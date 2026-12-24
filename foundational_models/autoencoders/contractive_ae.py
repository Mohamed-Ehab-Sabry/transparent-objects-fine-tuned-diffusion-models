
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContractiveAutoencoder(nn.Module):
    """
    General Convolutional Contractive Autoencoder.

    Expected input:
        [batch_size, channels, height, width]

    Height and width must be divisible by:
        2 ** len(hidden_dims)
    """

    def __init__(
        self,
        input_shape: tuple[int, int, int],
        hidden_dims: list[int] | None = None,
        activation: str = "relu",
        decoder_activation: str | None = None,
        output_activation: str = "sigmoid",
        reconstruction_loss: str = "mse",
        lr: float = 1e-3,
        contractive_weight: float = 1e-3,
        optimizer: str = "adam",
        device: str | None = None,
    ):
        super().__init__()

        # Input validation
        self.input_shape = tuple(input_shape)

        if len(self.input_shape) != 3 or any(
            dim <= 0 for dim in self.input_shape
        ):
            raise ValueError(
                "input_shape must be (channels, height, width) "
                "with positive dimensions."
            )

        # Hidden dimensions
        self.hidden_dims = (
            [128, 64] if hidden_dims is None else list(hidden_dims)
        )

        if not self.hidden_dims or any(
            not isinstance(dim, int) or dim <= 0
            for dim in self.hidden_dims
        ):
            raise ValueError(
                "hidden_dims must contain positive integers."
            )

        # Spatial dimensions validation
        downsample_factor = 2 ** len(self.hidden_dims)

        if (
            self.input_shape[1] % downsample_factor != 0
            or self.input_shape[2] % downsample_factor != 0
        ):
            raise ValueError(
                "Image height and width must be divisible by "
                f"{downsample_factor}."
            )

        # Configuration
        self.contractive_weight = float(contractive_weight)
        self.reconstruction_loss_name = reconstruction_loss
        self.activation_name = activation
        self.decoder_activation_name = (
            decoder_activation
            if decoder_activation is not None
            else activation
        )
        self.output_activation_name = output_activation
        self.optimizer_name = optimizer.lower()
        self.lr = float(lr)

        if self.contractive_weight < 0:
            raise ValueError(
                "contractive_weight must be non-negative."
            )

        if self.lr <= 0:
            raise ValueError("lr must be positive.")

        # Activations
        activations = {
            "relu": nn.ReLU,
            "leaky_relu": nn.LeakyReLU,
            "sigmoid": nn.Sigmoid,
            "tanh": nn.Tanh,
            "elu": nn.ELU,
            "gelu": nn.GELU,
        }

        if activation not in activations:
            raise ValueError("Unsupported encoder activation.")

        if self.decoder_activation_name not in activations:
            raise ValueError("Unsupported decoder activation.")

        output_activations = {
            "sigmoid": nn.Sigmoid,
            "tanh": nn.Tanh,
            "identity": nn.Identity,
        }

        if output_activation not in output_activations:
            raise ValueError("Unsupported output activation.")

        # Reconstruction loss
        reconstruction_losses = {
            "mse": F.mse_loss,
            "l1": F.l1_loss,
            "bce": F.binary_cross_entropy,
        }

        if reconstruction_loss not in reconstruction_losses:
            raise ValueError("Unsupported reconstruction loss.")

        if (
            reconstruction_loss == "bce"
            and output_activation != "sigmoid"
        ):
            raise ValueError(
                "BCE requires sigmoid output activation."
            )

        self.reconstruction_loss_fn = (
            reconstruction_losses[reconstruction_loss]
        )

        # Encoder
        Act = activations[activation]

        encoder_layers = []
        encoder_channels = (
            [self.input_shape[0]] + self.hidden_dims
        )

        for in_channels, out_channels in zip(
            encoder_channels[:-1],
            encoder_channels[1:],
        ):
            encoder_layers.extend([
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                ),
                Act(),
            ])

        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder
        DecoderAct = activations[self.decoder_activation_name]

        decoder_layers = []
        decoder_channels = list(reversed(encoder_channels))

        for index, (in_channels, out_channels) in enumerate(
            zip(
                decoder_channels[:-1],
                decoder_channels[1:],
            )
        ):
            decoder_layers.append(
                nn.ConvTranspose2d(
                    in_channels,
                    out_channels,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                )
            )

            if index < len(decoder_channels) - 2:
                decoder_layers.append(DecoderAct())

        decoder_layers.append(
            output_activations[output_activation]()
        )

        self.decoder = nn.Sequential(*decoder_layers)

        # Device
        selected_device = (
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.to(torch.device(selected_device))

        # Optimizer
        optimizers = {
            "adam": torch.optim.Adam,
            "adamw": torch.optim.AdamW,
        }

        if self.optimizer_name not in optimizers:
            raise ValueError("Unsupported optimizer.")

        self.opt = optimizers[self.optimizer_name](
            self.parameters(),
            lr=self.lr,
        )

    # Get the actual model device
    def _get_device(self):
        return next(self.parameters()).device

    # Input preparation
    def _prepare_input(self, x: torch.Tensor):

        if x.ndim != 4:
            raise ValueError(
                "Input must have shape "
                "[batch_size, channels, height, width]."
            )

        if tuple(x.shape[1:]) != self.input_shape:
            raise ValueError(
                f"Expected input shape {self.input_shape}, "
                f"but received {tuple(x.shape[1:])}."
            )

        return x.to(self._get_device())

    # Forward pass
    def forward(self, x: torch.Tensor):

        x = self._prepare_input(x)

        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)

        return reconstructed, encoded

    # Exact Jacobian Frobenius norm penalty
    def contractive_loss(
        self,
        encoded: torch.Tensor,
        input_images: torch.Tensor,
    ):

        encoded_flat = encoded.flatten(start_dim=1)

        contractive_penalty = encoded.new_zeros(())

        for index in range(encoded_flat.shape[1]):

            grad = torch.autograd.grad(
                outputs=encoded_flat[:, index].sum(),
                inputs=input_images,
                create_graph=True,
                retain_graph=True,
            )[0]

            contractive_penalty = (
                contractive_penalty
                + grad.pow(2).flatten(start_dim=1).sum(dim=1).mean()
            )

        return contractive_penalty

    # Total loss
    def loss_function(
        self,
        x: torch.Tensor,
        reconstructed: torch.Tensor,
        encoded: torch.Tensor,
        input_images: torch.Tensor,
    ):

        target = x.to(reconstructed.device)

        if self.reconstruction_loss_name == "bce":
            if torch.any((target < 0) | (target > 1)):
                raise ValueError(
                    "BCE targets must be between 0 and 1."
                )

        reconstruction_loss = self.reconstruction_loss_fn(
            reconstructed,
            target,
        )

        contractive_penalty = self.contractive_loss(
            encoded,
            input_images,
        )

        total_loss = (
            reconstruction_loss
            + self.contractive_weight * contractive_penalty
        )

        return {
            "total_loss": total_loss,
            "reconstruction_loss": reconstruction_loss,
            "contractive_loss": contractive_penalty,
        }

    # Single training step
    def train_step(self, real_x: torch.Tensor):

        self.train()

        real_x = self._prepare_input(real_x)

        self.opt.zero_grad(set_to_none=True)

        # Required for Jacobian calculation
        input_images = real_x.detach().requires_grad_(True)

        encoded = self.encoder(input_images)
        reconstructed = self.decoder(encoded)

        losses = self.loss_function(
            real_x,
            reconstructed,
            encoded,
            input_images,
        )

        losses["total_loss"].backward()

        self.opt.step()

        return {
            key: value.detach().item()
            for key, value in losses.items()
        }

    # Training loop
    def fit(self, dataloader, epochs: int = 20):

        if epochs <= 0:
            raise ValueError("epochs must be positive.")

        history = {
            "total_loss": [],
            "reconstruction_loss": [],
            "contractive_loss": [],
        }

        for epoch in range(1, epochs + 1):

            self.train()

            epoch_losses = {
                "total_loss": 0.0,
                "reconstruction_loss": 0.0,
                "contractive_loss": 0.0,
            }

            total_samples = 0

            for batch in dataloader:

                if isinstance(batch, dict):
                    real_x = batch["img"]

                elif isinstance(batch, (list, tuple)):
                    real_x = batch[0]

                else:
                    real_x = batch

                batch_size = real_x.size(0)

                batch_losses = self.train_step(real_x)

                for key in epoch_losses:
                    epoch_losses[key] += (
                        batch_losses[key] * batch_size
                    )

                total_samples += batch_size

            if total_samples == 0:
                raise ValueError("Dataloader is empty.")

            for key in epoch_losses:
                epoch_losses[key] /= total_samples
                history[key].append(epoch_losses[key])

            print(
                f"Epoch [{epoch}/{epochs}] | "
                f"Total: {history['total_loss'][-1]:.4f} | "
                f"Recon: {history['reconstruction_loss'][-1]:.4f} | "
                f"Contractive: "
                f"{history['contractive_loss'][-1]:.4f}"
            )

        return history

    # Encode
    @torch.no_grad()
    def encode(self, x: torch.Tensor):

        was_training = self.training

        try:
            self.eval()
            x = self._prepare_input(x)

            return self.encoder(x)

        finally:
            self.train(was_training)

    # Reconstruct
    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor):

        was_training = self.training

        try:
            self.eval()

            reconstructed, _ = self(x)

            return reconstructed

        finally:
            self.train(was_training)

    # Save checkpoint
    def save_checkpoint(
        self,
        path,
        extra_info: dict | None = None,
    ):

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "model_state_dict": self.state_dict(),
            "optimizer_state_dict": self.opt.state_dict(),

            "config": {
                "input_shape": self.input_shape,
                "hidden_dims": self.hidden_dims,
                "contractive_weight": self.contractive_weight,
                "reconstruction_loss": self.reconstruction_loss_name,
                "activation": self.activation_name,
                "decoder_activation": self.decoder_activation_name,
                "output_activation": self.output_activation_name,
                "optimizer": self.optimizer_name,
                "lr": self.lr,
            },
        }

        if extra_info is not None:
            checkpoint["extra_info"] = extra_info

        torch.save(checkpoint, path)

    # Load checkpoint
    def load_checkpoint(
        self,
        path,
        load_optimizer: bool = True,
    ):

        model_device = self._get_device()

        checkpoint = torch.load(
            path,
            map_location=model_device,
            weights_only=True,
        )

        config = checkpoint["config"]

        if tuple(config["input_shape"]) != self.input_shape:
            raise ValueError(
                "Checkpoint input_shape does not match this model."
            )

        if list(config["hidden_dims"]) != self.hidden_dims:
            raise ValueError(
                "Checkpoint hidden_dims do not match this model."
            )

        self.load_state_dict(checkpoint["model_state_dict"])

        if load_optimizer:
            if "optimizer_state_dict" in checkpoint:
                self.opt.load_state_dict(
                    checkpoint["optimizer_state_dict"]
                )

        return checkpoint.get("extra_info", {})
