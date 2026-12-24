
from pathlib import Path
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenoisingAutoencoder(nn.Module):
    """
    General Convolutional Denoising Autoencoder.

    Expected input:
        [batch_size, channels, height, width]

    Supported noise types:
        - gaussian
        - masking
        - salt_pepper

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
        noise_type: str = "gaussian",
        noise_factor: float = 0.2,
        clamp_noisy_input: bool = True,
        reconstruction_loss: str = "mse",
        lr: float = 1e-3,
        optimizer: str = "adam",
        device: str | None = None,
    ):
        super().__init__()

        # Input validation
        self.input_shape = tuple(input_shape)

        if len(self.input_shape) != 3 or any(
            not isinstance(dim, int) or dim <= 0
            for dim in self.input_shape
        ):
            raise ValueError(
                "input_shape must be (channels, height, width) "
                "with positive integer dimensions."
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
        self.reconstruction_loss_name = reconstruction_loss
        self.activation_name = activation

        self.decoder_activation_name = (
            decoder_activation
            if decoder_activation is not None
            else activation
        )

        self.output_activation_name = output_activation

        self.noise_type = noise_type
        self.noise_factor = float(noise_factor)
        self.clamp_noisy_input = bool(clamp_noisy_input)

        self.optimizer_name = optimizer.lower()
        self.lr = float(lr)

        # Noise validation
        if noise_type not in {
            "gaussian",
            "masking",
            "salt_pepper",
        }:
            raise ValueError("Unsupported noise_type.")

        if not math.isfinite(self.noise_factor) or self.noise_factor < 0:
            raise ValueError(
                "noise_factor must be a finite non-negative number."
            )

        if noise_type in {"masking", "salt_pepper"}:
            if self.noise_factor > 1:
                raise ValueError(
                    f"{noise_type} noise_factor must be between 0 and 1."
                )

        if self.lr <= 0 or not math.isfinite(self.lr):
            raise ValueError("lr must be a finite positive number.")

        # Activation functions
        activations = {
            "relu": nn.ReLU,
            "leaky_relu": nn.LeakyReLU,
            "tanh": nn.Tanh,
            "elu": nn.ELU,
            "gelu": nn.GELU,
            "sigmoid": nn.Sigmoid,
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

    # Get actual model device
    def _get_device(self):
        return next(self.parameters()).device

    # Prepare input
    def _prepare_input(self, x: torch.Tensor):

        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a torch.Tensor.")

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

        if not x.is_floating_point():
            raise TypeError("Input images must have a floating-point dtype.")

        return x.to(self._get_device())

    # Add noise
    def add_noise(self, x: torch.Tensor):

        x = self._prepare_input(x)

        if self.noise_factor == 0:
            return x.clone()

        # Gaussian noise
        if self.noise_type == "gaussian":

            noisy_x = (
                x
                + torch.randn_like(x) * self.noise_factor
            )

        # Masking noise
        elif self.noise_type == "masking":

            keep_probability = 1.0 - self.noise_factor

            mask = torch.bernoulli(
                torch.full_like(x, keep_probability)
            )

            noisy_x = x * mask

        # Salt and pepper noise
        elif self.noise_type == "salt_pepper":

            random_values = torch.rand_like(x)

            half_factor = self.noise_factor / 2.0

            salt_mask = random_values < half_factor

            pepper_mask = (
                (random_values >= half_factor)
                & (random_values < self.noise_factor)
            )

            noisy_x = x.clone()

            noisy_x[salt_mask] = 1.0
            noisy_x[pepper_mask] = 0.0

        else:
            raise ValueError("Unsupported noise_type.")

        if self.clamp_noisy_input:
            noisy_x = torch.clamp(noisy_x, 0.0, 1.0)

        return noisy_x

    # Forward pass
    def forward(
        self,
        x: torch.Tensor,
        add_noise: bool | None = None,
    ):

        x = self._prepare_input(x)

        # Add noise by default during training only
        if add_noise is None:
            add_noise = self.training

        model_input = (
            self.add_noise(x)
            if add_noise
            else x
        )

        encoded = self.encoder(model_input)

        reconstructed = self.decoder(encoded)

        return reconstructed, encoded

    # Reconstruction loss
    def loss_function(
        self,
        clean_x: torch.Tensor,
        reconstructed: torch.Tensor,
    ):

        target = self._prepare_input(clean_x)

        if self.reconstruction_loss_name == "bce":

            if torch.any((target < 0) | (target > 1)):
                raise ValueError(
                    "BCE targets must be between 0 and 1."
                )

        loss = self.reconstruction_loss_fn(
            reconstructed,
            target,
        )

        return {"loss": loss}

    # Single training step
    def train_step(self, real_x: torch.Tensor):

        self.train()

        real_x = self._prepare_input(real_x)

        self.opt.zero_grad(set_to_none=True)

        # Noisy input -> clean target
        reconstructed, _ = self(
            real_x,
            add_noise=True,
        )

        losses = self.loss_function(
            real_x,
            reconstructed,
        )

        losses["loss"].backward()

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
            "loss": [],
        }

        for epoch in range(1, epochs + 1):

            self.train()

            total_loss = 0.0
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

                total_loss += (
                    batch_losses["loss"] * batch_size
                )

                total_samples += batch_size

            if total_samples == 0:
                raise ValueError("Dataloader is empty.")

            average_loss = total_loss / total_samples

            history["loss"].append(average_loss)

            print(
                f"Epoch [{epoch}/{epochs}] | "
                f"Loss: {average_loss:.4f}"
            )

        return history

    # Encode clean input
    @torch.no_grad()
    def encode(self, x: torch.Tensor):

        was_training = self.training

        try:
            self.eval()

            x = self._prepare_input(x)

            return self.encoder(x)

        finally:
            self.train(was_training)

    # Reconstruct input
    @torch.no_grad()
    def reconstruct(
        self,
        x: torch.Tensor,
        add_noise: bool = False,
    ):

        was_training = self.training

        try:
            self.eval()

            reconstructed, _ = self(
                x,
                add_noise=add_noise,
            )

            return reconstructed

        finally:
            self.train(was_training)

    # Denoise an already corrupted image
    @torch.no_grad()
    def denoise(self, x: torch.Tensor):

        return self.reconstruct(
            x,
            add_noise=False,
        )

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
                "activation": self.activation_name,
                "decoder_activation": self.decoder_activation_name,
                "output_activation": self.output_activation_name,
                "noise_type": self.noise_type,
                "noise_factor": self.noise_factor,
                "clamp_noisy_input": self.clamp_noisy_input,
                "reconstruction_loss": self.reconstruction_loss_name,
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

        expected_config = {
            "input_shape": self.input_shape,
            "hidden_dims": self.hidden_dims,
            "activation": self.activation_name,
            "decoder_activation": self.decoder_activation_name,
            "output_activation": self.output_activation_name,
            "noise_type": self.noise_type,
            "noise_factor": self.noise_factor,
            "clamp_noisy_input": self.clamp_noisy_input,
            "reconstruction_loss": self.reconstruction_loss_name,
            "optimizer": self.optimizer_name,
            "lr": self.lr,
        }

        for key, expected_value in expected_config.items():

            saved_value = config[key]

            if key == "input_shape":
                saved_value = tuple(saved_value)

            elif key == "hidden_dims":
                saved_value = list(saved_value)

            if saved_value != expected_value:
                raise ValueError(
                    f"Checkpoint mismatch for {key}: "
                    f"expected {expected_value}, got {saved_value}."
                )

        self.load_state_dict(
            checkpoint["model_state_dict"]
        )

        if load_optimizer:
            if "optimizer_state_dict" in checkpoint:
                self.opt.load_state_dict(
                    checkpoint["optimizer_state_dict"]
                )

        return checkpoint.get("extra_info", {})
