
import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseAutoencoder(nn.Module):

    def __init__(
        self,
        input_shape,
        hidden_dims=None,
        activation="sigmoid",
        decoder_activation=None,
        output_activation="sigmoid",
        reconstruction_loss="mse",
        sparsity_method="kl",
        sparsity_weight=1e-3,
        target_sparsity=0.05,
        lr=1e-3,
        optimizer="adam",
        device=None,
    ):
        super().__init__()

        # Configuration
        self.input_shape = tuple(input_shape)

        self.hidden_dims = (
            [32, 64] if hidden_dims is None else list(hidden_dims)
        )

        if not self.hidden_dims:
            raise ValueError("hidden_dims cannot be empty.")

        if any(dim <= 0 for dim in self.hidden_dims):
            raise ValueError("All hidden dimensions must be positive.")

        if len(self.input_shape) != 3:
            raise ValueError(
                "input_shape must be (channels, height, width)."
            )

        if any(dim <= 0 for dim in self.input_shape):
            raise ValueError("All input dimensions must be positive.")

        if sparsity_method not in ["kl", "l1"]:
            raise ValueError("sparsity_method must be 'kl' or 'l1'.")

        if not 0 < target_sparsity < 1:
            raise ValueError("target_sparsity must be between 0 and 1.")

        if sparsity_weight < 0:
            raise ValueError("sparsity_weight cannot be negative.")

        self.activation_name = activation
        self.decoder_activation_name = decoder_activation
        self.output_activation_name = output_activation
        self.reconstruction_loss_name = reconstruction_loss
        self.sparsity_method = sparsity_method
        self.sparsity_weight = sparsity_weight
        self.target_sparsity = target_sparsity
        self.lr = lr

        # Device
        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Activation factory
        def get_activation(name):
            activations = {
                "relu": nn.ReLU,
                "sigmoid": nn.Sigmoid,
                "tanh": nn.Tanh,
                "leaky_relu": nn.LeakyReLU,
            }

            if name is None:
                return nn.Identity()

            if name not in activations:
                raise ValueError(f"Unsupported activation: {name}")

            return activations[name]()

        # KL sparsity requires sigmoid encoder activations
        if self.sparsity_method == "kl" and activation != "sigmoid":
            raise ValueError(
                "KL sparsity requires sigmoid encoder activation."
            )

        # Encoder
        encoder_layers = []
        in_channels = self.input_shape[0]

        for out_channels in self.hidden_dims:
            encoder_layers.extend([
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                ),
                get_activation(activation),
            ])

            in_channels = out_channels

        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder
        decoder_layers = []
        reversed_dims = self.hidden_dims[::-1]

        for i in range(len(reversed_dims) - 1):
            decoder_layers.extend([
                nn.ConvTranspose2d(
                    reversed_dims[i],
                    reversed_dims[i + 1],
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                ),
                get_activation(
                    self.decoder_activation_name or activation
                ),
            ])

        # Final reconstruction layer
        decoder_layers.append(
            nn.ConvTranspose2d(
                reversed_dims[-1],
                self.input_shape[0],
                kernel_size=3,
                stride=2,
                padding=1,
                output_padding=1,
            )
        )

        if self.output_activation_name is not None:
            decoder_layers.append(
                get_activation(self.output_activation_name)
            )

        self.decoder = nn.Sequential(*decoder_layers)

        # Reconstruction loss
        if reconstruction_loss == "mse":
            self.reconstruction_criterion = nn.MSELoss()

        elif reconstruction_loss == "l1":
            self.reconstruction_criterion = nn.L1Loss()

        elif reconstruction_loss == "bce":
            if output_activation != "sigmoid":
                raise ValueError(
                    "BCE requires sigmoid output activation."
                )

            self.reconstruction_criterion = nn.BCELoss()

        else:
            raise ValueError(
                "reconstruction_loss must be mse, l1, or bce."
            )

        # Optimizer
        if optimizer.lower() == "adam":
            self.optimizer = torch.optim.Adam(
                self.parameters(), lr=self.lr
            )

        elif optimizer.lower() == "sgd":
            self.optimizer = torch.optim.SGD(
                self.parameters(), lr=self.lr
            )

        else:
            raise ValueError("Unsupported optimizer.")

        self.to(self.device)

    # Forward pass
    def forward(self, x):
        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)

        # Handle odd input dimensions
        if reconstructed.shape != x.shape:
            reconstructed = F.interpolate(
                reconstructed,
                size=x.shape[2:],
                mode="bilinear",
                align_corners=False,
            )

        return reconstructed, encoded

    # Sparsity loss
    def sparsity_loss(self, encoded):
        if self.sparsity_method == "l1":
            return torch.mean(torch.abs(encoded))

        elif self.sparsity_method == "kl":

            eps = 1e-8

            # Average activation for each channel
            rho_hat = encoded.mean(
                dim=(0, 2, 3)
            ).clamp(eps, 1 - eps)

            rho = torch.full_like(
                rho_hat, self.target_sparsity
            )

            kl_loss = (
                rho * torch.log(rho / rho_hat)
                +
                (1 - rho)
                * torch.log(
                    (1 - rho) / (1 - rho_hat)
                )
            )

            return kl_loss.mean()

    # Total loss
    def loss_function(self, reconstructed, original, encoded):

        reconstruction = self.reconstruction_criterion(
            reconstructed, original
        )

        sparsity = self.sparsity_loss(encoded)

        total_loss = (
            reconstruction
            + self.sparsity_weight * sparsity
        )

        return {
            "total_loss": total_loss,
            "reconstruction_loss": reconstruction,
            "sparsity_loss": sparsity,
        }

    # Single training step
    def train_step(self, x):

        self.train()

        # Always use the actual model device
        model_device = next(self.parameters()).device
        x = x.to(model_device)

        self.optimizer.zero_grad()

        reconstructed, encoded = self.forward(x)

        losses = self.loss_function(
            reconstructed, x, encoded
        )

        losses["total_loss"].backward()

        self.optimizer.step()

        return {
            key: value.item()
            for key, value in losses.items()
        }

    # Training loop
    def fit(self, dataloader, epochs=10):

        history = {
            "total_loss": [],
            "reconstruction_loss": [],
            "sparsity_loss": [],
        }

        model_device = next(self.parameters()).device

        for epoch in range(epochs):

            self.train()

            epoch_losses = {
                "total_loss": 0.0,
                "reconstruction_loss": 0.0,
                "sparsity_loss": 0.0,
            }

            total_samples = 0

            for batch in dataloader:

                if isinstance(batch, dict):
                    x = batch["img"]

                elif isinstance(batch, (list, tuple)):
                    x = batch[0]

                else:
                    x = batch

                x = x.to(model_device)

                batch_size = x.size(0)

                self.optimizer.zero_grad()

                reconstructed, encoded = self.forward(x)

                losses = self.loss_function(
                    reconstructed, x, encoded
                )

                losses["total_loss"].backward()

                self.optimizer.step()

                # Weighted average by number of samples
                for key in epoch_losses:
                    epoch_losses[key] += (
                        losses[key].item() * batch_size
                    )

                total_samples += batch_size

            if total_samples == 0:
                raise ValueError("Dataloader is empty.")

            for key in epoch_losses:
                epoch_losses[key] /= total_samples
                history[key].append(epoch_losses[key])

            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Total: {epoch_losses['total_loss']:.6f} | "
                f"Reconstruction: "
                f"{epoch_losses['reconstruction_loss']:.6f} | "
                f"Sparsity: {epoch_losses['sparsity_loss']:.6f}"
            )

        return history

    # Reconstruction
    @torch.no_grad()
    def reconstruct(self, x):

        was_training = self.training
        self.eval()

        model_device = next(self.parameters()).device
        x = x.to(model_device)

        reconstructed, _ = self.forward(x)

        self.train(was_training)

        return reconstructed

    # Encoding
    @torch.no_grad()
    def encode(self, x):

        was_training = self.training
        self.eval()

        model_device = next(self.parameters()).device
        x = x.to(model_device)

        encoded = self.encoder(x)

        self.train(was_training)

        return encoded

    # Save checkpoint
    def save_checkpoint(self, path, extra_info=None):

        checkpoint = {
            "model_state_dict": self.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),

            "config": {
                "input_shape": self.input_shape,
                "hidden_dims": self.hidden_dims,
                "activation": self.activation_name,
                "decoder_activation": self.decoder_activation_name,
                "output_activation": self.output_activation_name,
                "reconstruction_loss": self.reconstruction_loss_name,
                "sparsity_method": self.sparsity_method,
                "sparsity_weight": self.sparsity_weight,
                "target_sparsity": self.target_sparsity,
                "lr": self.lr,
            },
        }

        if extra_info is not None:
            checkpoint["extra_info"] = extra_info

        torch.save(checkpoint, path)

    # Load checkpoint
    def load_checkpoint(self, path):

        model_device = next(self.parameters()).device

        checkpoint = torch.load(
            path,
            map_location=model_device,
            weights_only=True,
        )

        self.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        return checkpoint.get("extra_info", {})
