
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from main_project.xai import TSNEExplainer


class DenoisingAutoencoder(nn.Module):

    def __init__(
        self,
        input_shape: tuple[int, ...],
        hidden_dims: list[int] = None,
        activation: str = "relu",
        decoder_activation: str = None,
        output_activation: str = "sigmoid",
        noise_type: str = "gaussian",
        noise_factor: float = 0.3,
        clamp_noisy_input: bool = False,
        reconstruction_loss: str = "mse",
        lr: float = 1e-3,
        optimizer: str = "adam",
        device: str = "cpu",
    ):
        super().__init__()

        # Configuration
        self.input_shape = input_shape
        self.device = torch.device(device)
        self.flat_dim = math.prod(input_shape)

        self.hidden_dims = hidden_dims or [256, 128]
        self.noise_type = noise_type
        self.noise_factor = noise_factor
        self.clamp_noisy_input = clamp_noisy_input
        self.reconstruction_loss_name = reconstruction_loss

        # Validation
        if not input_shape or any(d <= 0 for d in input_shape):
            raise ValueError("input_shape must contain positive dimensions")

        if not self.hidden_dims or any(d <= 0 for d in self.hidden_dims):
            raise ValueError("hidden_dims must contain positive dimensions")

        if noise_factor < 0:
            raise ValueError("noise_factor must be non-negative")

        if noise_type not in {"gaussian", "salt_pepper"}:
            raise ValueError("Unsupported noise type")

        if noise_type == "salt_pepper" and noise_factor > 1:
            raise ValueError(
                "Salt and pepper noise_factor must be between 0 and 1"
            )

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
            raise ValueError("Unsupported encoder activation")

        if decoder_activation is None:
            decoder_activation = activation

        if decoder_activation not in activations:
            raise ValueError("Unsupported decoder activation")

        if output_activation not in {
            "sigmoid", "tanh", "identity"
        }:
            raise ValueError("Unsupported output activation")

        
        reconstruction_losses = {
            "mse": F.mse_loss,
            "l1": F.l1_loss,
            "bce": F.binary_cross_entropy,
        }

        if reconstruction_loss not in reconstruction_losses:
            raise ValueError("Unsupported reconstruction loss")

        if reconstruction_loss == "bce" and output_activation != "sigmoid":
            raise ValueError(
                "BCE requires sigmoid output activation"
            )

        self.reconstruction_loss_fn = reconstruction_losses[
            reconstruction_loss
        ]

        # Encoder
        Act = activations[activation]

        encoder_layers = []
        dimensions = [self.flat_dim] + self.hidden_dims

        for in_dim, out_dim in zip(
            dimensions[:-1], dimensions[1:]
        ):
            encoder_layers.extend([
                nn.Linear(in_dim, out_dim),
                Act()
            ])

        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder
        DecoderAct = activations[decoder_activation]

        decoder_layers = []
        decoder_dims = list(reversed(dimensions))

        for i in range(len(decoder_dims) - 1):

            decoder_layers.append(
                nn.Linear(
                    decoder_dims[i],
                    decoder_dims[i + 1]
                )
            )

            if i < len(decoder_dims) - 2:
                decoder_layers.append(DecoderAct())

        # Output activation
        output_activations = {
            "sigmoid": nn.Sigmoid,
            "tanh": nn.Tanh,
            "identity": nn.Identity,
        }

        decoder_layers.append(
            output_activations[output_activation]()
        )

        self.decoder = nn.Sequential(*decoder_layers)

        
        self.to(self.device)

        # Optimizer
        optimizers = {
            "adam": torch.optim.Adam,
            "adamw": torch.optim.AdamW,
        }

        if optimizer not in optimizers:
            raise ValueError("Unsupported optimizer")

        self.opt = optimizers[optimizer](
            self.parameters(),
            lr=lr
        )

    
    def add_noise(self, x):

        if self.noise_type == "gaussian":

            noise = torch.randn_like(x) * self.noise_factor
            noisy_x = x + noise

        elif self.noise_type == "salt_pepper":

            random_mask = torch.rand_like(x)

            salt_mask = random_mask < (self.noise_factor / 2)

            pepper_mask = (
                random_mask >= self.noise_factor / 2
            ) & (
                random_mask < self.noise_factor
            )

            noisy_x = x.clone()

            noisy_x[salt_mask] = 1.0
            noisy_x[pepper_mask] = 0.0

        if self.clamp_noisy_input:
            noisy_x = torch.clamp(noisy_x, 0.0, 1.0)

        return noisy_x

   
    def forward(self, x, add_noise=None):

        x = x.to(self.device).flatten(1)

        # Add noise only during training
        if add_noise is None:
            add_noise = self.training

        noisy_x = self.add_noise(x) if add_noise else x

        encoded = self.encoder(noisy_x)

        reconstructed = self.decoder(encoded)

        return reconstructed, encoded, noisy_x

    
    def loss_function(self, clean_x, reconstructed):

        clean_x = clean_x.to(self.device).flatten(1)

        if self.reconstruction_loss_name == "bce":
            if torch.any((clean_x < 0) | (clean_x > 1)):
                raise ValueError(
                    "BCE targets must be between 0 and 1"
                )

        reconstruction_loss = self.reconstruction_loss_fn(
            reconstructed,
            clean_x
        )

        return reconstruction_loss

    
    def train_step(self, real_x):

        self.train()
        self.opt.zero_grad()

        
        reconstructed, encoded, noisy_x = self(real_x)

        loss = self.loss_function(
            real_x,
            reconstructed
        )

        loss.backward()
        self.opt.step()

        return {
            "loss": loss.item()
        }

   
    @torch.no_grad()
    def denoise(self, x):

        self.eval()

        x = x.to(self.device).flatten(1)

        encoded = self.encoder(x)

        reconstructed = self.decoder(encoded)

        return reconstructed.view(
            x.size(0), *self.input_shape
        )

    # Reconstruct a clean input without adding noise
    @torch.no_grad()
    def reconstruct(self, x):

        self.eval()

        reconstructed, _, _ = self(
            x,
            add_noise=False
        )

        return reconstructed.view(
            x.size(0), *self.input_shape
        )

    # Extract latent representation
    @torch.no_grad()
    def encode(self, x):

        self.eval()

        x = x.to(self.device).flatten(1)

        return self.encoder(x)


    # Visualize latent representations using t-SNE
    @torch.no_grad()
    def visualize_tsne(
        self,
        x,
        labels=None,
        save_path=None,
        perplexity=30
    ):
        self.eval()

        # Extract latent features
        features = self.encode(x)

        # Apply the general t-SNE implementation
        tsne = TSNEExplainer(
            perplexity=perplexity,
            random_state=42
        )

        embeddings = tsne.fit_transform(features)

        # Plot results
        fig, ax = tsne.plot(
            embeddings,
            labels=labels,
            title=self.__class__.__name__ + " - t-SNE",
            save_path=save_path
        )

        return embeddings, fig, ax
