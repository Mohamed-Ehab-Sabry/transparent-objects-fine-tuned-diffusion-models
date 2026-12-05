
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from main_project.xai import TSNEExplainer


class SparseAutoencoder(nn.Module):

    def __init__(
        self,
        input_shape: tuple[int, ...],
        hidden_dims: list[int] = None,
        activation: str = "relu",
        decoder_activation: str = None,
        output_activation: str = "sigmoid",
        reconstruction_loss: str = "mse",
        sparsity_method: str = "l1",
        sparsity_weight: float = 1e-3,
        target_sparsity: float = 0.05,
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
        self.sparsity_weight = sparsity_weight
        self.target_sparsity = target_sparsity
        self.sparsity_method = sparsity_method
        self.reconstruction_loss_name = reconstruction_loss

        # Validation
        if not input_shape or any(d <= 0 for d in input_shape):
            raise ValueError("input_shape must contain positive dimensions")

        if not self.hidden_dims or any(d <= 0 for d in self.hidden_dims):
            raise ValueError("hidden_dims must contain positive dimensions")

        if sparsity_weight < 0:
            raise ValueError("sparsity_weight must be non-negative")

        if not 0 < target_sparsity < 1:
            raise ValueError("target_sparsity must be between 0 and 1")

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

        # Reconstruction loss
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

        # Sparsity method
        if sparsity_method not in {"l1", "kl"}:
            raise ValueError("Unsupported sparsity method")

        if sparsity_method == "kl" and activation != "sigmoid":
            raise ValueError(
                "KL sparsity requires sigmoid encoder activation"
            )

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

    
    def forward(self, x):

        x = x.to(self.device).flatten(1)

        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)

        return reconstructed, encoded

    
    def sparsity_loss(self, encoded):

        if self.sparsity_method == "l1":

            return encoded.abs().mean()

        elif self.sparsity_method == "kl":

            eps = 1e-8

            # Average activation of each hidden neuron
            rho_hat = encoded.mean(dim=0)

            # Avoid log(0)
            rho_hat = rho_hat.clamp(eps, 1 - eps)

            rho = self.target_sparsity

            kl_loss = (
                rho * torch.log(rho / rho_hat)
                + (1 - rho) * torch.log(
                    (1 - rho) / (1 - rho_hat)
                )
            )

            return kl_loss.mean()

    # Loss function
    def loss_function(self, x, reconstructed, encoded):

        x = x.to(self.device).flatten(1)

        if self.reconstruction_loss_name == "bce":
            if torch.any((x < 0) | (x > 1)):
                raise ValueError(
                    "BCE targets must be between 0 and 1"
                )

        reconstruction_loss = self.reconstruction_loss_fn(
            reconstructed, x
        )

        sparsity_loss = self.sparsity_loss(encoded)

        total_loss = (
            reconstruction_loss
            + self.sparsity_weight * sparsity_loss
        )

        return {
            "total_loss": total_loss,
            "reconstruction_loss": reconstruction_loss,
            "sparsity_loss": sparsity_loss
        }

    # One training step
    def train_step(self, real_x):

        self.train()
        self.opt.zero_grad()

        reconstructed, encoded = self(real_x)

        losses = self.loss_function(
            real_x, reconstructed, encoded
        )

        losses["total_loss"].backward()

        self.opt.step()

        return {
            k: v.item() for k, v in losses.items()
        }

    # Reconstruct input
    @torch.no_grad()
    def reconstruct(self, x):

        self.eval()

        reconstructed, _ = self(x)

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

        # Apply t-SNE
        tsne = TSNEExplainer(
            perplexity=perplexity,
            random_state=42
        )

        embeddings = tsne.fit_transform(features)

        # Plot results
        fig, ax = tsne.plot(
            embeddings,
            labels=labels,
            title="Sparse Autoencoder - t-SNE",
            save_path=save_path
        )

        return embeddings, fig, ax

