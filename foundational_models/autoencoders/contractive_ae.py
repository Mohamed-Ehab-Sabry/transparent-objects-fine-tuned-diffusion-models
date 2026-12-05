
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from main_project.xai import TSNEExplainer


class ContractiveAutoencoder(nn.Module):

    def __init__(
        self,
        input_shape: tuple[int, ...],
        hidden_dims: list[int] = None,
        activation: str = "sigmoid",
        decoder_activation: str = None,
        output_activation: str = "sigmoid",
        reconstruction_loss: str = "mse",
        lr: float = 1e-3,
        contractive_weight: float = 1e-3,
        optimizer: str = "adam",
        device: str = "cpu",
    ):
        super().__init__()

        # Configuration
        self.input_shape = input_shape
        self.device = torch.device(device)
        self.flat_dim = math.prod(input_shape)

        self.hidden_dims = hidden_dims or [256, 128]
        self.contractive_weight = contractive_weight
        self.reconstruction_loss_name = reconstruction_loss

        # Validation
        if not input_shape or any(d <= 0 for d in input_shape):
            raise ValueError("input_shape must contain positive dimensions")

        if not self.hidden_dims or any(d <= 0 for d in self.hidden_dims):
            raise ValueError("hidden_dims must contain positive dimensions")

        if contractive_weight < 0:
            raise ValueError("contractive_weight must be non-negative")

        
        activations = {
            "relu": nn.ReLU,
            "leaky_relu": nn.LeakyReLU,
            "sigmoid": nn.Sigmoid,
            "tanh": nn.Tanh,
            "elu": nn.ELU,
            "gelu": nn.GELU,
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

   
    def forward(self, x):

        x = x.to(self.device).flatten(1)

        encoded = self.encoder(x)

        reconstructed = self.decoder(encoded)

        return reconstructed, encoded

    # Contractive loss (Jacobian Frobenius norm)
    def contractive_loss(self, x):

        # Enable gradients for input
        x = x.detach().requires_grad_(True)

        # Get encoded representation
        encoded = self.encoder(x)

        contractive_penalty = torch.zeros(
            (), device=self.device
        )

        # Calculate Jacobian norm
        for i in range(encoded.shape[1]):

            grad = torch.autograd.grad(
                outputs=encoded[:, i].sum(),
                inputs=x,
                create_graph=True,
                retain_graph=True
            )[0]

            # Squared L2 norm of each neuron's input gradient
            contractive_penalty = (
                contractive_penalty
                + grad.pow(2).sum(dim=1).mean()
            )

        return contractive_penalty


    def loss_function(self, x, reconstructed):

        x = x.to(self.device).flatten(1)

        if self.reconstruction_loss_name == "bce":
            if torch.any((x < 0) | (x > 1)):
                raise ValueError(
                    "BCE targets must be between 0 and 1"
                )

        reconstruction_loss = self.reconstruction_loss_fn(
            reconstructed, x
        )

        contractive_penalty = self.contractive_loss(x)

        total_loss = (
            reconstruction_loss
            + self.contractive_weight * contractive_penalty
        )

        return {
            "total_loss": total_loss,
            "reconstruction_loss": reconstruction_loss,
            "contractive_loss": contractive_penalty
        }

   
    def train_step(self, real_x):

        self.train()
        self.opt.zero_grad()

        x = real_x.to(self.device).flatten(1)

        reconstructed, encoded = self(x)

        losses = self.loss_function(
            x, reconstructed
        )

        losses["total_loss"].backward()

        self.opt.step()

        return {
            k: v.item() for k, v in losses.items()
        }

    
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
