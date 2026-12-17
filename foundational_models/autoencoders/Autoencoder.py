import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class AutoencoderEncoder(nn.Module):
    def __init__(self, input_shape: tuple[int, ...], latent_dim: int, hidden_dims=(512, 256)):
        super().__init__()
        flat_dim = math.prod(input_shape)

        layers = [nn.Flatten()]
        in_dim = flat_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.ReLU(inplace=True),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, latent_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AutoencoderDecoder(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        input_shape: tuple[int, ...],
        hidden_dims=(256, 512),
        output_activation: str | None = "sigmoid",
    ):
        super().__init__()
        self.input_shape = input_shape
        flat_dim = math.prod(input_shape)

        layers = []
        in_dim = latent_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.ReLU(inplace=True),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, flat_dim))
        if output_activation == "tanh":
            layers.append(nn.Tanh())
        elif output_activation == "sigmoid":
            layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.net(z)
        return out.view(z.size(0), *self.input_shape)


class Autoencoder(nn.Module):
    def __init__(
        self,
        input_shape: tuple[int, ...],
        latent_dim: int = 64,
        hidden_dims: tuple[int, ...] = (512, 256),
        output_activation: str | None = "sigmoid",
        lr: float = 1e-3,
        device: str = "cpu",
    ):
        super().__init__()
        self.input_shape = input_shape
        self.latent_dim = latent_dim
        self.device = torch.device(device)

        self.E = AutoencoderEncoder(input_shape, latent_dim, hidden_dims).to(self.device)
        self.D = AutoencoderDecoder(latent_dim, input_shape, hidden_dims[::-1], output_activation).to(self.device)

        self.opt = torch.optim.Adam(
            list(self.E.parameters()) + list(self.D.parameters()),
            lr=lr,
        )
        self.criterion = nn.MSELoss()

    def train_step(self, real_x: torch.Tensor) -> dict[str, float]:
        real_x = real_x.to(self.device)

        self.opt.zero_grad()
        recon = self.D(self.E(real_x))
        loss = self.criterion(recon, real_x)
        loss.backward()
        self.opt.step()

        return {"loss": loss.item()}

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.E(x.to(self.device))

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.D(z.to(self.device))

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.D(self.E(x.to(self.device)))