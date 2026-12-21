import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from main_project.xai import CrossAttention1d


def _context_token_count(dim, max_tokens=8):
    """Largest token count <= max_tokens that evenly divides dim."""
    for tokens in range(min(max_tokens, dim), 0, -1):
        if dim % tokens == 0:
            return tokens
    return 1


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
        use_cross_attn: bool = True,
    ):
        super().__init__()
        self.input_shape = input_shape
        flat_dim = math.prod(input_shape)

        # Cross-attention context: latent z split into a small set of tokens
        self.ctx_tokens = _context_token_count(latent_dim)
        self.ctx_dim = latent_dim // self.ctx_tokens

        first_dim = hidden_dims[0] if hidden_dims else flat_dim
        self.head = nn.Sequential(
            nn.Linear(latent_dim, first_dim),
            nn.ReLU(inplace=True),
        )

        layers = []
        in_dim = first_dim
        for h_dim in hidden_dims[1:]:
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
        self.tail = nn.Sequential(*layers)

        self.cross_attn = (
            CrossAttention1d(first_dim, self.ctx_dim)
            if use_cross_attn
            else None
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.head(z)
        if self.cross_attn is not None:
            context = z.view(z.size(0), self.ctx_tokens, self.ctx_dim)
            h = self.cross_attn(h, context)
        out = self.tail(h)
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
        use_cross_attn: bool = True,
    ):
        super().__init__()
        self.input_shape = input_shape
        self.latent_dim = latent_dim
        self.device = torch.device(device)

        self.E = AutoencoderEncoder(input_shape, latent_dim, hidden_dims).to(self.device)
        self.D = AutoencoderDecoder(
            latent_dim,
            input_shape,
            hidden_dims[::-1],
            output_activation,
            use_cross_attn,
        ).to(self.device)

        self.opt = torch.optim.Adam(
            list(self.E.parameters()) + list(self.D.parameters()),
            lr=lr,
        )
        self.criterion = nn.MSELoss()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.D(self.E(x.to(self.device)))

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
