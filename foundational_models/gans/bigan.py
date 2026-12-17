import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import math

class BiGANEncoder(nn.Module):
  def __init__(self, input_shape: tuple[int, ...], latent_dim: int, hidden_dims=(512, 256)):
        super().__init__()
        self.input_shape = input_shape
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims
        flat_dim = math.prod(input_shape)

        layers = [nn.Flatten()]
        in_dim = flat_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.LeakyReLU(0.2, inplace=True),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, latent_dim))
        self.net = nn.Sequential(*layers)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class BiGANDecoder(nn.Module):
    def __init__(self,latent_dim:int, input_shape:tuple[int,...],
                hidden_dims=(256, 512),output_activation: str | None = "tanh"):
        super().__init__()
        self.latent_dim = latent_dim
        self.input_shape = input_shape
        self.hidden_dims = hidden_dims
        self.output_activation = output_activation
        flat_dim=math.prod(input_shape)

        layers = []
        in_dim = latent_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.LeakyReLU(0.2, inplace=True),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, flat_dim))
        if output_activation == "tanh":
                layers.append(nn.Tanh())       # For data scaled to [-1, 1]
        elif output_activation == "sigmoid":
                layers.append(nn.Sigmoid())    # For data scaled to [0, 1]
        self.net=nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
            out= self.net(z)
            return out.view(z.size(0),*self.input_shape)
    
class BiGANDiscriminator(nn.Module):
    """Evaluates joint pairs (x, z) and outputs real/fake logits."""
    def __init__(self, input_shape: tuple[int, ...], latent_dim: int, hidden_dims=(512, 256)):
        super().__init__()
        flat_dim = math.prod(input_shape)
        self.flatten = nn.Flatten()

        layers = []
        in_dim = flat_dim + latent_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout(0.2),
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x_flat = self.flatten(x)
        xz = torch.cat([x_flat, z], dim=1)
        return self.net(xz)


    
class BiGAN(nn.Module):
    """Dimension-agnostic Bidirectional GAN."""
    def __init__(
        self, 
        input_shape: tuple[int, ...],
        latent_dim: int = 64,
        hidden_dims: tuple[int, ...] = (512, 256),
        output_activation: str | None = None,
        lr: float = 2e-4,
        device: str = "cpu",
    ):
        super().__init__()
        self.input_shape = input_shape
        self.latent_dim = latent_dim
        self.device = torch.device(device)

        self.E = BiGANEncoder(input_shape, latent_dim, hidden_dims).to(self.device)
        self.G = BiGANDecoder(latent_dim, input_shape, hidden_dims[::-1], output_activation).to(self.device)
        self.D = BiGANDiscriminator(input_shape, latent_dim, hidden_dims).to(self.device)

        # G and E are optimized jointly against D
        self.opt_GE = torch.optim.Adam(
            list(self.G.parameters()) + list(self.E.parameters()),
            lr=lr,
            betas=(0.5, 0.999),
        )
        self.opt_D = torch.optim.Adam(self.D.parameters(), lr=lr, betas=(0.5, 0.999))
        self.criterion = nn.BCEWithLogitsLoss()

    def train_step(self, real_x: torch.Tensor) -> dict[str, float]:
        real_x = real_x.to(self.device)
        batch_size = real_x.size(0)

        real_labels = torch.ones(batch_size, 1, device=self.device)
        fake_labels = torch.zeros(batch_size, 1, device=self.device)

        # Sample prior z ~ N(0, I)
        z_prior = torch.randn(batch_size, self.latent_dim, device=self.device)

        # 1. Update Discriminator D: maximize log D(x, E(x)) + log(1 - D(G(z), z))
        self.opt_D.zero_grad()
        with torch.no_grad():
            z_enc = self.E(real_x)
            fake_x = self.G(z_prior)

        d_real = self.D(real_x, z_enc)
        d_fake = self.D(fake_x, z_prior)
        loss_D = self.criterion(d_real, real_labels) + self.criterion(d_fake, fake_labels)
        loss_D.backward()
        self.opt_D.step()

        # 2. Update Generator G and Encoder E simultaneously
        self.opt_GE.zero_grad()
        z_enc = self.E(real_x)
        fake_x = self.G(z_prior)

        d_real = self.D(real_x, z_enc)
        d_fake = self.D(fake_x, z_prior)
        # Fool D into classifying (real_x, E(real_x)) as fake and (G(z), z) as real
        loss_GE = self.criterion(d_real, fake_labels) + self.criterion(d_fake, real_labels)
        loss_GE.backward()
        self.opt_GE.step()

        return {"loss_D": loss_D.item(), "loss_GE": loss_GE.item()}

    def fit(self, dataloader, epochs=20):
        self.train()
        for epoch in range(epochs):
            running_loss_D = 0.0
            running_loss_GE = 0.0
            for batch in dataloader:
                # Handle cases where dataloader returns (data, targets)
                real_x = batch[0] if isinstance(batch, (list, tuple)) else batch
                losses = self.train_step(real_x)
                running_loss_D += losses["loss_D"]
                running_loss_GE += losses["loss_GE"]
            
            avg_loss_D = running_loss_D / len(dataloader)
            avg_loss_GE = running_loss_GE / len(dataloader)
            print(f"Epoch [{epoch+1}/{epochs}] | Loss D: {avg_loss_D:.4f} | Loss GE: {avg_loss_GE:.4f}")

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.E(x.to(self.device))

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.G(self.E(x.to(self.device)))