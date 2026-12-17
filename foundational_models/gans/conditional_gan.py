import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import math
hidden_dim=128

class CGANGenerator(nn.Module):
    """Generates conditioned samples G(z, y) matching data_shape."""
    def __init__(
        self,
        latent_dim: int,
        data_shape: int | tuple[int, ...],
        num_classes: int,
        hidden_dim: int = 256,
        output_activation: str | None = "sigmoid",
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.out_shape = (data_shape,) if isinstance(data_shape, int) else data_shape
        data_dim = math.prod(self.out_shape)
        in_features = latent_dim + num_classes

        layers = [
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(2 * hidden_dim, data_dim),
        ]
        if output_activation == "sigmoid":
            layers.append(nn.Sigmoid())
        elif output_activation == "tanh":
            layers.append(nn.Tanh())

        self.net = nn.Sequential(*layers)

    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if labels.dim() == 1:
            labels_oh = F.one_hot(labels.long(), num_classes=self.num_classes).float()
        else:
            labels_oh = labels.float()
        zy = torch.cat((noise, labels_oh), dim=1)
        out = self.net(zy)
        return out.view(noise.size(0), *self.out_shape)


class CGANDiscriminator(nn.Module):
    """Evaluates (x, y) pairs and outputs real/fake logits."""
    def __init__(self, num_classes: int, data_shape: int | tuple[int, ...], hidden_dim: int = 256):
        super().__init__()
        self.num_classes = num_classes
        data_dim = data_shape if isinstance(data_shape, int) else math.prod(data_shape)
        in_features = data_dim + num_classes

        self.flatten = nn.Flatten()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        x_flat = self.flatten(x)
        if labels.dim() == 1:
            labels_oh = F.one_hot(labels.long(), num_classes=self.num_classes).float()
        else:
            labels_oh = labels.float()
        xy = torch.cat((x_flat, labels_oh), dim=1)
        return self.net(xy)    


class cGAN(nn.Module):
    """Conditional GAN wrapper with training and class-conditioned sampling."""
    def __init__(
        self,
        data_shape: int | tuple[int, ...],
        num_classes: int,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        output_activation: str | None = "sigmoid",
        lr: float = 2e-4,
        device: str = "cpu",
    ):
        super().__init__()
        self.data_shape = data_shape
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.device = torch.device(device)

        self.G = CGANGenerator(latent_dim, data_shape, num_classes, hidden_dim, output_activation).to(self.device)
        self.D = CGANDiscriminator(num_classes, data_shape, hidden_dim).to(self.device)

        self.opt_G = torch.optim.Adam(self.G.parameters(), lr=lr, betas=(0.5, 0.999))
        self.opt_D = torch.optim.Adam(self.D.parameters(), lr=lr, betas=(0.5, 0.999))
        self.criterion = nn.BCEWithLogitsLoss()

    def train_step(self, real_x: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
        real_x = real_x.to(self.device)
        labels = labels.to(self.device)
        batch_size = real_x.size(0)

        real_targets = torch.ones(batch_size, 1, device=self.device)
        fake_targets = torch.zeros(batch_size, 1, device=self.device)
        noise = torch.randn(batch_size, self.latent_dim, device=self.device)

        # 1. Update Discriminator: maximize log D(x, y) + log(1 - D(G(z, y), y))
        self.opt_D.zero_grad()
        with torch.no_grad():
            fake_x = self.G(noise, labels)

        d_real = self.D(real_x, labels)
        d_fake = self.D(fake_x, labels)
        loss_D = self.criterion(d_real, real_targets) + self.criterion(d_fake, fake_targets)
        loss_D.backward()
        self.opt_D.step()

        # 2. Update Generator: maximize log D(G(z, y), y)
        self.opt_G.zero_grad()
        fake_x = self.G(noise, labels)
        d_fake = self.D(fake_x, labels)
        loss_G = self.criterion(d_fake, real_targets)
        loss_G.backward()
        self.opt_G.step()

        return {"loss_D": loss_D.item(), "loss_G": loss_G.item()}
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
    def generate(self, labels: torch.Tensor) -> torch.Tensor:
        labels = labels.to(self.device)
        noise = torch.randn(labels.size(0), self.latent_dim, device=self.device)
        return self.G(noise, labels)    