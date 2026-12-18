import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import math
hidden_dim=128



class CGANGenerator(nn.Module):
    def __init__(self, latent_dim=128, data_shape=(3, 128, 128), num_classes=5, base_channels=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.fc = nn.Sequential(
            nn.Linear(latent_dim + num_classes, base_channels * 8 * 4 * 4, bias=False),
            nn.BatchNorm1d(base_channels * 8 * 4 * 4),
            nn.ReLU(inplace=True),
        )
        self.conv_net = nn.Sequential(
            nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels, base_channels // 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base_channels // 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels // 2, data_shape[0], 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, noise, labels):
        y = F.one_hot(labels.long(), num_classes=self.num_classes).float()
        x = self.fc(torch.cat((noise, y), dim=1)).view(noise.size(0), -1, 4, 4)
        return self.conv_net(x)

class CGANDiscriminator(nn.Module):
    """Convolutional Conditional Discriminator D(x, y) for 3x128x128 images."""
    def __init__(
        self,
        num_classes: int = 5,
        data_shape: tuple[int, int, int] = (3, 128, 128),
        base_channels: int = 64,
    ):
        super().__init__()
        self.num_classes = num_classes
        in_channels = data_shape[0] + num_classes

        # Downsample: 128x128 -> 64x64 -> 32x32 -> 16x16 -> 8x8 -> 4x4 -> 1x1
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, base_channels // 2, 4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base_channels // 2, base_channels, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base_channels * 2, base_channels * 4, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base_channels * 4, base_channels * 8, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 8),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base_channels * 8, 1, 4, stride=1, padding=0, bias=False),
        )

    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if labels.dim() == 1:
            labels_oh = F.one_hot(labels.long(), num_classes=self.num_classes).float()
        else:
            labels_oh = labels.float()
        # Expand class channels spatially to match (B, num_classes, H, W)
        y_map = labels_oh.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, x.size(2), x.size(3))
        xy = torch.cat((x, y_map), dim=1)
        return self.net(xy).view(x.size(0), 1)



class cGAN(nn.Module):
    """Conditional GAN wrapper with training and class-conditioned sampling."""
    def __init__(
        self,
        data_shape: tuple[int, int, int] = (3, 128, 128),
        num_classes: int = 5,
        latent_dim: int = 128,
        hidden_dim: int = 64,
        output_activation: str = "tanh",
        lr: float = 2e-4,
        device: str = "cuda",
    ):
        super().__init__()
        self.data_shape = data_shape
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.G = CGANGenerator(latent_dim, data_shape, num_classes, hidden_dim).to(self.device)
        self.D = CGANDiscriminator(num_classes, data_shape, hidden_dim).to(self.device)

        

        self.opt_G = torch.optim.Adam(self.G.parameters(), lr=lr, betas=(0.5, 0.999))
        self.opt_D = torch.optim.Adam(self.D.parameters(), lr=lr, betas=(0.5, 0.999))
        self.criterion = nn.BCEWithLogitsLoss()
   
    def train_step(self, real_x: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
        real_x = real_x.to(self.device)
        labels = labels.to(self.device)
        batch_size = real_x.size(0)

        # Label smoothing (0.9 instead of 1.0) stabilizes GAN training on glass edges
        real_targets = torch.full((batch_size, 1), 0.9, device=self.device)
        fake_targets = torch.zeros(batch_size, 1, device=self.device)
        noise = torch.randn(batch_size, self.latent_dim, device=self.device)

        # 1. Update Discriminator
        self.opt_D.zero_grad()
        with torch.no_grad():
            fake_x = self.G(noise, labels)

        d_real = self.D(real_x, labels)
        d_fake = self.D(fake_x, labels)
        loss_D = self.criterion(d_real, real_targets) + self.criterion(d_fake, fake_targets)
        loss_D.backward()
        self.opt_D.step()

        # 2. Update Generator
        self.opt_G.zero_grad()
        fake_x = self.G(noise, labels)
        d_fake = self.D(fake_x, labels)
        loss_G = self.criterion(d_fake, torch.ones(batch_size, 1, device=self.device))
        loss_G.backward()
        self.opt_G.step()

        return {"loss_D": loss_D.item(), "loss_G": loss_G.item()}

    @torch.no_grad()
    def generate(self, labels: torch.Tensor,noise=None) -> torch.Tensor:

        self.G.eval()
        if noise is None:
            noise = torch.randn(num_samples, self.latent_dim, device=self.device)
        else:
            noise = noise.to(self.device)
        
        labels = labels.to(self.device)
        imgs = self.G(noise, labels)
        return imgs