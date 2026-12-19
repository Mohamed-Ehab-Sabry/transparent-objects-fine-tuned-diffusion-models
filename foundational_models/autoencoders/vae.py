import torch
import torch.nn as nn


class ConvVAE(nn.Module):
    def __init__(self, latent_dim: int = 128, image_size: int = 128):
        super().__init__()
        if image_size % 16 != 0:
            raise ValueError(f"image_size must be divisible by 16, got {image_size}")

        self.latent_dim = latent_dim
        self.image_size = image_size
        self.feature_hw = image_size // 16

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.flattened_size = 256 * (self.feature_hw ** 2)
        self.to_mu = nn.Linear(self.flattened_size, latent_dim)
        self.to_logvar = nn.Linear(self.flattened_size, latent_dim)
        self.from_latent = nn.Linear(latent_dim, self.flattened_size)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, images: torch.Tensor):
        encoded = self.encoder(images).flatten(start_dim=1)
        return self.to_mu(encoded), self.to_logvar(encoded).clamp(min=-20, max=20)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        decoded = self.from_latent(latent).view(-1, 256, self.feature_hw, self.feature_hw)
        return self.decoder(decoded)

    def forward(self, images: torch.Tensor):
        mu, logvar = self.encode(images)
        latent = self.reparameterize(mu, logvar) if self.training else mu
        return self.decode(latent), mu, logvar

