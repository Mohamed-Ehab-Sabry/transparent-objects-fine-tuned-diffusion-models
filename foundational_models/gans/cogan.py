"""Coupled GAN (CoGAN) on unpaired MNIST (normal vs. inverted domains).

Run from the repository root:
    python -m foundational_models.gans.cogan              # check, train, and evaluate
    python -m foundational_models.gans.cogan --check-only # architecture & gradient tests
    python -m foundational_models.gans.cogan --eval-only  # evaluate saved weights
"""

from __future__ import annotations

import argparse
import math
# from pathlib import Pathq

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.parametrizations import spectral_norm
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# # ---------------------------------------------------------------------------
# # Paths & Defaults (resolved relative to repository root)
# # ---------------------------------------------------------------------------
# PROJECT_ROOT = Path(__file__).resolve().parents[2]
# DATA_DIR = PROJECT_ROOT / "data"
# WEIGHTS_DIR = PROJECT_ROOT / "weights"
# OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "cogan"

DEFAULT_LATENT_DIM = 100
DEFAULT_IMG_CHANNELS = 1
DEFAULT_BATCH_SIZE = 64


# ---------------------------------------------------------------------------
# Model & Initialization Helpers
# ---------------------------------------------------------------------------
def init_weights(m: nn.Module) -> None:
    """Initialize Conv/ConvTranspose (including spectral_norm) and BatchNorm weights in place."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        if hasattr(m, "parametrizations") and "weight" in m.parametrizations:
            nn.init.normal_(m.parametrizations.weight.original, mean=0.0, std=0.02)
        else:
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)

    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, mean=1.0, std=0.02)
        nn.init.constant_(m.bias, 0.0)


class CoupledGenerator(nn.Module):
    """Generates aligned pairs (Domain 1, Domain 2) from a shared latent stem."""

    def __init__(self, latent_dim: int = DEFAULT_LATENT_DIM, img_channels: int = DEFAULT_IMG_CHANNELS):
        super().__init__()
        self.latent_dim = latent_dim
        self.img_channels = img_channels

        self.shared_stem = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 128, kernel_size=7, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # Keep exact attribute names (branch_1, branch_2) for checkpoint compatibility
        self.branch_1 = nn.Sequential(
            nn.ConvTranspose2d(64, img_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )
        self.branch_2 = nn.Sequential(
            nn.ConvTranspose2d(64, img_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shared_features = self.shared_stem(z)
        return self.branch_1(shared_features), self.branch_2(shared_features)

    @torch.no_grad()
    def generate(self, num_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
        device = next(self.parameters()).device
        z = torch.randn(num_samples, self.latent_dim, 1, 1, device=device)
        return self.forward(z)


class CoupledDiscriminator(nn.Module):
    """Scores Domain 1 and Domain 2 with separate early layers and a shared spectral-norm head."""

    def __init__(self, img_channels: int = DEFAULT_IMG_CHANNELS):
        super().__init__()
        self.img_channels = img_channels

        # Keep exact attribute names (branch1, branch2) for checkpoint compatibility
        self.branch1 = nn.Sequential(
            spectral_norm(nn.Conv2d(img_channels, 64, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.branch2 = nn.Sequential(
            spectral_norm(nn.Conv2d(img_channels, 64, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.shared_head = nn.Sequential(
            spectral_norm(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(128, 1, kernel_size=7, stride=1, padding=0)),
        )

    def forward(self, x_1: torch.Tensor, x_2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_1 = self.shared_head(self.branch1(x_1))
        x_2 = self.shared_head(self.branch2(x_2))
        return x_1.view(x_1.size(0), 1), x_2.view(x_2.size(0), 1)
