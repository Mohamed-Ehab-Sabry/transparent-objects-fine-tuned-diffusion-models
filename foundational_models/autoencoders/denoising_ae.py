import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv_ae import ConvAutoencoder


class DenoisingAutoencoder(ConvAutoencoder):
    arch = "denoising_cnn_ae"

    def __init__(self, input_shape=(3, 128, 128), noise_std=0.15, lr=1e-3, device="cuda"):
        super().__init__(input_shape, nn.ReLU(inplace=True), lr, device)
        self.noise_std = noise_std

    def add_noise(self, x):
        """The corruption used for training: Gaussian noise, clamped to [0, 1]."""
        return (x + self.noise_std * torch.randn_like(x)).clamp(0.0, 1.0)

    def forward(self, x, add_noise=False):
        """Returns only the reconstruction (the other variants return (reconstruction, code))."""
        return self.decode(self.encode(self.add_noise(x) if add_noise else x))

    @torch.no_grad()
    def reconstruct(self, x, add_noise=True):
        self.eval()
        return self.forward(x.to(self.device), add_noise=add_noise)

    def _loss(self, x):
        return F.mse_loss(self.forward(x, add_noise=True), x)
