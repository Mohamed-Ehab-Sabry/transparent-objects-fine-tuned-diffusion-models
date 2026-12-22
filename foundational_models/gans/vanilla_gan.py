import torch

from .dcgan import DCGAN, Discriminator, Generator  # noqa: F401 (re-exported)


class VanillaGAN(DCGAN):
    """DCGAN whose samples are de-normalised with the dataset's mean / std (a number, or one per channel)."""

    def __init__(self, latent_dim=100, channels=3, base_channels=32, lr=2e-4, device=None,
                 norm_mean=0.5, norm_std=0.5):
        super().__init__(latent_dim, channels, base_channels, lr, device)
        self.norm_mean = norm_mean
        self.norm_std = norm_std

    def _denormalize(self, samples):
        mean = torch.as_tensor(self.norm_mean, device=samples.device).view(1, -1, 1, 1)
        std = torch.as_tensor(self.norm_std, device=samples.device).view(1, -1, 1, 1)
        return (samples * std + mean).clamp(0, 1)
