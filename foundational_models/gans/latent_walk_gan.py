import torch
import torch.nn.functional as F

from .dcgan import DCGAN, Discriminator, Generator  # noqa: F401 (re-exported)


class LatentWalkGAN(DCGAN):
    """DCGAN with a smoothness penalty, so nearby latents give similar images and walks look continuous."""

    def __init__(self, latent_dim=100, channels=3, base_channels=32, lr=2e-4, smooth_weight=1.0, device=None):
        super().__init__(latent_dim, channels, base_channels, lr, device)
        self.smooth_weight = smooth_weight

    def _generator_penalty(self, z, fake_imgs):
        nudged = self.generator(z + 0.05 * torch.randn_like(z))
        return self.smooth_weight * F.mse_loss(fake_imgs, nudged)

    @staticmethod
    def _slerp(z1, z2, alpha):
        """Walks along the curved surface between z1 and z2 [1, D] for each alpha [S, 1] -> [S, D]."""
        dot = (F.normalize(z1, dim=1) * F.normalize(z2, dim=1)).sum(dim=1, keepdim=True)
        angle = torch.acos(dot.clamp(-0.9999, 0.9999))
        return (torch.sin((1 - alpha) * angle) * z1 + torch.sin(alpha * angle) * z2) / torch.sin(angle)

    def walk(self, steps=8, z_start=None, z_end=None, denormalize=True):
        """Generates `steps` frames morphing smoothly from z_start to z_end."""
        def endpoint(z):
            z = torch.randn(1, self.latent_dim, 1, 1, device=self.device) if z is None else z.to(self.device)
            return z.reshape(1, self.latent_dim)

        z_start, z_end = endpoint(z_start), endpoint(z_end)
        alphas = torch.linspace(0, 1, steps, device=self.device).view(-1, 1)
        return self._render(self._slerp(z_start, z_end, alphas), denormalize)
