import os
from contextlib import contextmanager

import torch
import torch.nn as nn

from .conditional_gan import SelfAttention


@contextmanager
def _eval_mode(*modules):
    """Temporarily switch modules to eval mode, then restore each one's previous mode."""
    modes = [m.training for m in modules]
    for m in modules:
        m.eval()
    try:
        yield
    finally:
        for m, mode in zip(modules, modes):
            m.train(mode)


class BiGANEncoder(nn.Module):
    """Encodes input image x (3x128x128) into latent vector z = E(x)."""
    def __init__(self, input_shape: tuple[int, int, int] = (3, 128, 128), latent_dim: int = 128, base_channels: int = 32):
        super().__init__()
        self.input_shape = input_shape
        self.latent_dim = latent_dim

        # 128x128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 1x1
        self.conv = nn.Sequential(
            nn.Conv2d(input_shape[0], base_channels, 4, stride=2, padding=1, bias=False),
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

            nn.Conv2d(base_channels * 8, base_channels * 16, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 16),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base_channels * 16, 512, 4, stride=1, padding=0, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc = nn.Linear(512, latent_dim)
        self.attn = SelfAttention(base_channels * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.attn(self.conv[:5](x))          # attention at 32x32
        feat = self.conv[5:](h).view(x.size(0), -1)
        return self.fc(feat)



class BiGANDecoder(nn.Module):
    """Generator G(z): maps latent vector z back to image space (3x128x128)."""
    def __init__(
        self,
        latent_dim: int = 128,
        input_shape: tuple[int, int, int] = (3, 128, 128),
        base_channels: int = 32,
        output_activation: str | None = "tanh",
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.input_shape = input_shape
        self.output_activation = output_activation

        self.fc = nn.Sequential(
            nn.Linear(latent_dim, base_channels * 16 * 4 * 4, bias=False),
            nn.BatchNorm1d(base_channels * 16 * 4 * 4),
            nn.ReLU(inplace=True),
        )

        # 4x4 -> 8 -> 16 -> 32 -> 64 -> 128x128
        layers = [
            nn.ConvTranspose2d(base_channels * 16, base_channels * 8, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(base_channels, input_shape[0], 4, stride=2, padding=1, bias=False),
        ]

        if output_activation == "tanh":
            layers.append(nn.Tanh())
        elif output_activation == "sigmoid":
            layers.append(nn.Sigmoid())

        self.deconv = nn.Sequential(*layers)
        self.attn = SelfAttention(base_channels * 2)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z).view(z.size(0), -1, 4, 4)
        x = self.attn(self.deconv[:9](x))        # attention at 32x32
        return self.deconv[9:](x)


class BiGANDiscriminator(nn.Module):
    """Joint Discriminator D(x, z): distinguishes (x, E(x)) from (G(z), z)."""
    def __init__(self, input_shape: tuple[int, int, int] = (3, 128, 128), latent_dim: int = 128, base_channels: int = 32):
        super().__init__()
        # Image pathway D_x(x) -> 512-d vector
        self.x_net = nn.Sequential(
            nn.Conv2d(input_shape[0], base_channels, 4, stride=2, padding=1, bias=False),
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

            nn.Conv2d(base_channels * 8, base_channels * 16, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 16),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(base_channels * 16, 512, 4, stride=1, padding=0, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Latent pathway D_z(z) -> 512-d vector
        self.z_net = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.2),
        )

        # Joint classifier D_xz([D_x(x), D_z(z)]) -> logit
        self.joint_net = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 1),
        )
        self.attn = SelfAttention(base_channels * 2)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        h = self.attn(self.x_net[:5](x))         # attention at 32x32
        x_feat = self.x_net[5:](h).view(x.size(0), -1)
        z_feat = self.z_net(z)
        joint = torch.cat((x_feat, z_feat), dim=1)
        return self.joint_net(joint)



class BiGAN(nn.Module):
    """Bidirectional GAN with joint (G, E) vs D training, visualization, and checkpointing."""
    def __init__(
        self,
        input_shape: tuple[int, int, int] = (3, 128, 128),
        latent_dim: int = 128,
        base_channels: int = 32,
        output_activation: str | None = "tanh",
        lr: float = 2e-4,
        device: str = "cuda",
    ):
        super().__init__()
        self.input_shape = input_shape
        self.latent_dim = latent_dim
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.E = BiGANEncoder(input_shape, latent_dim, base_channels).to(self.device)
        self.G = BiGANDecoder(latent_dim, input_shape, base_channels, output_activation).to(self.device)
        self.D = BiGANDiscriminator(input_shape, latent_dim, base_channels).to(self.device)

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

        real_targets_d = torch.full((batch_size, 1), 0.9, device=self.device)
        real_targets_g = torch.ones(batch_size, 1, device=self.device)
        fake_targets = torch.zeros(batch_size, 1, device=self.device)

        z_prior = torch.randn(batch_size, self.latent_dim, device=self.device)

        # 1. Update Discriminator D: maximize log D(x, E(x)) + log(1 - D(G(z), z))
        # One E / G pass serves both updates: neither changes during the D step
        z_enc = self.E(real_x)
        fake_x = self.G(z_prior)

        self.opt_D.zero_grad(set_to_none=True)
        d_real = self.D(real_x, z_enc.detach())
        d_fake = self.D(fake_x.detach(), z_prior)
        loss_D = self.criterion(d_real, real_targets_d) + self.criterion(d_fake, fake_targets)
        loss_D.backward()
        self.opt_D.step()

        # 2. Update Generator G and Encoder E simultaneously
        self.opt_GE.zero_grad(set_to_none=True)
        self.D.requires_grad_(False)          # no gradients needed for D's weights here
        try:
            d_real = self.D(real_x, z_enc)
            d_fake = self.D(fake_x, z_prior)
            loss_GE = self.criterion(d_real, fake_targets) + self.criterion(d_fake, real_targets_g)
            loss_GE.backward()
            self.opt_GE.step()
        finally:
            self.D.requires_grad_(True)

        return {"loss_D": loss_D.item(), "loss_GE": loss_GE.item()}

    def fit(
        self,
        dataloader,
        epochs: int = 30,
        save_dir: str = "/kaggle/working/bigan_outputs",
        num_saves: int = 5,
        ckpt_interval: int = 10,
        samples: int = 5,
    ):
        import matplotlib.pyplot as plt
        from torchvision.utils import make_grid
        from tqdm.auto import tqdm

        img_dir = os.path.join(save_dir, "images")
        ckpt_dir = os.path.join(save_dir, "checkpoints")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)

        # Fixed noise for a clean (samples x samples) grid across epochs
        fixed_z = torch.randn(samples * samples, self.latent_dim, device=self.device)

        self.train()
        ge_losses, d_losses = [], []

        for epoch in tqdm(range(epochs)):
            running_loss_D = 0.0
            running_loss_GE = 0.0
            for batch in dataloader:
                real_x = batch[0] if isinstance(batch, (list, tuple)) else batch
                losses = self.train_step(real_x)
                running_loss_D += losses["loss_D"]
                running_loss_GE += losses["loss_GE"]

            avg_loss_D = running_loss_D / len(dataloader)
            avg_loss_GE = running_loss_GE / len(dataloader)
            d_losses.append(avg_loss_D)
            ge_losses.append(avg_loss_GE)
            print(f"Epoch [{epoch+1}/{epochs}] | Loss D: {avg_loss_D:.4f} | Loss GE: {avg_loss_GE:.4f}")

            # 1. Generate, plot, and save images every `num_saves` epochs
            if (epoch + 1) % num_saves == 0:
                self.eval()
                fake_imgs = self.generate(z=fixed_z).detach().cpu()
                grid = make_grid(fake_imgs, nrow=samples, normalize=True, value_range=(-1, 1))

                fig, ax = plt.subplots(figsize=(samples * 2, samples * 2))
                ax.imshow(grid.permute(1, 2, 0).numpy())
                ax.set_title(f"BiGAN Generated Samples - Epoch {epoch+1}")
                ax.axis("off")

                img_path = os.path.join(img_dir, f"bigan_epoch_{epoch+1:03d}.png")
                plt.savefig(img_path, bbox_inches="tight", dpi=150)
                plt.show()
                plt.close(fig)
                self.train()  # Restore training mode for BatchNorm

            # 2. Save model checkpoint every `ckpt_interval` epochs
            if (epoch + 1) % ckpt_interval == 0:
                ckpt_path = os.path.join(ckpt_dir, f"bigan_model_epoch_{epoch+1:03d}.pt")
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": self.state_dict(),
                        "opt_GE_state_dict": self.opt_GE.state_dict(),
                        "opt_D_state_dict": self.opt_D.state_dict(),
                        "ge_losses": ge_losses,
                        "d_losses": d_losses,
                    },
                    ckpt_path,
                )
                print(f"Saved BiGAN checkpoint -> {ckpt_path}")

        return ge_losses, d_losses

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        with _eval_mode(self.E):
            return self.E(x.to(self.device))

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        with _eval_mode(self.E, self.G):
            return self.G(self.E(x.to(self.device)))

    @torch.no_grad()
    def generate(self, num_samples: int = 16, z: torch.Tensor | None = None) -> torch.Tensor:
        if z is None:
            z = torch.randn(num_samples, self.latent_dim, device=self.device)
        else:
            z = z.to(self.device)
        with _eval_mode(self.G):
            return self.G(z)
