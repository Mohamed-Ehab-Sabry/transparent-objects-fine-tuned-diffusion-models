import torch
import torch.nn as nn
class Generator(nn.Module):
    def __init__(self, latent_dim=100, channels=3, base_channels=32):
        super().__init__()

        if base_channels < 4:
            raise ValueError("base_channels must be at least 4")

        self.latent_dim = latent_dim

        b = base_channels

        self.net = nn.Sequential(
            # (B, latent_dim, 1, 1) -> (B, 8b, 4, 4)
            nn.ConvTranspose2d(
                latent_dim, b * 8,
                kernel_size=4, stride=1, padding=0, bias=False
            ),
            nn.BatchNorm2d(b * 8),
            nn.ReLU(inplace=True),

            # 4 -> 8
            nn.ConvTranspose2d(
                b * 8, b * 8,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(b * 8),
            nn.ReLU(inplace=True),

            # 8 -> 16
            nn.ConvTranspose2d(
                b * 8, b * 4,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(b * 4),
            nn.ReLU(inplace=True),

            # 16 -> 32
            nn.ConvTranspose2d(
                b * 4, b * 2,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(b * 2),
            nn.ReLU(inplace=True),

            # 32 -> 64
            nn.ConvTranspose2d(
                b * 2, b,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),

            # 64 -> 128
            nn.ConvTranspose2d(
                b, b // 2,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(b // 2),
            nn.ReLU(inplace=True),

            # 128 -> 256
            nn.ConvTranspose2d(
                b // 2, b // 4,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(b // 4),
            nn.ReLU(inplace=True),

            # 256 -> 512
            nn.ConvTranspose2d(
                b // 4, channels,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.Tanh()
        )

    def forward(self, z):
        if z.dim() == 2:
            z = z.view(z.size(0), self.latent_dim, 1, 1)

        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, channels=3, base_channels=32):
        super().__init__()

        if base_channels < 4:
            raise ValueError("base_channels must be at least 4")

        b = base_channels

        self.net = nn.Sequential(
            # 512 -> 256
            nn.Conv2d(
                channels, b // 4,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.LeakyReLU(0.2, inplace=True),

            # 256 -> 128
            nn.Conv2d(
                b // 4, b // 2,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(b // 2),
            nn.LeakyReLU(0.2, inplace=True),

            # 128 -> 64
            nn.Conv2d(
                b // 2, b,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(b),
            nn.LeakyReLU(0.2, inplace=True),

            # 64 -> 32
            nn.Conv2d(
                b, b * 2,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(b * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # 32 -> 16
            nn.Conv2d(
                b * 2, b * 4,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(b * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # 16 -> 8
            nn.Conv2d(
                b * 4, b * 8,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(b * 8),
            nn.LeakyReLU(0.2, inplace=True),

            # 8 -> 4
            nn.Conv2d(
                b * 8, b * 8,
                kernel_size=4, stride=2, padding=1, bias=False
            ),
            nn.BatchNorm2d(b * 8),
            nn.LeakyReLU(0.2, inplace=True),

            # 4 -> 1
            nn.Conv2d(
                b * 8, 1,
                kernel_size=4, stride=1, padding=0, bias=False
            )
        )

    def forward(self, img):
        return self.net(img).view(img.size(0), 1)



class VanillaGAN:
    def __init__(self, latent_dim=100, channels=3, base_channels=32, lr=2e-4, device=None, norm_mean=(0.5, 0.5, 0.5), norm_std=(0.5, 0.5, 0.5)):
        self.latent_dim = latent_dim
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.norm_mean = norm_mean
        self.norm_std = norm_std

        self.generator = Generator(latent_dim, channels, base_channels).to(self.device)
        self.discriminator = Discriminator(channels, base_channels).to(self.device)

        self.criterion = nn.BCEWithLogitsLoss()
        self.opt_g = torch.optim.Adam(self.generator.parameters(), lr=lr, betas=(0.5, 0.999))
        self.opt_d = torch.optim.Adam(self.discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

    # ---------------- Training ----------------

    def train_step(self, real_imgs):
        real_imgs = real_imgs.to(self.device)
        batch_size = real_imgs.size(0)

        real_labels = torch.ones((batch_size, 1), device=self.device)
        fake_labels = torch.zeros((batch_size, 1), device=self.device)

        # =====================================
        # 1. Train Discriminator
        # =====================================
        self.opt_d.zero_grad(set_to_none=True)

        # Real images
        d_real = self.discriminator(real_imgs)
        loss_d_real = self.criterion(d_real, real_labels)

        # Fake images
        z = torch.randn(batch_size, self.latent_dim, 1, 1,
                        device=self.device)
        fake_imgs = self.generator(z)

        # Detach: prevent gradients from reaching G
        d_fake = self.discriminator(fake_imgs.detach())
        loss_d_fake = self.criterion(d_fake, fake_labels)

        loss_d = 0.5 * (loss_d_real + loss_d_fake)
        loss_d.backward()
        self.opt_d.step()

        # =====================================
        # 2. Train Generator
        # =====================================
        self.opt_g.zero_grad(set_to_none=True)

        # Freeze D parameters, but preserve gradient flow through D to G.
        for param in self.discriminator.parameters():
            param.requires_grad_(False)

        try:
            g_fake = self.discriminator(fake_imgs)
            loss_g = self.criterion(g_fake, real_labels)

            loss_g.backward()
            self.opt_g.step()

        finally:
            # Always restore D gradients
            for param in self.discriminator.parameters():
                param.requires_grad_(True)

        return loss_d.item(), loss_g.item()


    def fit(self, dataloader, epochs=20):
        self.generator.train()
        self.discriminator.train()
        history = {"d_loss": [], "g_loss": []}

        for epoch in range(epochs):
            total_d, total_g, steps = 0.0, 0.0, 0
            for batch in dataloader:
                real_imgs = batch["img"] if isinstance(batch, dict) else batch[0]
                d_loss, g_loss = self.train_step(real_imgs)
                total_d += d_loss
                total_g += g_loss
                steps += 1

            avg_d = total_d / steps
            avg_g = total_g / steps
            history["d_loss"].append(avg_d)
            history["g_loss"].append(avg_g)
            print(f"Epoch {epoch+1}/{epochs} | D Loss: {avg_d:.4f} | G Loss: {avg_g:.4f}")

        return history

    # --------------- Generating ----------------
    @torch.no_grad()
    def generate(self, num_samples=16, denormalize=True):
        was_training = self.generator.training

        try:
            self.generator.eval()

            z = torch.randn(
                num_samples, self.latent_dim, 1, 1,
                device=self.device
            )

            samples = self.generator(z)

            if denormalize:
                mean = torch.tensor(
                    self.norm_mean, device=self.device
                ).view(1, -1, 1, 1)

                std = torch.tensor(
                    self.norm_std, device=self.device
                ).view(1, -1, 1, 1)

                samples = (samples * std + mean).clamp(0, 1)

            return samples.cpu()

        finally:
            self.generator.train(was_training)

    # ---------------- Saving ----------------
    def save_checkpoint(self, path):
        torch.save({
            "generator": self.generator.state_dict(),
            "discriminator": self.discriminator.state_dict(),
            "optimizer_g": self.opt_g.state_dict(),
            "optimizer_d": self.opt_d.state_dict(),
        }, path)

    def load_checkpoint(self, path):
        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=True
        )

        self.generator.load_state_dict(checkpoint["generator"])
        self.discriminator.load_state_dict(checkpoint["discriminator"])

        self.opt_g.load_state_dict(checkpoint["optimizer_g"])
        self.opt_d.load_state_dict(checkpoint["optimizer_d"])

    def save_generator(self, path):
        torch.save(self.generator.state_dict(), path)
