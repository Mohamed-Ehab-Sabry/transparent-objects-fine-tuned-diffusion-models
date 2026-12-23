import torch
import torch.nn as nn

from main_project.xai import SelfAttention2d

# =========================================================
# Stacked Autoencoder (128x128 + Self-Attention at 16x16)
# =========================================================
class Encoder(nn.Module):
    def __init__(self, channels=3, base_channels=32):
        super().__init__()
        b = base_channels
        self.attn = SelfAttention2d(b * 4)

        self.net = nn.Sequential(
            # (B, 3, 128, 128) -> (B, 32, 64, 64)
            nn.Conv2d(channels, b, 4, 2, 1),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),

            # (B, 32, 64, 64) -> (B, 64, 32, 32)
            nn.Conv2d(b, b * 2, 4, 2, 1),
            nn.BatchNorm2d(b * 2),
            nn.ReLU(inplace=True),

            # (B, 64, 32, 32) -> (B, 128, 16, 16)
            nn.Conv2d(b * 2, b * 4, 4, 2, 1),
            nn.BatchNorm2d(b * 4),
            nn.ReLU(inplace=True),

            # Long-range attention at 16x16
            self.attn,

            # (B, 128, 16, 16) -> (B, 256, 8, 8)
            nn.Conv2d(b * 4, b * 8, 4, 2, 1),
            nn.BatchNorm2d(b * 8),
            nn.ReLU(inplace=True),

            # (B, 256, 8, 8) -> (B, 512, 4, 4)
            nn.Conv2d(b * 8, b * 16, 4, 2, 1),
            nn.BatchNorm2d(b * 16),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, channels=3, base_channels=32):
        super().__init__()
        b = base_channels
        self.attn = SelfAttention2d(b * 4)

        self.net = nn.Sequential(
            # (B, 512, 4, 4) -> (B, 256, 8, 8)
            nn.ConvTranspose2d(b * 16, b * 8, 4, 2, 1),
            nn.BatchNorm2d(b * 8),
            nn.ReLU(inplace=True),

            # (B, 256, 8, 8) -> (B, 128, 16, 16)
            nn.ConvTranspose2d(b * 8, b * 4, 4, 2, 1),
            nn.BatchNorm2d(b * 4),
            nn.ReLU(inplace=True),

            # Long-range attention at 16x16
            self.attn,

            # (B, 128, 16, 16) -> (B, 64, 32, 32)
            nn.ConvTranspose2d(b * 4, b * 2, 4, 2, 1),
            nn.BatchNorm2d(b * 2),
            nn.ReLU(inplace=True),

            # (B, 64, 32, 32) -> (B, 32, 64, 64)
            nn.ConvTranspose2d(b * 2, b, 4, 2, 1),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),

            # (B, 32, 64, 64) -> (B, 3, 128, 128) in [-1, 1]
            nn.ConvTranspose2d(b, channels, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


class StackedAutoencoder(nn.Module):
    def __init__(self, channels=3, base_channels=32, lr=1e-3, device=None):
        super().__init__()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.encoder = Encoder(channels, base_channels)
        self.decoder = Decoder(channels, base_channels)

        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        self.to(self.device)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x))

    def train_step(self, real_imgs):
        real_imgs = real_imgs.to(self.device)
        self.optimizer.zero_grad(set_to_none=True)

        reconstructed = self(real_imgs)
        loss = self.criterion(reconstructed, real_imgs)

        loss.backward()
        self.optimizer.step()
        return loss.item()

    def fit(self, dataloader, epochs=20):
        self.train()
        history = {"loss": []}

        for epoch in range(epochs):
            total_loss, steps = 0.0, 0
            for batch in dataloader:
                real_imgs = batch["img"] if isinstance(batch, dict) else batch[0]
                total_loss += self.train_step(real_imgs)
                steps += 1

            if steps == 0:
                raise ValueError("The dataloader produced no batches.")
            avg_loss = total_loss / steps
            history["loss"].append(avg_loss)
            print(f"Epoch {epoch + 1}/{epochs} | Reconstruction Loss: {avg_loss:.6f}")

        return history

    @torch.no_grad()
    def reconstruct(self, images):
        was_training = self.training
        try:
            self.eval()
            return self(images.to(self.device)).cpu()
        finally:
            self.train(was_training)

    @torch.no_grad()
    def get_latent(self, images):
        was_training = self.training
        try:
            self.eval()
            return self.encode(images.to(self.device)).cpu()
        finally:
            self.train(was_training)

    def save_checkpoint(self, path):
        torch.save({"model": self.state_dict(), "optimizer": self.optimizer.state_dict()}, path)

    def load_checkpoint(self, checkpoint):
        """`checkpoint`: a path written by save_checkpoint(), or an already loaded dict."""
        if not isinstance(checkpoint, dict):
            checkpoint = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
