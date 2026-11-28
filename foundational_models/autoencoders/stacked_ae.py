import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, channels=3, base_channels=32):
        super().__init__()

        self.net = nn.Sequential(

            # 512 -> 256
            nn.Conv2d(channels, base_channels, 4, 2, 1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),

            # 256 -> 128
            nn.Conv2d(base_channels, base_channels * 2, 4, 2, 1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),

            # 128 -> 64
            nn.Conv2d(base_channels * 2, base_channels * 4, 4, 2, 1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),

            # 64 -> 32
            nn.Conv2d(base_channels * 4, base_channels * 8, 4, 2, 1),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),

            # 32 -> 16 (NEW BLOCK)
            nn.Conv2d(base_channels * 8, base_channels * 16, 4, 2, 1),
            nn.BatchNorm2d(base_channels * 16),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)




class Decoder(nn.Module):
    def __init__(self, channels=3, base_channels=32):
        super().__init__()

        self.net = nn.Sequential(

            # 16 -> 32
            nn.ConvTranspose2d(base_channels * 16, base_channels * 8, 4, 2, 1),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),

            # 32 -> 64
            nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 4, 2, 1),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),

            # 64 -> 128
            nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, 2, 1),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),

            # 128 -> 256
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, 2, 1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),

            # 256 -> 512
            nn.ConvTranspose2d(base_channels, channels, 4, 2, 1)
        )

    def forward(self, z):
        return self.net(z)




class StackedAutoencoder(nn.Module):
    def __init__(
        self,
        channels=3,
        base_channels=32,
        lr=1e-3,
        device=None
    ):
        super().__init__()

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.encoder = Encoder(channels, base_channels)
        self.decoder = Decoder(channels, base_channels)

        self.criterion = nn.MSELoss()

        self.optimizer = torch.optim.Adam(
            self.parameters(),
            lr=lr
        )

        self.to(self.device)

    # ---------------- Forward ----------------
    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z)

    # ---------------- Training ----------------
    def train_step(self, real_imgs):
        real_imgs = real_imgs.to(self.device)

        self.optimizer.zero_grad()

        reconstructed = self(real_imgs)

        loss = self.criterion(reconstructed, real_imgs)

        loss.backward()
        self.optimizer.step()

        return loss.item()

    def fit(self, dataloader, epochs=20):
        self.train()

        history = {"loss": []}

        for epoch in range(epochs):
            total_loss = 0.0
            steps = 0

            for batch in dataloader:
                real_imgs = (
                    batch["img"]
                    if isinstance(batch, dict)
                    else batch[0]
                )

                loss = self.train_step(real_imgs)

                total_loss += loss
                steps += 1

            avg_loss = total_loss / steps
            history["loss"].append(avg_loss)

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Reconstruction Loss: {avg_loss:.6f}"
            )

        return history

    # ---------------- Inference ----------------
    @torch.no_grad()
    def reconstruct(self, images):
        was_training = self.training

        try:
            self.eval()

            images = images.to(self.device)
            reconstructed = self(images)

            return reconstructed.cpu()

        finally:
            self.train(was_training)

    @torch.no_grad()
    def get_latent(self, images):
        was_training = self.training

        try:
            self.eval()

            images = images.to(self.device)

            return self.encode(images).cpu()

        finally:
            self.train(was_training)

    # ---------------- Saving ----------------
    def save_model(self, path):
        torch.save(self.state_dict(), path)

    def save_checkpoint(self, path):
        torch.save({
            "model": self.state_dict(),
            "optimizer": self.optimizer.state_dict()
        }, path)

    def load_checkpoint(self, path):
        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=True
        )

        self.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
