import torch
import torch.nn as nn
import torch.nn.functional as F


class DenoisingAutoencoder(nn.Module):
    def __init__(self, input_shape=(3, 128, 128), noise_std=0.15, lr=1e-3, device="cuda"):
        super().__init__()
        self.input_shape = tuple(input_shape)
        self.channels, self.height, self.width = self.input_shape
        self.noise_std = noise_std
        self.lr = lr
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")

        self.encoder = nn.Sequential(
            nn.Conv2d(self.channels, 32, kernel_size=4, stride=2, padding=1),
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
            nn.ReLU(inplace=True),
        )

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
            nn.ConvTranspose2d(32, self.channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

        self.to(self.device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, add_noise=False):
        inp = (x + self.noise_std * torch.randn_like(x)).clamp(0.0, 1.0) if add_noise else x
        z = self.encode(inp)
        return self.decode(z)

    def reconstruct(self, x, add_noise=True):
        self.eval()
        with torch.no_grad():
            x = x.to(self.device)
            return self.forward(x, add_noise=add_noise)

    def fit(self, dataloader, epochs=10):
        history = {"loss": []}
        for _ in range(epochs):
            self.train()
            total_loss = 0.0
            n_batches = 0
            for batch in dataloader:
                x = batch[0] if isinstance(batch, (tuple, list)) else batch
                x = x.to(self.device, non_blocking=True)
                self.optimizer.zero_grad(set_to_none=True)
                recon = self.forward(x, add_noise=True)
                loss = F.mse_loss(recon, x)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                n_batches += 1
            history["loss"].append(total_loss / max(1, n_batches))
        return history

    def save_checkpoint(self, path, extra_info=None):
        payload = {
            "arch": "denoising_cnn_ae",
            "input_shape": list(self.input_shape),
            "model_state_dict": self.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "extra_info": extra_info or {},
        }
        torch.save(payload, path)

    def load_checkpoint(self, path, load_optimizer=False):
        ckpt = torch.load(path, map_location=self.device)
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        self.load_state_dict(state)
        if load_optimizer and isinstance(ckpt, dict) and "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        return ckpt
