import torch
import torch.nn as nn
import torch.nn.functional as F


class ContractiveAutoencoder(nn.Module):
    def __init__(self, input_shape=(3, 128, 128), contractive_lambda=1e-4, lr=1e-3, device="cuda"):
        super().__init__()
        self.input_shape = tuple(input_shape)
        self.channels, self.height, self.width = self.input_shape
        self.contractive_lambda = contractive_lambda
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
            nn.Sigmoid(),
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

    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        return recon, z

    def contractive_loss(self, z, x):
        grad_x = torch.autograd.grad(
            outputs=z.sum(),
            inputs=x,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        return grad_x.pow(2).sum(dim=(1, 2, 3)).mean()

    def reconstruct(self, x):
        self.eval()
        with torch.no_grad():
            x = x.to(self.device)
            recon, _ = self.forward(x)
            return recon

    def fit(self, dataloader, epochs=10):
        history = {"loss": []}
        for _ in range(epochs):
            self.train()
            total_loss = 0.0
            n_batches = 0
            for batch in dataloader:
                x = batch[0] if isinstance(batch, (tuple, list)) else batch
                x = x.detach().to(self.device, non_blocking=True).requires_grad_(True)
                self.optimizer.zero_grad(set_to_none=True)
                recon, z = self.forward(x)
                mse = F.mse_loss(recon, x)
                c_pen = self.contractive_loss(z, x)
                loss = mse + self.contractive_lambda * c_pen
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                n_batches += 1
            history["loss"].append(total_loss / max(1, n_batches))
        return history

    def save_checkpoint(self, path, extra_info=None):
        payload = {
            "arch": "contractive_cnn_ae",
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
