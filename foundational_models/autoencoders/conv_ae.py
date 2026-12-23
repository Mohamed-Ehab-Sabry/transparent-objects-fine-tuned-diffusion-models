"""Shared convolutional autoencoder used by the contractive, denoising and sparse variants."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvAutoencoder(nn.Module):
    """Four stride-2 conv blocks down, four up, Sigmoid output (images in [0, 1]).

    Subclasses set `arch`, choose the code activation and override `_loss`. The layer order defines
    the checkpoint keys (encoder.N / decoder.N): do not reorder it.
    """

    arch = "cnn_ae"

    def __init__(self, input_shape, code_activation: nn.Module, lr, device):
        super().__init__()
        self.input_shape = tuple(input_shape)
        self.channels, self.height, self.width = self.input_shape
        self.lr = lr
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")

        def down(i, o, activation):
            return [nn.Conv2d(i, o, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(o), activation]

        def up(i, o):
            return [nn.ConvTranspose2d(i, o, kernel_size=4, stride=2, padding=1), nn.BatchNorm2d(o),
                    nn.ReLU(inplace=True)]

        self.encoder = nn.Sequential(
            *down(self.channels, 32, nn.LeakyReLU(0.2, inplace=True)),
            *down(32, 64, nn.LeakyReLU(0.2, inplace=True)),
            *down(64, 128, nn.LeakyReLU(0.2, inplace=True)),
            *down(128, 256, code_activation),
        )
        self.decoder = nn.Sequential(
            *up(256, 128), *up(128, 64), *up(64, 32),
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
        return self.decode(z), z

    @torch.no_grad()
    def reconstruct(self, x):
        self.eval()
        return self.forward(x.to(self.device))[0]

    def _loss(self, x):
        """Training loss of one batch; subclasses add their own regulariser."""
        return F.mse_loss(self.forward(x)[0], x)

    def fit(self, dataloader, epochs=10):
        history = {"loss": []}
        for _ in range(epochs):
            self.train()
            # Summed on the device: calling .item() every batch would stall the GPU
            total_loss = torch.zeros((), device=self.device)
            n_batches = 0
            for batch in dataloader:
                x = batch[0] if isinstance(batch, (tuple, list)) else batch
                x = x.to(self.device, non_blocking=True)
                self.optimizer.zero_grad(set_to_none=True)
                loss = self._loss(x)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.detach()
                n_batches += 1
            history["loss"].append(total_loss.item() / max(1, n_batches))
        return history

    def save_checkpoint(self, path, extra_info=None):
        torch.save({
            "arch": self.arch,
            "input_shape": list(self.input_shape),
            "model_state_dict": self.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "extra_info": extra_info or {},
        }, path)

    def load_checkpoint(self, path, load_optimizer=False):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.load_state_dict(ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)))
        if load_optimizer and "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        return ckpt
