from pathlib import Path
import json
import math
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import make_grid, save_image


class DenoisingAutoencoder(nn.Module):
    def __init__(
        self,
        input_shape: tuple[int, ...],
        hidden_dims: list[int] = None,
        activation: str = "relu",
        decoder_activation: str = None,
        output_activation: str = "sigmoid",
        reconstruction_loss: str = "mse",
        noise_type: str = "gaussian",
        noise_factor: float = 0.2,
        clamp_noisy_input: bool = True,
        lr: float = 1e-3,
        optimizer: str = "adam",
        device: str = None,
    ):
        super().__init__()

        self.input_shape = input_shape
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.flat_dim = math.prod(input_shape)

        self.hidden_dims = hidden_dims or [256, 128]
        self.reconstruction_loss_name = reconstruction_loss
        self.activation_name = activation
        self.decoder_activation_name = decoder_activation or activation
        self.output_activation_name = output_activation
        self.noise_type = noise_type
        self.noise_factor = noise_factor
        self.clamp_noisy_input = clamp_noisy_input
        self.optimizer_name = optimizer
        self.lr = lr

        if not input_shape or any(d <= 0 for d in input_shape):
            raise ValueError("input_shape must contain positive dimensions")

        if not self.hidden_dims or any(d <= 0 for d in self.hidden_dims):
            raise ValueError("hidden_dims must contain positive dimensions")

        if noise_type not in {"gaussian", "masking", "salt_pepper"}:
            raise ValueError("Unsupported noise_type")

        if noise_factor < 0:
            raise ValueError("noise_factor must be non-negative")

        activations = {
            "relu": nn.ReLU,
            "leaky_relu": nn.LeakyReLU,
            "tanh": nn.Tanh,
            "elu": nn.ELU,
            "gelu": nn.GELU,
            "sigmoid": nn.Sigmoid,
        }

        if activation not in activations:
            raise ValueError("Unsupported encoder activation")

        if decoder_activation is None:
            decoder_activation = activation

        if decoder_activation not in activations:
            raise ValueError("Unsupported decoder activation")

        if output_activation not in {"sigmoid", "tanh", "identity"}:
            raise ValueError("Unsupported output activation")

        reconstruction_losses = {
            "mse": F.mse_loss,
            "l1": F.l1_loss,
            "bce": F.binary_cross_entropy,
        }

        if reconstruction_loss not in reconstruction_losses:
            raise ValueError("Unsupported reconstruction loss")

        if reconstruction_loss == "bce" and output_activation != "sigmoid":
            raise ValueError("BCE requires sigmoid output activation")

        self.reconstruction_loss_fn = reconstruction_losses[reconstruction_loss]

        Act = activations[activation]
        encoder_layers = []
        dimensions = [self.flat_dim] + self.hidden_dims

        for in_dim, out_dim in zip(dimensions[:-1], dimensions[1:]):
            encoder_layers.extend([nn.Linear(in_dim, out_dim), Act()])

        self.encoder = nn.Sequential(*encoder_layers)

        DecoderAct = activations[decoder_activation]
        decoder_layers = []
        decoder_dims = list(reversed(dimensions))

        for i in range(len(decoder_dims) - 1):
            decoder_layers.append(nn.Linear(decoder_dims[i], decoder_dims[i + 1]))
            if i < len(decoder_dims) - 2:
                decoder_layers.append(DecoderAct())

        output_activations = {
            "sigmoid": nn.Sigmoid,
            "tanh": nn.Tanh,
            "identity": nn.Identity,
        }
        decoder_layers.append(output_activations[output_activation]())
        self.decoder = nn.Sequential(*decoder_layers)

        self.to(self.device)

        optimizers = {
            "adam": torch.optim.Adam,
            "adamw": torch.optim.AdamW,
        }
        if optimizer not in optimizers:
            raise ValueError("Unsupported optimizer")

        self.opt = optimizers[optimizer](self.parameters(), lr=lr)

    def add_noise(self, x):
        x = x.to(self.device)
        if self.noise_factor == 0:
            return x.clone()

        if self.noise_type == "gaussian":
            noisy = x + self.noise_factor * torch.randn_like(x)
        elif self.noise_type == "masking":
            keep_prob = max(0.0, min(1.0, 1.0 - self.noise_factor))
            mask = torch.bernoulli(torch.full_like(x, keep_prob))
            noisy = x * mask
        elif self.noise_type == "salt_pepper":
            rand = torch.rand_like(x)
            half = self.noise_factor / 2.0
            noisy = x.clone()
            noisy[rand < half] = 0.0
            noisy[(rand >= half) & (rand < self.noise_factor)] = 1.0
        else:
            noisy = x.clone()

        if self.clamp_noisy_input:
            noisy = torch.clamp(noisy, 0.0, 1.0)
        return noisy

    def forward(self, x, add_noise: bool = True):
        x = x.to(self.device)
        inp = self.add_noise(x) if add_noise else x
        flat_inp = inp.flatten(1)
        encoded = self.encoder(flat_inp)
        reconstructed = self.decoder(encoded)
        return reconstructed, encoded

    def loss_function(self, clean_x, reconstructed):
        target = clean_x.to(self.device).flatten(1)
        if self.reconstruction_loss_name == "bce":
            if torch.any((target < 0) | (target > 1)):
                raise ValueError("BCE targets must be between 0 and 1")
        loss = self.reconstruction_loss_fn(reconstructed, target)
        return {"loss": loss}

    def train_step(self, real_x):
        self.train()
        self.opt.zero_grad(set_to_none=True)
        reconstructed, _ = self(real_x, add_noise=True)
        losses = self.loss_function(real_x, reconstructed)
        losses["loss"].backward()
        self.opt.step()
        return {k: v.item() for k, v in losses.items()}

    def fit(self, dataloader, epochs: int = 20):
        self.train()
        history = {"loss": []}

        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            steps = 0

            for batch in dataloader:
                if isinstance(batch, dict):
                    real_x = batch["img"]
                elif isinstance(batch, (list, tuple)):
                    real_x = batch[0]
                else:
                    real_x = batch

                step_losses = self.train_step(real_x)
                total_loss += step_losses["loss"]
                steps += 1

            avg_loss = total_loss / max(steps, 1)
            history["loss"].append(avg_loss)
            print(f"Epoch [{epoch}/{epochs}] | Loss: {avg_loss:.4f}")

        return history

    @torch.no_grad()
    def reconstruct(self, x, add_noise: bool = True):
        was_training = self.training
        try:
            self.eval()
            reconstructed, _ = self(x, add_noise=add_noise)
            return reconstructed.view(x.size(0), *self.input_shape)
        finally:
            self.train(was_training)

    def save_checkpoint(self, path, extra_info: dict = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.state_dict(),
            "optimizer_state_dict": self.opt.state_dict(),
        }
        if extra_info:
            payload.update(extra_info)
        torch.save(payload, path)

    @torch.no_grad()
    def save_outputs(self, dataloader, history: dict, output_dir="/kaggle/working/outputs/denoising_ae"):
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        self.save_checkpoint(out_dir / "denoising_ae.pt", extra_info={"history": history})

        final_metrics = {k: v[-1] for k, v in history.items() if len(v) > 0}
        with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(final_metrics, f, indent=2)

        if history.get("loss"):
            epochs = range(1, len(history["loss"]) + 1)
            plt.figure(figsize=(8, 4))
            plt.plot(epochs, history["loss"], label="Denoising Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title("Denoising Autoencoder Training Loss")
            plt.legend()
            plt.tight_layout()
            plt.savefig(out_dir / "loss_curve.png", dpi=150)
            plt.close()

        batch = next(iter(dataloader))
        x = batch["img"] if isinstance(batch, dict) else (batch[0] if isinstance(batch, (list, tuple)) else batch)
        clean_vis = x[:8].to(self.device)
        noisy_vis = self.add_noise(clean_vis)
        denoised_vis = self.reconstruct(noisy_vis, add_noise=False)
        grid = make_grid(torch.cat([clean_vis, noisy_vis, denoised_vis], dim=0), nrow=8, normalize=True)
        save_image(grid.cpu(), out_dir / "denoising_comparison.png")
