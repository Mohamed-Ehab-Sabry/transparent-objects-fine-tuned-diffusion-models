from pathlib import Path
import json
import math
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import make_grid, save_image


class SparseAutoencoder(nn.Module):
    def __init__(
        self,
        input_shape: tuple[int, ...],
        hidden_dims: list[int] = None,
        activation: str = "relu",
        decoder_activation: str = None,
        output_activation: str = "sigmoid",
        reconstruction_loss: str = "mse",
        sparsity_method: str = "l1",
        sparsity_weight: float = 1e-3,
        target_sparsity: float = 0.05,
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
        self.sparsity_weight = sparsity_weight
        self.target_sparsity = target_sparsity
        self.sparsity_method = sparsity_method
        self.reconstruction_loss_name = reconstruction_loss
        self.activation_name = activation
        self.decoder_activation_name = decoder_activation or activation
        self.output_activation_name = output_activation
        self.optimizer_name = optimizer
        self.lr = lr

        if not input_shape or any(d <= 0 for d in input_shape):
            raise ValueError("input_shape must contain positive dimensions")

        if not self.hidden_dims or any(d <= 0 for d in self.hidden_dims):
            raise ValueError("hidden_dims must contain positive dimensions")

        if sparsity_weight < 0:
            raise ValueError("sparsity_weight must be non-negative")

        if not 0 < target_sparsity < 1:
            raise ValueError("target_sparsity must be between 0 and 1")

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

        if sparsity_method not in {"l1", "kl"}:
            raise ValueError("Unsupported sparsity method")

        if sparsity_method == "kl" and activation != "sigmoid":
            raise ValueError("KL sparsity requires sigmoid encoder activation")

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

    def forward(self, x):
        x = x.to(self.device).flatten(1)
        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)
        return reconstructed, encoded

    def sparsity_loss(self, encoded):
        if self.sparsity_method == "l1":
            return encoded.abs().mean()

        elif self.sparsity_method == "kl":
            eps = 1e-8
            rho_hat = encoded.mean(dim=0).clamp(eps, 1 - eps)
            rho = self.target_sparsity
            kl_loss = (
                rho * torch.log(rho / rho_hat)
                + (1 - rho) * torch.log((1 - rho) / (1 - rho_hat))
            )
            return kl_loss.mean()

    def loss_function(self, x, reconstructed, encoded):
        x = x.to(self.device).flatten(1)

        if self.reconstruction_loss_name == "bce":
            if torch.any((x < 0) | (x > 1)):
                raise ValueError("BCE targets must be between 0 and 1")

        reconstruction_loss = self.reconstruction_loss_fn(reconstructed, x)
        sparsity_loss = self.sparsity_loss(encoded)
        total_loss = reconstruction_loss + self.sparsity_weight * sparsity_loss

        return {
            "total_loss": total_loss,
            "reconstruction_loss": reconstruction_loss,
            "sparsity_loss": sparsity_loss,
        }

    def train_step(self, real_x):
        self.train()
        self.opt.zero_grad(set_to_none=True)

        reconstructed, encoded = self(real_x)
        losses = self.loss_function(real_x, reconstructed, encoded)

        losses["total_loss"].backward()
        self.opt.step()

        return {k: v.item() for k, v in losses.items()}

    def fit(self, dataloader, epochs: int = 20):
        self.train()
        history = {
            "total_loss": [],
            "reconstruction_loss": [],
            "sparsity_loss": [],
        }

        for epoch in range(1, epochs + 1):
            sums = {"total_loss": 0.0, "reconstruction_loss": 0.0, "sparsity_loss": 0.0}
            steps = 0

            for batch in dataloader:
                if isinstance(batch, dict):
                    real_x = batch["img"]
                elif isinstance(batch, (list, tuple)):
                    real_x = batch[0]
                else:
                    real_x = batch

                step_losses = self.train_step(real_x)
                for k in sums:
                    sums[k] += step_losses[k]
                steps += 1

            steps = max(steps, 1)
            avg_total = sums["total_loss"] / steps
            avg_recon = sums["reconstruction_loss"] / steps
            avg_sparse = sums["sparsity_loss"] / steps

            history["total_loss"].append(avg_total)
            history["reconstruction_loss"].append(avg_recon)
            history["sparsity_loss"].append(avg_sparse)

            print(
                f"Epoch [{epoch}/{epochs}] | "
                f"Total: {avg_total:.4f} | "
                f"Recon: {avg_recon:.4f} | "
                f"Sparsity: {avg_sparse:.4f}"
            )

        return history

    @torch.no_grad()
    def reconstruct(self, x):
        was_training = self.training
        try:
            self.eval()
            reconstructed, _ = self(x)
            return reconstructed.view(x.size(0), *self.input_shape)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def encode(self, x):
        was_training = self.training
        try:
            self.eval()
            x = x.to(self.device).flatten(1)
            return self.encoder(x)
        finally:
            self.train(was_training)

    def save_checkpoint(self, path, extra_info: dict = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.state_dict(),
            "optimizer_state_dict": self.opt.state_dict(),
            "config": {
                "input_shape": list(self.input_shape),
                "hidden_dims": self.hidden_dims,
                "activation": self.activation_name,
                "decoder_activation": self.decoder_activation_name,
                "output_activation": self.output_activation_name,
                "reconstruction_loss": self.reconstruction_loss_name,
                "sparsity_method": self.sparsity_method,
                "sparsity_weight": self.sparsity_weight,
                "target_sparsity": self.target_sparsity,
                "lr": self.lr,
                "optimizer": self.optimizer_name,
            },
        }
        if extra_info:
            payload.update(extra_info)
        torch.save(payload, path)

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            self.opt.load_state_dict(checkpoint["optimizer_state_dict"])
        return checkpoint

    @torch.no_grad()
    def save_outputs(self, dataloader, history: dict, output_dir="/kaggle/working/outputs/sparse_ae"):
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        self.save_checkpoint(out_dir / "sparse_ae.pt", extra_info={"history": history})

        final_metrics = {k: v[-1] for k, v in history.items() if len(v) > 0}
        with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(final_metrics, f, indent=2)

        if history.get("total_loss"):
            epochs = range(1, len(history["total_loss"]) + 1)
            plt.figure(figsize=(8, 4))
            plt.plot(epochs, history["total_loss"], label="Total Loss")
            plt.plot(epochs, history["reconstruction_loss"], label="Recon Loss")
            plt.plot(epochs, history["sparsity_loss"], label="Sparsity Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title("Sparse Autoencoder Training Losses")
            plt.legend()
            plt.tight_layout()
            plt.savefig(out_dir / "loss_curve.png", dpi=150)
            plt.close()

        batch = next(iter(dataloader))
        x = batch["img"] if isinstance(batch, dict) else (batch[0] if isinstance(batch, (list, tuple)) else batch)
        x_vis = x[:16].to(self.device)
        recon_vis = self.reconstruct(x_vis)
        grid = make_grid(torch.cat([x_vis, recon_vis], dim=0), nrow=8, normalize=True)
        save_image(grid.cpu(), out_dir / "reconstructions.png")
