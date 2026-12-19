"""Coupled GAN (CoGAN) on unpaired MNIST (normal vs. inverted domains).

Run from the repository root:
    python -m foundational_models.gans.cogan              # check, train, and evaluate
    python -m foundational_models.gans.cogan --check-only # architecture & gradient tests
    python -m foundational_models.gans.cogan --eval-only  # evaluate saved weights
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.parametrizations import spectral_norm
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# ---------------------------------------------------------------------------
# Paths & Defaults (resolved relative to repository root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "cogan"

DEFAULT_LATENT_DIM = 100
DEFAULT_IMG_CHANNELS = 1
DEFAULT_BATCH_SIZE = 64


# ---------------------------------------------------------------------------
# Model & Initialization Helpers
# ---------------------------------------------------------------------------
def init_weights(m: nn.Module) -> None:
    """Initialize Conv/ConvTranspose (including spectral_norm) and BatchNorm weights in place."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        if hasattr(m, "parametrizations") and "weight" in m.parametrizations:
            nn.init.normal_(m.parametrizations.weight.original, mean=0.0, std=0.02)
        else:
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)

    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, mean=1.0, std=0.02)
        nn.init.constant_(m.bias, 0.0)


class CoupledGenerator(nn.Module):
    """Generates aligned pairs (Domain 1, Domain 2) from a shared latent stem."""

    def __init__(self, latent_dim: int = DEFAULT_LATENT_DIM, img_channels: int = DEFAULT_IMG_CHANNELS):
        super().__init__()
        self.latent_dim = latent_dim
        self.img_channels = img_channels

        self.shared_stem = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 128, kernel_size=7, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # Keep exact attribute names (branch_1, branch_2) for checkpoint compatibility
        self.branch_1 = nn.Sequential(
            nn.ConvTranspose2d(64, img_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )
        self.branch_2 = nn.Sequential(
            nn.ConvTranspose2d(64, img_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shared_features = self.shared_stem(z)
        return self.branch_1(shared_features), self.branch_2(shared_features)

    @torch.no_grad()
    def generate(self, num_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
        device = next(self.parameters()).device
        z = torch.randn(num_samples, self.latent_dim, 1, 1, device=device)
        return self.forward(z)


class CoupledDiscriminator(nn.Module):
    """Scores Domain 1 and Domain 2 with separate early layers and a shared spectral-norm head."""

    def __init__(self, img_channels: int = DEFAULT_IMG_CHANNELS):
        super().__init__()
        self.img_channels = img_channels

        # Keep exact attribute names (branch1, branch2) for checkpoint compatibility
        self.branch1 = nn.Sequential(
            spectral_norm(nn.Conv2d(img_channels, 64, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.branch2 = nn.Sequential(
            spectral_norm(nn.Conv2d(img_channels, 64, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.shared_head = nn.Sequential(
            spectral_norm(nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(128, 1, kernel_size=7, stride=1, padding=0)),
        )

    def forward(self, x_1: torch.Tensor, x_2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_1 = self.shared_head(self.branch1(x_1))
        x_2 = self.shared_head(self.branch2(x_2))
        return x_1.view(x_1.size(0), 1), x_2.view(x_2.size(0), 1)


# # ---------------------------------------------------------------------------
# # Data Helpers (candidate for utils/datasets.py)
# # ---------------------------------------------------------------------------
# def invert_image(x: torch.Tensor) -> torch.Tensor:
#     """Top-level inversion transform (picklable for DataLoader num_workers > 0)."""
#     return 1.0 - x


# def get_unpaired_mnist_loaders(
#     data_dir: Path = DATA_DIR,
#     batch_size: int = DEFAULT_BATCH_SIZE,
#     num_workers: int = 0,
# ) -> tuple[DataLoader, DataLoader]:
#     """Split MNIST into two disjoint, independently shuffled 30k-image domains in [-1, 1]."""
#     transform_domain1 = transforms.Compose([
#         transforms.ToTensor(),
#         transforms.Normalize((0.5,), (0.5,)),
#     ])
#     transform_domain2 = transforms.Compose([
#         transforms.ToTensor(),
#         transforms.Lambda(invert_image),
#         transforms.Normalize((0.5,), (0.5,)),
#     ])

#     mnist_domain1 = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=transform_domain1)
#     mnist_domain2 = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=transform_domain2)

#     half = len(mnist_domain1) // 2
#     subset_domain1 = Subset(mnist_domain1, range(0, half))
#     subset_domain2 = Subset(mnist_domain2, range(half, len(mnist_domain2)))

#     loader_1 = DataLoader(subset_domain1, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=num_workers)
#     loader_2 = DataLoader(subset_domain2, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=num_workers)
#     return loader_1, loader_2


# # ---------------------------------------------------------------------------
# # Verification & Metrics Helpers (candidate for utils/metrics.py)
# # ---------------------------------------------------------------------------
# def add_noise(x: torch.Tensor, std: float) -> torch.Tensor:
#     return x + std * torch.randn_like(x) if std > 0 else x


# def verify_architecture(gen: CoupledGenerator, disc: CoupledDiscriminator, device: torch.device) -> None:
#     """Sanity-check parameter counts, output bounds, branch independence, and gradient flow."""
#     print(f"Generator params:     {sum(p.numel() for p in gen.parameters()):,}")
#     print(f"Discriminator params: {sum(p.numel() for p in disc.parameters()):,}")

#     z = torch.randn(4, gen.latent_dim, 1, 1, device=device)
#     fake_1, fake_2 = gen(z)
#     assert fake_1.shape == (4, 1, 28, 28) and fake_2.shape == (4, 1, 28, 28)
#     assert -1.0 <= fake_1.min() and fake_1.max() <= 1.0
#     assert -1.0 <= fake_2.min() and fake_2.max() <= 1.0

#     sample_1, _ = gen.generate(4)
#     assert sample_1.shape == (4, 1, 28, 28)

#     logit_1, logit_2 = disc(fake_1, fake_2)
#     assert logit_1.shape == (4, 1) and logit_2.shape == (4, 1)
#     assert not torch.isnan(logit_1).any() and not torch.isnan(logit_2).any()

#     assert gen.branch_1 is not gen.branch_2
#     assert disc.branch1 is not disc.branch2

#     dummy_loss = logit_1.sum() + logit_2.sum()
#     dummy_loss.backward()

#     modules_to_check = [
#         gen.shared_stem[0],
#         gen.branch_1[0],
#         gen.branch_2[0],
#         disc.branch1[0],
#         disc.branch2[0],
#         disc.shared_head[0],
#     ]
#     for layer in modules_to_check:
#         w = (
#             layer.parametrizations.weight.original
#             if (hasattr(layer, "parametrizations") and "weight" in layer.parametrizations)
#             else layer.weight
#         )
#         assert w.grad is not None and w.grad.abs().sum() > 0

#     gen.zero_grad()
#     disc.zero_grad()
#     print("All architecture and gradient checks passed!")


# @torch.no_grad()
# def compute_coupling_error(gen: CoupledGenerator, num_eval: int = 1000, chunk: int = 100) -> tuple[float, float]:
#     """Compute mean L1 and MSE of (fake_1 + fake_2); ideal inversion in [-1, 1] is 0."""
#     was_training = gen.training
#     gen.eval()

#     total_l1 = 0.0
#     total_mse = 0.0
#     total_pixels = 0
#     remaining = num_eval

#     while remaining > 0:
#         curr = min(chunk, remaining)
#         pf1, pf2 = gen.generate(curr)
#         diff = pf1 + pf2
#         total_l1 += diff.abs().sum().item()
#         total_mse += (diff ** 2).sum().item()
#         total_pixels += diff.numel()
#         remaining -= curr

#     if was_training:
#         gen.train()

#     return total_l1 / total_pixels, total_mse / total_pixels


# # ---------------------------------------------------------------------------
# # Plotting Helpers (candidate for utils/plots.py)
# # ---------------------------------------------------------------------------
# def save_pair_grid(
#     vis_1: torch.Tensor,
#     vis_2: torch.Tensor,
#     title: str,
#     save_path: Path,
#     max_cols: int = 8,
# ) -> None:
#     """Save aligned Domain 1 / Domain 2 pairs to disk without blocking script execution."""
#     save_path.parent.mkdir(parents=True, exist_ok=True)
#     n = vis_1.size(0)
#     cols = min(n, max_cols)
#     bands = math.ceil(n / cols)

#     fig, axes = plt.subplots(2 * bands, cols, figsize=(1.5 * cols, 3.1 * bands), squeeze=False)
#     fig.suptitle(title, fontsize=12)

#     for ax in axes.ravel():
#         ax.set_xticks([])
#         ax.set_yticks([])
#         for spine in ax.spines.values():
#             spine.set_visible(False)

#     for idx in range(n):
#         band = idx // cols
#         col = idx % cols
#         r_d1, r_d2 = band * 2, band * 2 + 1

#         img1 = (vis_1[idx].squeeze() * 0.5 + 0.5).cpu()
#         img2 = (vis_2[idx].squeeze() * 0.5 + 0.5).cpu()

#         axes[r_d1, col].imshow(img1, cmap="gray", vmin=0, vmax=1)
#         axes[r_d2, col].imshow(img2, cmap="gray", vmin=0, vmax=1)

#         if col == 0:
#             axes[r_d1, col].set_ylabel("D1", fontsize=10, fontweight="bold", rotation=0, labelpad=14, va="center")
#             axes[r_d2, col].set_ylabel("D2", fontsize=10, fontweight="bold", rotation=0, labelpad=14, va="center")

#     plt.tight_layout()
#     fig.savefig(save_path, dpi=150, bbox_inches="tight")
#     plt.close(fig)


# def save_training_curves(history: dict[str, list[float]], real_label: float, save_path: Path) -> None:
#     """Save training loss and discriminator probability curves with equilibrium reference lines."""
#     save_path.parent.mkdir(parents=True, exist_ok=True)
#     epochs_axis = range(1, len(history["d_losses"]) + 1)

#     p_eq = real_label / 2.0
#     d_eq = -(real_label * math.log(p_eq) + (2.0 - real_label) * math.log(1.0 - p_eq))
#     g_eq = -2.0 * math.log(p_eq)

#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

#     ax1.plot(epochs_axis, history["d_losses"], label="D_loss")
#     ax1.plot(epochs_axis, history["g_losses"], label="G_loss")
#     ax1.axhline(d_eq, color="tab:blue", linestyle="--", alpha=0.5, label=f"D eq ≈ {d_eq:.2f}")
#     ax1.axhline(g_eq, color="tab:orange", linestyle="--", alpha=0.5, label=f"G eq ≈ {g_eq:.2f}")
#     ax1.set_xlabel("Epoch")
#     ax1.set_ylabel("Loss")
#     ax1.set_title("CoGAN Training Losses (Spectral Norm)")
#     ax1.legend()
#     ax1.grid(True, alpha=0.3)

#     ax2.plot(epochs_axis, history["real_probs_1"], label="p_real D1")
#     ax2.plot(epochs_axis, history["real_probs_2"], label="p_real D2", linestyle="--")
#     ax2.plot(epochs_axis, history["fake_probs_1"], label="p_fake D1")
#     ax2.plot(epochs_axis, history["fake_probs_2"], label="p_fake D2", linestyle="--")
#     ax2.axhline(p_eq, color="gray", linestyle=":", alpha=0.7, label=f"p_eq = {p_eq:.2f}")
#     ax2.set_xlabel("Epoch")
#     ax2.set_ylabel("Probability")
#     ax2.set_ylim(0, 1)
#     ax2.set_title("Training-Mode Discriminator Probabilities")
#     ax2.legend()
#     ax2.grid(True, alpha=0.3)

#     plt.tight_layout()
#     fig.savefig(save_path, dpi=150, bbox_inches="tight")
#     plt.close(fig)


# # ---------------------------------------------------------------------------
# # Training & Evaluation
# # ---------------------------------------------------------------------------
# def train(
#     gen: CoupledGenerator,
#     disc: CoupledDiscriminator,
#     loader_1: DataLoader,
#     loader_2: DataLoader,
#     device: torch.device,
#     num_epochs: int = 40,
#     lr_g: float = 2e-4,
#     lr_d: float = 1e-4,
#     betas: tuple[float, float] = (0.5, 0.999),
#     real_label: float = 0.9,
#     initial_noise_std: float = 0.05,
#     plot_every: int = 10,
#     num_vis: int = 8,
#     weights_dir: Path = WEIGHTS_DIR,
#     outputs_dir: Path = OUTPUTS_DIR,
# ) -> dict[str, list[float]]:
#     criterion = nn.BCEWithLogitsLoss()
#     opt_gen = optim.Adam(gen.parameters(), lr=lr_g, betas=betas)
#     opt_disc = optim.Adam(disc.parameters(), lr=lr_d, betas=betas)

#     sample_r1, _ = next(iter(loader_1))
#     sample_r2, _ = next(iter(loader_2))
#     assert -1.0 <= sample_r1.min() and sample_r1.max() <= 1.0, "Domain 1 not in [-1, 1]"
#     assert -1.0 <= sample_r2.min() and sample_r2.max() <= 1.0, "Domain 2 not in [-1, 1]"

#     fixed_z = torch.randn(num_vis, gen.latent_dim, 1, 1, device=device)
#     history: dict[str, list[float]] = {
#         "d_losses": [], "g_losses": [],
#         "d1_losses": [], "d2_losses": [],
#         "g1_losses": [], "g2_losses": [],
#         "real_probs_1": [], "real_probs_2": [],
#         "fake_probs_1": [], "fake_probs_2": [],
#     }

#     for epoch in range(num_epochs):
#         gen.train()
#         disc.train()

#         curr_noise = initial_noise_std * max(0.0, 1.0 - epoch / max(1, num_epochs - 1))
#         run_d = run_g = run_d1 = run_d2 = run_g1 = run_g2 = 0.0
#         run_pr1 = run_pr2 = run_pf1 = run_pf2 = 0.0
#         num_batches = 0

#         for (real_1, _), (real_2, _) in zip(loader_1, loader_2):
#             real_1 = real_1.to(device)
#             real_2 = real_2.to(device)
#             curr_batch_size = real_1.size(0)

#             # Phase A: Train Discriminator
#             opt_disc.zero_grad()

#             real_logit_1, real_logit_2 = disc(
#                 add_noise(real_1, curr_noise),
#                 add_noise(real_2, curr_noise),
#             )
#             loss_d_real_1 = criterion(real_logit_1, torch.full_like(real_logit_1, real_label))
#             loss_d_real_2 = criterion(real_logit_2, torch.full_like(real_logit_2, real_label))

#             z = torch.randn(curr_batch_size, gen.latent_dim, 1, 1, device=device)
#             fake_1, fake_2 = gen(z)

#             fake_logit_1, fake_logit_2 = disc(
#                 add_noise(fake_1.detach(), curr_noise),
#                 add_noise(fake_2.detach(), curr_noise),
#             )
#             loss_d_fake_1 = criterion(fake_logit_1, torch.zeros_like(fake_logit_1))
#             loss_d_fake_2 = criterion(fake_logit_2, torch.zeros_like(fake_logit_2))

#             loss_d_1 = 0.5 * (loss_d_real_1 + loss_d_fake_1)
#             loss_d_2 = 0.5 * (loss_d_real_2 + loss_d_fake_2)
#             loss_d = loss_d_1 + loss_d_2
#             loss_d.backward()
#             opt_disc.step()

#             # Phase B: Train Generator
#             opt_gen.zero_grad()

#             pred_1, pred_2 = disc(
#                 add_noise(fake_1, curr_noise),
#                 add_noise(fake_2, curr_noise),
#             )
#             loss_g_1 = criterion(pred_1, torch.ones_like(pred_1))
#             loss_g_2 = criterion(pred_2, torch.ones_like(pred_2))
#             loss_g = loss_g_1 + loss_g_2
#             loss_g.backward()
#             opt_gen.step()

#             run_d += loss_d.item()
#             run_g += loss_g.item()
#             run_d1 += loss_d_1.item()
#             run_d2 += loss_d_2.item()
#             run_g1 += loss_g_1.item()
#             run_g2 += loss_g_2.item()
#             with torch.no_grad():
#                 run_pr1 += torch.sigmoid(real_logit_1).mean().item()
#                 run_pr2 += torch.sigmoid(real_logit_2).mean().item()
#                 run_pf1 += torch.sigmoid(fake_logit_1).mean().item()
#                 run_pf2 += torch.sigmoid(fake_logit_2).mean().item()
#             num_batches += 1

#         history["d_losses"].append(run_d / num_batches)
#         history["g_losses"].append(run_g / num_batches)
#         history["d1_losses"].append(run_d1 / num_batches)
#         history["d2_losses"].append(run_d2 / num_batches)
#         history["g1_losses"].append(run_g1 / num_batches)
#         history["g2_losses"].append(run_g2 / num_batches)
#         history["real_probs_1"].append(run_pr1 / num_batches)
#         history["real_probs_2"].append(run_pr2 / num_batches)
#         history["fake_probs_1"].append(run_pf1 / num_batches)
#         history["fake_probs_2"].append(run_pf2 / num_batches)

#         print(
#             f"Epoch [{epoch + 1:2d}/{num_epochs}] noise={curr_noise:.3f} | "
#             f"D: {history['d_losses'][-1]:.3f} (D1:{history['d1_losses'][-1]:.3f}, D2:{history['d2_losses'][-1]:.3f}) | "
#             f"G: {history['g_losses'][-1]:.3f} (G1:{history['g1_losses'][-1]:.3f}, G2:{history['g2_losses'][-1]:.3f}) | "
#             f"pR: [{history['real_probs_1'][-1]:.2f}, {history['real_probs_2'][-1]:.2f}] "
#             f"pF: [{history['fake_probs_1'][-1]:.2f}, {history['fake_probs_2'][-1]:.2f}]"
#         )

#         if epoch == 0 or (epoch + 1) % plot_every == 0 or (epoch + 1) == num_epochs:
#             gen.eval()
#             with torch.no_grad():
#                 vis_1, vis_2 = gen(fixed_z)
#             gen.train()
#             save_pair_grid(
#                 vis_1,
#                 vis_2,
#                 title=f"Epoch {epoch + 1} (Fixed Noise Pairs)",
#                 save_path=outputs_dir / f"fixed_pairs_epoch_{epoch + 1:02d}.png",
#             )

#     weights_dir.mkdir(parents=True, exist_ok=True)
#     torch.save(gen.state_dict(), weights_dir / "cogan_gen.pt")
#     torch.save(disc.state_dict(), weights_dir / "cogan_disc.pt")
#     print(f"Saved checkpoints to {weights_dir}")

#     save_training_curves(history, real_label=real_label, save_path=outputs_dir / "training_curves.png")
#     print(f"Saved plots to {outputs_dir}")
#     return history


# @torch.no_grad()
# def evaluate(
#     gen: CoupledGenerator,
#     disc: CoupledDiscriminator,
#     loader_1: DataLoader,
#     loader_2: DataLoader,
#     device: torch.device,
#     num_eval: int = 1000,
#     outputs_dir: Path = OUTPUTS_DIR,
# ) -> None:
#     gen.eval()
#     disc.eval()

#     real_1, _ = next(iter(loader_1))
#     real_2, _ = next(iter(loader_2))
#     real_1, real_2 = real_1.to(device), real_2.to(device)

#     fake_1, fake_2 = gen.generate(real_1.size(0))
#     r1, r2 = disc(real_1, real_2)
#     f1, f2 = disc(fake_1, fake_2)

#     print(f"Eval real prob - D1: {torch.sigmoid(r1).mean():.3f}, D2: {torch.sigmoid(r2).mean():.3f}")
#     print(f"Eval fake prob - D1: {torch.sigmoid(f1).mean():.3f}, D2: {torch.sigmoid(f2).mean():.3f}")
#     print(f"Fake range     - D1: [{fake_1.min():.2f}, {fake_1.max():.2f}], D2: [{fake_2.min():.2f}, {fake_2.max():.2f}]")

#     mean_l1, mean_mse = compute_coupling_error(gen, num_eval=num_eval)
#     print(f"Coupling L1 |f1 + f2|    ({num_eval} pairs): {mean_l1:.4f}")
#     print(f"Coupling MSE (f1 + f2)^2 ({num_eval} pairs): {mean_mse:.4f}")

#     vis_1, vis_2 = gen.generate(16)
#     save_pair_grid(
#         vis_1,
#         vis_2,
#         title="16 Random CoGAN Pairs (Top = D1, Bottom = D2 per band)",
#         save_path=outputs_dir / "eval_16_pairs.png",
#         max_cols=8,
#     )


# # def main() -> None:
# #     parser = argparse.ArgumentParser(description="Train/evaluate CoGAN on unpaired MNIST.")
# #     parser.add_argument("--epochs", type=int, default=40)
# #     parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
# #     parser.add_argument("--latent-dim", type=int, default=DEFAULT_LATENT_DIM)
# #     parser.add_argument("--num-workers", type=int, default=0)
# #     parser.add_argument("--check-only", action="store_true")
# #     parser.add_argument("--eval-only", action="store_true")
# #     args = parser.parse_args()

# #     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# #     gen = CoupledGenerator(latent_dim=args.latent_dim, img_channels=DEFAULT_IMG_CHANNELS).to(device)
# #     disc = CoupledDiscriminator(img_channels=DEFAULT_IMG_CHANNELS).to(device)

# #     if args.check_only:
# #         gen.apply(init_weights)
# #         disc.apply(init_weights)
# #         verify_architecture(gen, disc, device)
# #         return

# #     loader_1, loader_2 = get_unpaired_mnist_loaders(
# #         data_dir=DATA_DIR,
# #         batch_size=args.batch_size,
# #         num_workers=args.num_workers,
# #     )

# #     if args.eval_only:
# #         gen.load_state_dict(torch.load(WEIGHTS_DIR / "cogan_gen.pt", map_location=device, weights_only=True))
# #         disc.load_state_dict(torch.load(WEIGHTS_DIR / "cogan_disc.pt", map_location=device, weights_only=True))
# #         evaluate(gen, disc, loader_1, loader_2, device)
# #         return

# #     gen.apply(init_weights)
# #     disc.apply(init_weights)
# #     verify_architecture(gen, disc, device)
# #     train(gen, disc, loader_1, loader_2, device, num_epochs=args.epochs)
# #     evaluate(gen, disc, loader_1, loader_2, device)


# # if __name__ == "__main__":
# #     main()
