"""Convolutional VAE architecture and Explainable AI (XAI) utilities.

Includes only the ConvVAE model definition, checkpoint loader, and XAI
attribution/visualization functions (no dataset downloading, DataLoader
boilerplate, training loop, or prior-sampling cell).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

IMAGE_SIZE = 128
LATENT_DIM = 128


def get_default_device() -> torch.device:
    """Return the best available PyTorch device (CUDA, MPS, or CPU)."""
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )


def _model_device(
    model: nn.Module, device: Optional[Union[str, torch.device]] = None
) -> torch.device:
    if device is not None:
        return torch.device(device)
    return next(model.parameters()).device


def _extract_image(batch_or_item):
    """Support datasets/loaders yielding image tensors or (image, label) tuples."""
    if isinstance(batch_or_item, (tuple, list)):
        return batch_or_item[0]
    return batch_or_item


class ConvVAE(nn.Module):
    """Convolutional Variational Autoencoder matching saved checkpoint keys."""

    def __init__(self, latent_dim: int = LATENT_DIM, image_size: int = IMAGE_SIZE):
        super().__init__()
        if image_size % 16 != 0:
            raise ValueError(f"image_size must be divisible by 16, got {image_size}.")
        self.latent_dim = latent_dim
        self.image_size = image_size
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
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
            nn.LeakyReLU(0.2, inplace=True),
        )
        spatial_dim = image_size // 16
        self.flattened_size = 256 * spatial_dim ** 2
        self.to_mu = nn.Linear(self.flattened_size, latent_dim)
        self.to_logvar = nn.Linear(self.flattened_size, latent_dim)
        self.from_latent = nn.Linear(latent_dim, self.flattened_size)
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
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(images).flatten(start_dim=1)
        return self.to_mu(encoded), self.to_logvar(encoded).clamp(min=-20, max=20)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        spatial_dim = self.image_size // 16
        decoded = self.from_latent(latent).view(-1, 256, spatial_dim, spatial_dim)
        return self.decoder(decoded)

    def forward(
        self, images: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(images)
        latent = self.reparameterize(mu, logvar) if self.training else mu
        return self.decode(latent), mu, logvar


def load_vae_checkpoint(
    checkpoint_path: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
    latent_dim: int = LATENT_DIM,
    image_size: int = IMAGE_SIZE,
) -> Tuple[ConvVAE, Dict]:
    """Instantiate ConvVAE from a saved checkpoint (legacy or stabilized dict)."""
    target_device = get_default_device() if device is None else torch.device(device)
    path = Path(checkpoint_path)
    ckpt = torch.load(path, map_location=target_device, weights_only=True)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(
            f"Expected checkpoint dict containing 'model_state_dict' at {path}."
        )

    ckpt_latent = ckpt.get("latent_dim", latent_dim)
    ckpt_img_size = ckpt.get("image_size", image_size)
    model = ConvVAE(latent_dim=ckpt_latent, image_size=ckpt_img_size).to(target_device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def to_hwc(tensor: torch.Tensor) -> np.ndarray:
    """Convert a (C, H, W) tensor in [0, 1] to an (H, W, C) NumPy array."""
    return tensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()


def analyze_latent_space(
    model: ConvVAE,
    data_loader: DataLoader,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list]:
    """Compute per-dimension mean KL, posterior stats, mean image, and KL ranking."""
    target_device = _model_device(model, device)
    model.eval()
    kl_sum = torch.zeros(model.latent_dim, device=target_device)
    img_sum: Optional[torch.Tensor] = None
    all_mu = []
    n_samples = 0

    with torch.no_grad():
        for batch in data_loader:
            images = _extract_image(batch).to(
                target_device, non_blocking=target_device.type == "cuda"
            )
            if img_sum is None:
                img_sum = torch.zeros(
                    images.shape[1:], dtype=images.dtype, device=target_device
                )
            mu, logvar = model.encode(images)
            kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
            kl_sum += kl_per_dim.sum(dim=0)
            img_sum += images.sum(dim=0)
            all_mu.append(mu.cpu())
            n_samples += images.size(0)

    if n_samples == 0 or img_sum is None:
        raise ValueError("data_loader yielded no samples.")

    all_mu_tensor = torch.cat(all_mu, dim=0)
    mean_kl = (kl_sum / n_samples).cpu()
    mu_mean = all_mu_tensor.mean(dim=0)
    mu_std = all_mu_tensor.std(dim=0, unbiased=False)
    mean_image = (img_sum / n_samples).cpu()
    top_dims = torch.argsort(mean_kl, descending=True).tolist()
    return all_mu_tensor, mean_kl, mu_mean, mu_std, mean_image, top_dims


def plot_latent_kl_activity(
    mean_kl: torch.Tensor,
    mu_std: torch.Tensor,
    top_latent_dims: Sequence[int],
    active_threshold: float = 0.1,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
    verbose: bool = True,
) -> Tuple[plt.Figure, int]:
    """Print active-unit summary and plot sorted per-dimension mean KL divergence."""
    import matplotlib.pyplot as plt

    latent_dim = mean_kl.numel()
    active_units = int((mean_kl > active_threshold).sum().item())

    if verbose:
        print(
            f"Active latent units (mean KL > {active_threshold}): "
            f"{active_units}/{latent_dim}"
        )
        print("Top 10 latent dimensions by mean KL:")
        for idx in top_latent_dims[:10]:
            print(
                f"  z[{idx:3d}] | mean KL = {mean_kl[idx].item():.4f} | "
                f"std(mu) = {mu_std[idx].item():.4f}"
            )

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(range(latent_dim), mean_kl[list(top_latent_dims)].numpy())
    ax.axhline(
        active_threshold,
        color="red",
        linestyle="--",
        linewidth=1,
        label=f"Active threshold ({active_threshold})",
    )
    ax.set_xlabel("Latent dimension (sorted by mean KL)")
    ax.set_ylabel("Mean KL divergence")
    ax.set_title("Per-Dimension KL Activity (Test Set)")
    ax.legend()
    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, active_units


def vae_gradcam(
    model: ConvVAE,
    image_tensor: torch.Tensor,
    target: str = "recon",
    latent_idx: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> np.ndarray:
    """Compute Grad-CAM on the final encoder feature map.

    target:
      - "recon": regions driving BCE reconstruction loss
      - "kl": regions pushing posterior away from N(0, I)
      - "latent": regions pushing mu[latent_idx] in its active direction
    """
    target_device = _model_device(model, device)
    model.eval()
    x = image_tensor.unsqueeze(0).to(target_device).detach().requires_grad_(True)
    feat_map = model.encoder(x)  # (1, 256, H/16, W/16)
    flat = feat_map.flatten(start_dim=1)
    mu = model.to_mu(flat)
    logvar = model.to_logvar(flat).clamp(min=-20, max=20)

    if target == "recon":
        recon = model.decode(mu).clamp(1e-6, 1.0 - 1e-6)
        score = F.binary_cross_entropy(recon, x.detach(), reduction="sum")
    elif target == "kl":
        score = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    elif target == "latent":
        if latent_idx is None:
            raise ValueError("latent_idx is required when target='latent'.")
        sign = 1.0 if mu[0, latent_idx].item() >= 0 else -1.0
        score = sign * mu[0, latent_idx]
    else:
        raise ValueError(f"Unknown target: {target}")

    grads = torch.autograd.grad(score, feat_map)[0].detach()
    acts = feat_map.detach()
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
    cam = F.interpolate(
        cam, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False
    )[0, 0].cpu().numpy()
    cmin, cmax = cam.min(), cam.max()
    return (cam - cmin) / (cmax - cmin) if (cmax - cmin) > 1e-8 else np.zeros_like(cam)


def integrated_gradients(
    model: ConvVAE,
    image_tensor: torch.Tensor,
    target: str = "recon",
    latent_idx: Optional[int] = None,
    baseline: Optional[torch.Tensor] = None,
    steps: int = 32,
    chunk_size: int = 8,
    device: Optional[Union[str, torch.device]] = None,
) -> np.ndarray:
    """Compute pixel-level attribution via trapezoidal Integrated Gradients."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}.")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

    target_device = _model_device(model, device)
    model.eval()
    x = image_tensor.unsqueeze(0).to(target_device)
    if baseline is None:
        base = torch.zeros_like(x)
    else:
        base = (
            baseline.unsqueeze(0).to(target_device)
            if baseline.dim() == 3
            else baseline.to(target_device)
        )

    delta = x - base
    alphas = torch.linspace(0.0, 1.0, steps + 1, device=target_device)
    total_grads = torch.zeros_like(x)

    for start in range(0, len(alphas), chunk_size):
        end = min(start + chunk_size, len(alphas))
        a = alphas[start:end].view(-1, 1, 1, 1)
        interp = (base + a * delta).detach().requires_grad_(True)
        mu, logvar = model.encode(interp)

        if target == "recon":
            recon = model.decode(mu).clamp(1e-6, 1.0 - 1e-6)
            score = F.binary_cross_entropy(recon, x.expand_as(recon), reduction="sum")
        elif target == "kl":
            score = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        elif target == "latent":
            if latent_idx is None:
                raise ValueError("latent_idx is required when target='latent'.")
            score = mu[:, latent_idx].sum()
        else:
            raise ValueError(f"Unknown target: {target}")

        grads = torch.autograd.grad(score, interp)[0]
        w = torch.ones(grads.size(0), device=target_device)
        if start == 0:
            w[0] = 0.5
        if end == len(alphas):
            w[-1] = 0.5
        total_grads += (grads * w.view(-1, 1, 1, 1)).sum(dim=0, keepdim=True)

    ig = (delta * (total_grads / steps))[0]  # (3, H, W)
    attr = ig.abs().sum(dim=0).detach().cpu().numpy()
    vmax = np.percentile(attr, 99)
    return np.clip(attr / vmax, 0.0, 1.0) if vmax > 1e-8 else np.zeros_like(attr)


def plot_attribution_overview(
    model: ConvVAE,
    dataset,
    mean_image: torch.Tensor,
    sample_indices: Optional[Sequence[int]] = None,
    num_samples: int = 4,
    ig_steps: int = 32,
    ig_chunk_size: int = 8,
    device: Optional[Union[str, torch.device]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> plt.Figure:
    """Plot original, reconstruction, BCE error map, Grad-CAM (recon/KL), and IG (recon)."""
    import matplotlib.pyplot as plt

    target_device = _model_device(model, device)
    model.eval()

    if sample_indices is None:
        count = min(num_samples, len(dataset))
        if count == 0:
            raise ValueError("dataset is empty.")
        sample_indices = np.linspace(0, len(dataset) - 1, count, dtype=int).tolist()
    elif len(sample_indices) == 0:
        raise ValueError("sample_indices must not be empty.")

    fig, axes = plt.subplots(
        len(sample_indices), 6, figsize=(18, 3.2 * len(sample_indices)), squeeze=False
    )
    col_titles = [
        "Original",
        "Reconstruction",
        "Recon Error (BCE)",
        "Grad-CAM (Recon)",
        "Grad-CAM (KL)",
        "Integrated Gradients\n(Recon)",
    ]

    for row, idx in enumerate(sample_indices):
        img = _extract_image(dataset[idx])
        img_np = to_hwc(img)
        with torch.no_grad():
            img_batch = img.unsqueeze(0).to(target_device)
            recon, _, _ = model(img_batch)
            recon_clamped = recon.clamp(1e-6, 1.0 - 1e-6)
            err_map = (
                F.binary_cross_entropy(recon_clamped, img_batch, reduction="none")[0]
                .sum(dim=0)
                .cpu()
                .numpy()
            )
        recon_np = to_hwc(recon[0])
        cam_recon = vae_gradcam(model, img, target="recon", device=target_device)
        cam_kl = vae_gradcam(model, img, target="kl", device=target_device)
        ig_recon = integrated_gradients(
            model,
            img,
            target="recon",
            baseline=mean_image,
            steps=ig_steps,
            chunk_size=ig_chunk_size,
            device=target_device,
        )

        axes[row, 0].imshow(img_np)
        axes[row, 0].set_ylabel(f"Test #{idx}", fontsize=10)
        axes[row, 1].imshow(recon_np)
        axes[row, 2].imshow(err_map, cmap="magma")
        axes[row, 3].imshow(img_np)
        axes[row, 3].imshow(cam_recon, cmap="jet", alpha=0.45)
        axes[row, 4].imshow(img_np)
        axes[row, 4].imshow(cam_kl, cmap="jet", alpha=0.45)
        axes[row, 5].imshow(img_np)
        axes[row, 5].imshow(ig_recon, cmap="inferno", alpha=0.6)

        for col in range(6):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(col_titles[col], fontsize=10)

    fig.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def plot_latent_traversals(
    model: ConvVAE,
    dataset,
    all_mu: torch.Tensor,
    mean_kl: torch.Tensor,
    mu_mean: torch.Tensor,
    mu_std: torch.Tensor,
    top_latent_dims: Sequence[int],
    top_k: int = 4,
    sweep_sigmas: Sequence[float] = (-3.0, -1.5, 0.0, 1.5, 3.0),
    device: Optional[Union[str, torch.device]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> plt.Figure:
    """Plot encoder Grad-CAM, latent traversals, and |+sigma - -sigma| diff maps."""
    import matplotlib.pyplot as plt

    target_device = _model_device(model, device)
    model.eval()

    selected_dims = list(top_latent_dims[:top_k])
    if not selected_dims:
        raise ValueError("top_latent_dims must contain at least one dimension.")
    if len(sweep_sigmas) < 2:
        raise ValueError("sweep_sigmas must contain at least two values.")

    n_cols = len(sweep_sigmas) + 3
    fig, axes = plt.subplots(
        len(selected_dims),
        n_cols,
        figsize=(2.6 * n_cols, 2.8 * len(selected_dims)),
        squeeze=False,
    )

    for row, z_idx in enumerate(selected_dims):
        sample_idx = int(torch.argmax(all_mu[:, z_idx].abs()).item())
        img = _extract_image(dataset[sample_idx])
        img_np = to_hwc(img)
        cam_z = vae_gradcam(
            model, img, target="latent", latent_idx=z_idx, device=target_device
        )

        step_std = max(mu_std[z_idx].item(), 0.5)
        center = mu_mean[z_idx].item()
        with torch.no_grad():
            mu_base, _ = model.encode(img.unsqueeze(0).to(target_device))
            decoded = []
            for s in sweep_sigmas:
                z_mod = mu_base.clone()
                z_mod[0, z_idx] = center + s * step_std
                decoded.append(to_hwc(model.decode(z_mod)[0]))

        diff_map = np.abs(decoded[-1] - decoded[0]).mean(axis=2)
        if diff_map.max() > 1e-8:
            diff_map = diff_map / diff_map.max()

        axes[row, 0].imshow(img_np)
        axes[row, 0].set_ylabel(
            f"z[{z_idx}]\nKL={mean_kl[z_idx]:.2f}\n(#{sample_idx})", fontsize=9
        )
        axes[row, 1].imshow(img_np)
        axes[row, 1].imshow(cam_z, cmap="jet", alpha=0.45)
        for i, (s, dec_np) in enumerate(zip(sweep_sigmas, decoded)):
            axes[row, 2 + i].imshow(dec_np)
            if row == 0:
                axes[row, 2 + i].set_title(f"{s:+.1f}σ", fontsize=10)
        axes[row, -1].imshow(diff_map, cmap="magma")

        if row == 0:
            axes[row, 0].set_title("Input", fontsize=10)
            axes[row, 1].set_title("Encoder\nGrad-CAM", fontsize=10)
            axes[row, -1].set_title(
                f"Diff\n|{sweep_sigmas[-1]:+.0f}σ - {sweep_sigmas[0]:+.0f}σ|",
                fontsize=10,
            )
        for col in range(n_cols):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    fig.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def run_xai_report(
    model: ConvVAE,
    dataset,
    batch_size: int = 32,
    num_samples: int = 4,
    top_k: int = 4,
    sweep_sigmas: Sequence[float] = (-3.0, -1.5, 0.0, 1.5, 3.0),
    ig_steps: int = 32,
    ig_chunk_size: int = 8,
    active_threshold: float = 0.1,
    device: Optional[Union[str, torch.device]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    show: bool = True,
    verbose: bool = True,
) -> Dict:
    """Run all XAI steps (KL ranking, attribution overview, and latent traversals)."""
    target_device = _model_device(model, device)
    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=target_device.type == "cuda",
    )

    out_dir = Path(output_dir) if output_dir is not None else None
    kl_path = out_dir / "kl_activity.png" if out_dir is not None else None
    attr_path = out_dir / "attribution_overview.png" if out_dir is not None else None
    trav_path = out_dir / "latent_traversals.png" if out_dir is not None else None

    all_mu, mean_kl, mu_mean, mu_std, mean_image, top_latent_dims = (
        analyze_latent_space(model, data_loader, device=target_device)
    )
    _, active_units = plot_latent_kl_activity(
        mean_kl,
        mu_std,
        top_latent_dims,
        active_threshold=active_threshold,
        save_path=kl_path,
        show=show,
        verbose=verbose,
    )
    plot_attribution_overview(
        model,
        dataset,
        mean_image,
        num_samples=num_samples,
        ig_steps=ig_steps,
        ig_chunk_size=ig_chunk_size,
        device=target_device,
        save_path=attr_path,
        show=show,
    )
    plot_latent_traversals(
        model,
        dataset,
        all_mu,
        mean_kl,
        mu_mean,
        mu_std,
        top_latent_dims,
        top_k=top_k,
        sweep_sigmas=sweep_sigmas,
        device=target_device,
        save_path=trav_path,
        show=show,
    )

    return {
        "all_mu": all_mu,
        "mean_kl": mean_kl,
        "mu_mean": mu_mean,
        "mu_std": mu_std,
        "mean_image": mean_image,
        "top_latent_dims": top_latent_dims,
        "active_units": active_units,
    }


__all__ = [
    "IMAGE_SIZE",
    "LATENT_DIM",
    "ConvVAE",
    "get_default_device",
    "load_vae_checkpoint",
    "to_hwc",
    "analyze_latent_space",
    "plot_latent_kl_activity",
    "vae_gradcam",
    "integrated_gradients",
    "plot_attribution_overview",
    "plot_latent_traversals",
    "run_xai_report",
]
