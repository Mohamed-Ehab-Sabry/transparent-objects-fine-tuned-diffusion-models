"""Gaussian NADE model and Explainable AI (XAI) utilities.

Standalone Python module extracted from ``nade_explainable_2.ipynb`` containing
only the model definition, checkpoint loading, native density/uncertainty
diagnostics, Integrated Gradients (IG) attribution with completeness and
autoregressive causality checks, faithfulness testing, and optional plotting
helpers. Dataset downloading and training loops are intentionally omitted.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Device & Model
# ---------------------------------------------------------------------------


def get_default_device() -> torch.device:
    """Select CUDA, then Apple MPS, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class GaussianNADE(nn.Module):
    """Continuous Gaussian Neural Autoregressive Distribution Estimator.

    Expects flattened RGB inputs in HWC raster-scan order so each pixel's
    channels are ordered sequentially as R -> G -> B. Feature ``i`` is
    conditioned strictly on features ``< i`` via a shifted cumulative sum.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.input_weights = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.hidden_bias = nn.Parameter(torch.zeros(hidden_dim))
        self.mean_weights = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.mean_bias = nn.Parameter(torch.zeros(input_dim))
        self.log_scale_weights = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.log_scale_bias = nn.Parameter(torch.full((input_dim,), -2.0))

        nn.init.xavier_uniform_(self.input_weights)
        nn.init.xavier_uniform_(self.mean_weights)
        nn.init.xavier_uniform_(self.log_scale_weights)

    def conditional_parameters(
        self, values: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute conditional Gaussian means and clamped log-scales."""
        contributions = values.unsqueeze(-1) * self.input_weights.unsqueeze(0)
        # Subtract current contribution so feature i sees strictly features < i.
        cumulative = torch.cumsum(contributions, dim=1) - contributions
        hidden = torch.sigmoid(cumulative + self.hidden_bias)
        means = (hidden * self.mean_weights.unsqueeze(0)).sum(dim=-1) + self.mean_bias
        log_scales = (
            (hidden * self.log_scale_weights.unsqueeze(0)).sum(dim=-1)
            + self.log_scale_bias
        ).clamp(min=-5.0, max=1.5)
        return means, log_scales

    def forward(self, values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.conditional_parameters(values)

    @torch.no_grad()
    def sample(self, num_samples: int, device: Union[str, torch.device]) -> torch.Tensor:
        """Draw ancestral samples sequentially across the feature ordering."""
        samples = torch.zeros(num_samples, self.input_dim, device=device)
        preactivation = (
            self.hidden_bias.unsqueeze(0).expand(num_samples, -1).clone()
        )
        for index in range(self.input_dim):
            hidden = torch.sigmoid(preactivation)
            mean = (
                (hidden * self.mean_weights[index]).sum(dim=1)
                + self.mean_bias[index]
            )
            log_scale = (
                (hidden * self.log_scale_weights[index]).sum(dim=1)
                + self.log_scale_bias[index]
            ).clamp(min=-5.0, max=1.5)
            value = mean + torch.randn_like(mean) * log_scale.exp()
            samples[:, index] = value.clamp(0.0, 1.0)
            preactivation.add_(
                samples[:, index : index + 1] * self.input_weights[index]
            )
        return samples


def gaussian_nll_per_feature(
    means: torch.Tensor, log_scales: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """Element-wise Gaussian negative log-likelihood."""
    standardized = (targets - means) * torch.exp(-log_scales)
    return 0.5 * standardized.square() + log_scales + 0.5 * math.log(2.0 * math.pi)


def gaussian_nll(
    means: torch.Tensor, log_scales: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """Mean per-image Gaussian negative log-likelihood over a batch."""
    return gaussian_nll_per_feature(means, log_scales, targets).sum(dim=1).mean()


def load_nade_checkpoint(
    checkpoint_path: Union[str, Path],
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[GaussianNADE, dict]:
    """Load a trained GaussianNADE checkpoint saved by the notebook."""
    resolved_device = torch.device(device) if device is not None else get_default_device()
    checkpoint = torch.load(
        Path(checkpoint_path), map_location=resolved_device, weights_only=True
    )
    model = GaussianNADE(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
    ).to(resolved_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


# ---------------------------------------------------------------------------
# Image & Attribution Helpers
# ---------------------------------------------------------------------------


def display_images(flat_values: torch.Tensor, image_size: int) -> np.ndarray:
    """Reshape flattened RGB tensor ``(N, D)`` or ``(D,)`` to ``(N, H, W, 3)``."""
    return (
        flat_values.reshape(-1, image_size, image_size, 3)
        .detach()
        .cpu()
        .numpy()
        .clip(0.0, 1.0)
    )


def to_grayscale(rgb_image: np.ndarray) -> np.ndarray:
    """Convert an ``(H, W, 3)`` image in ``[0, 1]`` to luminance grayscale."""
    return np.clip(
        0.299 * rgb_image[..., 0]
        + 0.587 * rgb_image[..., 1]
        + 0.114 * rgb_image[..., 2],
        0.0,
        1.0,
    )


def signed_pixel_map(ig_flat: torch.Tensor, image_size: int) -> np.ndarray:
    """Sum RGB attributions per pixel to preserve IG completeness across pixels."""
    return ig_flat.reshape(image_size, image_size, 3).sum(dim=-1).detach().cpu().numpy()


def abs_pixel_map(ig_flat: torch.Tensor, image_size: int) -> np.ndarray:
    """Sum absolute RGB attributions per pixel for overall importance magnitude."""
    return (
        ig_flat.reshape(image_size, image_size, 3)
        .abs()
        .sum(dim=-1)
        .detach()
        .cpu()
        .numpy()
    )


def compute_mean_baseline(
    data_source: Union[torch.Tensor, Iterable[torch.Tensor]],
    input_dim: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """Compute a float32 mean baseline vector from a tensor or batch iterable."""
    if isinstance(data_source, torch.Tensor):
        if data_source.ndim != 2:
            raise ValueError(f"Expected 2D tensor (N, D), got shape {tuple(data_source.shape)}")
        target_device = torch.device(device) if device is not None else data_source.device
        return data_source.to(dtype=torch.float64).mean(dim=0).to(
            dtype=torch.float32, device=target_device
        )

    total_sum: Optional[torch.Tensor] = None
    total_count = 0
    inferred_device: Optional[torch.device] = None

    for batch in data_source:
        if not isinstance(batch, torch.Tensor):
            batch = torch.as_tensor(batch)
        if batch.ndim == 1:
            batch = batch.unsqueeze(0)
        if total_sum is None:
            dim = input_dim if input_dim is not None else batch.size(1)
            total_sum = torch.zeros(dim, dtype=torch.float64)
            inferred_device = batch.device
        total_sum += batch.detach().to(device="cpu", dtype=torch.float64).sum(dim=0)
        total_count += batch.size(0)

    if total_sum is None or total_count == 0:
        raise ValueError("Cannot compute mean baseline from an empty data_source.")

    target_device = (
        torch.device(device)
        if device is not None
        else (inferred_device or get_default_device())
    )
    return (total_sum / total_count).to(dtype=torch.float32, device=target_device)


# ---------------------------------------------------------------------------
# Structured XAI Outputs
# ---------------------------------------------------------------------------


@dataclass
class PixelDiagnostics:
    conditional_means: torch.Tensor
    conditional_log_scales: torch.Tensor
    pixel_nll_maps: np.ndarray
    pixel_sigma_maps: np.ndarray


@dataclass
class IGResult:
    attributions: torch.Tensor
    completeness_error: float
    relative_error: float
    fx: float
    fb: float


@dataclass
class GlobalExplanation:
    ig_result: IGResult
    signed_map: np.ndarray
    abs_map: np.ndarray


@dataclass
class TargetPixelExplanation:
    target_row: int
    target_col: int
    target_pixel_index: int
    target_start: int
    target_end: int
    ig_mean: IGResult
    ig_nll: IGResult
    mean_signed_map: np.ndarray
    nll_signed_map: np.ndarray
    intra_pixel_mean_ig: Tuple[float, float, float]
    intra_pixel_nll_ig: Tuple[float, float, float]
    future_leak_mean: float
    future_leak_nll: float


@dataclass
class FaithfulnessResult:
    target_row: int
    target_col: int
    fractions: Tuple[float, ...]
    top_shifts: np.ndarray
    random_mean_shifts: np.ndarray
    random_std_shifts: np.ndarray
    n_random_trials: int


# ---------------------------------------------------------------------------
# Native Diagnostics & Integrated Gradients
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_pixel_diagnostics(
    model: GaussianNADE, values: torch.Tensor, image_size: int
) -> PixelDiagnostics:
    """Compute native per-pixel NLL (surprise) and mean predictive sigma maps."""
    model.eval()
    if values.ndim == 1:
        values = values.unsqueeze(0)
    conditional_means, conditional_log_scales = model(values)
    per_feat_nll = gaussian_nll_per_feature(
        conditional_means, conditional_log_scales, values
    )
    pixel_nll_maps = (
        per_feat_nll.reshape(-1, image_size, image_size, 3)
        .sum(dim=-1)
        .cpu()
        .numpy()
    )
    pixel_sigma_maps = (
        conditional_log_scales.exp()
        .reshape(-1, image_size, image_size, 3)
        .mean(dim=-1)
        .cpu()
        .numpy()
    )
    return PixelDiagnostics(
        conditional_means=conditional_means,
        conditional_log_scales=conditional_log_scales,
        pixel_nll_maps=pixel_nll_maps,
        pixel_sigma_maps=pixel_sigma_maps,
    )


def integrated_gradients(
    x: torch.Tensor,
    baseline: torch.Tensor,
    scalar_fn: Callable[[torch.Tensor], torch.Tensor],
    steps: int = 64,
) -> IGResult:
    """Compute Integrated Gradients using midpoint Riemann quadrature.

    Args:
        x: Single flattened image tensor of shape ``(D,)``.
        baseline: Baseline tensor of shape ``(D,)`` (e.g. training-set mean).
        scalar_fn: Callable mapping a batch ``(B, D)`` to scalar outputs ``(B,)``.
        steps: Number of quadrature midpoint steps.
    """
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")

    x = x.detach()
    baseline = baseline.detach().to(device=x.device, dtype=x.dtype)
    delta = x - baseline

    # Midpoint Riemann rule: alpha_k = (k - 0.5) / steps for k = 1..steps
    alphas = (
        torch.arange(1, steps + 1, device=x.device, dtype=x.dtype) - 0.5
    ) / steps
    scaled_inputs = baseline.unsqueeze(0) + alphas.unsqueeze(1) * delta.unsqueeze(0)
    scaled_inputs.requires_grad_(True)

    outputs = scalar_fn(scaled_inputs)
    grads = torch.autograd.grad(outputs.sum(), scaled_inputs)[0]
    avg_grads = grads.mean(dim=0)
    ig_flat = (delta * avg_grads).detach()

    with torch.no_grad():
        fx = float(scalar_fn(x.unsqueeze(0)).item())
        fb = float(scalar_fn(baseline.unsqueeze(0)).item())

    completeness_error = abs(float(ig_flat.sum().item()) - (fx - fb))
    relative_error = completeness_error / max(abs(fx - fb), 1e-8)

    return IGResult(
        attributions=ig_flat,
        completeness_error=completeness_error,
        relative_error=relative_error,
        fx=fx,
        fb=fb,
    )


def explain_total_nll(
    model: GaussianNADE,
    x: torch.Tensor,
    baseline: torch.Tensor,
    image_size: int,
    steps: int = 64,
) -> GlobalExplanation:
    """Attribute total image negative log-likelihood ``-log p(x)`` across pixels."""
    model.eval()

    def total_nll_fn(batch_x: torch.Tensor) -> torch.Tensor:
        means, log_scales = model(batch_x)
        return gaussian_nll_per_feature(means, log_scales, batch_x).sum(dim=1)

    ig_result = integrated_gradients(x, baseline, total_nll_fn, steps=steps)
    return GlobalExplanation(
        ig_result=ig_result,
        signed_map=signed_pixel_map(ig_result.attributions, image_size),
        abs_map=abs_pixel_map(ig_result.attributions, image_size),
    )


def explain_target_pixel(
    model: GaussianNADE,
    x: torch.Tensor,
    baseline: torch.Tensor,
    image_size: int,
    target_row: Optional[int] = None,
    target_col: Optional[int] = None,
    min_row: int = 2,
    steps: int = 64,
    verify_causality: bool = True,
) -> TargetPixelExplanation:
    """Compute causal IG explanations for a single target pixel ``(r, c)``.

    Explains two scalar outputs:
      1. Predicted RGB mean brightness ``mean(mu[r, c, :])``.
      2. Conditional surprise ``sum(NLL[r, c, :])`` with observed RGB fixed.

    Under HWC flattening (R -> G -> B per pixel), all strictly future features
    ``j >= target_end`` must have exact zero attribution.
    """
    model.eval()
    x = x.detach()

    if target_row is None or target_col is None:
        diagnostics = compute_pixel_diagnostics(model, x, image_size)
        search_map = diagnostics.pixel_nll_maps[0].copy()
        safe_min_row = min(max(min_row, 0), image_size - 1)
        if safe_min_row > 0:
            search_map[:safe_min_row, :] = -np.inf
        target_row, target_col = (
            int(v) for v in np.unravel_index(int(np.argmax(search_map)), search_map.shape)
        )
    else:
        target_row = int(target_row)
        target_col = int(target_col)
        if not (0 <= target_row < image_size and 0 <= target_col < image_size):
            raise ValueError(
                f"Target ({target_row}, {target_col}) out of bounds for size {image_size}."
            )

    target_pixel_index = target_row * image_size + target_col
    target_start = 3 * target_pixel_index
    target_end = target_start + 3
    observed_target_rgb = x[target_start:target_end].detach().clone()

    def target_mean_fn(batch_x: torch.Tensor) -> torch.Tensor:
        means, _ = model(batch_x)
        return means[:, target_start:target_end].mean(dim=1)

    def target_nll_fn(batch_x: torch.Tensor) -> torch.Tensor:
        means, log_scales = model(batch_x)
        target_expanded = observed_target_rgb.unsqueeze(0).expand(batch_x.size(0), -1)
        return gaussian_nll_per_feature(
            means[:, target_start:target_end],
            log_scales[:, target_start:target_end],
            target_expanded,
        ).sum(dim=1)

    ig_mean = integrated_gradients(x, baseline, target_mean_fn, steps=steps)
    ig_nll = integrated_gradients(x, baseline, target_nll_fn, steps=steps)

    if target_end < x.numel():
        future_leak_mean = float(ig_mean.attributions[target_end:].abs().max().item())
        future_leak_nll = float(ig_nll.attributions[target_end:].abs().max().item())
    else:
        future_leak_mean = 0.0
        future_leak_nll = 0.0

    if verify_causality:
        assert future_leak_mean == 0.0, f"Causal leak in mean IG: {future_leak_mean}"
        assert future_leak_nll == 0.0, f"Causal leak in target NLL IG: {future_leak_nll}"

    intra_mean = tuple(float(v) for v in ig_mean.attributions[target_start:target_end].tolist())
    intra_nll = tuple(float(v) for v in ig_nll.attributions[target_start:target_end].tolist())

    return TargetPixelExplanation(
        target_row=target_row,
        target_col=target_col,
        target_pixel_index=target_pixel_index,
        target_start=target_start,
        target_end=target_end,
        ig_mean=ig_mean,
        ig_nll=ig_nll,
        mean_signed_map=signed_pixel_map(ig_mean.attributions, image_size),
        nll_signed_map=signed_pixel_map(ig_nll.attributions, image_size),
        intra_pixel_mean_ig=intra_mean,  # type: ignore[arg-type]
        intra_pixel_nll_ig=intra_nll,  # type: ignore[arg-type]
        future_leak_mean=future_leak_mean,
        future_leak_nll=future_leak_nll,
    )


def evaluate_faithfulness(
    model: GaussianNADE,
    x: torch.Tensor,
    baseline: torch.Tensor,
    target_explanation: TargetPixelExplanation,
    fractions: Sequence[float] = (0.0, 0.05, 0.10, 0.20, 0.35, 0.50),
    n_random_trials: int = 20,
    seed: int = 42,
) -> FaithfulnessResult:
    """Compare top-|IG| prior-pixel deletion against random prior-pixel deletion."""
    prior_pixel_count = target_explanation.target_pixel_index
    if prior_pixel_count == 0:
        raise ValueError(
            "Target pixel (0, 0) has no prior context; choose row > 0 or col > 0."
        )

    model.eval()
    x = x.detach()
    baseline = baseline.detach().to(device=x.device, dtype=x.dtype)
    t_start = target_explanation.target_start
    t_end = target_explanation.target_end
    fx_mean = target_explanation.ig_mean.fx

    prior_importance = (
        target_explanation.ig_mean.attributions[:t_start]
        .reshape(prior_pixel_count, 3)
        .abs()
        .sum(dim=-1)
    )
    sorted_prior_pixels = torch.argsort(prior_importance, descending=True)
    rng = np.random.default_rng(seed)

    def shift_after_masking(pixel_indices: Sequence[int]) -> float:
        masked = x.clone()
        for pixel in pixel_indices:
            start = int(pixel) * 3
            masked[start : start + 3] = baseline[start : start + 3]
        with torch.no_grad():
            means, _ = model(masked.unsqueeze(0))
            pred = float(means[:, t_start:t_end].mean(dim=1).item())
        return abs(pred - fx_mean)

    top_shifts = []
    rand_mean_shifts = []
    rand_std_shifts = []

    for frac in fractions:
        k = int(round(frac * prior_pixel_count))
        if k == 0:
            top_shifts.append(0.0)
            rand_mean_shifts.append(0.0)
            rand_std_shifts.append(0.0)
            continue

        top_idx = sorted_prior_pixels[:k].cpu().numpy()
        top_shifts.append(shift_after_masking(top_idx))

        trial_shifts = [
            shift_after_masking(rng.choice(prior_pixel_count, size=k, replace=False))
            for _ in range(n_random_trials)
        ]
        rand_mean_shifts.append(float(np.mean(trial_shifts)))
        rand_std_shifts.append(float(np.std(trial_shifts)))

    return FaithfulnessResult(
        target_row=target_explanation.target_row,
        target_col=target_explanation.target_col,
        fractions=tuple(float(f) for f in fractions),
        top_shifts=np.asarray(top_shifts, dtype=np.float64),
        random_mean_shifts=np.asarray(rand_mean_shifts, dtype=np.float64),
        random_std_shifts=np.asarray(rand_std_shifts, dtype=np.float64),
        n_random_trials=n_random_trials,
    )


# ---------------------------------------------------------------------------
# Optional Visualization Helpers (lazy matplotlib import)
# ---------------------------------------------------------------------------


def _finalize_figure(fig, save_path: Optional[Union[str, Path]], show: bool):
    import matplotlib.pyplot as plt

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_native_diagnostics(
    original_values: torch.Tensor,
    diagnostics: PixelDiagnostics,
    image_size: int,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
):
    """Plot original images, conditional means, pixel NLL, and predictive sigma."""
    import matplotlib.pyplot as plt

    original_images = display_images(original_values, image_size)
    conditional_images = display_images(diagnostics.conditional_means, image_size)
    n_show = original_images.shape[0]

    fig, axes = plt.subplots(4, n_show, figsize=(2 * n_show, 8))
    if n_show == 1:
        axes = axes[:, None]

    nll_vmax = np.percentile(diagnostics.pixel_nll_maps, 98)
    nll_vmin = np.percentile(diagnostics.pixel_nll_maps, 2)
    sig_vmax = np.percentile(diagnostics.pixel_sigma_maps, 98)
    sig_vmin = np.percentile(diagnostics.pixel_sigma_maps, 2)

    for idx in range(n_show):
        axes[0, idx].imshow(original_images[idx])
        axes[1, idx].imshow(conditional_images[idx])
        im_nll = axes[2, idx].imshow(
            diagnostics.pixel_nll_maps[idx], cmap="magma", vmin=nll_vmin, vmax=nll_vmax
        )
        im_sig = axes[3, idx].imshow(
            diagnostics.pixel_sigma_maps[idx], cmap="viridis", vmin=sig_vmin, vmax=sig_vmax
        )
        for row in range(4):
            axes[row, idx].set_xticks([])
            axes[row, idx].set_yticks([])
            for spine in axes[row, idx].spines.values():
                spine.set_visible(False)

    axes[0, 0].set_ylabel("Original", fontsize=11)
    axes[1, 0].set_ylabel("Cond. mean", fontsize=11)
    axes[2, 0].set_ylabel("Pixel NLL\n(surprise)", fontsize=10)
    axes[3, 0].set_ylabel("Pred. sigma\n(uncertainty)", fontsize=10)
    fig.suptitle("Native NADE Diagnostics", fontsize=13)
    plt.tight_layout()
    plt.colorbar(im_nll, ax=axes[2, :], fraction=0.015, pad=0.02, label="NLL / pixel")
    plt.colorbar(im_sig, ax=axes[3, :], fraction=0.015, pad=0.02, label="Mean sigma")
    return _finalize_figure(fig, save_path, show)


def plot_global_explanation(
    x: torch.Tensor,
    conditional_mean: torch.Tensor,
    explanation: GlobalExplanation,
    image_size: int,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
):
    """Plot image-level signed IG on total NLL and |IG| magnitude overlay."""
    import matplotlib.pyplot as plt

    x_img = display_images(x, image_size)[0]
    cond_img = display_images(conditional_mean, image_size)[0]
    x_gray = to_grayscale(x_img)
    vabs = np.max(np.abs(explanation.signed_map)) + 1e-8

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    axes[0].imshow(x_img)
    axes[0].set_title("Original Image")

    axes[1].imshow(cond_img)
    axes[1].set_title("Conditional Mean")

    im_s = axes[2].imshow(explanation.signed_map, cmap="RdBu_r", vmin=-vabs, vmax=vabs)
    axes[2].set_title("Signed IG on Total NLL\n(red=more surprise, blue=less)")
    plt.colorbar(im_s, ax=axes[2], fraction=0.046, pad=0.04)

    axes[3].imshow(x_gray, cmap="gray", vmin=0.0, vmax=1.0)
    im_a = axes[3].imshow(explanation.abs_map, cmap="inferno", alpha=0.65)
    axes[3].set_title("Total |IG| Magnitude\nOverlay")
    plt.colorbar(im_a, ax=axes[3], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    return _finalize_figure(fig, save_path, show)


def plot_target_explanation(
    x: torch.Tensor,
    explanation: TargetPixelExplanation,
    image_size: int,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
):
    """Plot causal IG maps for a target pixel's predicted mean and NLL."""
    import matplotlib.pyplot as plt

    x_img = display_images(x, image_size)[0]
    future_mask = np.zeros((image_size, image_size, 4), dtype=np.float32)
    flat_indices = np.arange(image_size * image_size).reshape(image_size, image_size)
    future_mask[flat_indices > explanation.target_pixel_index] = [0.15, 0.15, 0.15, 0.45]

    v_mean = np.max(np.abs(explanation.mean_signed_map)) + 1e-8
    v_nll = np.max(np.abs(explanation.nll_signed_map)) + 1e-8
    r, c = explanation.target_row, explanation.target_col

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    axes[0].imshow(x_img)
    axes[0].imshow(future_mask)
    axes[0].scatter([c], [r], s=140, marker="*", c="lime", edgecolors="black")
    axes[0].set_title(f"Target Pixel ({r}, {c})\n(shaded = causally future)")

    im_m = axes[1].imshow(
        explanation.mean_signed_map, cmap="RdBu_r", vmin=-v_mean, vmax=v_mean
    )
    axes[1].imshow(future_mask)
    axes[1].scatter([c], [r], s=140, marker="*", c="lime", edgecolors="black")
    axes[1].set_title("IG on Predicted RGB Mean\n(red=brighter, blue=darker)")
    plt.colorbar(im_m, ax=axes[1], fraction=0.046, pad=0.04)

    im_t = axes[2].imshow(
        explanation.nll_signed_map, cmap="RdBu_r", vmin=-v_nll, vmax=v_nll
    )
    axes[2].imshow(future_mask)
    axes[2].scatter([c], [r], s=140, marker="*", c="lime", edgecolors="black")
    axes[2].set_title("IG on Target Pixel NLL\n(red=more surprise, blue=less)")
    plt.colorbar(im_t, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    return _finalize_figure(fig, save_path, show)


def plot_faithfulness_curve(
    result: FaithfulnessResult,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
):
    """Plot top-|IG| deletion curve against random prior-pixel deletion."""
    import matplotlib.pyplot as plt

    pct = [f * 100 for f in result.fractions]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(pct, result.top_shifts, marker="o", linewidth=2, label="Top-|IG| prior pixels")
    ax.plot(
        pct,
        result.random_mean_shifts,
        marker="s",
        linestyle="--",
        label=f"Random prior pixels (mean +/- 1 std, n={result.n_random_trials})",
    )
    ax.fill_between(
        pct,
        np.maximum(0.0, result.random_mean_shifts - result.random_std_shifts),
        result.random_mean_shifts + result.random_std_shifts,
        alpha=0.2,
    )
    ax.set_xlabel("Prior pixels replaced with baseline (%)")
    ax.set_ylabel("|Delta predicted RGB mean|")
    ax.set_title(f"IG Faithfulness at Target Pixel ({result.target_row}, {result.target_col})")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return _finalize_figure(fig, save_path, show)


# ---------------------------------------------------------------------------
# Standalone CLI / Self-Test
# ---------------------------------------------------------------------------


def _run_demo(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = get_default_device()

    if args.checkpoint:
        model, ckpt = load_nade_checkpoint(args.checkpoint, device=device)
        image_size = int(ckpt["image_size"])
        print(
            f"Loaded checkpoint {args.checkpoint} "
            f"(image_size={image_size}, input_dim={model.input_dim}, hidden_dim={model.hidden_dim})"
        )
    else:
        image_size = args.image_size
        input_dim = 3 * image_size * image_size
        model = GaussianNADE(input_dim=input_dim, hidden_dim=args.hidden_dim).to(device)
        model.eval()
        print(
            f"Initialized untrained GaussianNADE on {device} "
            f"(image_size={image_size}, input_dim={input_dim}, hidden_dim={args.hidden_dim})"
        )

    if args.image:
        from PIL import Image

        with Image.open(args.image) as img:
            img = img.convert("RGB").resize(
                (image_size, image_size), resample=Image.Resampling.BILINEAR
            )
            arr = np.array(img, dtype=np.float32, copy=True) / 255.0
        x = torch.from_numpy(arr).reshape(-1).to(device)
        baseline = torch.full_like(x, 0.5)
        print(f"Loaded image {args.image}; using neutral 0.5 baseline (pass custom baseline in Python API).")
    else:
        synthetic_bank = torch.rand(16, model.input_dim, device=device)
        x = synthetic_bank[0]
        baseline = compute_mean_baseline(synthetic_bank, device=device)

    global_exp = explain_total_nll(model, x, baseline, image_size=image_size, steps=args.steps)
    g_ig = global_exp.ig_result
    print(
        f"Global NLL IG  | F(x)={g_ig.fx:.2f} | F(base)={g_ig.fb:.2f} | "
        f"abs_err={g_ig.completeness_error:.5f} (rel={g_ig.relative_error:.2%})"
    )

    target_exp = explain_target_pixel(
        model,
        x,
        baseline,
        image_size=image_size,
        target_row=args.target_row,
        target_col=args.target_col,
        steps=args.steps,
    )
    print(
        f"Target ({target_exp.target_row}, {target_exp.target_col}) "
        f"[features {target_exp.target_start}..{target_exp.target_end - 1}]"
    )
    print(
        f"  Mean RGB IG  | F(x)={target_exp.ig_mean.fx:.4f} | F(base)={target_exp.ig_mean.fb:.4f} | "
        f"err={target_exp.ig_mean.completeness_error:.2e} | max|IG[future]|={target_exp.future_leak_mean:.1e}"
    )
    print(
        f"  Cond. NLL IG | F(x)={target_exp.ig_nll.fx:.2f} | F(base)={target_exp.ig_nll.fb:.2f} | "
        f"err={target_exp.ig_nll.completeness_error:.2e} | max|IG[future]|={target_exp.future_leak_nll:.1e}"
    )
    r_ig, g_ig_c, b_ig = target_exp.intra_pixel_mean_ig
    print(f"  Intra-pixel mean IG (R->G->B): R={r_ig:+.5f}, G={g_ig_c:+.5f}, B={b_ig:+.5f}")

    if target_exp.target_pixel_index > 0:
        faith = evaluate_faithfulness(model, x, baseline, target_exp, seed=args.seed)
        print("Faithfulness (top-|IG| vs random deletion):")
        for frac, top_s, rand_s in zip(
            faith.fractions, faith.top_shifts, faith.random_mean_shifts
        ):
            print(f"  {frac * 100:4.0f}% replaced | Top-|IG|={top_s:.5f} | Random={rand_s:.5f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gaussian NADE + Integrated Gradients XAI module")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pt checkpoint")
    parser.add_argument("--image", type=str, default=None, help="Optional path to an RGB image")
    parser.add_argument("--image-size", type=int, default=16, help="Image side length if no checkpoint")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Hidden dim if no checkpoint")
    parser.add_argument("--target-row", type=int, default=None, help="Optional target pixel row")
    parser.add_argument("--target-col", type=int, default=None, help="Optional target pixel col")
    parser.add_argument("--steps", type=int, default=64, help="IG midpoint quadrature steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    _run_demo(parser.parse_args())


if __name__ == "__main__":
    main()
