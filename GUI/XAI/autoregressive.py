"""
Explainability for autoregressive image models (Direct, FVSBN, NADE).

Both methods assume the usual training-time interface: calling the model on an image returns the
per-pixel conditionals  p(x_i | x_<i)  (probabilities or logits, one value per input value).
The model may take an image [B,C,H,W] or a flat vector [B,C*H*W]; both are tried.

    pixel_dependency_map(model, image)       "attention" of an autoregressive model: how strongly
                                             the conditional of target pixels depends on each
                                             earlier pixel  (|d output_t / d input|, averaged)
    likelihood_occlusion_map(model, image)   hide one patch at a time and measure how much the
                                             image's negative log-likelihood changes
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .common import first_tensor


def _make_forward(model, shape: tuple[int, int, int], device):
    """Return f(flat[B, D]) -> conditionals[B, D], trying image then flat calling conventions."""
    C, H, W = shape
    probe = torch.zeros(1, C * H * W, device=device)
    calls = (
        ("image input", lambda f: model(f.view(f.size(0), C, H, W))),
        ("flat input", lambda f: model(f)),
    )
    errors = []
    for label, call in calls:
        try:
            with torch.no_grad():
                out = first_tensor(call(probe))
            if out.numel() == probe.numel():
                return lambda f, call=call: first_tensor(call(f)).reshape(f.size(0), -1)
            errors.append(f"{label}: returned {out.numel()} values, expected {probe.numel()}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "The model could not be called as a per-pixel conditional model (forward(x) must return "
        "one value per input pixel). Tried - " + "; ".join(errors)
    )


def _nll(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Bernoulli negative log-likelihood per image. `out` may be probabilities or logits."""
    p = out if (float(out.min()) >= 0 and float(out.max()) <= 1) else torch.sigmoid(out)
    p = p.clamp(1e-6, 1 - 1e-6)
    return F.binary_cross_entropy(p, target.expand_as(p), reduction="none").sum(dim=1)


def pixel_dependency_map(model, image: torch.Tensor, target: tuple[int, int] | None = None,
                         n_targets: int = 16):
    """
    image   [1, C, H, W] in [0, 1]  (a sample from the model)
    target  optional (row, col) pixel; default = 16 pixels spread over the lower half of the image
    returns (heat[H, W], info)
    """
    _, C, H, W = image.shape
    fwd = _make_forward(model, (C, H, W), image.device)
    x = image.detach().reshape(1, -1).clone().requires_grad_(True)

    if target is not None:
        r, c = max(0, min(H - 1, target[0])), max(0, min(W - 1, target[1]))
        idxs = [ch * H * W + r * W + c for ch in range(C)]
    else:
        side = max(1, int(math.sqrt(n_targets)))
        rows = torch.linspace(H * 0.5, H - 1, side).round().long().tolist()
        cols = torch.linspace(0, W - 1, side).round().long().tolist()
        idxs = [r * W + c for r in rows for c in cols]

    maps = []
    with torch.enable_grad():
        out = fwd(x)
        for t in idxs:
            g = torch.autograd.grad(out[0, t], x, retain_graph=True, allow_unused=True)[0]
            maps.append(torch.zeros_like(x) if g is None else g.abs())
    dep = torch.stack(maps).mean(dim=0).view(C, H, W).mean(dim=0)
    # Every gradient was zero: no pixel's conditional depends on another pixel. That is the correct
    # answer for an independent-pixels model (e.g. the Direct model), so return an empty map.
    independent = float(dep.max()) <= 0
    return dep.detach().cpu(), {"targets": len(idxs), "explicit_target": target is not None,
                                "independent": independent}


def likelihood_occlusion_map(model, image: torch.Tensor, grid: int = 8, fill: float = 0.0,
                             chunk: int = 16):
    """Hide each patch of a `grid` x `grid` layout; |delta NLL of the original image| -> heat[H, W]."""
    _, C, H, W = image.shape
    fwd = _make_forward(model, (C, H, W), image.device)
    ph, pw = max(1, H // grid), max(1, W // grid)
    rows, cols = math.ceil(H / ph), math.ceil(W / pw)

    variants = []
    for r in range(rows):
        for c in range(cols):
            v = image.detach().clone()
            v[:, :, r * ph:(r + 1) * ph, c * pw:(c + 1) * pw] = fill
            variants.append(v.reshape(1, -1))
    batch = torch.cat(variants, dim=0)
    target = image.detach().reshape(1, -1)

    with torch.no_grad():
        base = _nll(fwd(target), target)
        nll = torch.cat([
            _nll(fwd(batch[i:i + chunk]), target) for i in range(0, batch.size(0), chunk)
        ])
    delta = (nll - base).abs().view(1, 1, rows, cols)
    heat = F.interpolate(delta, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    return heat.detach().cpu(), {"patches": rows * cols, "base_nll": float(base)}