"""
Explainability for autoregressive image models (Direct, FVSBN, NADE).

    pixel_dependency_map(model, image)       "attention" of an autoregressive model: how strongly the
                                             conditional of target pixels depends on each earlier
                                             pixel  (|d output_t / d input|, averaged)
    causal_attention_map(model, image)       FVSBN with cross-attention: what one pixel attended to, or
                                             where attention changes the predictions
    likelihood_occlusion_map(model, image)   hide one patch at a time and measure how much the
                                             image's negative log-likelihood changes
    integrated_gradients_map(model, image)   Integrated Gradients of the image's negative log-likelihood
                                             along the straight path from a grey baseline to the image

Supported model interfaces (detected automatically):
    forward(x) -> logits / probabilities [B, D]          e.g. FVSBN                 (Bernoulli)
    forward(x) -> (means, log_scales)                     e.g. GaussianNADE          (Gaussian)
    no forward() but a `logits` parameter [D]             e.g. DirectModel           (independent pixels)
The model may take an image [B,C,H,W] or a flat vector [B,C*H*W]; both are tried.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import first_tensor


def _unpack(out):
    """Model output -> (main tensor, extra tensor | None). A (means, log_scales) pair keeps both."""
    if isinstance(out, (tuple, list)):
        tensors = [t for t in out if isinstance(t, torch.Tensor)]
        if len(tensors) >= 2 and tensors[0].shape == tensors[1].shape:
            return tensors[0], tensors[1]
        if tensors:
            return tensors[0], None
        raise TypeError("The model output does not contain a tensor.")
    return first_tensor(out), None


def _make_forward(model, shape: tuple[int, int, int], device):
    """Return fwd(flat[B, D]) -> (out[B, D], extra[B, D] | None)."""
    C, H, W = shape
    D = C * H * W

    # An independent-pixels model: a bare `logits` parameter and no forward() (e.g. DirectModel).
    logits = getattr(model, "logits", None)
    if (isinstance(model, nn.Module) and type(model).forward is nn.Module.forward
            and isinstance(logits, torch.Tensor) and logits.numel() == D):
        return lambda f: (logits.reshape(1, -1).expand(f.size(0), -1), None)

    def wrap(call):
        def fwd(f):
            out, extra = _unpack(call(f))
            b = f.size(0)
            return out.reshape(b, -1), (None if extra is None else extra.reshape(b, -1))
        return fwd

    probe = torch.zeros(1, D, device=device)
    calls = (
        ("image input", lambda f: model(f.view(f.size(0), C, H, W))),
        ("flat input", lambda f: model(f)),
    )
    errors = []
    for label, call in calls:
        try:
            with torch.no_grad():
                out, _ = _unpack(call(probe))
            if out.numel() == D:
                return wrap(call)
            errors.append(f"{label}: returned {out.numel()} values, expected {D}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
    raise RuntimeError(
        "The model could not be called as a per-pixel conditional model (forward(x) must return "
        "one value per input pixel). Tried - " + "; ".join(errors)
    )


def _nll(out: torch.Tensor, extra, target: torch.Tensor, likelihood: str = "auto") -> torch.Tensor:
    """Negative log-likelihood per image.
    likelihood: "gaussian" (out = means, extra = log_scales) | "bernoulli_logits" |
                "bernoulli_probs" | "auto" (Bernoulli; logits vs probabilities guessed from the range)."""
    target = target.expand_as(out)
    if extra is not None or likelihood == "gaussian":
        if extra is None:
            raise RuntimeError("A Gaussian likelihood needs the model to return (means, log_scales).")
        z = (target - out) * torch.exp(-extra)
        return (0.5 * z.square() + extra + 0.5 * math.log(2.0 * math.pi)).sum(dim=1)
    if likelihood == "bernoulli_logits":
        p = torch.sigmoid(out)
    elif likelihood == "bernoulli_probs":
        p = out
    else:
        p = out if (float(out.min()) >= 0 and float(out.max()) <= 1) else torch.sigmoid(out)
    p = p.clamp(1e-6, 1 - 1e-6)
    return F.binary_cross_entropy(p, target, reduction="none").sum(dim=1)


def pixel_dependency_map(model, image: torch.Tensor, target: tuple[int, int] | None = None,
                         n_targets: int = 16):
    """
    image   [1, C, H, W] in [0, 1]  (a sample from the model)
    target  optional (row, col) pixel; default = 16 pixels spread over the lower half of the image
    returns (heat[H, W], info)   info["independent"] is True when no pixel depends on another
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
        out, _ = fwd(x)
        for t in idxs:
            g = torch.autograd.grad(out[0, t], x, retain_graph=True, allow_unused=True)[0]
            maps.append(torch.zeros_like(x) if g is None else g.abs())
    dep = torch.stack(maps).mean(dim=0).view(C, H, W).mean(dim=0)
    # Every gradient was zero: no pixel's conditional depends on another pixel. That is the correct
    # answer for an independent-pixels model (e.g. the Direct model), so return an empty map.
    independent = float(dep.max()) <= 0
    return dep.detach().cpu(), {"targets": len(idxs), "explicit_target": target is not None,
                                "independent": independent}


@torch.no_grad()
def causal_attention_map(model, image: torch.Tensor, target: tuple[int, int] | None = None):
    """
    Cross-attention of a Bernoulli model whose pixel i attends to [null token, pixels 0 .. i-1].
    `model.cross_attn` must have a `gamma` and record `last_attn` [B, N, N + 1].
    image   [1, C, H, W]
    target  (row, col): the attention weights this pixel gave to the earlier pixels
    default how much each pixel's predicted probability changes when cross-attention is switched off.
            (Averaging the attention itself is misleading: early pixels are visible to many more pixels.)
    returns (heat[H, W], info)   info["recent"] = share of attention on the W pixels just before
    """
    _, C, H, W = image.shape
    gamma = model.cross_attn.gamma
    with_attention = torch.sigmoid(model(image))
    pixels = model.cross_attn.last_attn[0][:, 1:].float().cpu()          # rows: predicting pixel
    recent = float((pixels.tril(-1) - pixels.tril(-1 - W)).sum(dim=1).mean())
    if target is not None:
        r, c = max(0, min(H - 1, target[0])), max(0, min(W - 1, target[1]))
        flat = pixels[[ch * H * W + r * W + c for ch in range(C)]].mean(dim=0)
    else:
        trained = gamma.detach().clone()
        try:
            gamma.data.zero_()
            flat = (with_attention - torch.sigmoid(model(image))).abs().flatten().cpu()
        finally:
            gamma.data.copy_(trained)
    return flat.view(C, H, W).mean(dim=0), {"recent": recent, "explicit_target": target is not None}


def likelihood_occlusion_map(model, image: torch.Tensor, grid: int = 8, fill: float = 0.0,
                             chunk: int = 16, likelihood: str = "auto"):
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
        out, extra = fwd(target)
        base = _nll(out, extra, target, likelihood)
        parts = []
        for i in range(0, batch.size(0), chunk):
            out, extra = fwd(batch[i:i + chunk])
            parts.append(_nll(out, extra, target, likelihood))
        nll = torch.cat(parts)
    delta = (nll - base).abs().view(1, 1, rows, cols)
    heat = F.interpolate(delta, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    return heat.detach().cpu(), {"patches": rows * cols, "base_nll": float(base)}


def integrated_gradients_map(model, image: torch.Tensor, baseline: float = 0.5, steps: int = 64,
                             chunk: int = 16, likelihood: str = "auto"):
    """Integrated Gradients of NLL(image), summed as |IG| over channels -> heat[H, W].
    `image` is [1, C, H, W] in the layout the model was trained on. info["relative_error"] is the
    completeness error: how far sum(IG) is from NLL(image) - NLL(baseline)."""
    _, C, H, W = image.shape
    fwd = _make_forward(model, (C, H, W), image.device)
    x = image.detach().reshape(1, -1)
    base = torch.full_like(x, baseline)
    delta = x - base

    def nll(flat):
        out, extra = fwd(flat)
        return _nll(out, extra, flat, likelihood)

    alphas = (torch.arange(steps, device=x.device, dtype=x.dtype) + 0.5) / steps    # midpoint rule
    total = torch.zeros_like(x)
    with torch.enable_grad():
        for a in alphas.split(chunk):
            point = (base + a.unsqueeze(1) * delta).requires_grad_(True)
            total += torch.autograd.grad(nll(point).sum(), point)[0].sum(dim=0, keepdim=True)
    ig = delta * total / steps

    with torch.no_grad():
        change = float(nll(x) - nll(base))
    error = abs(float(ig.sum()) - change) / max(abs(change), 1e-8)
    heat = ig.abs().view(C, H, W).sum(dim=0)
    return heat.detach().cpu(), {"steps": steps, "relative_error": error}
