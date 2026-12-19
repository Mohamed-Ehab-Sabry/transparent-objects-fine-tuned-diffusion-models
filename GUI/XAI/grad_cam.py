"""
Grad-CAM (Selvaraju et al., 2017) for the models in this project.

    gradcam(fn, module, x, ...)   class-activation map of one spatial layer of `module`
    saliency(encode_fn, x)        input x gradient map, for MLP encoders that have no conv layers

How the layer is chosen
-----------------------
A forward hook records the output of every conv / activation layer while `fn(x)` runs. Then:
    prefer="last"        -> the last layer whose map is at least `min_spatial` x `min_spatial`
                            (discriminators and encoders: the deepest still-spatial features)
    prefer="bottleneck"  -> the layer with the smallest such map (generators / translators)
The CAM is   relu( sum_c  mean_hw(dScore/dA_c) * A_c )   upsampled to the image size.

Score functions (what the gradient is taken of):
    "mean"     out.mean()          discriminator logit  ("how real does this look?")
    "sq_sum"   (out ** 2).sum()    encoder code energy
    "sq_mean"  (out ** 2).mean()   generator output energy
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import first_tensor

_CANDIDATES = (nn.Conv2d, nn.ConvTranspose2d, nn.ReLU, nn.LeakyReLU, nn.ELU, nn.GELU, nn.SiLU)


def _score(out: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "mean":
        return out.mean()
    if kind == "sq_sum":
        return (out ** 2).sum()
    if kind == "sq_mean":
        return (out ** 2).mean()
    raise ValueError(f"Unknown score '{kind}'.")


def gradcam(fn, module: nn.Module, x: torch.Tensor, score: str = "mean", prefer: str = "last",
            min_spatial: int = 8, out_size: tuple[int, int] | None = None):
    """
    fn      callable  x -> model output (it must run the layers of `module`)
    module  the nn.Module whose layers are candidates for the CAM
    x       input tensor (an image [1,C,H,W] or a latent vector [1,D])
    returns (heat[H, W] on CPU, info dict with the chosen layer name and map size)
    """
    records: list[tuple[str, torch.Tensor]] = []
    seen: set[int] = set()
    handles = []

    def make_hook(name: str):
        def hook(_mod, _inp, out):
            if isinstance(out, torch.Tensor) and out.ndim == 4 and id(out) not in seen:
                seen.add(id(out))            # in-place activations return the same tensor
                records.append((name, out))
        return hook

    for name, sub in module.named_modules():
        if isinstance(sub, _CANDIDATES):
            handles.append(sub.register_forward_hook(make_hook(name or type(sub).__name__)))

    x = x.detach().clone().requires_grad_(True)
    try:
        with torch.enable_grad():
            out = first_tensor(fn(x))
            candidates = [(n, t) for n, t in records if min(t.shape[-2:]) >= min_spatial]
            if not candidates:
                candidates = [(n, t) for n, t in records if t.shape[-1] * t.shape[-2] > 1]
            if not candidates:
                raise RuntimeError("This model has no convolutional feature maps to explain "
                                   "with Grad-CAM.")
            if prefer == "bottleneck":
                smallest = min(t.shape[-1] * t.shape[-2] for _, t in candidates)
                name, act = [c for c in candidates if c[1].shape[-1] * c[1].shape[-2] == smallest][-1]
            else:
                name, act = candidates[-1]
            grad = torch.autograd.grad(_score(out, score), act, allow_unused=True)[0]
    finally:
        for h in handles:
            h.remove()
    if grad is None:
        raise RuntimeError("No gradient reached the chosen layer.")

    act = act.detach()
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    if float(cam.max()) <= 0:                     # no positive evidence: fall back to magnitude
        cam = (weights * act).sum(dim=1, keepdim=True).abs()
    size = out_size or tuple(x.shape[-2:] if x.ndim == 4 else out.shape[-2:])
    cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)[0, 0]
    return cam.detach().cpu(), {"layer": name, "map": tuple(act.shape[-2:])}


def saliency(encode_fn, x: torch.Tensor):
    """Input x gradient of the code energy, averaged over channels -> heat[H, W].
    Used for MLP encoders (no conv layers => Grad-CAM is not defined)."""
    x = x.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        code = first_tensor(encode_fn(x))
        grad = torch.autograd.grad((code ** 2).sum(), x)[0]
    return (grad * x).abs().mean(dim=1)[0].detach().cpu()
