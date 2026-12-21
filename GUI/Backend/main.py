"""
Unified API for every model in the project.

Run (from GUI/Backend):   uvicorn main:app --host 0.0.0.0 --port 8000

Unified routes (work for any registered model; unsupported ops return 400):
    GET  /health
    GET  /models                         status, capabilities and available XAI methods per model
    GET  /classes
    POST /models/{name}/generate         JSON body -> images
    POST /models/{name}/walk             JSON body -> latent interpolation frames
    GET  /models/{name}/all-classes      one row per class (conditional GANs only)
    POST /models/{name}/reconstruct      upload an image -> original / [noisy] / reconstruction

PRISM frontend routes (JSON payload with model_id; images returned as data-URLs):
    POST /generate     POST /compare     POST /explain
    xai_method: input_perturbation | latent_traversal | channel_ablation | grad_cam
                | self_attention | cross_attention   (see "xai_methods" in GET /models)

Agent (Server-Sent Events):
    POST /agent/run    GET /agent/status

Legacy aliases kept: /cgan/generate, /cgan/generate/all-classes,
                     /bigan/generate, /bigan/reconstruct
"""
from __future__ import annotations

import base64
import functools
import importlib
import inspect
import io
import json
import logging
import math
import os
import queue
import sys
import threading
import time
import types
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image
from pydantic import BaseModel, Field

log = logging.getLogger("prism_api")
logging.basicConfig(level=logging.INFO)

# --------------------------------------------------------------------------- #
# Import paths: Backend dir (XAI/, Agent/) and repository root (foundational_models/)
# --------------------------------------------------------------------------- #
BACKEND_DIR = Path(__file__).resolve().parent
try:
    ROOT_DIR = Path(__file__).resolve().parents[2]
except IndexError:  # pragma: no cover - main.py placed too close to the filesystem root
    ROOT_DIR = BACKEND_DIR
for _p in (str(ROOT_DIR), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _ensure_selfattention_alias() -> None:
    """stacked_ae / vanilla_gan / latent_walk_gan do `from main_project.xai import SelfAttention2d`.

    If that module is not importable, expose SelfAttention2d from the local XAI package under that
    name so `foundational_models` can be imported without touching its files."""
    try:
        importlib.import_module("main_project.xai")
        return
    except Exception:  # noqa: BLE001
        pass
    for cand in ("XAI", "XAI.self_attention", "XAI.attention", "XAI.xai", "xai"):
        try:
            mod = importlib.import_module(cand)
        except Exception:  # noqa: BLE001
            continue
        cls = getattr(mod, "SelfAttention2d", None)
        if cls is None:
            continue
        pkg = types.ModuleType("main_project")
        pkg.__path__ = []  # type: ignore[attr-defined]
        sub = types.ModuleType("main_project.xai")
        sub.SelfAttention2d = cls  # type: ignore[attr-defined]
        pkg.xai = sub  # type: ignore[attr-defined]
        sys.modules["main_project"] = pkg
        sys.modules["main_project.xai"] = sub
        log.info("SelfAttention2d aliased from %s as main_project.xai", cand)
        return
    log.warning("main_project.xai.SelfAttention2d is not importable and no XAI.* fallback was found; "
                "models that use self-attention will fail to import.")


_ensure_selfattention_alias()

_FM_ERROR: str | None = None
try:
    import foundational_models as _fm_pkg
except Exception as _exc:  # noqa: BLE001
    _fm_pkg = None
    _FM_ERROR = f"{type(_exc).__name__}: {_exc}"
    log.error("foundational_models could not be imported (%s). The API starts, but every model "
              "will report an error.", _FM_ERROR)


def _fm(*names: str):
    """Return the first class in `foundational_models` called one of `names`."""
    if _fm_pkg is None:
        raise ImportError(f"foundational_models failed to import: {_FM_ERROR}")
    for n in names:
        if hasattr(_fm_pkg, n):
            return getattr(_fm_pkg, n)
    raise ImportError(f"foundational_models does not export {' / '.join(names)}")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
DEVICE_STR = "cuda" if torch.cuda.is_available() else "cpu"
DEVICE = torch.device(DEVICE_STR)

IMG_SIZE = 128                       # GANs, stacked_ae and CNN autoencoders
IMG_SHAPE = (3, IMG_SIZE, IMG_SIZE)
FLAT_AE_SIZE = 128
FLAT_AE_SHAPE = (3, FLAT_AE_SIZE, FLAT_AE_SIZE)
MAX_IMAGES = 16
MAX_STEPS = 64
MAX_SEED = 2 ** 63 - 1
MAX_DIFFUSION_IMAGES = 4
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
LOAD_RETRY_SECONDS = float(os.getenv("LOAD_RETRY_SECONDS", "60"))

CLASS_NAMES = ["cup", "bottle", "bowl", "prism", "other"]
NUM_CLASSES = len(CLASS_NAMES)

# Checkpoints: CKPT_DIR/<file>, or override one with env var CKPT_<NAME> (e.g. CKPT_BIGAN=/path/x.pt)
CKPT_DIR = Path(os.getenv("CKPT_DIR", str(ROOT_DIR / "Weights")))
SAVE_DIR = Path(os.getenv("SAVE_DIR", str(ROOT_DIR / "generated_images")))

# Serialises inference: models are shared and several of them flip train/eval mode.
# Re-entrant so a helper that already holds it can safely call another that takes it.
INFER_LOCK = threading.RLock()
_LOAD_LOCK = threading.Lock()

TANH = (-1.0, 1.0)   # models whose output layer is Tanh
UNIT = (0.0, 1.0)    # models whose output layer is Sigmoid / clamped to [0, 1]

VAE_LATENT = 128
VAE_SIZE = 128
AR_SHAPE = (1, 16, 16)
VANILLA_AE_SHAPE = (1, 16, 16)
VANILLA_AE_HIDDEN = (256, 128)
VANILLA_AE_LATENT = 32
NADE_SHAPE = (3, 16, 16)
LATENT_STEP = 0.15

ALL_XAI = ("input_perturbation", "latent_traversal", "channel_ablation", "grad_cam",
           "self_attention", "cross_attention")

# frontend model_id -> registry name
FRONTEND_IDS = {
    "diffusion_ft": "diffusion_ft",
    "vanilla_gan": "vanilla_gan",
    "conditional_gan": "cgan",
    "cgan": "cgan",
    "bigan": "bigan",
    "latent_walk_gan": "latent_walk_gan",
    "denoising_ae": "denoising_ae",
    "sparse_ae": "sparse_ae",
    "stacked_ae": "stacked_ae",
    "contractive_ae": "contractive_ae",
    "vanilla_ae": "vanilla_ae",
    "vae": "vae",
    "cyclegan": "cyclegan",
    "cogan": "cogan",
    "ar_direct": "ar_direct",
    "ar_fvsbn": "ar_fvsbn",
    "ar_nade": "ar_nade",
}
_PRIMARY_FRONTEND_ID = {v: k for k, v in reversed(list(FRONTEND_IDS.items()))}
_PRIMARY_FRONTEND_ID["cgan"] = "conditional_gan"

def _resolve_seed(seed: int | None) -> int:
    """None -> a fresh random seed, so every click differs and the used seed can be returned."""
    return int(torch.randint(0, 2**31 - 1, (1,)).item()) if seed is None else int(seed)
# --------------------------------------------------------------------------- #
# Checkpoint helpers
# --------------------------------------------------------------------------- #
def _torch_load(path: Path) -> Any:
    try:
        return torch.load(path, map_location=DEVICE, weights_only=True)
    except Exception as exc:  # noqa: BLE001
        log.warning("weights_only load of %s failed (%s: %s); retrying with full unpickling "
                    "(only do this for checkpoints you trust)", path, type(exc).__name__, exc)
        return torch.load(path, map_location=DEVICE, weights_only=False)


def _state_of(ckpt: Any, keys: tuple[str, ...] = ("model_state_dict", "model", "state_dict")) -> dict:
    if isinstance(ckpt, dict):
        for k in keys:
            v = ckpt.get(k)
            if isinstance(v, dict):
                return v
        return ckpt
    return {}


def _shape(state: dict, key: str) -> tuple[int, ...] | None:
    w = state.get(key)
    return tuple(int(s) for s in w.shape) if torch.is_tensor(w) else None


def _infer_chw(flat: int, prefer: tuple[int, ...] = (1, 3)) -> tuple[int, int, int] | None:
    for c in prefer:
        if flat > 0 and flat % c == 0:
            side = math.isqrt(flat // c)
            if side > 0 and c * side * side == flat:
                return (c, side, side)
    return None


def _load_state(module: nn.Module, state: Any, label: str) -> None:
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{label}: the checkpoint holds no state_dict")
    own = module.state_dict()
    if not any(k in own for k in state):
        raise ValueError(f"{label}: none of the {len(state)} checkpoint keys match the model "
                         f"(checkpoint {list(state)[:3]} vs model {list(own)[:3]})")
    # shape mismatches raise inside load_state_dict even with strict=False -> reported as load error
    missing, unexpected = module.load_state_dict(state, strict=False)
    if len(missing) > 0.5 * max(1, len(own)):
        raise ValueError(f"{label}: {len(missing)} of {len(own)} model tensors are absent from the "
                         f"checkpoint (e.g. {missing[:5]})")
    if missing or unexpected:
        log.warning("state_dict mismatch on %s | missing=%s | unexpected=%s",
                    label, missing[:10], unexpected[:10])


def _load_module(model: nn.Module, ckpt: Any) -> None:
    _load_state(model, _state_of(ckpt), type(model).__name__)


def _load_gan_wrapper(model: Any, ckpt: Any) -> None:
    gen = ckpt.get("generator") if isinstance(ckpt, dict) else None
    if not isinstance(gen, dict):
        raise ValueError("checkpoint has no 'generator' state_dict "
                         f"(keys: {list(ckpt)[:8] if isinstance(ckpt, dict) else type(ckpt).__name__})")
    _load_state(model.generator, gen, "generator")
    model._d_loaded = False
    disc = ckpt.get("discriminator")
    if isinstance(disc, dict):
        try:
            _load_state(model.discriminator, disc, "discriminator")
            model._d_loaded = True
        except Exception as exc:  # noqa: BLE001
            log.warning("discriminator weights not loaded (discriminator Grad-CAM disabled): %s", exc)


def _set_eval(model: Any) -> None:
    if isinstance(model, nn.Module):
        model.eval()
    else:
        for attr in ("generator", "discriminator"):
            part = getattr(model, attr, None)
            if isinstance(part, nn.Module):
                part.eval()


def _clear_grads(model: Any) -> None:
    mods: list[nn.Module] = []
    if isinstance(model, nn.Module):
        mods.append(model)
    else:
        for attr in ("generator", "discriminator"):
            part = getattr(model, attr, None)
            if isinstance(part, nn.Module):
                mods.append(part)
    for mod in mods:
        for p in mod.parameters():
            p.grad = None


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


# --------------------------------------------------------------------------- #
# Model builders. Hyper-parameters are inferred from the checkpoint where it is possible
# (so a wrong guess cannot silently load garbage); the defaults match the training code.
# --------------------------------------------------------------------------- #
def _construct(cls, **candidates):
    params = inspect.signature(cls).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return cls(**candidates)
    return cls(**{k: v for k, v in candidates.items() if k in params})


def _no_build(ckpt: Any = None):
    raise RuntimeError("this entry uses custom_load")


def _build_cgan(ckpt: Any = None):
    latent, base = 128, 64
    s = _shape(_state_of(ckpt), "G.fc.0.weight")          # Linear(latent + classes, base * 8 * 4 * 4)
    if s and len(s) == 2 and s[0] % 128 == 0 and s[1] > NUM_CLASSES:
        base, latent = s[0] // 128, s[1] - NUM_CLASSES
    return _fm("cGAN")(data_shape=IMG_SHAPE, num_classes=NUM_CLASSES, latent_dim=latent,
                       hidden_dim=base, device=DEVICE_STR)


def _build_bigan(ckpt: Any = None):
    latent, base = 128, 32
    s = _shape(_state_of(ckpt), "G.fc.0.weight")          # Linear(latent, base * 16 * 4 * 4)
    if s and len(s) == 2 and s[0] % 256 == 0:
        base, latent = s[0] // 256, s[1]
    return _fm("BiGAN")(input_shape=IMG_SHAPE, latent_dim=latent, base_channels=base, device=DEVICE_STR)


def _gan_dims(ckpt: Any, default_latent: int, default_base: int) -> tuple[int, int]:
    gen = ckpt.get("generator") if isinstance(ckpt, dict) else None
    s = _shape(gen, "net.0.weight") if isinstance(gen, dict) else None   # ConvT(latent, 8b, 4, 4)
    if s and len(s) == 4 and s[1] % 8 == 0 and s[1] >= 8:
        return int(s[0]), int(s[1]) // 8
    return default_latent, default_base


def _build_vanilla_gan(ckpt: Any = None):
    latent, base = _gan_dims(ckpt, 100, 64)
    return _fm("VanillaGAN")(latent_dim=latent, channels=3, base_channels=base, device=DEVICE_STR)


def _build_latent_walk_gan(ckpt: Any = None):
    latent, base = _gan_dims(ckpt, 100, 32)
    return _fm("LatentWalkGAN")(latent_dim=latent, channels=3, base_channels=base, device=DEVICE_STR)


def _build_contractive_ae(ckpt: Any = None):
    return _fm("ContractiveAutoencoder")(input_shape=FLAT_AE_SHAPE, device=DEVICE_STR)


def _build_denoising_ae(ckpt: Any = None):
    return _fm("DenoisingAutoencoder")(input_shape=FLAT_AE_SHAPE, device=DEVICE_STR)


def _build_sparse_ae(ckpt: Any = None):
    return _fm("SparseAutoencoder")(input_shape=FLAT_AE_SHAPE, device=DEVICE_STR)


def _build_stacked_ae(ckpt: Any = None):
    channels, base = 3, 32
    s = _shape(_state_of(ckpt), "encoder.net.0.weight")   # Conv2d(channels, b, 4, 2, 1)
    if s and len(s) == 4:
        base, channels = s[0], s[1]
    return _fm("StackedAutoencoder")(channels=channels, base_channels=base, device=DEVICE_STR)


def _build_vanilla_ae(ckpt: Any = None):
    st = _state_of(ckpt)
    layers = sorted(
        (int(k.split(".")[2]), tuple(v.shape)) for k, v in st.items()
        if k.startswith("E.net.") and k.endswith(".weight") and torch.is_tensor(v) and v.ndim == 2
    )
    shape, hidden, latent = VANILLA_AE_SHAPE, VANILLA_AE_HIDDEN, VANILLA_AE_LATENT
    if layers:
        dims = [s[0] for _, s in layers]
        hidden, latent = tuple(dims[:-1]), dims[-1]
        shape = _infer_chw(layers[0][1][1]) or (1, 1, layers[0][1][1])
    return _construct(_fm("Autoencoder"), input_shape=shape, latent_dim=latent, hidden_dims=hidden,
                      output_activation="sigmoid", device=DEVICE_STR)


def _build_vae(ckpt: Any = None):
    latent, size = VAE_LATENT, VAE_SIZE
    s = _shape(_state_of(ckpt), "to_mu.weight")           # Linear(256 * (size/16)^2, latent)
    if s and len(s) == 2 and s[1] % 256 == 0:
        hw = math.isqrt(s[1] // 256)
        if hw > 0 and hw * hw * 256 == s[1]:
            latent, size = s[0], hw * 16
    m = _construct(_fm("ConvVAE"), latent_dim=latent, image_size=size, device=DEVICE_STR)
    return m.to(DEVICE)


def _build_cyclegan(ckpt: Any = None):
    return _construct(_fm("CycleGAN"), input_shape=IMG_SHAPE, channels=3, in_channels=3, device=DEVICE_STR)


def _build_ar(*class_names: str):
    def build(ckpt: Any = None):
        st = _state_of(ckpt)
        flat = None
        for key in ("logits", "bias"):
            s = _shape(st, key)
            if s:
                flat = s[0]
                break
        shape = AR_SHAPE
        if flat is not None and flat != math.prod(AR_SHAPE):
            shape = _infer_chw(flat) or (1, 1, flat)
        return _construct(_fm(*class_names), input_shape=shape, device=DEVICE_STR)
    return build


def _build_nade(ckpt: Any = None):
    dim, hidden = math.prod(NADE_SHAPE), 256
    s = _shape(_state_of(ckpt), "input_weights")
    if s and len(s) == 2:
        dim, hidden = s
    shape = _infer_chw(dim, prefer=(3, 1)) or (1, 1, dim)
    m = _fm("GaussianNADE")(input_dim=dim, hidden_dim=hidden).to(DEVICE)
    m._img_shape = shape
    return m


# --------------------------------------------------------------------------- #
# Diffusion loader
# --------------------------------------------------------------------------- #
def _diffusion_base() -> tuple[str, bool]:
    env = os.getenv("DIFFUSION_BASE")
    if env:
        return env, Path(env).exists()
    local = CKPT_DIR / "sd15"
    if (local / "model_index.json").exists():
        return str(local), True
    return "stable-diffusion-v1-5/stable-diffusion-v1-5", False


def _import_diffusion_class():
    errors = []
    for mod_name in ("foundational_models", "foundational_models.diffusion",
                     "foundational_models.diffusion_ft", "diffusion_ft"):
        try:
            cls = getattr(importlib.import_module(mod_name), "FineTunedDiffusion", None)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{mod_name}: {type(exc).__name__}: {exc}")
            continue
        if cls is not None:
            return cls
        errors.append(f"{mod_name}: no FineTunedDiffusion")
    raise ImportError("FineTunedDiffusion not found (" + "; ".join(errors) + "). Expected "
                      "foundational_models/diffusion.py; pip install diffusers peft transformers "
                      "accelerate safetensors")


def _load_diffusion(path: Path):
    cls = _import_diffusion_class()
    base, local_only = _diffusion_base()
    log.info("diffusion base model: %s (%s)", base,
             "local folder, no download" if local_only else "Hugging Face download")
    return cls(
        lora_path=path,
        base_model_id=base,
        local_files_only=local_only,
        device=DEVICE_STR,
        steps=int(os.getenv("DIFFUSION_STEPS", "25")),
        guidance_scale=float(os.getenv("DIFFUSION_GUIDANCE", "7.5")),
        offload=os.getenv("DIFFUSION_OFFLOAD", "0") == "1",
    )


# --------------------------------------------------------------------------- #
# Per-model operations
# --------------------------------------------------------------------------- #
def _as_images(t: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    t = torch.nan_to_num(t.detach().cpu().float())
    if t.ndim == 2:
        t = t.reshape(t.size(0), *shape)
    elif t.ndim == 3:
        t = t.unsqueeze(1)
    if t.size(1) == 1:
        t = t.repeat(1, 3, 1, 1)
    if float(t.min()) < -0.05:
        t = (t + 1) / 2
    return t.clamp(0, 1)


def _vae_decode(m, z):
    if hasattr(m, "decode"):
        return m.decode(z)
    if hasattr(m, "decoder"):
        return m.decoder(z)
    raise HTTPException(501, "The VAE class needs decode(z) or a `decoder` module.")


def _sample_vae(m, z, y):
    size = int(getattr(m, "image_size", VAE_SIZE))
    return _as_images(_vae_decode(m, z), (3, size, size))


def _ar_shape(m) -> tuple[int, ...]:
    s = getattr(m, "input_shape", None) or getattr(m, "_img_shape", None) or AR_SHAPE
    return tuple(int(v) for v in s)


def _sample_ar(m, z, y):
    for name in ("sample", "generate", "sample_images"):
        fn = getattr(m, name, None)
        if callable(fn):
            return _as_images(fn(1), _ar_shape(m))
    raise HTTPException(501, "The autoregressive class needs sample(n) or generate(n).")



def _cyclegan_generator(m, cycle_from=None, cycle_to=None):
    """(callable x -> translated x, nn.Module holding its layers). A->B when from-index <= to-index."""
    a2b = _cls_idx(cycle_from, 0) <= _cls_idx(cycle_to, 1)
    if hasattr(m, "translate"):
        return (lambda x: m.translate(x, "AB" if a2b else "BA")), (m if isinstance(m, nn.Module) else None)
    names = ("G_AB", "G_A2B", "gen_AB", "netG_A2B", "G_A") if a2b else \
            ("G_BA", "G_B2A", "gen_BA", "netG_B2A", "G_B")
    gen = next((getattr(m, n) for n in names if hasattr(m, n)), None)
    if gen is None:
        raise HTTPException(501, "The CycleGAN class must expose translate(x, 'AB'|'BA') "
                                 "or generators G_AB / G_BA.")
    return gen, gen


def _recon_cyclegan(m, x, add_noise, cycle_from=None, cycle_to=None, **_):
    """Translate an image between two classes/domains."""
    fn, _module = _cyclegan_generator(m, cycle_from, cycle_to)
    return [fn(x.to(DEVICE)).detach().cpu()]


# --------------------------------------------------------------------------- #
# Checkpoint loaders
# --------------------------------------------------------------------------- #
def _load_module(model: nn.Module, ckpt: Any) -> None:
    """Whole-model state dict, bare or wrapped in model_state_dict / model / state_dict."""
    state = ckpt
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "model", "state_dict"):
            if key in ckpt:
                state = ckpt[key]
                break
    # Checkpoints saved before self-attention was added have no "*.attn.*" weights. gamma
    # starts at 0, so attention is then a no-op and the old model gives the same output.
    result = model.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if ".attn." not in k]
    if missing or result.unexpected_keys:
        raise RuntimeError(f"checkpoint does not match the model: missing {missing}, "
                           f"unexpected {list(result.unexpected_keys)}")
    if result.missing_keys:
        attn_modules = {k.rsplit(".attn.", 1)[0] for k in result.missing_keys}
        log.warning("checkpoint has no self-attention weights for %s; attention is inactive there",
                    sorted(attn_modules))


def _load_gan_wrapper(model: Any, ckpt: dict) -> None:
    """VanillaGAN / LatentWalkGAN are plain classes. The generator is needed to serve; the
    discriminator is also loaded (when present) for Discriminator Grad-CAM."""
    model.generator.load_state_dict(ckpt["generator"])
    model._d_loaded = False
    if "discriminator" in ckpt:
        try:
            model.discriminator.load_state_dict(ckpt["discriminator"])
            model._d_loaded = True
        except Exception as exc:  # noqa: BLE001
            log.warning("discriminator weights not loaded (Grad-CAM disabled): %s", exc)


def _set_eval(model: Any) -> None:
    if isinstance(model, nn.Module):
        model.eval()
    else:
        for attr in ("generator", "discriminator"):
            if hasattr(model, attr):
                getattr(model, attr).eval()


# --------------------------------------------------------------------------- #
# Per-model operations
# --------------------------------------------------------------------------- #
# sample(model, z[B, D], labels | None) -> images[B, C, H, W]
def _sample_cgan(m, z, y):
    return m.generate(y, noise=z)


def _sample_bigan(m, z, y):
    return m.generate(z=z)


def _sample_generator(m, z, y):
    return m.generator(z.view(z.size(0), -1, 1, 1))


def _recon_default(m, x, add_noise, **_):
    return [m.reconstruct(x)]


def _recon_vae(m, x, add_noise, **_):
    mu, _logvar = m.encode(x.to(DEVICE))
    return [m.decode(mu)]


def _recon_denoising(m, x, add_noise, **_):
    """Rows shown under the original: [noisy input, reconstruction] when add_noise, else [reconstruction]."""
    if add_noise:
        if hasattr(m, "add_noise"):                        # older class
            noisy = m.add_noise(x)
        else:                                              # same corruption as training: x + N(0, noise_std)
            xd = x.to(getattr(m, "device", DEVICE))
            noisy = (xd + float(getattr(m, "noise_std", 0.15)) * torch.randn_like(xd)).clamp(0.0, 1.0)
        return [noisy.detach().cpu(), m.reconstruct(noisy, add_noise=False).detach().cpu()]
    return [m.reconstruct(x, add_noise=False).detach().cpu()]


def _class_index(name: str | None, what: str = "target_class") -> int:
    n = (name or "").lower()
    if n not in CLASS_NAMES:
        raise HTTPException(422, f"Unknown {what} '{name}'. Use one of {CLASS_NAMES}.")
    return CLASS_NAMES.index(n)


def _cyclegan_generator(m, cycle_from=None, cycle_to=None):
    fi = _class_index(cycle_from or "cup", "cycle_from")
    ti = _class_index(cycle_to or "bottle", "cycle_to")
    if fi == ti:
        raise HTTPException(422, "cycle_from and cycle_to must be different classes.")
    a2b = fi < ti
    if hasattr(m, "translate"):
        return (lambda x: m.translate(x, "AB" if a2b else "BA")), (m if isinstance(m, nn.Module) else None)
    names = ("G_AB", "G_A2B", "gen_AB", "netG_A2B", "G_A") if a2b else \
            ("G_BA", "G_B2A", "gen_BA", "netG_B2A", "G_B")
    gen = next((getattr(m, n) for n in names if hasattr(m, n)), None)
    if gen is None:
        raise HTTPException(501, "The CycleGAN class must expose translate(x, 'AB'|'BA') "
                                 "or generators G_AB / G_BA.")
    return gen, (gen if isinstance(gen, nn.Module) else None)


def _recon_cyclegan(m, x, add_noise, cycle_from=None, cycle_to=None, **_):
    fn, _module = _cyclegan_generator(m, cycle_from, cycle_to)
    return [fn(x.to(DEVICE)).detach().cpu()]


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def _build_cogan(ckpt: Any = None):
    st = ckpt.get("generator") if isinstance(ckpt, dict) and isinstance(ckpt.get("generator"), dict) \
        else _state_of(ckpt)
    latent, channels = 100, 1
    s = _shape(st, "shared_stem.0.weight")       # ConvT(latent, 128, 7)
    if s and len(s) == 4:
        latent = s[0]
    s = _shape(st, "branch_1.0.weight")          # ConvT(64, channels, 4, 2, 1)
    if s and len(s) == 4:
        channels = s[1]
    return _fm("CoupledGenerator")(latent_dim=latent, img_channels=channels).to(DEVICE)


def _load_cogan(model: nn.Module, ckpt: Any) -> None:
    st = ckpt.get("generator") if isinstance(ckpt, dict) and isinstance(ckpt.get("generator"), dict) \
        else _state_of(ckpt, ("model_state_dict", "generator_state_dict", "model", "state_dict"))
    _load_state(model, st, "CoupledGenerator")


def _sample_cogan(m, z, y):
    """Both domains of the coupled pair, side by side: [domain 1 | domain 2]."""
    a, b = m(z.view(z.size(0), -1, 1, 1))
    return torch.cat([a, b], dim=3)


@dataclass
class Entry:
    name: str
    kind: str                       # gan | autoencoder | autoregressive | diffusion
    build: Callable[..., Any]
    ckpt: str
    value_range: tuple[float, float]
    latent_dim: int | None = None
    img_size: int = IMG_SIZE
    channels: int = 3
    conditional: bool = False
    sample: Callable | None = None
    reconstruct: Callable | None = None
    load: Callable = _load_module
    custom_load: Callable[[Path], Any] | None = None
    lazy: bool = False
    model: Any = None
    error: str | None = None
    _tried_mtime: float | None = None
    _tried_at: float | None = None

    @property
    def ckpt_path(self) -> Path:
        return Path(os.getenv(f"CKPT_{self.name.upper()}", CKPT_DIR / self.ckpt))

    @property
    def capabilities(self) -> list[str]:
        if self.kind in ("diffusion", "autoregressive"):
            return ["generate"]
        caps: list[str] = []
        if self.sample:
            caps += ["generate", "walk"]
            if self.conditional:
                caps.append("all-classes")
        if self.reconstruct:
            caps.append("reconstruct")
        return caps

    @property
    def xai_methods(self) -> list[str]:
        if self.kind == "diffusion":
            return ["cross_attention", "input_perturbation", "channel_ablation", "self_attention"]
        if self.kind == "autoregressive":
            return ["input_perturbation", "cross_attention", "self_attention"]
        methods = ["input_perturbation", "grad_cam", "self_attention"]
        if self.name == "cogan":          # generator only here, no discriminator to run Grad-CAM on
            methods.remove("grad_cam")
        if self.sample:
            methods.insert(1, "latent_traversal")
        if self.sample or self.name == "cyclegan":
            methods.insert(2 if self.sample else 1, "channel_ablation")
        return methods

    @property
    def weights_found(self) -> bool:
        p = self.ckpt_path
        if self.kind == "diffusion":
            return p.is_dir() and (p / "adapter_config.json").exists()
        return p.is_file()

    @property
    def status(self) -> str:
        if self.model is not None:
            return "ready"
        if not self.weights_found:
            return "missing"
        return "pending" if self._tried_at is None else "error"

    def _apply_meta(self, model: Any) -> None:
        dim = getattr(model, "latent_dim", None)
        if isinstance(dim, int):
            self.latent_dim = dim
        shape = (getattr(model, "input_shape", None) or getattr(model, "data_shape", None)
                 or getattr(model, "_img_shape", None))
        if isinstance(shape, (tuple, list)) and len(shape) == 3:
            self.channels, self.img_size = int(shape[0]), int(shape[1])
        elif isinstance(getattr(model, "image_size", None), int):
            self.img_size = int(model.image_size)

    def try_load(self) -> None:
        path = self.ckpt_path
        try:
            if not self.weights_found:
                raise FileNotFoundError(f"weights not found: {path}")
            if self.custom_load is not None:
                model = self.custom_load(path)
            else:
                ckpt = _torch_load(path)
                model = self.build(ckpt)
                self.load(model, ckpt)
                del ckpt
            _set_eval(model)
            self._apply_meta(model)
            self.model, self.error = model, None
            log.info("loaded %s from %s", self.name, path)
        except Exception as exc:  # noqa: BLE001
            self.model = None
            self.error = f"{type(exc).__name__}: {exc}"
            log.warning("could not load %s: %s", self.name, self.error)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            self._tried_at = time.time()
            self._tried_mtime = _mtime(path)

    def ensure_loaded(self) -> None:
        if self.model is not None or not self.weights_found:
            return
        with _LOAD_LOCK:
            if self.model is not None:
                return
            if self._tried_at is not None:
                changed = _mtime(self.ckpt_path) != self._tried_mtime
                if not changed and time.time() - self._tried_at < LOAD_RETRY_SECONDS:
                    return
            self.try_load()


REGISTRY: dict[str, Entry] = {e.name: e for e in [
    Entry("diffusion_ft", "diffusion", _no_build, "lora_epoch_12", TANH, img_size=512,
          custom_load=_load_diffusion),
    Entry("cgan", "gan", _build_cgan, "cgan_model_epoch_250.pt", TANH, latent_dim=128,
          conditional=True, sample=_sample_cgan),
    Entry("bigan", "gan", _build_bigan, "bigan_model_epoch_251.pt", TANH, latent_dim=128,
          sample=_sample_bigan, reconstruct=_recon_default),
    Entry("vanilla_gan", "gan", _build_vanilla_gan, "vanilla_gan.pt", TANH, latent_dim=100,
          sample=_sample_generator, load=_load_gan_wrapper),
    Entry("latent_walk_gan", "gan", _build_latent_walk_gan, "latent_space_walk_gan.pt", TANH,
          latent_dim=100, sample=_sample_generator, load=_load_gan_wrapper),
    Entry("contractive_ae", "autoencoder", _build_contractive_ae, "contractive_ae_gans.pt", UNIT,
          img_size=FLAT_AE_SIZE, reconstruct=_recon_default),
    Entry("denoising_ae", "autoencoder", _build_denoising_ae, "denoising_ae_gans.pt", UNIT,
          img_size=FLAT_AE_SIZE, reconstruct=_recon_denoising),
    Entry("sparse_ae", "autoencoder", _build_sparse_ae, "sparse_ae_gans.pt", UNIT,
          img_size=FLAT_AE_SIZE, reconstruct=_recon_default),
    Entry("stacked_ae", "autoencoder", _build_stacked_ae, "stacked_autoencoder.pt", TANH,
          reconstruct=_recon_default),
    Entry("vanilla_ae", "autoencoder", _build_vanilla_ae, "vanilla_ae.pt", UNIT,
          img_size=VANILLA_AE_SHAPE[1], channels=VANILLA_AE_SHAPE[0], reconstruct=_recon_default),
    Entry("vae", "autoencoder", _build_vae, "vae.pt", UNIT, latent_dim=VAE_LATENT,
          img_size=VAE_SIZE, sample=_sample_vae, reconstruct=_recon_vae),
    Entry("cogan", "gan", _build_cogan, "cogan.pt", TANH, latent_dim=100, img_size=28, channels=1,
          sample=_sample_cogan, load=_load_cogan),
    Entry("cyclegan", "gan", _build_cyclegan, "cyclegan.pt", TANH,
          img_size=IMG_SIZE, reconstruct=_recon_cyclegan),
    Entry("ar_direct", "autoregressive", _build_ar("DirectModel", "DirectAutoregressive"),
          "ar_direct.pt", UNIT, img_size=AR_SHAPE[1], channels=AR_SHAPE[0], sample=_sample_ar),
    Entry("ar_fvsbn", "autoregressive", _build_ar("FVSBN"), "ar_fvsbn.pt", UNIT,
          img_size=AR_SHAPE[1], channels=AR_SHAPE[0], sample=_sample_ar),
    Entry("ar_nade", "autoregressive", _build_nade, "ar_nade.pt", UNIT,
          img_size=NADE_SHAPE[1], channels=NADE_SHAPE[0], sample=_sample_ar),
]}


# --------------------------------------------------------------------------- #
# Image / latent helpers
# --------------------------------------------------------------------------- #
class OutputFormat(str, Enum):
    base64 = "base64"
    grid = "grid"


def _to_pil(t: torch.Tensor, value_range: tuple[float, float]) -> Image.Image:
    lo, hi = value_range
    t = torch.nan_to_num(t.detach().cpu().float(), nan=lo, posinf=hi, neginf=lo).clamp(lo, hi)
    if t.size(0) == 1:
        t = t.repeat(3, 1, 1)
    arr = ((t - lo) / (hi - lo) * 255).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(arr)


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _data_url(img: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_bytes(img)).decode()


def _grid(imgs: list[Image.Image], nrow: int) -> Image.Image:
    nrow = max(1, min(nrow, len(imgs)))
    w, h = imgs[0].size
    canvas = Image.new("RGB", (w * nrow, h * math.ceil(len(imgs) / nrow)))
    for i, im in enumerate(imgs):
        canvas.paste(im, ((i % nrow) * w, (i // nrow) * h))
    return canvas


def _respond(imgs: list[Image.Image], fmt: OutputFormat, extra: dict | None = None, nrow: int = 4):
    if fmt == OutputFormat.grid:
        return Response(_png_bytes(_grid(imgs, nrow)), media_type="image/png")
    return JSONResponse({
        **(extra or {}),
        "count": len(imgs),
        "images": [base64.b64encode(_png_bytes(i)).decode() for i in imgs],
    })


def _save(imgs: list[Image.Image], prefix: str) -> None:
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time() * 1000)
    for i, img in enumerate(imgs):
        img.save(SAVE_DIR / f"{prefix}_{stamp}_{i}.png")


def _noise(n: int, dim: int | None, seed: int | None) -> torch.Tensor:
    if not dim:
        raise HTTPException(500, "This model has no known latent dimension.")
    gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None
    return torch.randn(n, dim, generator=gen)


def _slerp(z0: torch.Tensor, z1: torch.Tensor, ts: torch.Tensor) -> torch.Tensor:
    a, b = F.normalize(z0, dim=1), F.normalize(z1, dim=1)
    omega = torch.acos((a * b).sum(1, keepdim=True).clamp(-0.9999, 0.9999))
    t = ts.view(-1, 1)
    out = (torch.sin((1 - t) * omega) * a + torch.sin(t * omega) * b) / torch.sin(omega)
    norm = (1 - t) * z0.norm(dim=1, keepdim=True) + t * z1.norm(dim=1, keepdim=True)
    return out * norm


def _unavailable_msg(name: str, e: Entry) -> str:
    if not e.weights_found:
        return f"Model '{name}' is unavailable: weights not found at {e.ckpt_path}."
    return f"Model '{name}' failed to load: {e.error}"


def _get(name: str, op: str) -> Entry:
    e = REGISTRY.get(name)
    if e is None:
        raise HTTPException(404, f"Unknown model '{name}'. Available: {list(REGISTRY)}")
    e.ensure_loaded()
    if e.model is None:
        raise HTTPException(503, _unavailable_msg(name, e))
    if op not in e.capabilities:
        raise HTTPException(400, f"'{name}' does not support '{op}'. Supported: {e.capabilities}")
    return e


def _resolve_class(e: Entry, class_id: int | None, class_name: str | None) -> int | None:
    if not e.conditional:
        return None
    if class_id is not None:
        return class_id
    if class_name is not None:
        return _class_index(class_name, "class_name")
    raise HTTPException(422, "Provide class_id or class_name for this model.")


def _raw_sample(e: Entry, z: torch.Tensor | None, labels: torch.Tensor | None) -> torch.Tensor:
    out = e.sample(e.model, None if z is None else z.to(DEVICE), None if labels is None else labels.to(DEVICE))
    return out.detach().cpu().float()


def _sample(e: Entry, z: torch.Tensor, labels: torch.Tensor | None) -> list[Image.Image]:
    with INFER_LOCK, torch.no_grad():
        _set_eval(e.model)
        out = _raw_sample(e, z, labels)
    return [_to_pil(t, e.value_range) for t in out]


def _open_image(raw: bytes) -> Image.Image:
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Image larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img
    except Exception:  # noqa: BLE001
        raise HTTPException(400, "Could not read the uploaded image.")


def _pil_to_input(img: Image.Image, e: Entry) -> torch.Tensor:
    img = img.convert("L" if e.channels == 1 else "RGB").resize((e.img_size, e.img_size))
    arr = np.array(img)
    if arr.ndim == 2:
        arr = arr[..., None]
    lo, hi = e.value_range
    return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0 * (hi - lo) + lo


def _decode_input(data: str | None, e: Entry) -> torch.Tensor:
    if not data:
        raise HTTPException(422, "This model needs an input image. Upload one first.")
    raw = data.split(",", 1)[1] if data.startswith("data:") else data
    if len(raw) > MAX_UPLOAD_BYTES * 4 // 3 + 16:
        raise HTTPException(413, f"Image larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    try:
        decoded = base64.b64decode(raw)
    except Exception:  # noqa: BLE001
        raise HTTPException(400, "input_image is not valid base64.")
    return _pil_to_input(_open_image(decoded), e)


def _guard(fn):
    """Turn unexpected errors into JSON HTTP errors (so CORS headers are still sent)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except HTTPException:
            raise
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise HTTPException(503, "GPU out of memory - try fewer images or a smaller request.") from exc
        except Exception as exc:  # noqa: BLE001
            log.exception("unhandled error in %s", fn.__name__)
            raise HTTPException(500, f"{type(exc).__name__}: {exc}") from exc
    return wrapper


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    for entry in REGISTRY.values():
        if entry.lazy and os.getenv("PRELOAD_DIFFUSION", "0") != "1":
            continue
        entry.try_load()
    log.info("model status: %s", {n: e.status for n, e in REGISTRY.items()})
    yield
    for entry in REGISTRY.values():
        entry.model = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(title="Transparent Objects PRISM API", version="3.0.0", lifespan=lifespan)

_DEFAULT_ORIGINS = ",".join([
    "http://localhost:3000", "http://127.0.0.1:3000",
    "http://localhost:5173", "http://127.0.0.1:5173",
    "http://localhost:4173", "http://127.0.0.1:4173",
    "http://localhost:8000", "http://localhost:8080", "http://127.0.0.1:8080",
])
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", _DEFAULT_ORIGINS).split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    num_images: int = Field(4, ge=1, le=MAX_IMAGES)
    class_id: int | None = Field(None, ge=0, lt=NUM_CLASSES)
    class_name: str | None = None
    seed: int | None = Field(None, ge=0, le=MAX_SEED)
    prompt: str | None = None
    steps: int | None = Field(None, ge=1, le=100)
    guidance_scale: float | None = Field(None, ge=1, le=20)


class WalkRequest(BaseModel):
    steps: int = Field(8, ge=2, le=MAX_STEPS)
    seed: int | None = Field(None, ge=0, le=MAX_SEED)
    seed_end: int | None = Field(None, ge=0, le=MAX_SEED)
    class_id: int | None = Field(None, ge=0, lt=NUM_CLASSES)
    class_name: str | None = None


@app.get("/health")
def health():
    return {
        "device": DEVICE_STR,
        "foundational_models_error": _FM_ERROR,
        "cgan_loaded": REGISTRY["cgan"].model is not None,
        "bigan_loaded": REGISTRY["bigan"].model is not None,
        "models": {n: e.model is not None for n, e in REGISTRY.items()},
        "status": {n: e.status for n, e in REGISTRY.items()},
    }


@app.get("/models")
def list_models():
    return [
        {
            "name": e.name,
            "kind": e.kind,
            "frontend_id": _PRIMARY_FRONTEND_ID.get(e.name),
            "loaded": e.model is not None,
            "status": e.status,
            "weights_found": e.weights_found,
            "weights_path": str(e.ckpt_path),
            "error": e.error,
            "conditional": e.conditional,
            "capabilities": e.capabilities,
            "xai_methods": e.xai_methods,
            "img_size": e.img_size,
            "channels": e.channels,
            "latent_dim": e.latent_dim,
            "value_range": list(e.value_range),
            "checkpoint": str(e.ckpt_path),
        }
        for e in REGISTRY.values()
    ]


@app.get("/classes")
def classes():
    return {i: n for i, n in enumerate(CLASS_NAMES)}


def _diffusion_generate(e: Entry, prompt: str | None, seed: int | None, n: int = 1,
                        steps: int | None = None, guidance: float | None = None) -> list[Image.Image]:
    if not (prompt or "").strip():
        raise HTTPException(422, "Enter a text prompt for the diffusion model.")
    with INFER_LOCK, torch.no_grad():
        return e.model.generate(prompt, seed=42 if seed is None else seed, num_images=n,
                                steps=steps, guidance_scale=guidance)


@app.post("/models/{name}/generate")
@_guard
def generate(
    name: str,
    req: GenerateRequest,
    response_format: OutputFormat = Query(OutputFormat.base64),
    save: bool = Query(False),
):
    e = _get(name, "generate")
    if e.kind == "diffusion":
        if req.num_images > MAX_DIFFUSION_IMAGES:
            raise HTTPException(422, f"diffusion_ft supports at most {MAX_DIFFUSION_IMAGES} images per request.")
        imgs = _diffusion_generate(e, req.prompt, req.seed, req.num_images, req.steps, req.guidance_scale)
        if save:
            _save(imgs, name)
        return _respond(imgs, response_format, {"model": name, "prompt": req.prompt}, nrow=2)
    if e.kind == "autoregressive":
        base_seed = int(time.time()) if req.seed is None else req.seed
        imgs = []
        with INFER_LOCK, torch.no_grad():
            _set_eval(e.model)
            for i in range(req.num_images):
                torch.manual_seed(base_seed + i)
                imgs += [_to_pil(t, UNIT) for t in _raw_sample(e, None, None)]
        if save:
            _save(imgs, name)
        return _respond(imgs, response_format, {"model": name})
    cid = _resolve_class(e, req.class_id, req.class_name)
    z = _noise(req.num_images, e.latent_dim, req.seed)
    labels = None if cid is None else torch.full((req.num_images,), cid, dtype=torch.long)
    imgs = _sample(e, z, labels)

    extra: dict = {"model": name}
    if cid is not None:
        extra.update(class_id=cid, class_name=CLASS_NAMES[cid])
    if save:
        _save(imgs, CLASS_NAMES[cid] if cid is not None else name)
    return _respond(imgs, response_format, extra)


@app.post("/models/{name}/walk")
@_guard
def walk(
    name: str,
    req: WalkRequest,
    response_format: OutputFormat = Query(OutputFormat.base64),
):
    e = _get(name, "walk")
    cid = _resolve_class(e, req.class_id, req.class_name)
    seed_end = req.seed_end if req.seed_end is not None else (
        req.seed + 1 if req.seed is not None else None
    )
    z0 = _noise(1, e.latent_dim, req.seed)
    z1 = _noise(1, e.latent_dim, seed_end)
    z = _slerp(z0, z1, torch.linspace(0, 1, req.steps))
    labels = None if cid is None else torch.full((req.steps,), cid, dtype=torch.long)
    imgs = _sample(e, z, labels)

    extra: dict = {"model": name, "steps": req.steps}
    if cid is not None:
        extra.update(class_id=cid, class_name=CLASS_NAMES[cid])
    return _respond(imgs, response_format, extra, nrow=req.steps)


@app.get("/models/{name}/all-classes")
@_guard
def all_classes(
    name: str,
    samples_per_class: int = Query(5, ge=1, le=8),
    seed: int | None = Query(None, ge=0, le=MAX_SEED),
):
    e = _get(name, "all-classes")
    labels = torch.arange(NUM_CLASSES).repeat_interleave(samples_per_class)
    z = _noise(labels.size(0), e.latent_dim, seed)
    imgs = _sample(e, z, labels)
    return Response(_png_bytes(_grid(imgs, samples_per_class)), media_type="image/png")


@app.post("/models/{name}/reconstruct")
@_guard
def reconstruct(
    name: str,
    file: UploadFile = File(...),
    add_noise: bool = Query(False),
):
    e = _get(name, "reconstruct")
    size = e.img_size
    x = _pil_to_input(_open_image(file.file.read(MAX_UPLOAD_BYTES + 1)), e)

    with INFER_LOCK, torch.no_grad():
        _set_eval(e.model)
        rows = e.reconstruct(e.model, x.unsqueeze(0), add_noise)

    tiles = [_to_pil(x, e.value_range)] + [_to_pil(r[0], e.value_range) for r in rows]
    canvas = Image.new("RGB", (size, size * len(tiles)))
    for i, tile in enumerate(tiles):
        canvas.paste(tile, (0, i * size))
    return Response(_png_bytes(canvas), media_type="image/png")


@app.post("/cgan/generate")
@_guard
def cgan_generate(req: GenerateRequest, response_format: OutputFormat = Query(OutputFormat.base64),
                  save: bool = Query(False)):
    return generate("cgan", req, response_format, save)


@app.get("/cgan/generate/all-classes")
@_guard
def cgan_all_classes(samples_per_class: int = Query(5, ge=1, le=8),
                     seed: int | None = Query(None, ge=0, le=MAX_SEED)):
    return all_classes("cgan", samples_per_class, seed)


@app.post("/bigan/generate")
@_guard
def bigan_generate(req: GenerateRequest, response_format: OutputFormat = Query(OutputFormat.base64),
                   save: bool = Query(False)):
    return generate("bigan", req, response_format, save)


@app.post("/bigan/reconstruct")
@_guard
def bigan_reconstruct(file: UploadFile = File(...)):
    return reconstruct("bigan", file, False)


# =========================================================================== #
# PRISM frontend compatibility layer
# =========================================================================== #
class FrontendBase(BaseModel):
    prompt: str | None = None            # diffusion only (unused here)
    latent_z: float = 0.0
    latent_z2: float = 0.0
    seed: int | None = None
    seed_2: int | None = None
    alpha: float = 0.5
    target_class: str | None = "cup"
    cycle_from: str | None = "cup"
    cycle_to: str | None = "bottle"
    input_image: str | None = None
    guidance_scale: float | None = Field(None, ge=1.0, le=20.0)


class FrontendRequest(FrontendBase):
    model_id: str


class CompareRequest(FrontendBase):
    selected_models: dict[str, str]


class ExplainRequest(FrontendRequest):
    xai_method: str
    target_token: str | None = None
    mute_channel: bool = False


def _frontend_entry(model_id: str) -> Entry:
    name = FRONTEND_IDS.get(model_id) or (model_id if model_id in REGISTRY else None)
    if name is None:
        raise HTTPException(404, f"Unknown model_id '{model_id}'. Available: {sorted(FRONTEND_IDS)}")
    e = REGISTRY[name]
    e.ensure_loaded()
    if e.model is None:
        raise HTTPException(503, _unavailable_msg(model_id, e))
    return e


def _direction(dim: int) -> torch.Tensor:
    return F.normalize(_noise(1, dim, 1234), dim=1)


def _latent(dim: int, seed: int | None, s: float) -> torch.Tensor:
    """z=0 -> the seed's latent; z=+3 -> seed+1's latent; z=-3 -> seed+2's latent (slerp, stays on the prior)."""
    seed = _resolve_seed(seed)
    z0 = _noise(1, dim, seed)
    other = _noise(1, dim, seed + (1 if s >= 0 else 2))
    t = torch.tensor([min(abs(float(s)) / 3.0, 1.0)])
    return _slerp(z0, other, t)

def _frontend_latent(e: Entry, req: FrontendBase) -> torch.Tensor:
    z = _latent(e.latent_dim, req.seed, req.latent_z)
    if e.name == "latent_walk_gan":
        z2 = _latent(e.latent_dim, req.seed_2, req.latent_z2)
        z = _slerp(z, z2, torch.tensor([float(req.alpha)]))
    return z


def _frontend_labels(e: Entry, req: FrontendBase, n: int = 1) -> torch.Tensor | None:
    if not e.conditional:
        return None
    return torch.full((n,), _class_index(req.target_class), dtype=torch.long)


def _frontend_run(e: Entry, req: FrontendBase) -> list[Image.Image]:
    if e.kind == "diffusion":
        return _diffusion_generate(e, req.prompt, req.seed, 1, None, req.guidance_scale)
    if e.kind == "autoregressive":
        with INFER_LOCK, torch.no_grad():
            _set_eval(e.model)
            torch.manual_seed(42 if req.seed is None else req.seed)
            out = _raw_sample(e, None, None)
        return [_to_pil(t, UNIT) for t in out]
    if e.sample:
        return _sample(e, _frontend_latent(e, req), _frontend_labels(e, req))
    x = _decode_input(req.input_image, e)
    with INFER_LOCK, torch.no_grad():
        _set_eval(e.model)
        if e.name == "denoising_ae":
            rows = e.reconstruct(e.model, x.unsqueeze(0), True)
        elif e.name == "cyclegan":
            rows = e.reconstruct(e.model, x.unsqueeze(0), False,
                                 cycle_from=req.cycle_from, cycle_to=req.cycle_to)
        else:
            rows = e.reconstruct(e.model, x.unsqueeze(0), False)
    return [_to_pil(rows[-1][0], e.value_range)]


@app.post("/generate")
@_guard
def frontend_generate(req: FrontendRequest):
    req.seed = _resolve_seed(req.seed)
    req.seed_2 = _resolve_seed(req.seed_2)
    e = _frontend_entry(req.model_id)
    imgs = _frontend_run(e, req)
    return {"model_id": req.model_id, "seed": req.seed, "seed_2": req.seed_2,
            "images": [_data_url(i) for i in imgs]}



@app.post("/compare")
@_guard
def frontend_compare(req: CompareRequest):
    req.seed = _resolve_seed(req.seed)
    req.seed_2 = _resolve_seed(req.seed_2)
    results: dict[str, list[str]] = {}
    errors: dict[str, str] = {}
    for family, model_id in req.selected_models.items():
        try:
            e = _frontend_entry(model_id)
            results[family] = [_data_url(i) for i in _frontend_run(e, req)]
        except HTTPException as exc:
            errors[family] = f"{model_id}: {exc.detail}"
        except Exception as exc:  # noqa: BLE001
            log.exception("compare failed for %s", model_id)
            errors[family] = f"{model_id}: {type(exc).__name__}: {exc}"
    if not results:
        raise HTTPException(503, "; ".join(errors.values()) or "No models selected.")
    return {"results": results, "errors": errors, "seed": req.seed, "seed_2": req.seed_2}

# ------------------------------- XAI --------------------------------------- #
_XAI_ERRORS = (RuntimeError, TypeError, ValueError, KeyError, IndexError, AttributeError)


def _sanitize_heat(heat: torch.Tensor) -> torch.Tensor:
    t = torch.nan_to_num(heat.detach().cpu().float(), nan=0.0, posinf=0.0, neginf=0.0)
    if t.numel() == 0:
        return torch.zeros(1, 1)
    if t.ndim == 0:
        t = t.view(1, 1)
    elif t.ndim == 1:
        side = math.isqrt(t.numel())
        t = t.view(side, side) if side * side == t.numel() else t.view(1, -1)
    elif t.ndim > 2:
        t = t.reshape(-1, t.shape[-2], t.shape[-1]).mean(dim=0)
    return t


def _normalized(heat: torch.Tensor) -> torch.Tensor:
    h = _sanitize_heat(heat)
    rng = float(h.max() - h.min())
    return (h - h.min()) / rng if rng > 1e-12 else torch.zeros_like(h)


def _heat_png(heat: torch.Tensor) -> str:
    x = _normalized(heat).numpy()
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    rgba = (np.stack([r, g, b, x ** 0.7], axis=-1) * 255).astype(np.uint8)
    return _data_url(Image.fromarray(rgba))


def _zone_scores(heat: torch.Tensor) -> dict[str, float]:
    h = _normalized(heat)
    if float(h.max()) <= 1e-12:
        return {"center": 0.0, "middle": 0.0, "border": 0.0}
    H, W = h.shape
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    r = torch.maximum(yy.abs(), xx.abs())
    zones = {"center": r < 0.33, "middle": (r >= 0.33) & (r < 0.66), "border": r >= 0.66}
    return {k: round(float(h[m].mean()) if m.any() else 0.0, 4) for k, m in zones.items()}


def _xai_module(sub: str):
    try:
        return importlib.import_module(f"XAI.{sub}")
    except ImportError as exc:
        raise HTTPException(501, f"XAI.{sub} is not importable ({exc}). The XAI/ package must sit "
                                 "next to main.py (GUI/Backend/XAI/).") from exc


def _xai_fn(module, name: str) -> Callable:
    fn = getattr(module, name, None)
    if not callable(fn):
        raise HTTPException(501, f"{module.__name__}.{name} is missing - the XAI package does not "
                                 "match what the backend expects.")
    return fn


def _grad_call(fn: Callable, *args, **kwargs):
    with torch.enable_grad():
        return fn(*args, **kwargs)


def _perturbation_map(e: Entry, req: ExplainRequest):
    if e.sample:
        K = 8
        base = _frontend_latent(e, req)
        zs = base + 0.5 * _noise(K, e.latent_dim, 7)
        outs = _raw_sample(e, zs, _frontend_labels(e, req, K))
        heat = outs.std(dim=0).mean(dim=0)
        return heat, ("Latent perturbation (8 samples, sigma=0.5): bright regions change most "
                      "when the noise vector is perturbed.")
    x = _decode_input(req.input_image, e)
    S, n = e.img_size, 8
    ps = max(1, S // n)
    lo, hi = e.value_range
    batch = x.unsqueeze(0).repeat(n * n, 1, 1, 1)
    for i in range(n * n):
        r, c = divmod(i, n)
        batch[i, :, r * ps:(r + 1) * ps, c * ps:(c + 1) * ps] = (lo + hi) / 2
    ctx = dict(cycle_from=req.cycle_from, cycle_to=req.cycle_to)
    base = e.reconstruct(e.model, x.unsqueeze(0), False, **ctx)[-1].detach().cpu().float()
    occ = e.reconstruct(e.model, batch, False, **ctx)[-1].detach().cpu().float()
    imp = ((occ - base) ** 2).mean(dim=(1, 2, 3)).view(1, 1, n, n)
    heat = F.interpolate(imp, size=(S, S), mode="bilinear", align_corners=False)[0, 0]
    return heat, "Patch occlusion (8x8 grid): bright patches change the reconstruction the most."


def _traversal_map(e: Entry, req: ExplainRequest):
    steps = torch.linspace(-3, 3, 7)
    zs = torch.cat([_latent(e.latent_dim, req.seed, float(s)) for s in steps], dim=0)
    outs = _raw_sample(e, zs, _frontend_labels(e, req, len(steps)))
    heat = outs.std(dim=0).mean(dim=0)
    return heat, ("Latent traversal from -3 to +3 along one direction (7 steps): "
                  "bright pixels change the most along the walk.")


def _generator_body(m: Any) -> nn.Module:
    for parent_name, body_name in (("G", "conv_net"), ("G", "deconv"), ("generator", "net")):
        parent = getattr(m, parent_name, None)
        body = getattr(parent, body_name, None) if parent is not None else None
        if isinstance(body, nn.Module):
            return body
    for name in ("decoder", "dec", "generator", "shared_stem"):
        body = getattr(m, name, None)
        if isinstance(body, nn.Module):
            return body
    raise HTTPException(501, "Channel ablation is not supported for this generator.")


def _ablation_map(e: Entry, req: ExplainRequest):
    if e.name == "cyclegan":
        x = _decode_input(req.input_image, e).unsqueeze(0).to(DEVICE)
        fn, body = _cyclegan_generator(e.model, req.cycle_from, req.cycle_to)
        if body is None:
            raise HTTPException(501, "The CycleGAN generator is not an nn.Module.")

        def run():
            return fn(x).detach().cpu().float()
    else:
        z, labels = _frontend_latent(e, req), _frontend_labels(e, req)
        body = _generator_body(e.model)

        def run():
            return _raw_sample(e, z, labels)

    base = run()
    if not req.mute_channel:
        return torch.zeros(base.shape[-2:]), "Channels restored - showing the unmodified generator."

    relus = [m for m in body.modules() if isinstance(m, nn.ReLU)]
    if not relus:
        raise HTTPException(501, "No ReLU layer found to ablate in this generator.")
    layer = relus[len(relus) // 2]
    info: dict[str, Any] = {}

    def hook(_mod, _inp, out):
        if out.ndim < 4:
            return out
        act = out.abs().mean(dim=(0, 2, 3))
        k = max(1, act.numel() // 16)
        idx = act.topk(k).indices
        info.update(k=k, c=act.numel())
        out = out.clone()
        out[:, idx] = 0
        return out

    handle = layer.register_forward_hook(hook)
    try:
        ablated = run()
    finally:
        handle.remove()
    heat = (base - ablated).abs().mean(dim=(0, 1))
    return heat, (f"Muted the top {info.get('k', 0)} of {info.get('c', 0)} channels at a middle "
                  "generator layer: bright regions changed the most.")


def _attention_modules(root: nn.Module) -> list[nn.Module]:
    return [m for m in root.modules() if type(m).__name__ == "SelfAttention2d"]


def _self_attention_map(e: Entry, req: ExplainRequest):
    """Heat map of the model's own SelfAttention2d layer (16x16)."""
    root = e.model if isinstance(e.model, nn.Module) else getattr(e.model, "generator", None)
    mods = _attention_modules(root) if isinstance(root, nn.Module) else []
    if not mods:
        raise HTTPException(400, f"'{e.name}' has no SelfAttention2d layer.")

    captures: list[tuple[nn.Module, torch.Tensor, torch.Tensor]] = []

    def hook(module, inputs, output):
        out = output[0] if isinstance(output, (tuple, list)) else output
        captures.append((module, inputs[0].detach(), out.detach()))

    handles = [m.register_forward_hook(hook) for m in mods]
    try:
        if e.sample:
            _raw_sample(e, _frontend_latent(e, req), _frontend_labels(e, req))
        else:
            x = _decode_input(req.input_image, e)
            e.reconstruct(e.model, x.unsqueeze(0), False)
    finally:
        for h in handles:
            h.remove()
    if not captures:
        raise HTTPException(400, "The self-attention layer was not reached by the forward pass.")

    module, inp, out = captures[0]
    h, w = int(inp.shape[-2]), int(inp.shape[-1])
    n = h * w
    att = next((v for v in vars(module).values()
                if torch.is_tensor(v) and v.ndim in (3, 4) and v.shape[-1] == n and v.shape[-2] == n), None)
    if att is not None:
        heat = att.detach().float().reshape(-1, n, n).mean(dim=(0, 1)).view(h, w).cpu()
        how = "attention each 16x16 position receives from all others"
    else:
        heat = (out - inp).abs().float().mean(dim=(0, 1)).cpu()
        how = "size of the feature change the self-attention layer adds at each position"
    return heat, f"Self-attention layer ({h}x{w}): bright cells show the {how}."


def _gradcam_map(e: Entry, req: ExplainRequest):
    gc = _xai_module("grad_cam")
    gradcam, saliency = _xai_fn(gc, "gradcam"), _xai_fn(gc, "saliency")
    m, name = e.model, e.name
    try:
        if name in ("vanilla_gan", "latent_walk_gan", "cgan", "bigan"):
            if getattr(m, "_d_loaded", True) is False:
                raise HTTPException(501, "This checkpoint has no discriminator weights, so "
                                         "Discriminator Grad-CAM is unavailable.")
            z, labels = _frontend_latent(e, req), _frontend_labels(e, req)
            img = _raw_sample(e, z, labels).to(DEVICE)
            if name == "cgan":
                lab = labels.to(DEVICE)
                disc, fn = m.D, (lambda t: m.D(t, lab))
            elif name == "bigan":
                with torch.no_grad():
                    code = m.E(img)
                disc, fn = m.D, (lambda t: m.D(t, code))
            else:
                disc = fn = m.discriminator
            heat, info = _grad_call(gradcam, fn, disc, img, score="mean", prefer="last")
            what = "discriminator"
        elif name == "vae":
            z = _frontend_latent(e, req).to(DEVICE)
            module = getattr(m, "decoder", None)
            if not isinstance(module, nn.Module):
                raise HTTPException(501, "The VAE decoder is not an nn.Module.")
            heat, info = _grad_call(gradcam, lambda t: _vae_decode(m, t), module, z,
                                    score="sq_mean", prefer="bottleneck")
            what = "decoder"
        else:
            x = _decode_input(req.input_image, e).unsqueeze(0).to(DEVICE)
            if name == "stacked_ae":
                heat, info = _grad_call(gradcam, m.encoder, m.encoder, x, score="sq_sum", prefer="last")
                what = "encoder"
            elif name == "cyclegan":
                fn, module = _cyclegan_generator(m, req.cycle_from, req.cycle_to)
                if module is None:
                    raise HTTPException(501, "The CycleGAN generator is not an nn.Module.")
                heat, info = _grad_call(gradcam, fn, module, x, score="sq_mean", prefer="bottleneck")
                what = "generator"
            elif name in ("denoising_ae", "sparse_ae", "contractive_ae"):
                try:
                    heat, info = _grad_call(gradcam, m.encoder, m.encoder, x, score="sq_sum", prefer="last")
                    what = "encoder"
                except _XAI_ERRORS:
                    heat = _grad_call(saliency, lambda t: m.encoder(t), x)
                    return heat, "Showing input x gradient saliency of the CNN encoder."
            elif name == "vanilla_ae":
                heat = _grad_call(saliency, m.E, x)
                return heat, ("This autoencoder is fully connected (no convolutional layers), so "
                              "Grad-CAM is not defined. Showing input x gradient saliency of the "
                              "latent code instead: bright pixels drive the code the most.")
            else:
                raise HTTPException(400, f"grad_cam is not defined for '{name}'.")
    except HTTPException:
        raise
    except _XAI_ERRORS as exc:
        raise HTTPException(500, f"Grad-CAM failed: {type(exc).__name__}: {exc}") from exc
    finally:
        _clear_grads(m)
    info = info if isinstance(info, dict) else {}
    hw = info.get("map") or ("?", "?")
    return heat, (f"Grad-CAM on the {what}'s layer '{info.get('layer', '?')}' ({hw[0]}x{hw[1]} feature "
                  "map): bright regions are the ones that push the model's output the most.")


def _self_attention_dispatch(e: Entry, req: ExplainRequest):
    """Real attention map when the model has SelfAttention2d, otherwise Grad-CAM, then perturbation."""
    try:
        return _self_attention_map(e, req)
    except HTTPException:
        pass
    try:
        heat, summary = _gradcam_map(e, req)
        return heat, f"{summary} (no SelfAttention2d layer - showing Grad-CAM/saliency instead)"
    except HTTPException:
        heat, summary = _perturbation_map(e, req)
        return heat, f"{summary} (no SelfAttention2d layer - showing perturbation instead)"


def _diffusion_explain(e: Entry, req: ExplainRequest):
    m = e.model
    seed = 42 if req.seed is None else req.seed
    prompt = (req.prompt or "").strip()
    if not prompt:
        raise HTTPException(422, "Enter a text prompt first.")
    try:
        if req.xai_method == "cross_attention":
            word = (req.target_token or prompt.split()[0]).strip()
            _img, heat = m.cross_attention_map(prompt, word, seed=seed)
            return heat, (f"Cross-attention for '{word}' (averaged over denoising steps and the 16x16 / "
                          "32x32 attention layers): bright regions are where the model places this word."), None
        if req.xai_method == "input_perturbation":
            heat, words, influence = m.prompt_occlusion(prompt, seed=seed)
            influence = [v if math.isfinite(v) else 0.0 for v in influence]
            top = max(influence) or 1.0
            scores: dict[str, float] = {}
            for i, (w, v) in enumerate(zip(words, influence)):
                scores[w if w not in scores else f"{w}#{i}"] = round(v / top, 4)
            return heat, ("Each word was removed in turn (same seed). Bright pixels change most when "
                          "words are dropped; the bars show each word's relative influence."), scores
        if not req.mute_channel:
            return torch.zeros(m.resolution, m.resolution), \
                "Channels restored - showing the unmodified model.", {}
        heat, info = m.channel_ablation_map(prompt, seed=seed)
        return heat, (f"Muted the top {info.get('k', 0)} of {info.get('c', 0)} U-Net mid-block channels: "
                      "bright regions changed the most."), None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _parse_target(token: str | None) -> tuple[int, int] | None:
    if not (token or "").strip():
        return None
    try:
        r, c = (int(v) for v in token.replace(" ", "").split(","))
        return r, c
    except ValueError:
        return None


def _gradcam_map(e: Entry, req: ExplainRequest):
    gc = _xai_package().grad_cam
    m, name = e.model, e.name
    try:
        if name in ("vanilla_gan", "latent_walk_gan", "cgan", "bigan"):
            # Discriminator Grad-CAM on the image that was generated for this request
            if getattr(m, "_d_loaded", True) is False:
                raise HTTPException(501, "This checkpoint has no discriminator weights, so "
                                         "Discriminator Grad-CAM is unavailable.")
            z, labels = _frontend_latent(e, req), _frontend_labels(e, req)
            img = _raw_sample(e, z, labels).to(DEVICE)
            if name == "cgan":
                lab = labels.to(DEVICE)
                disc, fn = m.D, (lambda t: m.D(t, lab))
            elif name == "bigan":
                with torch.no_grad():
                    code = m.E(img)
                disc, fn = m.D, (lambda t: m.D(t, code))
            else:
                disc = fn = m.discriminator
            heat, info = gc.gradcam(fn, disc, img, score="mean", prefer="last")
            what = "discriminator"
        elif name == "vae":
            z = _frontend_latent(e, req).to(DEVICE)
            module = getattr(m, "decoder", m)
            if not isinstance(module, nn.Module):
                raise HTTPException(501, "The VAE decoder is not an nn.Module.")
            heat, info = gc.gradcam(lambda t: _vae_decode(m, t), module, z, score="sq_mean",
                                    prefer="bottleneck")
            what = "decoder"
        else:
            x = _decode_input(req.input_image, e).unsqueeze(0).to(DEVICE)
            if name == "cyclegan":
                fn, module = _cyclegan_generator(m, req.cycle_from, req.cycle_to)
                if module is None:
                    raise HTTPException(501, "The CycleGAN generator is not an nn.Module.")
                heat, info = gc.gradcam(fn, module, x, score="sq_mean", prefer="bottleneck")
                what = "generator"
            else:
                # Autoencoders. A convolutional encoder gets real Grad-CAM; a fully-connected one
                # (the vanilla Autoencoder) has no feature maps, so it gets input x gradient saliency.
                encoder = getattr(m, "encoder", None)
                if encoder is None:
                    encoder = getattr(m, "E", None)
                if not isinstance(encoder, nn.Module):
                    raise HTTPException(501, "Could not find this autoencoder's encoder.")
                if any(isinstance(layer, nn.Conv2d) for layer in encoder.modules()):
                    heat, info = gc.gradcam(encoder, encoder, x, score="sq_sum", prefer="last")
                    what = "encoder"
                else:
                    def enc_fn(t):
                        try:
                            return encoder(t)
                        except RuntimeError:               # encoder without its own Flatten
                            return encoder(t.flatten(1))
                    heat = gc.saliency(enc_fn, x)
                    return heat, ("This autoencoder is fully connected (no convolutional layers), so "
                                  "Grad-CAM is not defined. Showing input x gradient saliency of the "
                                  "latent code instead: bright pixels drive the code the most.")
    except (RuntimeError, TypeError, ValueError) as exc:
        raise HTTPException(501, f"Grad-CAM failed: {exc}")
    h, w = info["map"]
    return heat, (f"Grad-CAM on the {what}'s layer '{info['layer']}' ({h}x{w} feature map): bright "
                  "regions are the ones that push the model's output the most.")


def _self_attention_map(e: Entry, req: ExplainRequest):
    """Where the discriminator's self-attention looks. target_token "row,col" (image pixels)
    shows what that one location attends to; otherwise the average over all locations."""
    if e.name not in ("cgan", "bigan"):
        raise HTTPException(501, "Self-attention maps are only available for cGAN and BiGAN.")
    m = e.model
    if float(m.D.attn.gamma) == 0.0:       # never trained: the map would be random noise
        raise HTTPException(501, f"The loaded {e.name} checkpoint has no trained self-attention. "
                                 f"Set CKPT_{e.name.upper()} to the attention checkpoint and restart.")
    z, labels = _frontend_latent(e, req), _frontend_labels(e, req)
    img = _raw_sample(e, z, labels).to(DEVICE)    # same image as /generate for this request
    if e.name == "cgan":
        m.D(img, labels.to(DEVICE))
    else:
        m.D(img, m.E(img))
    attn = m.D.attn.last_attn[0]                  # (N, N): row = query, column = attended
    side = math.isqrt(attn.size(-1))
    h, w = img.shape[-2:]
    target = _parse_target(req.target_token)
    if target:
        row = min(max(target[0], 0), h - 1) * side // h
        col = min(max(target[1], 0), w - 1) * side // w
        weights, where = attn[row * side + col], f"pixel {target} attends to"
    else:
        weights, where = attn.mean(0), "all locations attend to on average"
    heat = F.interpolate(weights.view(1, 1, side, side).cpu().float(), size=(h, w),
                         mode="bilinear", align_corners=False)[0, 0]
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    return heat, (f"Discriminator self-attention ({side}x{side}): bright regions are what {where}.")


# Likelihood each autoregressive model was trained with (used by the occlusion method)
_AR_LIKELIHOOD = {"ar_direct": "bernoulli_logits", "ar_fvsbn": "bernoulli_logits", "ar_nade": "gaussian"}


def _autoregressive_explain(e: Entry, req: ExplainRequest):
    xai = _xai_package().autoregressive
    shape = NADE_SHAPE if e.name == "ar_nade" else AR_SHAPE    # NADE: 3x16x16, Direct/FVSBN: 1x16x16
    torch.manual_seed(42 if req.seed is None else req.seed)
    sample = e.sample(e.model, None, None)[:1]            # the same sample /generate shows
    image = sample[:, :shape[0]].to(DEVICE)               # the model's own channel count
    try:
        if req.xai_method == "cross_attention":
            target = _parse_target(req.target_token)
            heat, info = _grad_call(dependency, e.model, image, target=target)
            where = f"pixel {target}" if target else f"{info.get('targets', 'several')} pixels in the lower half"
            if info.get("independent"):
                return heat, ("This model treats every pixel as independent (no pixel's probability "
                              "depends on another), so there is no dependency to show - expected for "
                              "the Direct model.")
            return heat, (f"Pixel dependency: how strongly the conditional distribution of {where} "
                          "depends on each earlier pixel. Bright pixels are relied on the most.")
        heat, info = xai.likelihood_occlusion_map(e.model, image,
                                                  likelihood=_AR_LIKELIHOOD.get(e.name, "auto"))
        if float(heat.max()) <= 1e-9:
            return heat, ("Hiding patches did not change the model's probabilities at all: it treats "
                          "every pixel as independent (expected for the Direct model).")
        return heat, (f"Hid each of {info.get('patches', 'several')} patches in turn and measured the "
                      "change in the image's log-likelihood: bright patches matter most to the model.")
    except _XAI_ERRORS as exc:
        raise HTTPException(500, f"Autoregressive XAI failed: {type(exc).__name__}: {exc}") from exc
    finally:
        _clear_grads(e.model)


@app.post("/explain")
def frontend_explain(req: ExplainRequest):
    req.seed = _resolve_seed(req.seed)
    req.seed_2 = _resolve_seed(req.seed_2)
    e = _frontend_entry(req.model_id)
    if e.kind == "diffusion":
        allowed = {"cross_attention", "input_perturbation", "channel_ablation"}
        if req.xai_method not in allowed:
            raise HTTPException(501, f"'{req.xai_method}' is not available for the diffusion model "
                                     f"(available: {sorted(allowed)}).")
        with INFER_LOCK, torch.no_grad():
            heat, summary, scores = _diffusion_explain(e, req)
        return {
            "xai_method": req.xai_method,
            "heatmap_image": _heat_png(heat),
            "summary": summary,
            "scores": _zone_scores(heat) if scores is None else scores,
        }
    if e.kind == "autoregressive":
        allowed = {"input_perturbation", "cross_attention"}
        if req.xai_method not in allowed:
            raise HTTPException(501, f"'{req.xai_method}' is not available for autoregressive "
                                     f"models (available: {sorted(allowed)}).")
        with INFER_LOCK, torch.no_grad():
            _set_eval(e.model)
            heat, summary = _autoregressive_explain(e, req)
        return {
            "xai_method": req.xai_method,
            "heatmap_image": _heat_png(heat),
            "summary": summary,
            "scores": _zone_scores(heat),
        }
    supported = {"input_perturbation", "latent_traversal", "channel_ablation", "grad_cam",
                 "self_attention"}
    if req.xai_method not in supported:
        raise HTTPException(
            501, f"XAI method '{req.xai_method}' is not implemented on the backend yet "
                 f"(available: {sorted(supported)})."
        )
    needs_generator = (req.xai_method == "latent_traversal" and not e.sample) or (
        req.xai_method == "channel_ablation" and not (e.sample or e.name == "cyclegan"))
    if needs_generator:
        raise HTTPException(400, f"'{req.xai_method}' needs a generative model; "
                                 f"{req.model_id} is an autoencoder.")
    fn = {"input_perturbation": _perturbation_map,
          "latent_traversal": _traversal_map,
          "channel_ablation": _ablation_map,
          "grad_cam": _gradcam_map,
          "self_attention": _self_attention_map}[req.xai_method]
    with INFER_LOCK, torch.no_grad():
        _set_eval(e.model)
        heat, summary = fn(e, req)
    return {
        "xai_method": method,
        "heatmap_image": _heat_png(heat),
        "summary": summary,
        "scores": _zone_scores(heat) if scores is None else scores,
    }


@app.post("/explain")
@_guard
def frontend_explain(req: ExplainRequest):
    method = _norm_method(req.xai_method)
    if method not in ALL_XAI:
        raise HTTPException(400, f"Unknown xai_method '{req.xai_method}'. Known methods: {list(ALL_XAI)}.")
    e = _frontend_entry(req.model_id)
    requested = method
    if method == "cross_attention" and e.kind not in ("diffusion", "autoregressive"):
        # GANs and autoencoders have no text conditioning; answer with the attention map instead.
        method = "self_attention"
    if method not in e.xai_methods:
        raise HTTPException(400, f"'{method}' is not available for '{req.model_id}' "
                                 f"(available: {e.xai_methods}).")
    req = req.model_copy(update={"xai_method": method})

    if e.kind == "diffusion":
        eff = "cross_attention" if method == "self_attention" else method
        eff_req = req if eff == method else req.model_copy(update={"xai_method": eff})
        with INFER_LOCK, torch.no_grad():
            heat, summary, scores = _diffusion_explain(e, eff_req)
        if method == "self_attention":
            summary += " (self_attention is served by the cross-attention recorder for this model)"
        return _xai_payload(method, heat, summary, scores)

    if e.kind == "autoregressive":
        eff = "cross_attention" if method == "self_attention" else method
        eff_req = req if eff == method else req.model_copy(update={"xai_method": eff})
        with INFER_LOCK:
            _set_eval(e.model)
            heat, summary = _autoregressive_explain(e, eff_req)
        if method == "self_attention":
            summary += " (self_attention is served by the pixel-dependency map for this model)"
        return _xai_payload(method, heat, summary)

    fn = {
        "input_perturbation": _perturbation_map,
        "latent_traversal": _traversal_map,
        "channel_ablation": _ablation_map,
        "grad_cam": _gradcam_map,
        "self_attention": _self_attention_dispatch,
    }[method]
    with INFER_LOCK, torch.no_grad():
        _set_eval(e.model)
        heat, summary = fn(e, req)
    if requested != method:
        summary += f" ('{requested}' has no meaning for this model, so '{method}' was used)"
    return _xai_payload(requested, heat, summary)


# --------------------------------------------------------------------------- #
# Agent:  POST /agent/run  (Server-Sent Events)   GET /agent/status
# --------------------------------------------------------------------------- #
_AGENT_SLOT = threading.Semaphore(1)
_AGENT_BUSY = False
_AGENT_BUSY_LOCK = threading.Lock()


class AgentRequest(BaseModel):
    goal: str = Field(..., min_length=3, max_length=500)


def _agent_input_spec(e: Entry) -> str:
    if e.kind == "diffusion":
        return "prompt (text), seed, guidance_scale 5-12"
    if e.kind == "autoregressive":
        return "seed only (low-resolution pixel sampling)"
    if e.name == "latent_walk_gan":
        return "seed, seed_2, alpha 0-1 (blend of two latents), latent_z"
    if e.conditional:
        return f"seed, target_class one of {CLASS_NAMES}, latent_z"
    if e.name == "cyclegan":
        return f"source_image_id + cycle_from/cycle_to (two different classes of {CLASS_NAMES})"
    if e.sample:
        return "seed, latent_z -3..3"
    return "source_image_id (reconstructs an image you generated earlier)"


def _as_tool(fn: Callable) -> Callable:
    """Agent tools raise plain, readable errors instead of HTTPException."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except HTTPException as exc:
            raise ValueError(str(exc.detail)) from exc
    return wrapper


def _agent_tools() -> dict:
    def _i(v, default):
        return default if v is None else int(v)

    def _f(v, default):
        return default if v is None else float(v)

    @_as_tool
    def list_models():
        """List the models the agent can generate with or explain, with their inputs and availability."""
        rows = []
        for fid, name in FRONTEND_IDS.items():
            if fid == "cgan":          # alias of conditional_gan
                continue
            e = REGISTRY[name]
            rows.append({
                "model_id": fid,
                "family": {"diffusion": "diffusion", "autoregressive": "autoregressive",
                           "autoencoder": "autoencoder"}.get(e.kind, "gan"),
                "inputs": _agent_input_spec(e),
                "xai_methods": e.xai_methods,
                "available": bool(e.weights_found and e.status != "error"),
                "status": e.status,
            })
        return {"models": rows}, None

    @_as_tool
    def generate_with_model(model_id: str, prompt: str | None = None, seed: int | None = 42,
                            guidance_scale: float | None = None, target_class: str | None = "cup",
                            latent_z: float | None = 0.0, seed_2: int | None = 42, alpha: float | None = 0.5,
                            cycle_from: str | None = "cup", cycle_to: str | None = "bottle",
                            source_image: Image.Image | None = None):
        """Generate one image with a model (or reconstruct/translate a previously generated image)."""
        e = _frontend_entry(model_id)
        seed = _i(seed, 42)
        if e.kind == "diffusion":
            g = None if guidance_scale is None else max(1.0, min(20.0, float(guidance_scale)))
            imgs = _diffusion_generate(e, prompt, seed, 1, None, g)
            info = {"prompt_used": e.model.full_prompt(prompt)}
        else:
            fr = FrontendBase(prompt=prompt, seed=seed, seed_2=_i(seed_2, 42),
                              alpha=min(1.0, max(0.0, _f(alpha, 0.5))),
                              latent_z=max(-10.0, min(10.0, _f(latent_z, 0.0))),
                              target_class=target_class, cycle_from=cycle_from, cycle_to=cycle_to,
                              input_image=_data_url(source_image) if source_image is not None else None)
            imgs = _frontend_run(e, fr)
            info = {}
        return {"model_id": model_id, "size": f"{imgs[0].width}x{imgs[0].height}", **info}, imgs[0]

    @_as_tool
    def explain_model(model_id: str, xai_method: str, prompt: str | None = None,
                      target_token: str | None = None, mute_channel: bool | None = False,
                      seed: int | None = 42, latent_z: float | None = 0.0,
                      target_class: str | None = "cup", source_image: Image.Image | None = None):
        """Explain a model's output with one XAI method and return a heat map plus zone scores."""
        er = ExplainRequest(model_id=model_id, xai_method=xai_method, prompt=prompt,
                            target_token=target_token, mute_channel=bool(mute_channel),
                            seed=_i(seed, 42), latent_z=max(-10.0, min(10.0, _f(latent_z, 0.0))),
                            target_class=target_class,
                            input_image=_data_url(source_image) if source_image is not None else None)
        out = frontend_explain(er)
        return {"xai_method": out["xai_method"], "summary": out["summary"], "scores": out["scores"]}, \
            out["heatmap_image"]

    return {"list_models": list_models, "generate_with_model": generate_with_model,
            "explain_model": explain_model}


def _load_agent():
    """Return (module, None) or (None, reason)."""
    try:
        mod = importlib.import_module("Agent")
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"
    if not callable(getattr(mod, "run_agent", None)):
        return None, "the Agent package has no run_agent(goal, tools, emit, cancel)"
    return mod, None


def _agent_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")) and bool(os.getenv("GEMINI_MODEL"))


def _jsonable_event(ev: dict) -> dict:
    ev = dict(ev)
    if isinstance(ev.get("image"), Image.Image):
        ev["image"] = _data_url(ev["image"])
    gallery = ev.get("gallery")
    if isinstance(gallery, list):
        fixed = []
        for g in gallery:
            if isinstance(g, dict):
                g = dict(g)
                if isinstance(g.get("image"), Image.Image):
                    g["image"] = _data_url(g["image"])
            fixed.append(g)
        ev["gallery"] = fixed
    return ev


@app.get("/agent/status")
def agent_status():
    mod, reason = _load_agent()
    with _AGENT_BUSY_LOCK:
        busy = _AGENT_BUSY
    return {
        "available": mod is not None,
        "error": reason,
        "configured": _agent_configured(),
        "model": os.getenv("GEMINI_MODEL"),
        "busy": busy,
    }


@app.post("/agent/run")
@_guard
def agent_run(req: AgentRequest):
    global _AGENT_BUSY
    agent_mod, reason = _load_agent()
    if agent_mod is None:
        raise HTTPException(501, f"Agent unavailable ({reason}). Run: pip install google-genai")
    if not _agent_configured():
        raise HTTPException(503, "Set GEMINI_API_KEY (or GOOGLE_API_KEY) and GEMINI_MODEL in the "
                                 "backend environment.")
    if not _AGENT_SLOT.acquire(blocking=False):
        raise HTTPException(429, "Another agent run is already in progress.")
    with _AGENT_BUSY_LOCK:
        _AGENT_BUSY = True

    q: queue.Queue = queue.Queue()
    cancel = threading.Event()

    def emit(ev: dict) -> None:
        try:
            q.put(_jsonable_event(ev))
        except Exception as exc:  # noqa: BLE001
            log.warning("dropped an agent event: %s", exc)

    def work() -> None:
        global _AGENT_BUSY
        try:
            agent_mod.run_agent(req.goal, _agent_tools(), emit, cancel)
        except Exception as exc:  # noqa: BLE001
            log.exception("agent run failed")
            q.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            with _AGENT_BUSY_LOCK:
                _AGENT_BUSY = False
            _AGENT_SLOT.release()
            q.put(None)

    try:
        threading.Thread(target=work, daemon=True).start()
    except Exception:  # noqa: BLE001
        with _AGENT_BUSY_LOCK:
            _AGENT_BUSY = False
        _AGENT_SLOT.release()
        raise

    def stream():
        try:
            yield ": connected\n\n"
            while True:
                try:
                    ev = q.get(timeout=15)
                except queue.Empty:
                    yield ": ping\n\n"
                    continue
                if ev is None:
                    break
                yield f"data: {json.dumps(ev, default=str)}\n\n"
        finally:
            cancel.set()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":  # pragma: no cover
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
