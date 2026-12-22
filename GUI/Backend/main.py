"""
Unified API for every model in the project.

Run:   uvicorn api:app --host 0.0.0.0 --port 8000

Unified routes (work for any registered model; unsupported ops return 400):
    GET  /health
    GET  /models
    GET  /classes
    POST /models/{name}/generate        JSON body -> images (GANs only)
    POST /models/{name}/walk            JSON body -> latent interpolation frames (GANs only)
    GET  /models/{name}/all-classes     one row per class (conditional GANs only)
    POST /models/{name}/reconstruct     upload an image -> original / [noisy] / reconstruction (BiGAN + autoencoders)

PRISM frontend routes (JSON payload with model_id; images returned as data-URLs):
    POST /generate     POST /compare     POST /explain   (input_perturbation, latent_traversal, channel_ablation)

Legacy aliases kept: /cgan/generate, /cgan/generate/all-classes,
                     /bigan/generate, /bigan/reconstruct
"""
from __future__ import annotations

import base64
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

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from foundational_models import (
    BiGAN,
    ContractiveAutoencoder,
    DenoisingAutoencoder,
    LatentWalkGAN,
    SparseAutoencoder,
    StackedAutoencoder,
    VanillaGAN,
    cGAN,
    ConvVAE,
    GaussianNADE
)

log = logging.getLogger("gan_api")
logging.basicConfig(level=logging.INFO)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
DEVICE_STR = "cuda" if torch.cuda.is_available() else "cpu"
DEVICE = torch.device(DEVICE_STR)

IMG_SIZE = 128                       # GANs and stacked_ae
IMG_SHAPE = (3, IMG_SIZE, IMG_SIZE)
FLAT_AE_SIZE = 128                    # contractive / denoising / sparse AEs were trained at 64x64
FLAT_AE_SHAPE = (3, FLAT_AE_SIZE, FLAT_AE_SIZE)
MAX_IMAGES = 16
MAX_STEPS = 64

CLASS_NAMES = ["cup", "bottle", "bowl", "prism", "other"]
NUM_CLASSES = len(CLASS_NAMES)

# Checkpoints: CKPT_DIR/<file>, or override one with env var CKPT_<NAME> (e.g. CKPT_BIGAN=/path/x.pt)
CKPT_DIR = Path(os.getenv(
    "CKPT_DIR", r"../../Weights"
))
SAVE_DIR = Path(os.getenv(
    "SAVE_DIR",
    r"../../generated_images",
))

# Serialises inference: the models are shared and several of them flip train/eval mode.
INFER_LOCK = threading.Lock()
_LOAD_LOCK = threading.Lock()
MAX_DIFFUSION_IMAGES = 4

TANH = (-1.0, 1.0)   # models whose output layer is Tanh
UNIT = (0.0, 1.0)    # models whose output layer is Sigmoid

def _resolve_seed(seed: int | None) -> int:
    """None -> a fresh random seed, so every click differs and the used seed can be returned."""
    return int(torch.randint(0, 2**31 - 1, (1,)).item()) if seed is None else int(seed)
# --------------------------------------------------------------------------- #
# Model builders. Hyper-parameters MUST match the ones used at training time.
# --------------------------------------------------------------------------- #
def _build_cgan():
    return cGAN(
        data_shape=IMG_SHAPE, num_classes=NUM_CLASSES, latent_dim=128,
        hidden_dim=64, device=DEVICE_STR,
    )


def _build_bigan():
    return BiGAN(
        input_shape=IMG_SHAPE, latent_dim=128, base_channels=32, device=DEVICE_STR,
    )


def _build_vanilla_gan():
    return VanillaGAN(latent_dim=100, channels=3, base_channels=64, device=DEVICE_STR)


def _build_latent_walk_gan():
    return LatentWalkGAN(latent_dim=100, channels=3, base_channels=32, device=DEVICE_STR)


def _build_contractive_ae():
    return ContractiveAutoencoder(input_shape=FLAT_AE_SHAPE, device=DEVICE_STR)


def _build_denoising_ae():
    return DenoisingAutoencoder(input_shape=FLAT_AE_SHAPE, device=DEVICE_STR)


def _build_sparse_ae():
    return SparseAutoencoder(input_shape=FLAT_AE_SHAPE, device=DEVICE_STR)


def _build_stacked_ae():
    return StackedAutoencoder(channels=3, base_channels=32, device=DEVICE_STR)


def _no_build():
    raise RuntimeError("this entry uses custom_load")


def _diffusion_base() -> tuple[str, bool]:
    """Where the Stable Diffusion 1.5 base weights come from -> (path or repo id, is_local).
    Order: DIFFUSION_BASE env var, then the local `<CKPT_DIR>/sd15` folder, then the Hugging Face repo."""
    env = os.getenv("DIFFUSION_BASE")
    if env:
        return env, Path(env).exists()
    local = CKPT_DIR / "sd15"
    if (local / "model_index.json").exists():
        return str(local), True
    return "stable-diffusion-v1-5/stable-diffusion-v1-5", False


def _load_diffusion(path: Path):
    """Stable Diffusion 1.5 + merged LoRA folder (e.g. weights/lora_epoch_12). Loaded lazily."""
    try:
        from foundational_models import FineTunedDiffusion
    except ImportError:
        try:
            from diffusion_ft import FineTunedDiffusion
        except ImportError as exc:
            raise ImportError(
                "FineTunedDiffusion not found: put diffusion_ft.py in foundational_models/ "
                "(and export it in __init__.py) or next to api.py; "
                "pip install diffusers peft transformers accelerate safetensors"
            ) from exc
    base, local_only = _diffusion_base()
    log.info("diffusion base model: %s (%s)", base, "local folder, no download" if local_only
             else "Hugging Face download")
    return FineTunedDiffusion(
        lora_path=path,
        base_model_id=base,
        local_files_only=local_only,
        device=DEVICE_STR,
        steps=int(os.getenv("DIFFUSION_STEPS", "25")),
        guidance_scale=float(os.getenv("DIFFUSION_GUIDANCE", "7.5")),
        offload=os.getenv("DIFFUSION_OFFLOAD", "0") == "1",
    )


# --------------------------------------------------------------------------- #
# Models whose class lives in your `foundational_models` package. Constructor arguments are
# matched to each class's signature (only the ones it accepts are passed), so EDIT THE
# CONSTANTS BELOW to match how you trained them.
# --------------------------------------------------------------------------- #
VAE_SHAPE = (3, 128, 128)       # image shape the VAE decodes to
VAE_LATENT = 128               # VAE latent size
CYCLE_SHAPE = IMG_SHAPE        # CycleGAN input/output shape
AR_SHAPE = (1, 16, 16)         # autoregressive models: 256 inputs in your checkpoints = 1 x 16 x 16
VANILLA_AE_SHAPE = (1, 128, 128)  # vanilla AE checkpoint: 256 -> 256 -> 128 -> 32 (latent)
VANILLA_AE_HIDDEN = (256, 128)
VANILLA_AE_LATENT = 32
NADE_SHAPE = (3, 16, 16)


def _fm(*names: str):
    """First class found in `foundational_models` under any of these names."""
    import importlib
    mod = importlib.import_module("foundational_models")
    for n in names:
        if hasattr(mod, n):
            return getattr(mod, n)
    raise ImportError(f"foundational_models has no class named {' / '.join(names)}")


def _construct(cls, **candidates):
    """Instantiate `cls` with only the keyword arguments its __init__ accepts."""
    params = inspect.signature(cls).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return cls(**candidates)
    return cls(**{k: v for k, v in candidates.items() if k in params})




def _load_vanilla_ae(model: nn.Module, ckpt: Any) -> None:
    state = ckpt
    for key in ("model_state_dict", "model", "state_dict"):
        if key in ckpt:
            state = ckpt[key]
            break
    rename = {"D.net.0.": "D.head.0.", "D.net.2.": "D.tail.0.", "D.net.4.": "D.tail.2."}
    fixed = {}
    for k, v in state.items():
        for old, new in rename.items():
            if k.startswith(old):
                k = new + k[len(old):]
                break
        fixed[k] = v
    model.load_state_dict(fixed)    # strict: fails if anything still doesn't match

def _build_vanilla_ae():
    return _construct(_fm("Autoencoder"), input_shape=VANILLA_AE_SHAPE, latent_dim=VANILLA_AE_LATENT,
                      hidden_dims=VANILLA_AE_HIDDEN, output_activation="sigmoid",
                      use_cross_attn=False, device=DEVICE_STR)
def _build_vae():
    m = _construct(ConvVAE, latent_dim=VAE_LATENT, image_size=VAE_SHAPE[1], device=DEVICE_STR)
    return m.to(DEVICE) if isinstance(m, nn.Module) else m

def _build_cyclegan():
    return _construct(_fm("CycleGAN"), input_shape=CYCLE_SHAPE, channels=3, in_channels=3,
                      device=DEVICE_STR)

AR_DIRECT_SHAPE = (1, 128, 128)     # add below AR_SHAPE

def _build_ar(*class_names: str, shape=AR_SHAPE):
    return lambda: _construct(
        _fm(*class_names), input_shape=shape, data_shape=shape, image_shape=shape,
        img_shape=shape, shape=shape, channels=shape[0], image_size=shape[1],
        input_dim=math.prod(shape), device=DEVICE_STR,
    )
NADE_SHAPE = (3, 16, 16)

def _build_nade():
    return GaussianNADE(input_dim=math.prod(NADE_SHAPE), hidden_dim=256).to(DEVICE)
def _as_images(t: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
    """Any model output -> [B, 3, H, W] in [0, 1] (reshapes flat output, repeats grey, maps tanh)."""
    t = t.detach().cpu().float()
    if t.ndim == 2:
        t = t.view(t.size(0), *shape)
    elif t.ndim == 3:
        t = t.unsqueeze(1)
    if t.size(1) == 1:
        t = t.repeat(1, 3, 1, 1)
    if float(t.min()) < -0.05:        # tanh output
        t = (t + 1) / 2
    return t.clamp(0, 1)


def _vae_decode(m, z):
    """Raw VAE decode (keeps the autograd graph, unlike _sample_vae)."""
    if hasattr(m, "decode"):
        return m.decode(z)
    if hasattr(m, "decoder"):
        return m.decoder(z)
    if hasattr(m, "generate"):
        return m.generate(z.size(0))
    raise HTTPException(501, "The VAE class needs decode(z), a `decoder` module or generate(n).")


def _sample_vae(m, z, y):
    return _as_images(_vae_decode(m, z), VAE_SHAPE)

def _sample_ar(m, z, y):
    for name in ("sample", "generate", "sample_images"):
        fn = getattr(m, name, None)
        if callable(fn):
            kwargs = {"device": DEVICE} if "device" in inspect.signature(fn).parameters else {}
            out = fn(1, **kwargs)
            shapes = {math.prod(s): s for s in (AR_SHAPE, AR_DIRECT_SHAPE, NADE_SHAPE)}
            shape = shapes.get(out[0].numel(), AR_SHAPE)
            return _as_images(out, shape)
    raise HTTPException(501, "The autoregressive class needs sample(n) or generate(n).")

def _cls_idx(name: str | None, default: int) -> int:
    n = (name or "").lower()
    return CLASS_NAMES.index(n) if n in CLASS_NAMES else default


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
    return m.generate(y, noise=z)        # requires the generate() fix so `noise` is honoured


def _sample_bigan(m, z, y):
    return m.generate(z=z)


def _sample_generator(m, z, y):
    return m.generator(z.view(z.size(0), -1, 1, 1))


# reconstruct(model, x[1, C, H, W], add_noise, **ctx) -> list of rows shown under the original
def _recon_default(m, x, add_noise, **_):
    return [m.reconstruct(x)]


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


@dataclass
class Entry:
    name: str
    kind: str                                   # "gan" | "autoencoder"
    build: Callable[[], Any]
    ckpt: str
    value_range: tuple[float, float]
    latent_dim: int | None = None
    img_size: int = IMG_SIZE                    # input size expected by /reconstruct
    channels: int = 3                           # 1 = grayscale model
    conditional: bool = False
    sample: Callable | None = None
    reconstruct: Callable | None = None
    load: Callable = _load_module
    custom_load: Callable[[Path], Any] | None = None   # e.g. diffusion: builds the model from a folder
    lazy: bool = False                                 # load on first request instead of at startup
    model: Any = None
    error: str | None = None
    _tried_mtime: float | None = None                  # mtime of the weights at the last load attempt

    @property
    def ckpt_path(self) -> Path:
        return Path(os.getenv(f"CKPT_{self.name.upper()}", CKPT_DIR / self.ckpt))

    @property
    def capabilities(self) -> list[str]:
        if self.kind in ("diffusion", "autoregressive"):
            return ["generate"]
        caps = []
        if self.sample:
            caps += ["generate", "walk"]
            if self.conditional:
                caps.append("all-classes")
        if self.reconstruct:
            caps.append("reconstruct")
        return caps

    @property
    def weights_found(self) -> bool:
        return self.ckpt_path.exists()

    @property
    def status(self) -> str:
        """ready | pending (weights found, not loaded yet) | missing (no weights) | error."""
        if self.model is not None:
            return "ready"
        if not self.weights_found:
            return "missing"
        return "pending" if self._tried_mtime is None else "error"

    def try_load(self) -> None:
        path = self.ckpt_path
        try:
            if not path.exists():
                raise FileNotFoundError(f"weights not found: {path}")
            if self.custom_load is not None:
                model = self.custom_load(path)
            else:
                model = self.build()
                ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
                self.load(model, ckpt)
            _set_eval(model)
            dim = getattr(model, "latent_dim", None)
            if isinstance(dim, int):
                self.latent_dim = dim
            self.model, self.error = model, None
            log.info("loaded %s from %s", self.name, path)
        except Exception as exc:  # noqa: BLE001 - report any failure via /models
            self.model = None
            self.error = f"{type(exc).__name__}: {exc}"
            log.warning("could not load %s: %s", self.name, self.error)
        finally:
            self._tried_mtime = path.stat().st_mtime if path.exists() else None

    def ensure_loaded(self) -> None:
        """(Re)try loading when the weights exist and are new since the last attempt.
        This is what lets you drop a weights file in later without restarting the server."""
        if self.model is not None or not self.weights_found:
            return
        if self._tried_mtime == self.ckpt_path.stat().st_mtime:
            return
        with _LOAD_LOCK:
            if self.model is None:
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
    # ---- weights not uploaded yet: they show as "does not exist" until the file appears ----
  Entry("vanilla_ae", "autoencoder", _build_vanilla_ae, "vanilla_ae.pt", UNIT,
      img_size=VANILLA_AE_SHAPE[1], channels=VANILLA_AE_SHAPE[0], reconstruct=_recon_default,
      load=_load_vanilla_ae),
    Entry("vae", "autoencoder", _build_vae, "vae.pt", UNIT, latent_dim=VAE_LATENT,
          img_size=VAE_SHAPE[1], sample=_sample_vae),
    # Entry("cyclegan", "gan", _build_cyclegan, "cyclegan.pt", TANH,
    #       img_size=CYCLE_SHAPE[1], reconstruct=_recon_cyclegan),
   Entry("ar_direct", "autoregressive", _build_ar("DirectModel", "DirectAutoregressive", shape=AR_DIRECT_SHAPE),
      "ar_direct.pt", UNIT, img_size=AR_DIRECT_SHAPE[1], sample=_sample_ar),
    Entry("ar_fvsbn", "autoregressive", _build_ar("FVSBN"), "ar_fvsbn.pt", UNIT,
          img_size=AR_SHAPE[1], sample=_sample_ar),
    Entry("ar_nade", "autoregressive", _build_nade, "ar_nade.pt", UNIT,
          img_size=AR_SHAPE[1], sample=_sample_ar),
]}


# --------------------------------------------------------------------------- #
# Image / latent helpers
# --------------------------------------------------------------------------- #
class OutputFormat(str, Enum):
    base64 = "base64"   # JSON with a list of base64 PNGs
    grid = "grid"       # one PNG grid


def _to_pil(t: torch.Tensor, value_range: tuple[float, float]) -> Image.Image:
    lo, hi = value_range
    t = t.detach().cpu().float().clamp(lo, hi)
    if t.size(0) == 1:
        t = t.repeat(3, 1, 1)
    arr = ((t - lo) / (hi - lo) * 255).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(arr)


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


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


def _noise(n: int, dim: int, seed: int | None) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    return torch.randn(n, dim, generator=gen)


def _slerp(z0: torch.Tensor, z1: torch.Tensor, ts: torch.Tensor) -> torch.Tensor:
    """Spherical interpolation between z0, z1 (each [1, D]) at ts [S] -> [S, D]."""
    a, b = F.normalize(z0, dim=1), F.normalize(z1, dim=1)
    omega = torch.acos((a * b).sum(1, keepdim=True).clamp(-0.9999, 0.9999))
    t = ts.view(-1, 1)
    out = (torch.sin((1 - t) * omega) * a + torch.sin(t * omega) * b) / torch.sin(omega)
    norm = (1 - t) * z0.norm(dim=1, keepdim=True) + t * z1.norm(dim=1, keepdim=True)
    return out * norm


def _unavailable_msg(name: str, e: Entry) -> str:
    if not e.weights_found:
        return f"The model '{name}' does not exist yet - weights not found at {e.ckpt_path}"
    return f"The model '{name}' failed to load: {e.error}"


def _get(name: str, op: str) -> Entry:
    e = REGISTRY.get(name)
    if e is None:
        raise HTTPException(404, f"Unknown model '{name}'. Available: {list(REGISTRY)}")
    e.ensure_loaded()
    if e.model is None:
        raise HTTPException(503, _unavailable_msg(name, e))
    if op not in e.capabilities:
        raise HTTPException(
            400, f"'{name}' does not support '{op}'. Supported: {e.capabilities}"
        )
    return e


def _resolve_class(e: Entry, class_id: int | None, class_name: str | None) -> int | None:
    if not e.conditional:
        return None
    if class_id is not None:
        return class_id
    if class_name is not None:
        name = class_name.lower()
        if name not in CLASS_NAMES:
            raise HTTPException(422, f"Unknown class_name. Use one of {CLASS_NAMES}.")
        return CLASS_NAMES.index(name)
    raise HTTPException(422, "Provide class_id or class_name for this model.")


def _raw_sample(e: Entry, z: torch.Tensor, labels: torch.Tensor | None) -> torch.Tensor:
    """Run a generator WITHOUT taking the lock (caller must hold INFER_LOCK). Returns CPU tensor."""
    out = e.sample(e.model, z.to(DEVICE), None if labels is None else labels.to(DEVICE))
    return out.detach().cpu().float()


def _sample(e: Entry, z: torch.Tensor, labels: torch.Tensor | None) -> list[Image.Image]:
    with INFER_LOCK, torch.no_grad():
        _set_eval(e.model)   # some generate() methods leave the model in train mode
        out = _raw_sample(e, z, labels)
    return [_to_pil(t, e.value_range) for t in out]


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    for entry in REGISTRY.values():
        if entry.lazy and os.getenv("PRELOAD_DIFFUSION", "0") != "1":
            entry.error = "not loaded yet - loads on the first request"
            continue
        entry.try_load()
    yield
    for entry in REGISTRY.values():
        entry.model = None


app = FastAPI(title="Transparent Objects GAN API", version="2.1.0", lifespan=lifespan)

# Allow the browser frontend to call the API. Override with CORS_ORIGINS="http://host:port,http://other"
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://localhost:5173,http://localhost:8080,http://127.0.0.1:5173",
    ).split(",")],
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    num_images: int = Field(4, ge=1, le=MAX_IMAGES)
    class_id: int | None = Field(None, ge=0, lt=NUM_CLASSES,
                                 description="0=cup 1=bottle 2=bowl 3=prism 4=other (conditional models only)")
    class_name: str | None = Field(None, description="Alternative to class_id")
    seed: int | None = None
    prompt: str | None = Field(None, description="Text prompt (diffusion_ft only)")
    steps: int | None = Field(None, ge=1, le=100, description="Sampling steps (diffusion_ft only)")
    guidance_scale: float | None = Field(None, ge=1, le=20, description="CFG scale (diffusion_ft only)")


class WalkRequest(BaseModel):
    steps: int = Field(8, ge=2, le=MAX_STEPS)
    seed: int | None = Field(None, description="Seed of the start point")
    seed_end: int | None = Field(None, description="Seed of the end point (default: seed + 1)")
    class_id: int | None = Field(None, ge=0, lt=NUM_CLASSES)
    class_name: str | None = None


@app.get("/health")
def health():
    return {
        "device": DEVICE_STR,
        "cgan_loaded": REGISTRY["cgan"].model is not None,
        "bigan_loaded": REGISTRY["bigan"].model is not None,
        "models": {n: e.model is not None for n, e in REGISTRY.items()},
    }


@app.get("/models")
def list_models():
    return [
        {
            "name": e.name,
            "kind": e.kind,
            "frontend_id": next((k for k, v in FRONTEND_IDS.items() if v == e.name), None),
            "loaded": e.model is not None,
            "status": e.status,
            "weights_found": e.weights_found,
            "weights_path": str(e.ckpt_path),
            "error": e.error,
            "conditional": e.conditional,
            "capabilities": e.capabilities,
            "img_size": e.img_size,
            "checkpoint": str(e.ckpt_path),
        }
        for e in REGISTRY.values()
    ]


@app.get("/classes")
def classes():
    return {i: n for i, n in enumerate(CLASS_NAMES)}


@app.post("/models/{name}/generate")
def generate(
    name: str,
    req: GenerateRequest,
    response_format: OutputFormat = Query(OutputFormat.base64),
    save: bool = Query(False, description="Also write the PNGs to SAVE_DIR"),
):
    """Generate images with any GAN (cgan, bigan, vanilla_gan, latent_walk_gan)."""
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
                imgs += [_to_pil(t, UNIT) for t in e.sample(e.model, None, None)]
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
def walk(
    name: str,
    req: WalkRequest,
    response_format: OutputFormat = Query(OutputFormat.base64),
):
    """Spherical latent interpolation between two seeds, rendered as `steps` frames."""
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
def all_classes(
    name: str,
    samples_per_class: int = Query(5, ge=1, le=8),
    seed: int | None = None,
):
    """PNG grid with one row per class (conditional GANs only)."""
    e = _get(name, "all-classes")
    labels = torch.arange(NUM_CLASSES).repeat_interleave(samples_per_class)
    z = _noise(labels.size(0), e.latent_dim, seed)
    imgs = _sample(e, z, labels)
    return Response(_png_bytes(_grid(imgs, samples_per_class)), media_type="image/png")


@app.post("/models/{name}/reconstruct")
def reconstruct(
    name: str,
    file: UploadFile = File(...),
    add_noise: bool = Query(False, description="Denoising AE only: corrupt the input first"),
):
    """Upload an image -> PNG with rows: original, [noisy input], reconstruction."""
    e = _get(name, "reconstruct")
    size = e.img_size
    try:
        x = _pil_to_input(Image.open(io.BytesIO(file.file.read())), e)
    except Exception:
        raise HTTPException(400, "Could not read the uploaded image.")

    with INFER_LOCK, torch.no_grad():
        _set_eval(e.model)
        rows = e.reconstruct(e.model, x.unsqueeze(0), add_noise)

    tiles = [_to_pil(x, e.value_range)] + [_to_pil(r[0], e.value_range) for r in rows]
    canvas = Image.new("RGB", (size, size * len(tiles)))
    for i, tile in enumerate(tiles):
        canvas.paste(tile, (0, i * size))
    return Response(_png_bytes(canvas), media_type="image/png")


# --------------------------------------------------------------------------- #
# Legacy aliases (old URLs keep working)
# --------------------------------------------------------------------------- #
@app.post("/cgan/generate")
def cgan_generate(req: GenerateRequest, response_format: OutputFormat = Query(OutputFormat.base64),
                  save: bool = Query(False)):
    return generate("cgan", req, response_format, save)


@app.get("/cgan/generate/all-classes")
def cgan_all_classes(samples_per_class: int = Query(5, ge=1, le=8), seed: int | None = None):
    return all_classes("cgan", samples_per_class, seed)


@app.post("/bigan/generate")
def bigan_generate(req: GenerateRequest, response_format: OutputFormat = Query(OutputFormat.base64),
                   save: bool = Query(False)):
    return generate("bigan", req, response_format, save)


@app.post("/bigan/reconstruct")
def bigan_reconstruct(file: UploadFile = File(...)):
    return reconstruct("bigan", file, False)



# =========================================================================== #
# PRISM frontend compatibility layer:  POST /generate, /compare, /explain
# (the React app sends one JSON payload with a `model_id`; images go back as data-URLs)
# =========================================================================== #
# Frontend model id -> registry name. Anything not listed is not served by this backend.
FRONTEND_IDS = {
    "diffusion_ft": "diffusion_ft",
    "vanilla_gan": "vanilla_gan",
    "conditional_gan": "cgan",
    "bigan": "bigan",
    "latent_walk_gan": "latent_walk_gan",
    "denoising_ae": "denoising_ae",
    "sparse_ae": "sparse_ae",
    "stacked_ae": "stacked_ae",
    "contractive_ae": "contractive_ae",
    "vanilla_ae": "vanilla_ae",
    "vae": "vae",
    "cyclegan": "cyclegan",
    "ar_direct": "ar_direct",
    "ar_fvsbn": "ar_fvsbn",
    "ar_nade": "ar_nade",
}

# The UI has a single latent slider z in [-3, 3]. It moves the seeded latent vector along a fixed
# random direction; z = +-1 shifts the vector by LATENT_STEP * sqrt(latent_dim). z = 0 -> the pure seed.
LATENT_STEP = 0.15


class FrontendBase(BaseModel):
    prompt: str | None = None            # diffusion only (unused here)
    latent_z: float = 0.0
    latent_z2: float = 0.0
    seed: int | None = None
    seed_2: int | None = None
    alpha: float = 0.5
    target_class: str | None = "cup"
    cycle_from: str | None = "cup"       # CycleGAN direction
    cycle_to: str | None = "bottle"
    input_image: str | None = None       # data-URL or raw base64


class FrontendRequest(FrontendBase):
    model_id: str


class CompareRequest(FrontendBase):
    selected_models: dict[str, str]      # family -> model_id


class ExplainRequest(FrontendRequest):
    xai_method: str
    target_token: str | None = None
    mute_channel: bool = False


def _data_url(img: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_bytes(img)).decode()


def _frontend_entry(model_id: str) -> Entry:
    name = FRONTEND_IDS.get(model_id)
    if name is None:
        raise HTTPException(501, f"'{model_id}' is not available on this server.")
    e = REGISTRY[name]
    e.ensure_loaded()
    if e.model is None:
        raise HTTPException(503, _unavailable_msg(model_id, e))
    return e


def _diffusion_generate(e: Entry, prompt: str | None, seed: int | None, n: int = 1,
                        steps: int | None = None, guidance: float | None = None) -> list[Image.Image]:
    if not (prompt or "").strip():
        raise HTTPException(422, "Enter a text prompt for the diffusion model.")
    with INFER_LOCK, torch.no_grad():
        return e.model.generate(prompt, seed=42 if seed is None else seed, num_images=n,
                                steps=steps, guidance_scale=guidance)


def _class_index(name: str | None) -> int:
    n = (name or "").lower()
    if n not in CLASS_NAMES:
        raise HTTPException(422, f"Unknown target_class. Use one of {CLASS_NAMES}.")
    return CLASS_NAMES.index(n)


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


def _pil_to_input(img: Image.Image, e: Entry) -> torch.Tensor:
    """PIL image -> [C, H, W] tensor in the model's value range (grayscale if the model is 1-channel)."""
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
    try:
        return _pil_to_input(Image.open(io.BytesIO(base64.b64decode(raw))), e)
    except Exception:
        raise HTTPException(400, "Could not read the uploaded image.")


def _frontend_run(e: Entry, req: FrontendBase) -> list[Image.Image]:
    if e.kind == "diffusion":                            # text -> image
        return _diffusion_generate(e, req.prompt, req.seed)
    if e.kind == "autoregressive":                       # pixel-by-pixel sampling from a seed
        with INFER_LOCK, torch.no_grad():
            _set_eval(e.model)
            torch.manual_seed(42 if req.seed is None else req.seed)
            out = e.sample(e.model, None, None)
        return [_to_pil(t, UNIT) for t in out]
    if e.sample:                                         # GANs / VAE: generate from the slider latent
        return _sample(e, _frontend_latent(e, req), _frontend_labels(e, req))
    x = _decode_input(req.input_image, e)                # autoencoders: reconstruct the upload
    with INFER_LOCK, torch.no_grad():
        _set_eval(e.model)
        rows = e.reconstruct(e.model, x.unsqueeze(0), True,    # denoising AE corrupts the input first
                             cycle_from=req.cycle_from, cycle_to=req.cycle_to)
    return [_to_pil(rows[-1][0], e.value_range)]


@app.post("/generate")
def frontend_generate(req: FrontendRequest):
    req.seed = _resolve_seed(req.seed)
    req.seed_2 = _resolve_seed(req.seed_2)
    e = _frontend_entry(req.model_id)
    imgs = _frontend_run(e, req)
    return {"model_id": req.model_id, "seed": req.seed, "seed_2": req.seed_2,
            "images": [_data_url(i) for i in imgs]}



@app.post("/compare")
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
    if not results:
        raise HTTPException(503, "; ".join(errors.values()) or "No models selected.")
    return {"results": results, "errors": errors, "seed": req.seed, "seed_2": req.seed_2}

# ------------------------------- XAI --------------------------------------- #
def _heat_png(heat: torch.Tensor) -> str:
    """[H, W] map -> transparent RGBA heatmap PNG (low = transparent, high = red)."""
    h = heat.detach().cpu().float().numpy()
    rng = float(h.max() - h.min())
    x = (h - h.min()) / rng if rng > 1e-12 else np.zeros_like(h)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    rgba = (np.stack([r, g, b, x ** 0.7], axis=-1) * 255).astype(np.uint8)
    return _data_url(Image.fromarray(rgba))


def _zone_scores(heat: torch.Tensor) -> dict[str, float]:
    h = heat / heat.max().clamp_min(1e-12)
    H, W = h.shape
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    r = torch.maximum(yy.abs(), xx.abs())
    zones = {"center": r < 0.33, "middle": (r >= 0.33) & (r < 0.66), "border": r >= 0.66}
    return {k: round(float(h[m].mean()), 4) for k, m in zones.items()}


def _perturbation_map(e: Entry, req: ExplainRequest):
    if e.sample:   # generators: how much does each pixel move when the latent is perturbed?
        K, base = 8, _frontend_latent(e, req)
        zs = base + 0.5 * _noise(K, e.latent_dim, 7)
        labels = _frontend_labels(e, req, K)
        outs = _raw_sample(e, zs, labels)
        heat = outs.std(dim=0).mean(dim=0)
        return heat, ("Latent perturbation (8 samples, sigma=0.5): bright regions change most "
                      "when the noise vector is perturbed.")
    # autoencoders: occlude patches of the input and measure the change in the reconstruction
    x = _decode_input(req.input_image, e)
    S, n = e.img_size, 8
    ps = S // n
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
    for name in ("decoder", "dec", "generator"):          # e.g. a VAE decoder
        body = getattr(m, name, None)
        if isinstance(body, nn.Module):
            return body
    raise HTTPException(501, "Channel ablation is not supported for this generator.")


def _ablation_map(e: Entry, req: ExplainRequest):
    if e.name == "cyclegan":                       # image-to-image generator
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
    return heat, (f"Muted the top {info['k']} of {info['c']} channels at a middle generator layer: "
                  "bright regions changed the most.")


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
            top = max(influence) or 1.0
            scores: dict[str, float] = {}
            for i, (w, v) in enumerate(zip(words, influence)):
                scores[w if w not in scores else f"{w}#{i}"] = round(v / top, 4)
            return heat, ("Each word was removed in turn (same seed). Bright pixels change most when "
                          "words are dropped; the bars show each word's relative influence."), scores
        # channel_ablation
        if not req.mute_channel:
            return torch.zeros(m.resolution, m.resolution), "Channels restored - showing the unmodified model.", {}
        heat, info = m.channel_ablation_map(prompt, seed=seed)
        return heat, (f"Muted the top {info['k']} of {info['c']} U-Net mid-block channels: "
                      "bright regions changed the most."), None
    except ValueError as exc:
        raise HTTPException(422, str(exc))


def _xai_package():
    try:
        import XAI
    except ImportError as exc:
        raise HTTPException(501, "The XAI package was not found - put the XAI/ folder next to "
                                 "api.py (e.g. GUI/Backend/XAI/).") from exc
    return XAI


def _parse_target(token: str | None) -> tuple[int, int] | None:
    """'12,20' -> (12, 20): an optional pixel (row, col) typed into the target-token field."""
    try:
        r, c = (int(v) for v in (token or "").replace(" ", "").split(","))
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
    """Reads last_attn from the SelfAttention2d layer in main_project.xai."""
    m = e.model
    if e.name in ("vanilla_gan", "latent_walk_gan"):
        net = m.generator
        def run():
            return _raw_sample(e, _frontend_latent(e, req), None)
    elif e.name in ("cgan", "bigan"):
        net = m.D
        def run():
            labels = _frontend_labels(e, req)
            img = _raw_sample(e, _frontend_latent(e, req), labels).to(DEVICE)
            m.D(img, labels.to(DEVICE) if e.name == "cgan" else m.E(img))
            return img
    else:
        net = m
        def run():
            x = _decode_input(req.input_image, e).unsqueeze(0)
            e.reconstruct(m, x, False)
            return x

    layer = next((l for l in net.modules()
                  if type(l).__name__.startswith("SelfAttention")), None) if isinstance(net, nn.Module) else None
    if layer is None:
        raise HTTPException(501, f"{e.name} has no self-attention layer.")
    if abs(float(layer.gamma)) < 1e-6:
        raise HTTPException(501, f"{e.name}: attention was not trained (gamma = 0).")

    layer.last_attn = None
    img = run()
    if layer.last_attn is None:
        raise HTTPException(501, f"{e.name}: the attention layer was not used.")

    attn = layer.last_attn[0].cpu().float()
    side = math.isqrt(attn.size(-1))
    h, w = img.shape[-2:]
    target = _parse_target(req.target_token)
    if target:
        row = min(max(target[0], 0), h - 1) * side // h
        col = min(max(target[1], 0), w - 1) * side // w
        weights = attn[row * side + col]
    else:
        weights = attn.mean(0)
    heat = F.interpolate(weights.view(1, 1, side, side), size=(h, w),
                         mode="bilinear", align_corners=False)[0, 0]
    return heat, f"Self-attention ({side}x{side}): bright regions receive the most attention."


def _latent_dimension_walk_map(e: Entry, req: ExplainRequest) -> dict[str, Any]:
    if not e.sample:
        raise HTTPException(400, "latent_dimension_walk needs a generative model.")
    z = _frontend_latent(e, req)
    num_dims = int(z.size(1))

    def run(zs: torch.Tensor) -> torch.Tensor:
        return _raw_sample(e, zs, _frontend_labels(e, req, zs.size(0)))

    token = (req.target_token or "").strip()
    top_dims: list[dict[str, float | int]] | None = None
    if token.isascii() and token.isdigit() and int(token) < num_dims:
        dim = int(token)
    else:                                    # pick the most influential dimension
        scores = []
        for dims in torch.arange(num_dims).split(16):
            low = z.repeat(len(dims), 1)
            high = low.clone()
            rows = torch.arange(len(dims))
            low[rows, dims], high[rows, dims] = -3.0, 3.0
            scores.append((run(high) - run(low)).abs().mean(dim=(1, 2, 3)))
        all_scores = torch.cat(scores)
        dim = int(all_scores.argmax())
        vals, idxs = torch.topk(all_scores, min(5, num_dims))
        top_dims = [
            {"dim": int(i), "impact": round(float(v), 4)}
            for i, v in zip(idxs.tolist(), vals.tolist())
        ]

    values = torch.linspace(-3.0, 3.0, 7)
    zs = z.repeat(len(values), 1)
    zs[:, dim] = values
    outs = run(zs)
    heat = outs.std(dim=0).mean(dim=0)
    frames = [_data_url(_to_pil(t, e.value_range)) for t in outs]
    frame_values = [round(float(v), 2) for v in values.tolist()]
    base_val = round(float(z[0, dim].item()), 4)

    return {
        "heat": heat,
        "summary": (
            f"Walked latent dimension {dim} (of {num_dims}) from -3 to +3 "
            f"(base value {base_val:+.2f}): scrub the slider or click a frame; "
            "bright heatmap regions change the most."
        ),
        "frames": frames,
        "frame_values": frame_values,
        "latent_dim": dim,
        "latent_dim_total": num_dims,
        "base_value": base_val,
        "top_dims": top_dims,
    }

# Likelihood each autoregressive model was trained with (used by the occlusion method)
_AR_LIKELIHOOD = {"ar_direct": "bernoulli_logits", "ar_fvsbn": "bernoulli_logits", "ar_nade": "gaussian"}


def _autoregressive_explain(e: Entry, req: ExplainRequest):
    xai = _xai_package().autoregressive
    shape = {"ar_nade": NADE_SHAPE, "ar_direct": AR_DIRECT_SHAPE}.get(e.name, AR_SHAPE)
    torch.manual_seed(42 if req.seed is None else req.seed)
    sample = e.sample(e.model, None, None)[:1]            # add this back
    if sample.ndim == 2:
        sample = sample.view(1, *shape)
    image = sample[:, :shape[0]].to(DEVICE)# the model's own channel count
    try:
        if req.xai_method == "cross_attention":
            target = _parse_target(req.target_token)
            heat, info = xai.pixel_dependency_map(e.model, image, target=target)
            where = (f"pixel {target}" if target else f"{info['targets']} pixels in the lower half")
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
        return heat, (f"Hid each of {info['patches']} patches in turn and measured the change in the "
                      "image's log-likelihood: bright patches matter most to the model.")
    except (RuntimeError, TypeError, ValueError) as exc:
        raise HTTPException(501, f"Autoregressive XAI failed: {exc}")


@app.post("/explain")
def frontend_explain(req: ExplainRequest):
    req.seed = _resolve_seed(req.seed)
    req.seed_2 = _resolve_seed(req.seed_2)
    e = _frontend_entry(req.model_id)

    if e.kind == "diffusion":
        allowed = {"daam"}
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
        allowed = {"integrated_gradients", "cross_attention"}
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

    methods = {
        "input_perturbation": _perturbation_map,
        "latent_traversal": _traversal_map,
        "latent_dimension_walk": _latent_dimension_walk_map,
        "channel_ablation": _ablation_map,
        "grad_cam": _gradcam_map,
        "self_attention": _self_attention_map,
        # "cross_attention": _cross_attention_map,   # uncomment if you added that function
    }
    if req.xai_method not in methods:
        raise HTTPException(501, f"'{req.xai_method}' is not available (available: {sorted(methods)}).")
    needs_generator = (req.xai_method == "latent_traversal" and not e.sample) or (
        req.xai_method == "channel_ablation" and not (e.sample or e.name == "cyclegan"))
    if needs_generator:
        raise HTTPException(400, f"'{req.xai_method}' needs a generative model.")

    with INFER_LOCK, torch.no_grad():
        _set_eval(e.model)
        result = methods[req.xai_method](e, req)

    if isinstance(result, dict):
        heat = result.pop("heat")
        return {
            "xai_method": req.xai_method,
            "heatmap_image": _heat_png(heat),
            "scores": _zone_scores(heat),
            **result,
        }

    heat, summary = result
    return {
        "xai_method": req.xai_method,
        "heatmap_image": _heat_png(heat),
        "summary": summary,
        "scores": _zone_scores(heat),
    }


# --------------------------------------------------------------------------- #
# Gemini agent:  POST /agent/run  (Server-Sent Events)   GET /agent/status
# The agent logic lives in agent.py; here we only give it tools and stream its steps.
# --------------------------------------------------------------------------- #
_AGENT_SLOT = threading.Semaphore(1)     # one agent run at a time (one GPU, one API quota)


class AgentRequest(BaseModel):
    goal: str = Field(..., min_length=3, max_length=500)


def _agent_input_spec(e: Entry) -> str:
    """One line telling the agent which fields this model takes."""
    if e.kind == "diffusion":
        return "prompt (text), seed, guidance_scale 5-12"
    if e.kind == "autoregressive":
        return "seed only (low-resolution pixel sampling)"
    if e.name == "latent_walk_gan":
        return "seed, seed_2, alpha 0-1 (blend of two latents), latent_z"
    if e.conditional:
        return f"seed, target_class one of {CLASS_NAMES}, latent_z"
    if e.name == "cyclegan":
        return f"source_image_id + cycle_from/cycle_to (classes {CLASS_NAMES})"
    if e.sample:
        return "seed, latent_z -3..3"
    return "source_image_id (reconstructs an image you generated earlier)"


def _agent_tools() -> dict:
    """Wrap the project's models as agent tools. Every tool returns (result for the model, extra)."""

    def _i(v, default):                      # Gemini may send 42.0 for an integer
        return default if v is None else int(v)

    def _f(v, default):
        return default if v is None else float(v)

    def list_models():
        rows = []
        for fid, name in FRONTEND_IDS.items():
            e = REGISTRY[name]
            rows.append({
                "model_id": fid,
                "family": {"diffusion": "diffusion", "autoregressive": "autoregressive",
                           "autoencoder": "autoencoder"}.get(e.kind, "gan"),
                "inputs": _agent_input_spec(e),
                "available": bool(e.weights_found and e.status != "error"),
                "status": e.status,
            })
        return {"models": rows}, None

    def generate_with_model(model_id: str, prompt: str | None = None, seed: int | None = 42,
                            guidance_scale: float | None = None, target_class: str | None = "cup",
                            latent_z: float | None = 0.0, seed_2: int | None = 42, alpha: float | None = 0.5,
                            cycle_from: str | None = "cup", cycle_to: str | None = "bottle",
                            source_image: Image.Image | None = None):
        e = _frontend_entry(model_id)                 # HTTPException if unknown / weights missing
        seed = _i(seed, 42)
        if e.kind == "diffusion":
            g = None if guidance_scale is None else max(1.0, min(20.0, float(guidance_scale)))
            imgs = _diffusion_generate(e, prompt, seed, 1, None, g)
            info = {"prompt_used": e.model.full_prompt(prompt)}
        else:
            req = FrontendBase(prompt=prompt, seed=seed, seed_2=_i(seed_2, 42), alpha=_f(alpha, 0.5),
                               latent_z=_f(latent_z, 0.0), target_class=target_class,
                               cycle_from=cycle_from, cycle_to=cycle_to,
                               input_image=_data_url(source_image) if source_image is not None else None)
            imgs = _frontend_run(e, req)
            info = {}
        return {"model_id": model_id, "size": f"{imgs[0].width}x{imgs[0].height}", **info}, imgs[0]

    def explain_model(model_id: str, xai_method: str, prompt: str | None = None,
                      target_token: str | None = None, mute_channel: bool | None = False,
                      seed: int | None = 42, latent_z: float | None = 0.0,
                      target_class: str | None = "cup", source_image: Image.Image | None = None):
        req = ExplainRequest(model_id=model_id, xai_method=xai_method, prompt=prompt,
                             target_token=target_token, mute_channel=bool(mute_channel),
                             seed=_i(seed, 42), latent_z=_f(latent_z, 0.0), target_class=target_class,
                             input_image=_data_url(source_image) if source_image is not None else None)
        out = frontend_explain(req)                   # the same code the Studio tab uses
        return {"xai_method": xai_method, "summary": out["summary"], "scores": out["scores"]}, out["heatmap_image"]

    return {"list_models": list_models, "generate_with_model": generate_with_model,
            "explain_model": explain_model}


def _import_agent():
    try:
        import Agent as agent_mod
    except ImportError as exc:
        raise HTTPException(501, f"Agent unavailable ({exc}). Run: pip install google-genai") from exc
    return agent_mod


@app.get("/agent/status")
def agent_status():
    _import_agent()
    return {"configured": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
            "model": os.getenv("GEMINI_MODEL"),
            "busy": not _AGENT_SLOT._value}          # noqa: SLF001 (Semaphore has no public getter)


@app.post("/agent/run")
def agent_run(req: AgentRequest):
    agent_mod = _import_agent()
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")) or not os.getenv("GEMINI_MODEL"):
        raise HTTPException(503, "Set GEMINI_API_KEY and GEMINI_MODEL in the backend environment.")
    if not _AGENT_SLOT.acquire(blocking=False):
        raise HTTPException(429, "Another agent run is already in progress.")

    q: queue.Queue = queue.Queue()
    cancel = threading.Event()

    def emit(ev: dict) -> None:
        ev = dict(ev)
        if isinstance(ev.get("image"), Image.Image):
            ev["image"] = _data_url(ev["image"])
        if isinstance(ev.get("gallery"), list):      # final event: every image the agent made
            ev["gallery"] = [{**g, "image": _data_url(g["image"])} for g in ev["gallery"]]
        q.put(ev)

    def work() -> None:
        try:
            agent_mod.run_agent(req.goal, _agent_tools(), emit, cancel)
        except Exception as exc:                 # noqa: BLE001
            log.exception("agent run failed")
            q.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            _AGENT_SLOT.release()
            q.put(None)

    threading.Thread(target=work, daemon=True).start()

    def stream():
        try:
            while True:
                try:
                    ev = q.get(timeout=15)
                except queue.Empty:
                    yield ": ping\n\n"           # keep-alive during long generations
                    continue
                if ev is None:
                    break
                yield f"data: {json.dumps(ev)}\n\n"
        finally:
            cancel.set()                         # browser closed / pressed Stop

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
