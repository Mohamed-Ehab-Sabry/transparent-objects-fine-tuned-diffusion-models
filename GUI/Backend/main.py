"""
Unified API for every model in the project.

Run:   uvicorn api:app --host 0.0.0.0 --port 8000

Frontend routes (used by the PRISM React app; ids are the frontend's model ids):
    POST /generate                      one model  -> {"images": [data-URL PNG, ...]}
    POST /explain                       XAI method -> {"heatmap_image", "summary", "scores"}
    POST /compare                       1 model per family -> {"results": {family: [...]}, "errors": {family: msg}}
  Models the frontend lists but the server does not have (diffusion, CoGAN, CycleGAN, VAE,
  autoregressive, vanilla AE) answer 501 "not currently available"; a model whose checkpoint
  failed to load answers 503 with the same wording plus the reason.

Unified routes (work for any registered model; unsupported ops return 400):
    GET  /health
    GET  /models
    GET  /classes
    POST /models/{name}/generate        JSON body -> images (GANs only)
    POST /models/{name}/walk            JSON body -> latent interpolation frames (GANs only)
    GET  /models/{name}/all-classes     one row per class (conditional GANs only)
    POST /models/{name}/reconstruct     upload an image -> original / [noisy] / reconstruction (BiGAN + autoencoders)

Legacy aliases kept: /cgan/generate, /cgan/generate/all-classes,
                     /bigan/generate, /bigan/reconstruct
"""
from __future__ import annotations

import base64
import io
import logging
import math
import os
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
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from foundational_models import (
    Autoencoder,
    BiGAN,
    ContractiveAutoencoder,
    DenoisingAutoencoder,
    LatentWalkGAN,
    SparseAutoencoder,
    StackedAutoencoder,
    VanillaGAN,
    cGAN,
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
FLAT_AE_SIZE = 64                    # contractive / denoising / sparse AEs were trained at 64x64
FLAT_AE_SHAPE = (3, FLAT_AE_SIZE, FLAT_AE_SIZE)
MAX_IMAGES = 16
MAX_STEPS = 64

CLASS_NAMES = ["cup", "bottle", "bowl", "prism", "other"]
NUM_CLASSES = len(CLASS_NAMES)

# Checkpoints: CKPT_DIR/<file>, or override one with env var CKPT_<NAME> (e.g. CKPT_BIGAN=/path/x.pt)
CKPT_DIR = Path(os.getenv(
    "CKPT_DIR", r"D:\gans\transparent-objects-fine-tuned-diffusion-models\weights"
))
SAVE_DIR = Path(os.getenv(
    "SAVE_DIR",
    r"D:\gans\transparent-objects-fine-tuned-diffusion-models\generated_images",
))

# Serialises inference: the models are shared and several of them flip train/eval mode.
INFER_LOCK = threading.Lock()

TANH = (-1.0, 1.0)   # models whose output layer is Tanh
UNIT = (0.0, 1.0)    # models whose output layer is Sigmoid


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
    model.load_state_dict(state)


def _load_gan_wrapper(model: Any, ckpt: dict) -> None:
    """VanillaGAN / LatentWalkGAN are plain classes; only the generator is needed to serve."""
    model.generator.load_state_dict(ckpt["generator"])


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


# reconstruct(model, x[1, C, H, W], add_noise) -> list of rows shown under the original
def _recon_default(m, x, add_noise):
    return [m.reconstruct(x)]


def _recon_denoising(m, x, add_noise):
    if add_noise:
        noisy = m.add_noise(x)
        return [noisy, m.reconstruct(noisy, add_noise=False)]
    return [m.reconstruct(x, add_noise=False)]


@dataclass
class Entry:
    name: str
    kind: str                                   # "gan" | "autoencoder" | "diffusion" | "autoregressive"
    build: Callable[[], Any] | None             # None => model not implemented on this server
    ckpt: str
    value_range: tuple[float, float]
    latent_dim: int | None = None
    img_size: int = IMG_SIZE                    # input size expected by /reconstruct
    conditional: bool = False
    sample: Callable | None = None
    reconstruct: Callable | None = None
    load: Callable = _load_module
    label: str = ""                             # human name, used in "not available" messages
    family: str = ""                            # frontend family: diffusion | gans | autoencoders | autoregressive
    input_mode: str = ""                        # seed_only | class_seed | two_seeds | image_to_image | ...
    model: Any = None
    error: str | None = None

    @property
    def implemented(self) -> bool:
        return self.build is not None

    @property
    def ckpt_path(self) -> Path | None:
        if not self.ckpt:
            return None
        return Path(os.getenv(f"CKPT_{self.name.upper()}", CKPT_DIR / self.ckpt))

    @property
    def capabilities(self) -> list[str]:
        caps = []
        if self.sample:
            caps += ["generate", "walk"]
            if self.conditional:
                caps.append("all-classes")
        if self.reconstruct:
            caps.append("reconstruct")
        if caps:
            caps.append("explain")
        return caps

    def try_load(self) -> None:
        if not self.implemented:
            self.model, self.error = None, "Not implemented on the server yet."
            return
        path = self.ckpt_path
        try:
            if not path.exists():
                raise FileNotFoundError(f"checkpoint not found: {path}")
            model = self.build()
            ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
            self.load(model, ckpt)
            _set_eval(model)
            self.model, self.error = model, None
            log.info("loaded %s from %s", self.name, path)
        except Exception as exc:  # noqa: BLE001 - report any failure via /models
            self.model = None
            self.error = f"{type(exc).__name__}: {exc}"
            log.warning("could not load %s: %s", self.name, self.error)


REGISTRY: dict[str, Entry] = {e.name: e for e in [
    # ---- models that exist on this server --------------------------------- #
    Entry("cgan", "gan", _build_cgan, "cgan_model_epoch_200.pt", TANH, latent_dim=128,
          conditional=True, sample=_sample_cgan,
          label="Conditional GAN (cGAN)", family="gans", input_mode="class_seed"),
    Entry("bigan", "gan", _build_bigan, "bigan_model_epoch_200.pt", TANH, latent_dim=128,
          sample=_sample_bigan, reconstruct=_recon_default,
          label="BiGAN (Bidirectional GAN)", family="gans", input_mode="seed_only"),
    Entry("vanilla_gan", "gan", _build_vanilla_gan, "vanilla_gan.pt", TANH, latent_dim=100,
          sample=_sample_generator, load=_load_gan_wrapper,
          label="Vanilla GAN", family="gans", input_mode="seed_only"),
    Entry("latent_walk_gan", "gan", _build_latent_walk_gan, "latent_space_walk_gan.pt", TANH,
          latent_dim=100, sample=_sample_generator, load=_load_gan_wrapper,
          label="Latent Space Walk GAN", family="gans", input_mode="two_seeds"),
    Entry("contractive_ae", "autoencoder", _build_contractive_ae, "contractive_ae_gans.pt", UNIT,
          img_size=FLAT_AE_SIZE, reconstruct=_recon_default,
          label="Contractive Autoencoder", family="autoencoders", input_mode="image_to_image"),
    Entry("denoising_ae", "autoencoder", _build_denoising_ae, "denoising_ae_gans.pt", UNIT,
          img_size=FLAT_AE_SIZE, reconstruct=_recon_denoising,
          label="Denoising Autoencoder", family="autoencoders", input_mode="image_to_image"),
    Entry("sparse_ae", "autoencoder", _build_sparse_ae, "sparse_ae_gans.pt", UNIT,
          img_size=FLAT_AE_SIZE, reconstruct=_recon_default,
          label="Sparse Autoencoder", family="autoencoders", input_mode="image_to_image"),
    Entry("stacked_ae", "autoencoder", _build_stacked_ae, "stacked_autoencoder.pt", TANH,
          reconstruct=_recon_default,
          label="Stacked Autoencoder", family="autoencoders", input_mode="image_to_image"),

    # ---- shown by the frontend but NOT available on this server ------------ #
    # build=None => every request for them answers "not currently available".
    # To enable one later: give it a builder, a checkpoint name and sample/reconstruct callables.
    # (`Autoencoder` is already imported above, so vanilla_ae only needs a builder + checkpoint.)
    *[
        Entry(name, kind, None, "", TANH, label=label, family=family, input_mode=mode)
        for name, kind, label, family, mode in [
            ("diffusion_ft", "diffusion", "Fine-Tuned Diffusion Model", "diffusion", "text_prompt"),
            ("cogan", "gan", "CoGAN (Coupled GAN)", "gans", "seed_only"),
            ("cyclegan", "gan", "CycleGAN", "gans", "cycle_image"),
            ("vanilla_ae", "autoencoder", "Vanilla Autoencoder", "autoencoders", "image_to_image"),
            ("vae", "autoencoder", "Variational Autoencoder (VAE)", "autoencoders", "seed_only"),
            ("ar_direct", "autoregressive", "Direct Autoregressive Method", "autoregressive", "seed_only"),
            ("ar_fvsbn", "autoregressive", "FVSBN", "autoregressive", "seed_only"),
            ("ar_nade", "autoregressive", "NADE", "autoregressive", "seed_only"),
        ]
    ],
]}

# Frontend model id -> registry name, where they differ.
MODEL_ALIASES = {"conditional_gan": "cgan"}


# --------------------------------------------------------------------------- #
# Image / latent helpers
# --------------------------------------------------------------------------- #
class OutputFormat(str, Enum):
    base64 = "base64"   # JSON with a list of base64 PNGs
    grid = "grid"       # one PNG grid


def _to_pil(t: torch.Tensor, value_range: tuple[float, float]) -> Image.Image:
    lo, hi = value_range
    t = t.detach().cpu().float().clamp(lo, hi)
    arr = ((t - lo) / (hi - lo) * 255).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(arr)


def _pil_to_tensor(img: Image.Image, value_range: tuple[float, float]) -> torch.Tensor:
    lo, hi = value_range
    return torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0 * (hi - lo) + lo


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


def _lookup(name: str) -> Entry:
    """Resolve a model id (registry name or frontend id) to a *loaded* entry, or raise a clear error."""
    e = REGISTRY.get(MODEL_ALIASES.get(name, name))
    if e is None:
        raise HTTPException(404, f"Unknown model '{name}'. Available: {list(REGISTRY)}")
    if not e.implemented:
        raise HTTPException(501, f"The model '{e.label or e.name}' is not currently available on the server.")
    if e.model is None:
        raise HTTPException(
            503, f"The model '{e.label or e.name}' is not currently available on the server ({e.error})."
        )
    return e


def _get(name: str, op: str) -> Entry:
    e = _lookup(name)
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


def _sample(e: Entry, z: torch.Tensor, labels: torch.Tensor | None) -> list[Image.Image]:
    with INFER_LOCK, torch.no_grad():
        _set_eval(e.model)   # some generate() methods leave the model in train mode
        out = e.sample(
            e.model,
            z.to(DEVICE),
            None if labels is None else labels.to(DEVICE),
        )
    return [_to_pil(t, e.value_range) for t in out.detach().cpu()]


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    for entry in REGISTRY.values():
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
        "available": [n for n, e in REGISTRY.items() if e.model is not None],
        "unavailable": [n for n, e in REGISTRY.items() if e.model is None],
    }


@app.get("/models")
def list_models():
    return [
        {
            "name": e.name,
            "frontend_id": next((a for a, n in MODEL_ALIASES.items() if n == e.name), e.name),
            "label": e.label,
            "family": e.family,
            "kind": e.kind,
            "input_mode": e.input_mode,
            "available": e.model is not None,
            "loaded": e.model is not None,
            "error": e.error,
            "conditional": e.conditional,
            "capabilities": e.capabilities,
            "img_size": e.img_size,
            "checkpoint": str(e.ckpt_path) if e.ckpt_path else None,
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
        img = Image.open(io.BytesIO(file.file.read())).convert("RGB").resize((size, size))
    except Exception:
        raise HTTPException(400, "Could not read the uploaded image.")

    x = _pil_to_tensor(img, e.value_range)

    with INFER_LOCK, torch.no_grad():
        _set_eval(e.model)
        rows = e.reconstruct(e.model, x.unsqueeze(0), add_noise)

    tiles = [_to_pil(x, e.value_range)] + [_to_pil(r[0], e.value_range) for r in rows]
    canvas = Image.new("RGB", (size, size * len(tiles)))
    for i, tile in enumerate(tiles):
        canvas.paste(tile, (0, i * size))
    return Response(_png_bytes(canvas), media_type="image/png")


# --------------------------------------------------------------------------- #
# Frontend routes: /generate, /explain, /compare
# --------------------------------------------------------------------------- #
# The React app sends ONE scalar latent value z in [-3, 3] (plus a fixed seed) instead of a full
# latent vector. We turn it into a vector as:   z_vec = N(0, I)[seed] + z * LATENT_STEP * u
# where u is a fixed unit direction derived from the seed. z = 0 is the plain seeded sample and
# moving the slider walks smoothly away from it.
def _latent_step(dim: int) -> float:
    return math.sqrt(dim) / 6.0      # at |z| = 3 the shift is ~half the norm of a typical sample


def _latent_point(dim: int, seed: int | None, z: float) -> torch.Tensor:
    base = _noise(1, dim, seed)
    direction = F.normalize(_noise(1, dim, None if seed is None else seed + 10_007), dim=1)
    return base + z * _latent_step(dim) * direction


class StudioInputs(BaseModel):
    """Everything the frontend may send. Unused fields are ignored by models that don't need them."""
    prompt: str = ""
    latent_z: float = Field(0.0, ge=-10, le=10)
    latent_z2: float = Field(0.0, ge=-10, le=10)
    seed: int | None = None
    seed_2: int | None = None
    alpha: float = Field(0.5, ge=0, le=1)
    target_class: str | None = None
    cycle_from: str | None = None
    cycle_to: str | None = None
    input_image: str | None = Field(None, description="data-URL or raw base64 image")


class StudioRequest(StudioInputs):
    model_id: str


class ExplainRequest(StudioRequest):
    xai_method: str
    target_token: str | None = None
    mute_channel: bool = False


class CompareRequest(StudioInputs):
    selected_models: dict[str, str] = Field(..., description="family -> model id")


def _data_url(img: Image.Image) -> str:
    return "data:image/png;base64," + base64.b64encode(_png_bytes(img)).decode()


def _decode_input_image(data: str | None, e: Entry) -> torch.Tensor:
    """data-URL / base64 -> [C, H, W] tensor in the model's value range."""
    if not data:
        raise HTTPException(422, f"'{e.label or e.name}' needs an input image. Upload one first.")
    try:
        payload = data.split(",", 1)[1] if data.startswith("data:") else data
        img = Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
        img = img.resize((e.img_size, e.img_size))
    except Exception:  # noqa: BLE001
        raise HTTPException(400, "Could not read the uploaded image.")
    return _pil_to_tensor(img, e.value_range)


def _latent_for(e: Entry, req: StudioInputs) -> torch.Tensor:
    """[1, D] latent for the current request (interpolated at alpha for the two-seed walk model)."""
    dim = e.latent_dim
    if e.input_mode == "two_seeds":
        seed_end = req.seed_2 if req.seed_2 is not None else (req.seed + 1 if req.seed is not None else None)
        if seed_end is not None and seed_end == req.seed:
            seed_end += 1                         # identical seeds would make the walk degenerate
        z0 = _latent_point(dim, req.seed, req.latent_z)
        z1 = _latent_point(dim, seed_end, req.latent_z2)
        return _slerp(z0, z1, torch.tensor([req.alpha]))
    return _latent_point(dim, req.seed, req.latent_z)


def _recon_pil(e: Entry, x: torch.Tensor, seed: int | None) -> Image.Image:
    """Autoencoder pass; returns the final reconstruction (denoising AE: input is corrupted first)."""
    with INFER_LOCK, torch.no_grad():
        _set_eval(e.model)
        if seed is not None:
            torch.manual_seed(seed)               # makes the denoising AE's corruption reproducible
        rows = e.reconstruct(e.model, x.unsqueeze(0).to(DEVICE), True)
    return _to_pil(rows[-1][0], e.value_range)


def _run_studio(e: Entry, req: StudioInputs) -> list[Image.Image]:
    if e.input_mode == "image_to_image":
        x = _decode_input_image(req.input_image, e)
        return [_recon_pil(e, x, req.seed)]
    cid = _resolve_class(e, None, req.target_class)
    labels = None if cid is None else torch.tensor([cid], dtype=torch.long)
    return _sample(e, _latent_for(e, req), labels)


@app.post("/generate")
def studio_generate(req: StudioRequest):
    """One model, one request. Image models reconstruct `input_image`; GANs sample from z / seed."""
    e = _lookup(req.model_id)
    imgs = _run_studio(e, req)
    return {
        "model_id": req.model_id,
        "count": len(imgs),
        "images": [_data_url(i) for i in imgs],
    }


@app.post("/compare")
def studio_compare(req: CompareRequest):
    """Runs one model per family. A family whose model is missing/failed gets an entry in `errors`
    instead of failing the whole comparison."""
    results: dict[str, list[str]] = {}
    errors: dict[str, str] = {}
    for family, model_id in req.selected_models.items():
        try:
            results[family] = [_data_url(i) for i in _run_studio(_lookup(model_id), req)]
        except HTTPException as exc:
            errors[family] = str(exc.detail)
        except Exception as exc:  # noqa: BLE001
            log.exception("compare failed for %s", model_id)
            errors[family] = f"{type(exc).__name__}: {exc}"
    return {"results": results, "errors": errors}


# ----------------------------- XAI ----------------------------------------- #
XAI_IDS = {"input_perturbation", "cross_attention", "grad_cam", "latent_traversal", "channel_ablation"}
_CONV = (nn.Conv2d, nn.ConvTranspose2d)


class _Subject:
    """Uniform view of a model for XAI: forward(v) -> [B, C, H, W] and the input `inp` being explained."""

    def __init__(self, e: Entry, req: ExplainRequest):
        self.e, self.seed = e, req.seed
        self.latent = e.input_mode != "image_to_image"
        if self.latent:
            self.cid = _resolve_class(e, None, req.target_class)
            self.inp = _latent_for(e, req)
        else:
            self.cid = None
            self.inp = _decode_input_image(req.input_image, e).unsqueeze(0)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        v = v.to(DEVICE)
        if self.latent:
            labels = None if self.cid is None else torch.full((v.size(0),), self.cid, dtype=torch.long, device=DEVICE)
            return self.e.sample(self.e.model, v, labels)
        if self.seed is not None:
            torch.manual_seed(self.seed)
        return self.e.reconstruct(self.e.model, v, True)[-1]


def _target_layer(e: Entry) -> nn.Module:
    """Conv layer the layer-based methods look at: encoder's last conv for autoencoders, the generator's
    second-to-last conv for GANs (the very last one already is the RGB image)."""
    root = e.model if isinstance(e.model, nn.Module) else getattr(e.model, "generator", None)
    if not isinstance(root, nn.Module):
        raise HTTPException(400, f"'{e.label}' exposes no network to inspect.")
    sub = getattr(root, "encoder" if e.kind == "autoencoder" else "generator", None)
    scope = sub if isinstance(sub, nn.Module) else root
    convs = [m for m in scope.modules() if isinstance(m, _CONV)]
    if not convs:
        raise HTTPException(
            400, f"This XAI method needs convolutional layers, and '{e.label}' has none (it is fully connected)."
        )
    if e.kind == "autoencoder":
        return convs[-1] if scope is not root else convs[(len(convs) - 1) // 2]
    return convs[-2] if len(convs) > 1 else convs[-1]


def _norm01(a: torch.Tensor) -> torch.Tensor:
    a = a.detach().float().cpu()
    a = a - a.min()
    m = a.max()
    return a / m if m > 1e-8 else torch.zeros_like(a)


def _heat_url(heat: torch.Tensor, size: tuple[int, int]) -> str:
    """[h, w] importance -> transparent RGBA PNG (jet colours, alpha grows with importance)."""
    h = _norm01(heat)
    h = F.interpolate(h[None, None], size=size, mode="bilinear", align_corners=False)[0, 0].clamp(0, 1)
    r = (1.5 - (4 * h - 3).abs()).clamp(0, 1)
    g = (1.5 - (4 * h - 2).abs()).clamp(0, 1)
    b = (1.5 - (4 * h - 1).abs()).clamp(0, 1)
    a = h.pow(0.7)
    rgba = (torch.stack([r, g, b, a], dim=-1) * 255).round().byte().numpy()
    return _data_url(Image.fromarray(rgba, mode="RGBA"))


def _region_scores(heat: torch.Tensor) -> dict[str, float]:
    h = _norm01(heat)
    H, W = h.shape
    parts = {
        "top": h[: H // 2].mean(), "bottom": h[H // 2:].mean(),
        "left": h[:, : W // 2].mean(), "right": h[:, W // 2:].mean(),
        "center": h[H // 4: 3 * H // 4, W // 4: 3 * W // 4].mean(),
    }
    top = max(float(v) for v in parts.values()) or 1.0
    return {k: round(float(v) / top, 4) for k, v in parts.items()}


def _unit_scores(values: dict[str, float]) -> dict[str, float]:
    top = max(values.values(), default=0.0) or 1.0
    return {k: round(v / top, 4) for k, v in values.items()}


def _xai_input_perturbation(s: _Subject):
    base = s.forward(s.inp)
    size = tuple(base.shape[-2:])
    if s.latent:
        gen = torch.Generator().manual_seed(s.seed or 0)
        noise = torch.randn(8, s.inp.size(1), generator=gen) * 0.5
        heat = (s.forward(s.inp.cpu() + noise) - base).abs().mean(dim=(0, 1))
        summary = "Jittered the latent vector 8 times: bright regions change the most, i.e. depend most on z."
    else:
        x = s.inp.to(DEVICE)
        H, W = x.shape[-2:]
        p = max(4, H // 8)
        mid = sum(s.e.value_range) / 2
        ys, xs = list(range(0, H, p)), list(range(0, W, p))
        grid = torch.zeros(len(ys), len(xs))
        for i, y in enumerate(ys):
            for j, c in enumerate(xs):
                xm = x.clone()
                xm[..., y:y + p, c:c + p] = mid
                grid[i, j] = (s.forward(xm) - base).pow(2).mean().item()
        heat = grid
        summary = f"Occluded {p}x{p} patches one at a time: bright patches change the reconstruction the most."
    return heat, size, summary, _region_scores(heat.detach().cpu())


def _xai_grad_cam(s: _Subject):
    layer = _target_layer(s.e)
    store: dict[str, torch.Tensor] = {}

    def hook(_m, _i, out):
        store["a"] = out

    handle = layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            out = s.forward(s.inp.clone())
            act = store["a"]
            if act.dim() != 4:
                raise HTTPException(400, "The inspected layer is not spatial.")
            if out.requires_grad and act.requires_grad:
                grad = torch.autograd.grad(out.abs().mean(), act)[0]
                cam = F.relu((grad.mean(dim=(2, 3), keepdim=True) * act).sum(1))[0]
                summary = "Grad-CAM: regions of the inspected layer that most increase the output."
            else:  # inference path is wrapped in no_grad -> gradient-free fallback
                cam = act.detach().abs().mean(1)[0]
                summary = ("Activation map of the inspected layer (this model's inference path hides "
                           "gradients, so true Grad-CAM was not possible).")
    finally:
        handle.remove()
    return cam, tuple(out.shape[-2:]), summary, _region_scores(cam.detach().cpu())


def _xai_channel_ablation(s: _Subject, mute: bool):
    layer = _target_layer(s.e)

    def run(ablate: int | None = None):
        store: dict[str, torch.Tensor] = {}

        def hook(_m, _i, out):
            store["a"] = out
            if ablate is not None:
                out = out.clone()
                out[:, ablate] = 0
                return out

        handle = layer.register_forward_hook(hook)
        try:
            res = s.forward(s.inp)
        finally:
            handle.remove()
        return res, store["a"]

    base, act = run()
    if act.dim() != 4:
        raise HTTPException(400, "The inspected layer is not spatial.")
    top = act.abs().mean(dim=(0, 2, 3)).topk(min(5, act.size(1))).indices.tolist()
    effects = {f"ch #{c}": (base - run(c)[0]).abs().mean().item() for c in top}
    if mute:
        heat = (base - run(top[0])[0]).abs().mean(dim=(0, 1))
        summary = f"Muted channel #{top[0]}: bright regions are what that channel was rendering."
    else:
        heat = act[0, top[0]].abs()
        summary = f"Spatial activation of the strongest channel (#{top[0]}). Press mute to remove it."
    return heat, tuple(base.shape[-2:]), summary, _unit_scores(effects)


def _principal_direction(e: Entry, dim: int, seed: int | None) -> tuple[torch.Tensor, str]:
    """SeFa: top eigenvector of W^T W for the generator's first layer. Falls back to a random direction."""
    root = e.model if isinstance(e.model, nn.Module) else getattr(e.model, "generator", None)
    gen = getattr(root, "generator", root)
    try:
        first = next(m for m in gen.modules() if isinstance(m, (nn.Linear, nn.ConvTranspose2d)))
        w = first.weight.detach().float().cpu()
        if isinstance(first, nn.ConvTranspose2d):
            w = w.reshape(w.size(0), -1).T                      # [out*k*k, in]
        if w.size(1) < dim:
            raise ValueError("first layer smaller than the latent")
        w = w[:, :dim]                                           # cGAN: latent is the first `dim` inputs
        vec = torch.linalg.eigh(w.T @ w).eigenvectors[:, -1]
        return F.normalize(vec[None], dim=1), "SeFa principal direction"
    except Exception:  # noqa: BLE001
        return F.normalize(_noise(1, dim, seed), dim=1), "random direction"


def _xai_latent_traversal(s: _Subject):
    if not s.latent:
        raise HTTPException(400, f"Latent traversal needs a latent-space model; '{s.e.label}' takes an image input.")
    d, how = _principal_direction(s.e, s.e.latent_dim, s.seed)
    ts = torch.linspace(-3, 3, 7)
    zs = s.inp.cpu() + ts[:, None] * 2.0 * d                     # [7, D]
    outs, base = s.forward(zs), s.forward(s.inp)
    heat = outs.std(dim=0).mean(0)
    scores = _unit_scores({f"t={t:+.1f}": (outs[i] - base[0]).abs().mean().item() for i, t in enumerate(ts.tolist())})
    return heat, tuple(base.shape[-2:]), f"Walked 7 steps along a {how}: bright regions vary most along it.", scores


@app.post("/explain")
def studio_explain(req: ExplainRequest):
    """XAI heatmap for the same inputs /generate was called with."""
    if req.xai_method not in XAI_IDS:
        raise HTTPException(400, f"Unknown xai_method '{req.xai_method}'. Use one of {sorted(XAI_IDS)}.")
    e = _lookup(req.model_id)
    if "explain" not in e.capabilities:
        raise HTTPException(400, f"'{e.label}' does not support explanations.")
    if req.xai_method == "cross_attention":
        raise HTTPException(
            501, "Cross-attention maps are only available for the diffusion / autoregressive models, "
                 "which are not currently available on the server."
        )
    try:
        s = _Subject(e, req)
        with INFER_LOCK, torch.no_grad():
            _set_eval(e.model)
            if req.xai_method == "input_perturbation":
                heat, size, summary, scores = _xai_input_perturbation(s)
            elif req.xai_method == "grad_cam":
                heat, size, summary, scores = _xai_grad_cam(s)
            elif req.xai_method == "channel_ablation":
                heat, size, summary, scores = _xai_channel_ablation(s, req.mute_channel)
            else:
                heat, size, summary, scores = _xai_latent_traversal(s)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        log.exception("explain %s failed for %s", req.xai_method, req.model_id)
        raise HTTPException(500, f"'{req.xai_method}' failed on '{e.label}': {type(exc).__name__}: {exc}")
    return {
        "xai_method": req.xai_method,
        "heatmap_image": _heat_url(heat, size),
        "summary": summary,
        "scores": scores,
    }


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