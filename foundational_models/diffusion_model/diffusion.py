"""
diffusion_ft.py - Stable Diffusion 1.5 + merged LoRA (glass / liquid / bowls).

Put this file inside your `foundational_models/` package and export it from `__init__.py`:
    from .diffusion_ft import FineTunedDiffusion
(or keep it next to api.py - the API tries both locations).

Requires:  pip install diffusers peft transformers accelerate safetensors

Usage
-----
    model = FineTunedDiffusion(lora_path="weights/lora_epoch_12")
    images = model.generate("a clear glass bottle on a wooden table", seed=42)   # -> [PIL.Image]

Explainability helpers (all return tensors/arrays that the API turns into heatmaps):
    model.cross_attention_map(prompt, word)   -> (PIL image, heat[32, 32])
    model.prompt_occlusion(prompt)            -> (heat[H, W], words, per-word influence)
    model.channel_ablation_map(prompt)        -> (heat[H, W], info)
"""
from __future__ import annotations

import math
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

BASE_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
TRIGGER = "ai442_glass"          # trigger word used during LoRA fine-tuning
ATTN_CACHE_SIZE = 8              # recorded cross-attention runs kept in memory (about 1 MB each)


# --------------------------------------------------------------------------- #
# Cross-attention recording (used only by cross_attention_map)
# --------------------------------------------------------------------------- #
class _AttnStore:
    """Accumulates the text-conditioned cross-attention probabilities per spatial resolution."""

    def __init__(self, resolutions=(16, 32)):
        self.resolutions = set(resolutions)
        self.maps: dict[int, list] = {}          # res -> [sum[HW, tokens], count]

    def add(self, probs: torch.Tensor) -> None:  # probs: [HW, tokens] (already head-averaged)
        res = math.isqrt(probs.shape[0])
        if res not in self.resolutions:
            return
        entry = self.maps.setdefault(res, [torch.zeros_like(probs, dtype=torch.float32), 0])
        entry[0] += probs.float()
        entry[1] += 1

    def token_map(self, token_idx: list[int], out_size: int = 32) -> torch.Tensor:
        """Average over timesteps/layers, select the word's tokens -> [out_size, out_size]."""
        if not self.maps:
            raise RuntimeError("No cross-attention maps were recorded.")
        per_res = []
        for res, (total, count) in self.maps.items():
            m = (total / max(count, 1))[:, token_idx].mean(-1).view(1, 1, res, res)
            per_res.append(F.interpolate(m, size=(out_size, out_size), mode="bilinear", align_corners=False))
        return torch.stack(per_res).mean(0)[0, 0].cpu()


class _StoreProcessor:
    """Drop-in replacement for diffusers' default attention processor that records cross-attn maps."""

    def __init__(self, store: _AttnStore):
        self.store = store

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 temb=None, *args, **kwargs):
        residual = hidden_states
        if getattr(attn, "spatial_norm", None) is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            b, c, h, w = hidden_states.shape
            hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)

        batch_size, seq_len, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        attention_mask = attn.prepare_attention_mask(attention_mask, seq_len, batch_size)

        if getattr(attn, "group_norm", None) is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        is_cross = encoder_hidden_states is not None
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif getattr(attn, "norm_cross", None):
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        probs = attn.get_attention_scores(query, key, attention_mask)   # [B*heads, HW, tokens]
        if is_cross:
            heads = attn.heads
            p = probs.view(-1, heads, probs.shape[1], probs.shape[2])   # [B, heads, HW, tokens]
            self.store.add(p[-1].mean(0))       # last batch item = text-conditioned branch (CFG)

        hidden_states = torch.bmm(probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(b, c, h, w)
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attn.rescale_output_factor


# --------------------------------------------------------------------------- #
# Model wrapper
# --------------------------------------------------------------------------- #
class FineTunedDiffusion:
    def __init__(
        self,
        lora_path: str | Path,
        base_model_id: str = BASE_MODEL_ID,
        trigger: str = TRIGGER,
        device: str | None = None,
        steps: int = 20,
        guidance_scale: float = 7.5,
        resolution: int = 512,
        offload: bool = False,
        local_files_only: bool = False,
    ):
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
        from peft import PeftModel

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.on_cuda = self.device.type == "cuda"
        dtype = torch.float16 if self.on_cuda else torch.float32     # fp16 is not usable on CPU
        self.trigger = trigger
        self.steps = steps
        self.guidance_scale = guidance_scale
        self.resolution = resolution
        self.lora_path = str(lora_path)

        pipe = StableDiffusionPipeline.from_pretrained(
            base_model_id,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
            local_files_only=local_files_only,
        )
        pipe.unet = PeftModel.from_pretrained(pipe.unet, self.lora_path).merge_and_unload()
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)
        pipe.vae.enable_slicing()                        # decode a batch one image at a time: less VRAM
        if self.on_cuda:
            # Convolutions run about 15% faster in this memory layout
            pipe.unet.to(memory_format=torch.channels_last)
            pipe.vae.to(memory_format=torch.channels_last)
        if offload and self.on_cuda:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(self.device)
        self.pipe = pipe
        self._attn_cache: OrderedDict[tuple, tuple[Image.Image, _AttnStore]] = OrderedDict()

    # ----------------------------- helpers ---------------------------------- #
    def full_prompt(self, prompt: str) -> str:
        """Prepend the fine-tuning trigger word unless the user already wrote it."""
        p = (prompt or "").strip()
        if self.trigger.lower() in p.lower():
            return p
        return f"{self.trigger}, {p}" if p else self.trigger

    def _generators(self, seed: int, n: int, same_seed: bool = False) -> list[torch.Generator]:
        dev = "cuda" if self.on_cuda else "cpu"
        return [
            torch.Generator(device=dev).manual_seed(int(seed) + (0 if same_seed else i))
            for i in range(n)
        ]

    def _call(self, prompts: list[str], seed: int, steps: int | None, guidance_scale: float | None,
              same_seed: bool = False, output_type: str = "pil"):
        return self.pipe(
            [self.full_prompt(p) for p in prompts],
            num_inference_steps=steps or self.steps,
            guidance_scale=self.guidance_scale if guidance_scale is None else guidance_scale,
            generator=self._generators(seed, len(prompts), same_seed),
            height=self.resolution,
            width=self.resolution,
            output_type=output_type,
        ).images

    # ----------------------------- generation ------------------------------- #
    @torch.no_grad()
    def generate(self, prompt: str, seed: int = 42, num_images: int = 1,
                 steps: int | None = None, guidance_scale: float | None = None) -> list[Image.Image]:
        """Text -> images. Image i uses seed + i, so results are reproducible.
        A single image also records its attention (about 3% slower), so DAAM for it is then instant."""
        if num_images == 1:
            return [self._record_attention(prompt, seed, steps, guidance_scale)[0]]
        return self._call([prompt] * num_images, seed, steps, guidance_scale)

    # ----------------------------- XAI: cross-attention --------------------- #
    def token_span(self, prompt: str, word: str) -> list[int]:
        """Positions of `word` inside the tokenised (trigger-prefixed) prompt."""
        tok = self.pipe.tokenizer
        ids = tok(self.full_prompt(prompt), padding="max_length",
                  max_length=tok.model_max_length, truncation=True).input_ids
        clean = re.sub(r"[^\w\-]", "", word or "").lower()
        wid = tok(clean, add_special_tokens=False).input_ids if clean else []
        for i in range(len(ids) - len(wid) + 1):
            if wid and ids[i:i + len(wid)] == wid:
                return list(range(i, i + len(wid)))
        return []

    def _record_attention(self, prompt: str, seed: int, steps: int | None,
                          guidance_scale: float | None) -> tuple[Image.Image, _AttnStore]:
        """Generate once while recording the attention of every token; recent runs are cached."""
        steps = steps or self.steps
        guidance_scale = self.guidance_scale if guidance_scale is None else guidance_scale
        key = (self.full_prompt(prompt), int(seed), steps, float(guidance_scale))
        if key in self._attn_cache:
            self._attn_cache.move_to_end(key)
            return self._attn_cache[key]

        store = _AttnStore()
        unet = self.pipe.unet
        original = dict(unet.attn_processors)
        unet.set_attn_processor({
            name: (_StoreProcessor(store) if name.endswith("attn2.processor") else proc)
            for name, proc in original.items()
        })
        try:
            image = self._call([prompt], seed, steps, guidance_scale)[0]
        finally:
            unet.set_attn_processor(dict(original))      # pass a copy: some diffusers versions consume the dict

        self._attn_cache[key] = (image, store)
        if len(self._attn_cache) > ATTN_CACHE_SIZE:
            self._attn_cache.popitem(last=False)         # drop the least recently used run
        return image, store

    @torch.no_grad()
    def cross_attention_map(self, prompt: str, word: str, seed: int = 42,
                            steps: int | None = None, guidance_scale: float | None = None,
                            map_size: int = 32) -> tuple[Image.Image, torch.Tensor]:
        """Where in the image does the model 'look' for `word`? Returns (image, heat[map, map]).
        Reuses the run of generate() or of an earlier word when prompt, seed and settings match."""
        idx = self.token_span(prompt, word)
        if not idx:
            raise ValueError(f"The word '{word}' was not found in the prompt.")

        image, store = self._record_attention(prompt, seed, steps, guidance_scale)
        return image, store.token_map(idx, map_size)

    # ----------------------------- XAI: prompt occlusion -------------------- #
    @torch.no_grad()
    def prompt_occlusion(self, prompt: str, seed: int = 42, steps: int = 15,
                         guidance_scale: float | None = None, max_words: int = 10,
                         chunk: int = 4) -> tuple[torch.Tensor, list[str], list[float]]:
        """Drop each word in turn (same seed) and measure how much each pixel changes."""
        words = prompt.split()[:max_words]
        if not words:
            raise ValueError("The prompt is empty.")
        variants = [" ".join(words)] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]

        arrays = []
        for i in range(0, len(variants), chunk):
            part = variants[i:i + chunk]
            arrays.append(np.asarray(
                self._call(part, seed, steps, guidance_scale, same_seed=True, output_type="np")
            ))
        images = np.concatenate(arrays, axis=0)                  # [N, H, W, 3] in 0..1
        diffs = np.stack([np.abs(im - images[0]).mean(-1) for im in images[1:]])   # [W, H, W]
        heat = torch.from_numpy(diffs.mean(0)).float()
        return heat, words, [float(d.mean()) for d in diffs]

    # ----------------------------- XAI: channel ablation -------------------- #
    @torch.no_grad()
    def channel_ablation_map(self, prompt: str, seed: int = 42, steps: int | None = None,
                             guidance_scale: float | None = None,
                             fraction: float = 1 / 32) -> tuple[torch.Tensor, dict]:
        """Mute the most active U-Net mid-block channels and show where the image changes."""
        base = np.asarray(self._call([prompt], seed, steps, guidance_scale, output_type="np"))[0]
        info: dict = {}

        def hook(_module, _inputs, out):
            hs = out[0] if isinstance(out, tuple) else out
            act = hs.abs().mean(dim=(0, 2, 3))
            k = max(1, int(act.numel() * fraction))
            idx = act.topk(k).indices
            info.update(k=k, c=act.numel())
            hs = hs.clone()
            hs[:, idx] = 0
            return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs

        handle = self.pipe.unet.mid_block.register_forward_hook(hook)
        try:
            ablated = np.asarray(self._call([prompt], seed, steps, guidance_scale, output_type="np"))[0]
        finally:
            handle.remove()
        heat = torch.from_numpy(np.abs(ablated - base).mean(-1)).float()
        return heat, info
