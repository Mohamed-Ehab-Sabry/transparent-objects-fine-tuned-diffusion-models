"""DAAM: diffusion attentive attribution maps recorded with forward hooks on a U-Net."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F


class DAAMExplainer:
    def __init__(self, tokenizer=None, aggregate_timesteps: str = "mean"):
        self.tokenizer = tokenizer
        if aggregate_timesteps not in {"mean", "max", "sum"}:
            raise ValueError("aggregate_timesteps must be 'mean', 'max', or 'sum'")
        self.aggregate_timesteps = aggregate_timesteps
        self.recorded_maps: dict[int, dict[str, torch.Tensor]] = {}
        self._current_step: int = 0
        self._hooks = []

    def reset(self):
        self.recorded_maps.clear()
        self._current_step = 0

    def set_step(self, step_idx: int):
        self._current_step = int(step_idx)

    def register_attention_hooks(self, unet, layer_filter=None):
        self.remove_hooks()

        for name, module in unet.named_modules():
            if layer_filter is not None and not layer_filter(name, module):
                continue

            is_attn = "attn2" in name or module.__class__.__name__.lower().endswith("attention")
            if not is_attn:
                continue

            def _make_hook(layer_name):
                def _hook(mod, args, kwargs, output):
                    encoder_hidden_states = kwargs.get("encoder_hidden_states", None)
                    if encoder_hidden_states is None and len(args) > 1:
                        encoder_hidden_states = args[1]
                    if encoder_hidden_states is None:
                        return

                    hidden_states = kwargs.get("hidden_states", None)
                    if hidden_states is None and len(args) > 0:
                        hidden_states = args[0]
                    if hidden_states is None or not torch.is_tensor(hidden_states):
                        return

                    if hasattr(mod, "to_q") and hasattr(mod, "to_k"):
                        q = mod.to_q(hidden_states)
                        k = mod.to_k(encoder_hidden_states)
                        heads = getattr(mod, "heads", 1)
                        dim_head = q.shape[-1] // max(heads, 1)

                        q = q.view(q.shape[0], q.shape[1], heads, dim_head).transpose(1, 2)
                        k = k.view(k.shape[0], k.shape[1], heads, dim_head).transpose(1, 2)

                        scale = dim_head ** -0.5
                        probs = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * scale, dim=-1)
                        self.recorded_maps.setdefault(self._current_step, {})[layer_name] = (
                            probs.detach().cpu()
                        )

                return _hook

            handle = module.register_forward_hook(_make_hook(name), with_kwargs=True)
            self._hooks.append(handle)

        return self._hooks

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _reduce_steps(self, step_heatmaps):
        stacked = torch.stack(step_heatmaps, dim=0)
        if self.aggregate_timesteps == "mean":
            return stacked.mean(dim=0)
        if self.aggregate_timesteps == "max":
            return stacked.max(dim=0).values
        return stacked.sum(dim=0)

    def compute_token_map(
        self,
        token_idx: int,
        target_size: tuple[int, int] = (128, 128),
        batch_idx: int = 0,
        step_range: tuple[int, int] | None = None,
    ):
        """Heat map of one prompt token. With classifier-free guidance the batch is
        [unconditional, conditional], so pass batch_idx=1 to read the prompt's attention."""
        if not self.recorded_maps:
            raise RuntimeError("No attention maps recorded. Run inference with hooks first.")

        steps = sorted(self.recorded_maps.keys())
        if step_range is not None:
            start_s, end_s = step_range
            steps = [s for s in steps if start_s <= s <= end_s]

        per_step_maps = []
        for s in steps:
            layer_maps = []
            for _, attn in self.recorded_maps[s].items():
                if token_idx >= attn.shape[-1]:
                    continue
                token_attn = attn[batch_idx, :, :, token_idx].mean(dim=0)
                q_len = token_attn.shape[0]
                side = math.isqrt(q_len)
                if side * side == q_len:
                    spatial = token_attn.view(1, 1, side, side)
                else:
                    h_side = max(1, math.isqrt(q_len))
                    w_side = max(1, q_len // h_side)
                    spatial = token_attn[: h_side * w_side].view(1, 1, h_side, w_side)

                resized = F.interpolate(spatial, size=target_size, mode="bilinear", align_corners=False)
                layer_maps.append(resized.squeeze(0).squeeze(0))

            if layer_maps:
                per_step_maps.append(torch.stack(layer_maps, dim=0).mean(dim=0))

        if not per_step_maps:
            raise ValueError(f"Could not build heatmap for token_idx={token_idx}.")

        combined = self._reduce_steps(per_step_maps).float()
        c_min, c_max = combined.min(), combined.max()
        if (c_max - c_min) > 1e-8:
            combined = (combined - c_min) / (c_max - c_min)
        else:
            combined = torch.zeros_like(combined)

        return combined.numpy()

    def plot_attribution(
        self,
        image,
        heatmap,
        word: str,
        save_path: str | None = None,
        alpha: float = 0.45,
    ):
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(image)
        axes[0].set_title("Generated Image")
        axes[0].axis("off")

        axes[1].imshow(image)
        axes[1].imshow(heatmap, cmap="jet", alpha=alpha)
        axes[1].set_title(f'DAAM: "{word}"')
        axes[1].axis("off")

        plt.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150)
        return fig, axes
