import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import torch.nn.functional as F

# Self Attention 2D XAI
class SelfAttention2d(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        inter_channels = max(in_channels // 8, 1)
        self.scale = inter_channels ** -0.5

        self.query = nn.Conv2d(in_channels, inter_channels, kernel_size=1)
        self.key = nn.Conv2d(in_channels, inter_channels, kernel_size=1)
        self.value = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

        self.last_attn = None  # Shape: (B, H*W, H*W)

    def forward(self, x):
        b, c, h, w = x.shape
        q = self.query(x).view(b, -1, h * w).permute(0, 2, 1)  # (B, N, C')
        k = self.key(x).view(b, -1, h * w)                     # (B, C', N)

        attn = torch.softmax(torch.bmm(q, k) * self.scale, dim=-1)
        self.last_attn = attn.detach()

        v = self.value(x).view(b, c, h * w)
        out = torch.bmm(v, attn.permute(0, 2, 1)).view(b, c, h, w)
        return self.gamma * out + x

    def build_attention_overlay(self, img_tensor, attn_matrix, query_xy=None):

        img_h, img_w = img_tensor.shape[1], img_tensor.shape[2]
        grid_size = int(attn_matrix.shape[0] ** 0.5)  # 16

        if query_xy is not None:
            qy, qx = query_xy
            heatmap = attn_matrix[qy * grid_size + qx].view(1, 1, grid_size, grid_size)
        else:
            heatmap = attn_matrix.mean(dim=0).view(1, 1, grid_size, grid_size)

        heatmap = F.interpolate(heatmap, size=(img_h, img_w), mode="bilinear", align_corners=False)
        heatmap = heatmap.squeeze().cpu().numpy()
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)

        img_disp = (img_tensor.detach().cpu() * 0.5 + 0.5).clamp(0, 1).permute(1, 2, 0).numpy()
        return img_disp, heatmap

    def plot_attention(self, img_tensor, attn_matrix, query_xy=None, title="Self-Attention"):
        img_disp, heatmap = self.build_attention_overlay(img_tensor, attn_matrix, query_xy=query_xy)

        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
        axes[0].imshow(img_disp)
        axes[0].set_title("Image")

        axes[1].imshow(heatmap, cmap="jet")
        axes[1].set_title("Attention Map")

        axes[2].imshow(img_disp)
        axes[2].imshow(heatmap, cmap="jet", alpha=0.45)
        if query_xy is not None:
            axes[2].scatter([query_xy[1] * 8 + 4], [query_xy[0] * 8 + 4], c="white", s=70, marker="x")
        axes[2].set_title(title)

        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.show()

# Cross Attention 2D XAI
class CrossAttention2d(nn.Module):
    def __init__(self, in_channels, context_dim):
        super().__init__()

        self.in_channels = in_channels
        self.context_dim = context_dim

        inter_channels = max(in_channels // 8, 1)

        self.query = nn.Conv2d(
            in_channels, inter_channels, kernel_size=1
        )

        self.key = nn.Linear(context_dim, inter_channels)
        self.value = nn.Linear(context_dim, in_channels)

        self.output_proj = nn.Conv2d(
            in_channels, in_channels, kernel_size=1
        )

        self.scale = inter_channels ** -0.5
        self.gamma = nn.Parameter(torch.zeros(1))
        self.last_attn = None

    def forward(self, x, context, context_mask=None):
        if x.ndim != 4:
            raise ValueError("x must have shape (B,C,H,W)")

        if context.ndim != 3:
            raise ValueError("context must have shape (B,T,D)")

        B, C, H, W = x.shape
        B_context, T, D = context.shape

        if B != B_context:
            raise ValueError("Batch sizes must match")

        if C != self.in_channels:
            raise ValueError("Unexpected image channel count")

        if D != self.context_dim:
            raise ValueError("Unexpected context dimension")

        if T == 0:
            raise ValueError("Context cannot be empty")

        q = self.query(x).flatten(2).transpose(1, 2)
        k = self.key(context).transpose(1, 2)
        v = self.value(context)

        scores = torch.bmm(q, k) * self.scale

        if context_mask is not None:
            if context_mask.shape != (B, T):
                raise ValueError("context_mask must have shape (B,T)")

            context_mask = context_mask.to(
                device=scores.device,
                dtype=torch.bool
            )

            if not context_mask.any(dim=-1).all():
                raise ValueError("Each sample needs a valid token")

            scores = scores.masked_fill(
                ~context_mask[:, None, :],
                torch.finfo(scores.dtype).min
            )

        attn = F.softmax(scores, dim=-1)
        self.last_attn = attn.detach()

        out = torch.bmm(attn, v)
        out = out.transpose(1, 2).reshape(B, C, H, W)
        out = self.output_proj(out)

        return x + self.gamma * out


# Cross Attention 1D XAI (for MLP / flattened / sequence models)
class CrossAttention1d(nn.Module):
    def __init__(self, in_dim, context_dim):
        super().__init__()

        self.in_dim = in_dim
        self.context_dim = context_dim

        inter_dim = max(in_dim // 8, 1)

        self.query = nn.Linear(in_dim, inter_dim)
        self.key = nn.Linear(context_dim, inter_dim)
        self.value = nn.Linear(context_dim, in_dim)

        self.output_proj = nn.Linear(in_dim, in_dim)

        self.scale = inter_dim ** -0.5
        self.gamma = nn.Parameter(torch.zeros(1))
        self.last_attn = None

    def forward(self, x, context, context_mask=None, attn_mask=None):
        squeezed = x.ndim == 2
        if squeezed:
            x = x.unsqueeze(1)

        if x.ndim != 3:
            raise ValueError("x must have shape (B,N,C) or (B,C)")

        if context.ndim != 3:
            raise ValueError("context must have shape (B,T,D)")

        B, N, C = x.shape
        B_context, T, D = context.shape

        if B != B_context:
            raise ValueError("Batch sizes must match")

        if C != self.in_dim:
            raise ValueError("Unexpected query feature dimension")

        if D != self.context_dim:
            raise ValueError("Unexpected context dimension")

        if T == 0:
            raise ValueError("Context cannot be empty")

        q = self.query(x)
        k = self.key(context)
        v = self.value(context)

        scores = torch.bmm(q, k.transpose(1, 2)) * self.scale

        # keep[b, n, t] == True means query n may attend to context token t
        keep = None

        if context_mask is not None:
            if context_mask.shape != (B, T):
                raise ValueError("context_mask must have shape (B,T)")

            context_mask = context_mask.to(
                device=scores.device,
                dtype=torch.bool
            )

            keep = context_mask[:, None, :].expand(B, N, T)

        if attn_mask is not None:
            attn_mask = attn_mask.to(
                device=scores.device,
                dtype=torch.bool
            )

            if attn_mask.ndim == 2:
                if attn_mask.shape != (N, T):
                    raise ValueError("attn_mask must have shape (N,T) or (B,N,T)")
                attn_mask = attn_mask.unsqueeze(0)
            elif attn_mask.ndim == 3:
                if attn_mask.shape != (B, N, T):
                    raise ValueError("attn_mask must have shape (N,T) or (B,N,T)")
            else:
                raise ValueError("attn_mask must have shape (N,T) or (B,N,T)")

            keep = attn_mask if keep is None else keep & attn_mask

        if keep is not None:
            if not keep.any(dim=-1).all():
                raise ValueError(
                    "Each query position needs at least one valid context token"
                )

            scores = scores.masked_fill(
                ~keep,
                torch.finfo(scores.dtype).min
            )

        attn = F.softmax(scores, dim=-1)
        self.last_attn = attn.detach()

        out = torch.bmm(attn, v)
        out = self.output_proj(out)
        out = x + self.gamma * out

        return out.squeeze(1) if squeezed else out


def visualize_cross_attention(
    attention_module,
    token_labels,
    image_size=None,
    batch_index=0,
    figsize=(12, 5)
):
    attn = attention_module.last_attn

    if attn is None:
        raise RuntimeError("Run forward before visualization")

    if batch_index >= attn.shape[0]:
        raise IndexError("Invalid batch index")

    attn = attn[batch_index]
    num_positions, num_tokens = attn.shape

    if len(token_labels) != num_tokens:
        raise ValueError("Token labels count must match token count")

    if image_size is None:
        side = int(num_positions ** 0.5)

        if side * side != num_positions:
            raise ValueError("Provide image_size=(H,W)")

        H, W = side, side
    else:
        H, W = image_size

        if H * W != num_positions:
            raise ValueError("image_size does not match spatial positions")

    maps = attn.transpose(0, 1).reshape(num_tokens, H, W)

    cols = min(4, num_tokens)
    rows = (num_tokens + cols - 1) // cols

    fig, axes = plt.subplots(
        rows, cols, figsize=figsize, squeeze=False
    )

    for i, ax in enumerate(axes.flat):
        if i < num_tokens:
            heatmap = maps[i]

            ax.imshow(
                heatmap.cpu().numpy(),
                cmap="jet"
            )
            ax.set_title(token_labels[i])
            ax.axis("off")
        else:
            ax.axis("off")

    plt.tight_layout()
    plt.show()

    return maps
    
# =========================================================
# t-SNE XAI Visualization
# =========================================================
class DAAMExplainer:
    def __init__(self, tokenizer=None, aggregate_timesteps: str = "mean"):
        self.tokenizer = tokenizer
        if aggregate_timesteps not in {"mean", "max", "sum"}:
            raise ValueError("aggregate_timesteps must be 'mean', 'max', or 'sum'")
        self.aggregate_timesteps = aggregate_timesteps
        self.recorded_maps: dict[int, dict[str, "torch.Tensor"]] = {}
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
        import numpy as np
        import torch.nn.functional as F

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
                side = int(np.sqrt(q_len))
                if side * side == q_len:
                    spatial = token_attn.view(1, 1, side, side)
                else:
                    h_side = max(1, int(np.floor(np.sqrt(q_len))))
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
            plt.savefig(save_path, dpi=150)
        return fig, axes
