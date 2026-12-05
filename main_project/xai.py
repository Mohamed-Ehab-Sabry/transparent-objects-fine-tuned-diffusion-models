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

