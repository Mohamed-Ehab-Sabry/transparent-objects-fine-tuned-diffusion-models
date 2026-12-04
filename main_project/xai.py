import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import torch.nn.functional as F

# =========================================================
# Self Attention 2D XAI
# =========================================================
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
        """
        img_tensor: (3, 128, 128) normalized in [-1, 1]
        attn_matrix: (256, 256) tensor from module.attn.last_attn[i]
        query_xy: tuple (y, x) in 0..15 for a specific spot, or None for global attention
        """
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