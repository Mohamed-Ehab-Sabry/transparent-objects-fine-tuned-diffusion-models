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



# =========================================================
# t-SNE XAI Visualization
# =========================================================

class TSNEExplainer:
    """
    General t-SNE visualization class.

    Receives features extracted from any model,
    reduces them to 2D, and visualizes the result.
    """

    def __init__(
        self,
        perplexity=30,
        random_state=42,
        learning_rate="auto"
    ):
        self.perplexity = perplexity
        self.random_state = random_state
        self.learning_rate = learning_rate
        self.embedding_ = None

    def fit_transform(self, features):
        """
        Convert model features into a 2D t-SNE embedding.

        Args:
            features: Tensor or NumPy array.
                       Shape: (samples, features)

        Returns:
            2D NumPy array: (samples, 2)
        """
        import numpy as np
        from sklearn.manifold import TSNE

        # Convert PyTorch tensors to NumPy
        if hasattr(features, "detach"):
            features = features.detach().cpu().numpy()
        else:
            features = np.asarray(features)

        # Flatten feature maps while preserving the sample dimension
        if features.ndim < 2:
            raise ValueError(
                "Features must contain a sample dimension "
                "and a feature dimension."
            )

        if features.ndim > 2:
            features = features.reshape(features.shape[0], -1)

        if features.shape[0] < 2:
            raise ValueError("t-SNE requires at least 2 samples.")

        if not np.isfinite(features).all():
            raise ValueError("Features contain NaN or infinite values.")

        # Perplexity must be smaller than the number of samples
        effective_perplexity = min(
            self.perplexity,
            features.shape[0] - 1
        )

        if effective_perplexity <= 0:
            raise ValueError("Perplexity must be greater than zero.")

        tsne = TSNE(
            n_components=2,
            perplexity=effective_perplexity,
            random_state=self.random_state,
            learning_rate=self.learning_rate,
            init="pca"
        )

        self.embedding_ = tsne.fit_transform(features)

        return self.embedding_

    def plot(
        self,
        embeddings=None,
        labels=None,
        title="t-SNE Feature Visualization",
        save_path=None
    ):
        """
        Plot the 2D t-SNE embedding.

        Args:
            embeddings: Output of fit_transform().
            labels: Optional labels for coloring the samples.
            title: Plot title.
            save_path: Optional path to save the plot.

        Returns:
            fig, ax
        """
        import numpy as np
        import matplotlib.pyplot as plt
        import os

        if embeddings is None:
            embeddings = self.embedding_

        if embeddings is None:
            raise ValueError(
                "Run fit_transform() before plotting."
            )

        embeddings = np.asarray(embeddings)

        if embeddings.ndim != 2 or embeddings.shape[1] != 2:
            raise ValueError("Embeddings must have shape (samples, 2).")

        fig, ax = plt.subplots(figsize=(8, 6))

        if labels is None:
            ax.scatter(
                embeddings[:, 0],
                embeddings[:, 1],
                alpha=0.7
            )
        else:
            if hasattr(labels, "detach"):
                labels = labels.detach().cpu().numpy()

            labels = np.asarray(labels).reshape(-1)

            if len(labels) != len(embeddings):
                raise ValueError(
                    "The number of labels must match the number of samples."
                )

            for label in np.unique(labels):
                mask = labels == label

                ax.scatter(
                    embeddings[mask, 0],
                    embeddings[mask, 1],
                    label=str(label),
                    alpha=0.7
                )

            ax.legend(title="Labels")

        ax.set_title(title)
        ax.set_xlabel("t-SNE Component 1")
        ax.set_ylabel("t-SNE Component 2")
        ax.grid(alpha=0.2)

        if save_path is not None:
            folder = os.path.dirname(save_path)
            if folder:
                os.makedirs(folder, exist_ok=True)

            fig.savefig(save_path, dpi=300, bbox_inches="tight")

        return fig, ax

    def save(self, embeddings=None, output_path="tsne_embeddings.csv"):
        """
        Save the 2D embeddings as a CSV file.
        """
        import numpy as np
        import os

        if embeddings is None:
            embeddings = self.embedding_

        if embeddings is None:
            raise ValueError(
                "Run fit_transform() before saving."
            )

        embeddings = np.asarray(embeddings)

        folder = os.path.dirname(output_path)
        if folder:
            os.makedirs(folder, exist_ok=True)

        np.savetxt(
            output_path,
            embeddings,
            delimiter=",",
            header="tsne_1,tsne_2",
            comments=""
        )

        return output_path
