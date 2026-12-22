"""
main_project.xai - the project's single explainability package, shared by the model classes,
the notebooks and the API (GUI/Backend/main.py).

    attention        SelfAttention2d / CrossAttention2d / CrossAttention1d layers that record their
                     attention (`last_attn`), plus plotting helpers
    daam             DAAMExplainer: per-word attribution maps recorded from a diffusion U-Net
    grad_cam         gradcam() for convolutional models, saliency() for fully connected encoders
    autoregressive   pixel-dependency, likelihood-occlusion and integrated-gradients maps
                     (Direct, FVSBN, NADE)

Nothing in here depends on FastAPI. matplotlib is imported only when something is plotted.
"""
from . import autoregressive, grad_cam
from .attention import (
    CrossAttention1d,
    CrossAttention2d,
    SelfAttention2d,
    visualize_cross_attention,
)
from .daam import DAAMExplainer

__all__ = [
    "CrossAttention1d",
    "CrossAttention2d",
    "DAAMExplainer",
    "SelfAttention2d",
    "autoregressive",
    "grad_cam",
    "visualize_cross_attention",
]
