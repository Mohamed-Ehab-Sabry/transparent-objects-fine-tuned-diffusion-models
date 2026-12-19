"""
XAI/ - explainability methods used by the API's POST /explain endpoint.

Put this whole folder next to api.py (e.g. GUI/Backend/XAI/).

    XAI.grad_cam        Grad-CAM for discriminators / encoders / generators,
                        and input-gradient saliency for MLP (non-convolutional) encoders
    XAI.autoregressive  pixel-dependency maps and likelihood-occlusion maps for
                        autoregressive models (Direct, FVSBN, NADE)

Every function returns a heat map tensor [H, W] on the CPU plus an info dict. The API turns the
heat map into a transparent PNG overlay, so nothing in here depends on FastAPI.
(Diffusion explainability - cross-attention maps, prompt occlusion, channel ablation - lives in
diffusion_ft.py because it needs the Stable Diffusion pipeline.)
"""
from . import autoregressive, grad_cam  # noqa: F401

__all__ = ["autoregressive", "grad_cam"]
