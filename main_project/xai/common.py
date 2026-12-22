"""Small helpers shared by the XAI modules."""
from __future__ import annotations

import torch


def first_tensor(out) -> torch.Tensor:
    """Models sometimes return (output, extra...) or a dict; take the first tensor."""
    if isinstance(out, torch.Tensor):
        return out
    values = out.values() if isinstance(out, dict) else out
    if isinstance(values, (tuple, list)) or hasattr(values, "__iter__"):
        for item in values:
            if isinstance(item, torch.Tensor):
                return item
    raise TypeError("The model output does not contain a tensor.")
