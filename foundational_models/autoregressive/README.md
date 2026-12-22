# Autoregressive models

These models create an image one pixel at a time. FVSBN and NADE predict each pixel from the pixels before it; the
direct model is the simple baseline that ignores them. All three give an exact likelihood, a number for how
probable an image is, which GANs cannot do.

| Class | File | How a pixel is predicted | Checkpoint image |
| :--- | :--- | :--- | :--- |
| `DirectModel` | [direct_method.py](direct_method.py) | Every pixel is independent | 1×128×128, black and white |
| `FVSBN` | [fvsbn.py](fvsbn.py) | Logistic regression on the earlier pixels, with optional cross-attention | 1×16×16, black and white |
| `GaussianNADE` | [nade.py](nade.py) | A shared hidden layer predicts a mean and a spread | 3×16×16, colour |

## Usage

```python
import torch
from foundational_models import FVSBN
from foundational_models.autoregressive.nade import load_nade_checkpoint

nade, info = load_nade_checkpoint("Weights/ar_nade.pt", device="cpu")
flat = nade.sample(4, device="cpu")                         # [4, 768], values in [0, 1]
images = flat.view(4, 16, 16, 3).permute(0, 3, 1, 2)        # to [4, 3, 16, 16]

state = torch.load("Weights/ar_fvsbn.pt", map_location="cpu", weights_only=True)["model_state_dict"]
fvsbn = FVSBN((1, 16, 16), use_cross_attn="query_embed" in state)
fvsbn.load_state_dict(state)
samples = fvsbn.generate(4)                                 # [4, 1, 16, 16], values 0 or 1
```

**NADE stores pixels as height, width, colour.** Reshape to `16, 16, 3` as above. Using `3, 16, 16` directly
scrambles the image.

## Training

`DirectModel` and `FVSBN` have `train_step(batch)` and expect pixels that are 0 or 1. NADE is trained in
`notebooks/nade.ipynb`.

To train FVSBN on a GPU, pass the device: `FVSBN((1, 16, 16), device="cuda")`.

## Results

| Model | Test result | Epochs |
| :--- | :--- | :--- |
| Direct | 0.999 bits per dimension | 100 |
| FVSBN, saved checkpoint without cross-attention | 0.355 bits per dimension | 100 |
| NADE | NLL -1022.9 per image | not recorded |

Lower is better. The direct model stays near 1 bit per pixel, which is no better than guessing, because it cannot
learn shapes. NADE models continuous values, so its likelihood can be negative and cannot be compared with the
others. In a separate comparison from the project report, cross-attention improved FVSBN from 0.624 to 0.591 bits
per dimension.

![FVSBN samples](../../outputs/fvsbn_samples.png)

## Explainability

* **FVSBN:** a pixel dependency map shows how strongly the prediction relies on each earlier pixel. The app labels
  it "Cross-Attention", but it is calculated from gradients and works with or without cross-attention.
* **NADE:** Integrated Gradients shows which pixels contribute the most to the image's likelihood. `nade.py` also
  has per-pixel explanations and a faithfulness test.
* **Direct:** pixels do not depend on each other, so there is nothing to explain.

The web app runs these models on the CPU, where pixel-by-pixel sampling is 2-5 times faster than on a GPU.
