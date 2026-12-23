# Fine-tuned diffusion model

Text-to-image generation with Stable Diffusion 1.5, adapted to transparent objects with LoRA. This is the main
model of the project. The class is `FineTunedDiffusion` in [diffusion.py](diffusion.py).

## How it works

Stable Diffusion starts from random noise in a small latent space and removes the noise step by step, guided by
the text prompt. LoRA adds small trainable matrices to the attention layers while the original weights stay
frozen, so the model learns glass and liquids without forgetting everything else. The LoRA weights are merged
into the U-Net when the model loads, so they cost nothing at generation time.

| Setting | Value |
| :--- | :--- |
| Base model | Stable Diffusion 1.5 |
| LoRA rank / alpha / dropout | 16 / 16 / 0.05 |
| Adapted layers | Attention projections: `to_q`, `to_k`, `to_v`, `to_out.0` |
| Checkpoint | `Weights/lora_epoch_12` |
| Trigger word | `ai442_glass`, added to the prompt automatically |
| Sampler | DPM-Solver multistep, 20 steps, guidance 7.5 |
| Output | 512×512 |

## Usage

```python
from foundational_models import FineTunedDiffusion

model = FineTunedDiffusion(lora_path="Weights/lora_epoch_12", base_model_id="Weights/sd15",
                           local_files_only=True)
image = model.generate("a clear glass bottle on a wooden table", seed=42)[0]
image.save("bottle.png")
```

The same prompt, seed and settings always give the same image. For several images, image `i` uses `seed + i`.

## Explainability

| Method | Question it answers |
| :--- | :--- |
| `cross_attention_map(prompt, word)` | Where is this word in the image? (DAAM) |
| `prompt_occlusion(prompt)` | Which words change the image the most when they are removed? |
| `channel_ablation_map(prompt)` | What changes when the most active U-Net channels are muted? |

`generate()` records the attention of single images, and the last 8 runs are kept. DAAM is therefore instant for
an image that was just generated. The other two methods generate new images, so they take several seconds.

## Speed and memory

On an RTX 3050 Laptop GPU (4 GB), one image takes 3.6 s and PyTorch reserves about 2.8 GB. Pictures at 20 steps
look almost the same as at 25; at 15 steps the shapes start to change. With less GPU memory, pass
`offload=True`: it is slower and needs more RAM.
