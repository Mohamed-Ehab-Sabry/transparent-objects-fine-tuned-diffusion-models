# Autoencoders

An autoencoder squeezes an image into a small code with an **encoder** and rebuilds the image with a **decoder**.
Each variant adds something that makes the code more useful.

| Class | File | Idea | Checkpoint input |
| :--- | :--- | :--- | :--- |
| `Autoencoder` | [vanilla_ae.py](vanilla_ae.py) | Fully connected, with optional cross-attention in the decoder | 1×128×128, [0, 1] |
| `DenoisingAutoencoder` | [denoising_ae.py](denoising_ae.py) | Gets a noisy image, must rebuild the clean one | 3×128×128, [0, 1] |
| `SparseAutoencoder` | [sparse_ae.py](sparse_ae.py) | Penalises large codes, so few units are active | 3×128×128, [0, 1] |
| `ContractiveAutoencoder` | [contractive_ae.py](contractive_ae.py) | Penalises codes that react strongly to small input changes | 3×128×128, [0, 1] |
| `StackedAutoencoder` | [stacked_ae.py](stacked_ae.py) | Deeper network with self-attention | 3×128×128, [-1, 1] |
| `ConvVAE` | [vae.py](vae.py) | Learns a distribution of codes, so it can also create new images | 3×128×128, [0, 1] |

The denoising, sparse and contractive models share their network, training loop and checkpoint code in
[conv_ae.py](conv_ae.py).

## Usage

```python
import torch
from foundational_models import DenoisingAutoencoder

model = DenoisingAutoencoder(device="cpu")
model.load_checkpoint("Weights/denoising_ae_gans.pt")

images = torch.rand(2, 3, 128, 128)                    # replace with real images in [0, 1]
restored = model.reconstruct(images, add_noise=True)   # adds noise, then removes it
```

Create new images with the VAE:

```python
import torch
from foundational_models.autoencoders.vae import load_vae_checkpoint

vae, info = load_vae_checkpoint("Weights/vae.pt", device="cpu")
with torch.no_grad():
    images = vae.decode(torch.randn(4, vae.latent_dim))
```

## Training

The denoising, sparse, contractive and stacked models have `fit(dataloader, epochs)`, which returns the loss history.
`Autoencoder` has `train_step(batch)`. The VAE is trained in `notebooks/vae_XAI.ipynb`.

**Contractive autoencoder:** the penalty is now a correct random estimate of the squared Jacobian norm. It is much
larger than the formula used for the saved checkpoint, so try a lower `contractive_lambda` than the default `1e-4`
when you retrain.

## Results

| Model | MSE | SSIM | PSNR | Epochs |
| :--- | :--- | :--- | :--- | :--- |
| Sparse | 0.00081 | 0.990 | not measured | 50 |
| Denoising | 0.00118 | 0.982 | 31.4 dB | 50 |
| Contractive | 0.00127 | 0.984 | not measured | 50 |
| Stacked | 0.00268 | 0.855 | 27.7 dB | 60 |

The stacked model uses a different input range and evaluation, so its row is not directly comparable. The VAE's
test loss is 29,820.7 per image (reconstruction 29,599.9, KL 220.8).

![Reconstructions and training curves](../../outputs/sparse%20denoising%20contractive%20results.png)

## Explainability

* **Stacked:** self-attention map from the encoder.
* **VAE:** Grad-CAM on the decoder, and a walk along one latent dimension. `vae.py` also has Integrated Gradients,
  latent activity plots and `run_xai_report()` for a full report on a dataset.
* **Vanilla:** the decoder splits the latent code into 8 tokens and attends to them. The app shows the attention per
  token as bars, and highlights where cross-attention changes the reconstruction. The "Grad-CAM" button shows input ×
  gradient saliency instead, because this model has no convolutions.
* **Denoising, sparse, contractive:** no button in the app, but the API supports `grad_cam` and
  `input_perturbation` for them.
