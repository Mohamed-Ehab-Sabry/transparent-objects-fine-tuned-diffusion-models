# GANs

In a GAN, a **generator** turns random noise into images while a **discriminator** learns to tell them from real
ones. Each network improves by competing with the other.

| Class | File | Idea | Output |
| :--- | :--- | :--- | :--- |
| `VanillaGAN` | [vanilla_gan.py](vanilla_gan.py) | Convolutional GAN with self-attention | 3×128×128 |
| `LatentWalkGAN` | [latent_walk_gan.py](latent_walk_gan.py) | Adds a smoothness loss, so similar noise gives similar images | 3×128×128 |
| `cGAN` | [conditional_gan.py](conditional_gan.py) | You choose the class: cup, bottle, bowl, prism or other | 3×128×128 |
| `BiGAN` | [bigan.py](bigan.py) | Also learns an encoder, from image back to noise | 3×128×128 |
| `CoupledGenerator` | [cogan.py](cogan.py) | CoGAN: two linked images from the same noise (MNIST) | two 1×28×28 |

`VanillaGAN` and `LatentWalkGAN` share their networks and training loop in [dcgan.py](dcgan.py).

## Usage

```python
import torch
from foundational_models import LatentWalkGAN, cGAN

walk_gan = LatentWalkGAN(latent_dim=100, base_channels=32)
walk_gan.load_checkpoint("Weights/latent_space_walk_gan.pt")
images = walk_gan.generate(num_samples=4)     # values in [0, 1]
frames = walk_gan.walk(steps=8)               # smooth change between two random images

cgan = cGAN(num_classes=5, latent_dim=128, hidden_dim=64)
checkpoint = torch.load("Weights/cgan_model_epoch_250.pt", map_location=cgan.device, weights_only=True)
cgan.load_state_dict(checkpoint["model_state_dict"])
cups = cgan.generate(torch.tensor([0, 0]))    # class 0 = cup, values in [-1, 1]
```

## Training

Images must be scaled to [-1, 1], because the generators end in `tanh`.

* `VanillaGAN`, `LatentWalkGAN`: `fit(dataloader, epochs)` trains and returns the loss history.
* `BiGAN`: `fit(...)` also saves sample images and checkpoints. Set `save_dir`: the default is a Kaggle folder.
* `cGAN`: call `train_step(images, labels)` for each batch. The checkpoint was trained in
  `notebooks/conditional_gan.ipynb` on 5,781 images: self-attention was added at epoch 200, then 50 more epochs.
* CoGAN: the training loop is in `notebooks/cogan.ipynb`.

The first two label real images 0.9 instead of 1 and add a little noise to the discriminator's input, which keeps
the discriminator from winning too easily.

**Limit of the Conditional GAN:** the training images are only labelled `prism` or `other`. The model never saw an
example of `cup`, `bottle` or `bowl`, so choosing those classes does not give a real cup, bottle or bowl.

## Results

| Model | FID | KID | Epochs |
| :--- | :--- | :--- | :--- |
| Vanilla GAN | 183.8 | 0.107 | 60 |
| Latent Walk GAN | 197.5 | 0.112 | 60 |

Lower is better. These values are high: the samples have glass-like colours and edges but rarely form a clear
object. The smoothness loss did not improve FID.

![Stacked autoencoder and GAN report](../../outputs/youssef-amgad_model_evaluation_report.png)

## Explainability

All four image GANs use self-attention, which lets distant parts of an image influence each other.

For all four, the app generates the same image with the generator's attention on and off and highlights what
changed. Plain attention maps were not useful for these checkpoints:

* **Vanilla and Latent Walk GAN:** most of the attention falls on one or two cells of a 16×16 grid, so the map is
  only a dot.
* **Conditional GAN and BiGAN:** on many images the attention is spread almost evenly over a 32×32 grid, so the map
  mostly shows stripes or a grid pattern.
