# Finetuning Text-to-Image Diffusion Models for Transparent Object Image Synthesis

![Course](https://img.shields.io/badge/Cairo%20University-FCAI%20%7C%20AI442-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c?logo=pytorch)
![Diffusers](https://img.shields.io/badge/HuggingFace-Diffusers%20%7C%20PEFT-yellow)

Official repository for the **Generative Adversarial Networks (AI442)** course project at the **Faculty of Computers and Artificial Intelligence (FCAI), Cairo University** (Fall 2026).

* **Supervised by:** Dr. Ghada Dahy
* **Instructed by:** Eng. Seif Gad
* **Team Members:** Youssef Edris, Mohamed Ehab, Youssef Amgad, Mai Esmail, Mariam Badr

---

## Project Overview

This repository brings together our primary course research project alongside modular PyTorch implementations of 14 foundational generative architectures:

1. **Main Project (`main_project/`):** Parameter-Efficient Fine-Tuning (**LoRA**) of a pre-trained Text-to-Image Latent Diffusion Model to synthesize photorealistic transparent objects (glassware, optical lenses, acrylic prisms, liquid containers, and crystals). The pipeline addresses key optical challenges—refraction, specular highlights, caustics, sharp boundaries, and background preservation—and evaluates performance using **FID**, **CLIP Score**, and **Explainable AI (XAI)** techniques.
2. **Foundational Generative Models (`foundational_models/`):** Clean, self-contained PyTorch implementations of **14 classical and adversarial generative models** spanning Autoregressive estimators, Autoencoders, and GAN variants.

---

## Repository Structure

```text
transparent-objects-fine-tuned-diffusion-models/
├── data/                            # Local datasets (ignored by Git)
├── foundational_models/             # 14 Autoregressive, Autoencoder, and GAN models
│   ├── __init__.py
│   ├── autoregressive/
│   │   ├── direct_method.py
│   │   ├── fvsbn.py
│   │   └── nade.py
│   ├── autoencoders/
│   │   ├── vanilla_ae.py
│   │   ├── sparse_ae.py
│   │   ├── denoising_ae.py
│   │   ├── contractive_ae.py
│   │   ├── stacked_ae.py
│   │   └── vae.py
│   └── gans/
│       ├── vanilla_gan.py
│       ├── conditional_gan.py
│       ├── bigan.py
│       ├── cogan.py
│       └── cyclegan.py
├── main_project/                    # Transparent object T2I diffusion training, evaluation & XAI
│   ├── dataset.py                   # Transparent object image-caption dataset loader
│   ├── train_lora.py                # LoRA fine-tuning pipeline for Latent Diffusion
│   ├── evaluate.py                  # Quantitative evaluation (FID & CLIP Score)
│   └── xai.py                       # Cross-Attention, DAAM & t-SNE/PCA visualizations
├── notebooks/                       # Jupyter notebooks for prototyping & visual experiments
├── outputs/                         # Saved weights, generated samples & XAI plots (ignored by Git)
├── utils/                           # Shared dataloaders, evaluation metrics & plotting helpers
│   ├── __init__.py
│   ├── datasets.py
│   ├── metrics.py
│   └── plots.py
├── train_foundational.py            # Unified CLI entry point for the 14 foundational models
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Quickstart

### 1. Clone & Environment Setup

```powershell
git clone https://github.com/<YOUR_USERNAME>/transparent-objects-fine-tuned-diffusion-models.git
cd transparent-objects-fine-tuned-diffusion-models

python -m venv .venv
.venv\Scripts\Activate.ps1        # On Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Main Project: Transparent Object Synthesis (`main_project/`)

* **LoRA Fine-Tuning (`train_lora.py`):** Adapts cross-attention layers of a pre-trained Latent Diffusion U-Net on transparent object image-caption pairs while preventing catastrophic forgetting.
* **Quantitative Evaluation (`evaluate.py`):** Compares the original pre-trained model against the LoRA fine-tuned model using **Fréchet Inception Distance (FID)** and **CLIP Score**.
* **Explainable AI (`xai.py`):**
  * **Cross-Attention Map Visualization:** Inspects how transparency-related prompt tokens (e.g., *"glass bottle"*, *"refraction"*, *"transparent"*) map to spatial U-Net layers.
  * **DAAM (Diffusion Attentive Attribution Maps):** Tracks pixel attribution across denoising timesteps $t$ to analyze when optical refraction and edge details emerge.
  * **Latent Space Trajectory Inspection:** Visualizes latent representations via **t-SNE / PCA** to verify disentanglement of transparent material features.

```powershell
# Fine-tune the Text-to-Image Diffusion Model with LoRA
python -m main_project.train_lora --data_dir data/transparent_objects --epochs 20 --rank 8

# Evaluate Base vs. Fine-Tuned models (FID & CLIP Score)
python -m main_project.evaluate --checkpoint outputs/lora_weights

# Run XAI visualizations (Cross-Attention, DAAM, and t-SNE/PCA)
python -m main_project.xai --prompt "a transparent crystal prism refracting sunlight on a wooden table"
```

### 3. Foundational Generative Models (`foundational_models/`)

Train and sample any of the 14 foundational models from the unified CLI script:

```powershell
python train_foundational.py --model vae --dataset mnist --epochs 30
python train_foundational.py --model cyclegan --dataset monet2photo --epochs 50
python train_foundational.py --model nade --dataset binarized_mnist --epochs 20
```

---

## Foundational Models Distribution

| Family | Model | File Path | Assigned Owner |
| :--- | :--- | :--- | :--- |
| **Autoregressive** | Direct Method | `foundational_models/autoregressive/direct_method.py` | Person 1 |
| **Autoregressive** | FVSBN | `foundational_models/autoregressive/fvsbn.py` | Person 1 |
| **Autoregressive** | NADE | `foundational_models/autoregressive/nade.py` | Shared / Core |
| **Autoencoders** | Vanilla Autoencoder | `foundational_models/autoencoders/vanilla_ae.py` | Person 1 / Core |
| **Autoencoders** | Sparse Autoencoder | `foundational_models/autoencoders/sparse_ae.py` | Person 2 |
| **Autoencoders** | Denoising Autoencoder | `foundational_models/autoencoders/denoising_ae.py` | Person 2 |
| **Autoencoders** | Contractive Autoencoder | `foundational_models/autoencoders/contractive_ae.py` | Person 2 |
| **Autoencoders** | Stacked Autoencoder | `foundational_models/autoencoders/stacked_ae.py` | Person 3 |
| **Autoencoders** | Variational Autoencoder (VAE) | `foundational_models/autoencoders/vae.py` | Shared / Core |
| **GANs** | Vanilla GAN | `foundational_models/gans/vanilla_gan.py` | Person 3 |
| **GANs** | Conditional GAN (cGAN) | `foundational_models/gans/conditional_gan.py` | Person 4 |
| **GANs** | BiGAN | `foundational_models/gans/bigan.py` | Person 4 |
| **GANs** | CoGAN | `foundational_models/gans/cogan.py` | Person 5 |
| **GANs** | CycleGAN | `foundational_models/gans/cyclegan.py` | Person 5 |

---

## Team Git Workflow

1. **Feature Branches:** Never push directly to `main`. Create a dedicated branch per model or feature:
   ```powershell
   git checkout -b feat/<model_or_feature_name>
   ```
2. **Keep Data & Artifacts Local:** Place datasets in `data/` and checkpoints/plots in `outputs/` (both are ignored by `.gitignore`). Use `notebooks/` for exploratory experiments before moving clean code into `main_project/` or `foundational_models/`.
3. **Pull Requests:** Open a Pull Request into `main` once your implementation runs end-to-end without errors.