# [PRISM: Transparent Object Synthesis with Generative Models](https://prism-generation-heaven.vercel.app/)

![Course](https://img.shields.io/badge/Cairo%20University-FCAI%20%7C%20AI442-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c?logo=pytorch)
![Diffusers](https://img.shields.io/badge/HuggingFace-Diffusers%20%7C%20PEFT-yellow)

Glass, lenses, prisms and liquids are hard to generate: their look comes from refraction, reflection and
transmission rather than from a surface colour. This project fine-tunes Stable Diffusion 1.5 with LoRA for
transparent objects, compares it with a range of classic generative models, explains the models with XAI
methods, and brings everything together in a web app called **PRISM**.

![Demo of the PRISM app](outputs/demo.gif)

*43-second demo: text to image, DAAM, autoencoders, VAE latent walk, GANs and the Gemini agent. Waiting times are
shortened. [Watch the sharper MP4 version](outputs/demo.mp4).*

Course project for **Generative Adversarial Networks (AI442)**, Faculty of Computers and Artificial
Intelligence, Cairo University (Fall 2026).

* **Supervised by:** Dr. Ghada Dahy
* **Instructed by:** Eng. Seif Gad
* **Team:** Youssef Edris, Mohamed Ehab, Youssef Amgad, Mai Esmail, Mariam Badr

## Contents

[How it works](#how-the-main-model-works) · [Quick start](#quick-start) · [Dataset](#dataset) · [Models](#models) · [Explainability](#explainability) · [Results](#results) ·
[Project structure](#project-structure) · [Notebooks](#notebooks) · [Settings](#settings) · [API](#api) · [Performance](#performance) ·
[Troubleshooting](#troubleshooting)

## How the main model works

![Latent diffusion architecture](outputs/latent_diffusion_architecture.png)

*Latent diffusion architecture. Figure from Rombach et al., [High-Resolution Image Synthesis with Latent Diffusion
Models](https://arxiv.org/abs/2112.10752), CVPR 2022.*

Stable Diffusion works in a small **latent space** instead of on pixels. An encoder compresses the image, a U-Net
removes noise step by step, and a decoder turns the result back into an image. The text prompt guides the U-Net
through **cross-attention**. We train small LoRA matrices on the U-Net's attention layers, and DAAM reads the same
cross-attention to show where each prompt word appears.

## Quick start

You need Python 3.10+, Node.js, and preferably an NVIDIA GPU with at least 4 GB of memory.

**1. Install the Python packages**

```powershell
git clone https://github.com/Mohamed-Ehab-Sabry/transparent-objects-fine-tuned-diffusion-models.git
cd transparent-objects-fine-tuned-diffusion-models
python -m venv .venv
.venv\Scripts\Activate.ps1
```

With an NVIDIA GPU on Windows, install the CUDA build of PyTorch first, using the command from
[pytorch.org](https://pytorch.org/get-started/locally/). Plain `pip` installs the CPU-only version. Then:

```powershell
pip install -r requirements.txt
```

The notebooks need a few more packages: `pip install -r requirements-notebooks.txt`.

**2. Add the weights**

The large weight files are not in Git. Download them from
**[Google Drive](https://drive.google.com/drive/folders/1ANTx0tMDXbhVsfqL1I7a9IGvIjdbxefB)** (about 1 GB) into `Weights/`,
by hand or from the project root with:

```powershell
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1ANTx0tMDXbhVsfqL1I7a9IGvIjdbxefB" -O Weights
```

Three files have another name on Drive. Rename them, or the app shows those models as missing:

```powershell
Rename-Item Weights/direct_model.pt ar_direct.pt
Rename-Item Weights/nade_transparent_objects.pt ar_nade.pt
Rename-Item Weights/vae_transparent_objects.pt vae.pt
```

The app uses these files:

| File or folder | Model |
| :--- | :--- |
| `lora_epoch_12/` | Fine-tuned diffusion (LoRA) |
| `sd15/` | Stable Diffusion 1.5 base. It is not on Drive: the app downloads it from Hugging Face on first use |
| `vanilla_gan.pt`, `latent_space_walk_gan.pt` | Vanilla GAN, Latent Walk GAN |
| `cgan_model_epoch_250.pt`, `bigan_model_epoch_251.pt` | Conditional GAN, BiGAN |
| `vanilla_ae.pt`, `stacked_autoencoder.pt`, `vae.pt` | Vanilla, stacked and variational autoencoders |
| `denoising_ae_gans.pt`, `sparse_ae_gans.pt`, `contractive_ae_gans.pt` | Denoising, sparse and contractive autoencoders |
| `ar_direct.pt`, `ar_fvsbn.pt`, `ar_nade.pt` | Autoregressive models |

A missing file only disables its own model.

**3. Start the backend**

```powershell
cd GUI/Backend
uvicorn main:app --port 8000
```

**4. Start the frontend** in a second terminal, from the project root

```powershell
cd GUI/frontend
npm install
npm run dev
```

Open the address that Vite prints, normally <http://localhost:5173>.

## Dataset

**Download:** [Gans_project on Kaggle](https://www.kaggle.com/datasets/stud20230480/gans-project) (866 MB) ·
[cleaned captions](https://www.kaggle.com/datasets/stud20230480/datadddd)

We combined two public datasets of transparent objects. Every image has a mask that marks the transparent area.

| Source | Images | What it adds |
| :--- | :--- | :--- |
| [Trans10K](https://arxiv.org/abs/2003.13948) (`t10k`) | 5,534 | Real scenes: doors, windows, shop fronts, cups and bottles, with natural light and reflections |
| [ClearGrasp](https://arxiv.org/abs/1910.02550) (`cg`) | 1,267 | Small clear plastic objects on tables, with clean shapes and sharp edges |

The images come in two versions:

| Folder | Size | Train | Validation | Test | Used for |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `data_128` | 128×128 | 5,781 | 340 | 680 | GANs |
| `data_512` | 512×512, with captions | 983 | 338 | 679 | LoRA fine-tuning of Stable Diffusion |

`data_512` is a subset of `data_128` with the same splits, and no image appears in two splits.

**Captions:** each `data_512` image has a short text such as *"three clear glass flower shaped cookie cutters"*. The
final captions start with the trigger word `ai442_glass`. They are in the second Kaggle dataset, which the
fine-tuning notebook also needs.

**Labels:** `labels.jsonl` gives the class and source of each `data_128` image. Only two classes are present: `prism`
(837 images, all from ClearGrasp) and `other` (5,964). No image is labelled `cup`, `bottle` or `bowl`.

```powershell
pip install kaggle
kaggle datasets download -d stud20230480/gans-project -p data --unzip
```

The images belong to the authors of the two source datasets. Check their terms before using them outside research.

## Models

| Family | Models | Details |
| :--- | :--- | :--- |
| Diffusion | Stable Diffusion 1.5 + LoRA | [diffusion_model](foundational_models/diffusion_model/README.md) |
| GANs | Vanilla, Latent Walk, Conditional, BiGAN, CoGAN | [gans](foundational_models/gans/README.md) |
| Autoencoders | Vanilla, Denoising, Sparse, Contractive, Stacked, VAE | [autoencoders](foundational_models/autoencoders/README.md) |
| Autoregressive | Direct, FVSBN, Gaussian NADE | [autoregressive](foundational_models/autoregressive/README.md) |

All of them can be used without the web app, from the project root:

```python
from foundational_models import VanillaGAN

model = VanillaGAN(latent_dim=100, base_channels=64)
model.load_checkpoint("Weights/vanilla_gan.pt")
images = model.generate(num_samples=4)      # [4, 3, 128, 128], values in [0, 1]
```

CoGAN is trained in `notebooks/cogan.ipynb` on MNIST and is not part of the web app.

## Explainability

All XAI code lives in one package, `main_project/xai/`, shared by the models and the backend.

| Model | Method in the app | What a bright area means |
| :--- | :--- | :--- |
| Fine-tuned diffusion | DAAM | Where the chosen prompt word appears in the image |
| Vanilla GAN, Latent Walk GAN, Conditional GAN, BiGAN | Self-attention effect | Where the image changes when the generator's self-attention is switched off |
| Stacked AE | Self-attention | Which regions the encoder attends to the most |
| VAE | Grad-CAM | Which regions drive the decoder's output the most |
| VAE | Latent dimension walk | What changes when one latent value moves from -3 to +3 |
| Vanilla AE | Cross-attention | Where cross-attention changes the reconstruction. The bars show the attention per part of the latent code |
| Vanilla AE | Input × gradient saliency (the "Grad-CAM" button) | Which pixels affect the latent code the most |
| FVSBN | Cross-attention | Which pixels are predicted differently when cross-attention is switched off. Weights without cross-attention show pixel dependency instead |
| NADE | Integrated Gradients | Which pixels contribute the most to the image's likelihood |

The API also offers occlusion, latent traversal and channel ablation for many of the models. Heat maps are
scaled per image, so compare patterns between images, not brightness.

![Cross-attention report](outputs/cross_attention_report.png)

## Results

These numbers come from the project report and the saved checkpoints. The models were run at different
resolutions and on different data splits, so do not compare numbers across rows of different types.

| Model | Result |
| :--- | :--- |
| Sparse AE | MSE 0.00081, SSIM 0.990 |
| Denoising AE | MSE 0.00118, SSIM 0.982, PSNR 31.4 dB |
| Contractive AE | MSE 0.00127, SSIM 0.984 |
| Stacked AE | MSE 0.00268, SSIM 0.855, PSNR 27.7 dB |
| Vanilla GAN | FID 183.8, KID 0.107 |
| Latent Walk GAN | FID 197.5, KID 0.112 |
| FVSBN with cross-attention | 0.591 bits per dimension (0.624 without) |
| NADE | Test NLL -1022.9 per image |

The autoencoders reconstruct well. The GANs' high FID means their samples are still far from real photos. The
FID / CLIP comparison between the base and the fine-tuned diffusion model has not been done yet.

![Autoencoder results](outputs/sparse%20denoising%20contractive%20results.png)

## Project structure

```text
├── foundational_models/         Model classes, one README per folder
│   ├── autoencoders/
│   ├── autoregressive/
│   ├── diffusion_model/
│   └── gans/
├── main_project/
│   └── xai/                     Explainability methods
├── GUI/
│   ├── Backend/                 main.py (FastAPI server), Agent.py (Gemini agent)
│   └── frontend/                React + TypeScript app
├── notebooks/                   Training and experiment notebooks
├── outputs/                     Figures used in the report
├── Weights/                     Checkpoints (large files are ignored by Git)
├── requirements.txt             Packages for the app
└── requirements-notebooks.txt   Extra packages for the notebooks
```

## Notebooks

The notebooks were written for Kaggle or Colab, so change the dataset paths before running them elsewhere. Those that
download the dataset need a Kaggle token: set `KAGGLE_API_TOKEN` in your environment and never save it in a notebook.

| Notebook | Contents |
| :--- | :--- |
| `diffusion_fine_tuning.ipynb` | LoRA fine-tuning of Stable Diffusion 1.5 |
| `stacked_ae-vanilla_gan-latent_walk_gan.ipynb` | Stacked autoencoder, Vanilla GAN and Latent Walk GAN |
| `conditional_gan.ipynb` | Conditional GAN: 50 more epochs with self-attention, starting from epoch 200. Also has BiGAN code |
| `BiGAN_training.ipynb` | BiGAN training |
| `cogan.ipynb` | CoGAN on MNIST |
| `vae_XAI.ipynb` | VAE training and explainability |
| `nade.ipynb`, `nade_explainable.ipynb` | NADE training and explainability |

## Settings

The backend reads these from a `.env` file in the project root. All of them are optional, except the two Gemini
values if you use the Agent tab. Never commit `.env`: it holds your API key.

| Setting | Default | Meaning |
| :--- | :--- | :--- |
| `CKPT_DIR` | `Weights/` | Folder with the checkpoints |
| `CKPT_<NAME>` | | Another file for one model, e.g. `CKPT_CGAN` or `CKPT_AR_FVSBN` |
| `SAVE_DIR` | `generated_images/` | Where images are written when a request sets `save=true` |
| `PRELOAD_DIFFUSION` | `0` | `1` loads diffusion at startup instead of on first use |
| `DIFFUSION_STEPS` | `20` | Denoising steps. More is slower |
| `DIFFUSION_GUIDANCE` | `7.5` | How closely the image follows the prompt |
| `DIFFUSION_OFFLOAD` | `0` | `1` uses less GPU memory but more RAM, and is slower |
| `DIFFUSION_BASE` | `Weights/sd15` | Another Stable Diffusion 1.5 folder or Hugging Face id |
| `CORS_ORIGINS` | local dev ports | Web addresses allowed to call the API, separated by commas |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | | Required by the Agent tab |
| `GEMINI_FALLBACK_MODEL` | | Other models for the Agent tab, separated by commas. Used in order when a model is overloaded or out of quota |

## API

Interactive documentation is at <http://127.0.0.1:8000/docs> while the backend is running.

| Route | Purpose |
| :--- | :--- |
| `GET /health`, `GET /models` | Server and model status |
| `POST /generate` | Run one model |
| `POST /explain` | Run an XAI method |
| `POST /compare` | Run one model per family with the same inputs |
| `POST /agent/run` | Let the Gemini agent pick, run and rate models |
| `POST /models/{name}/generate`, `/walk`, `/reconstruct` | Direct access to one model |

```powershell
curl.exe "http://127.0.0.1:8000/models/ar_nade/generate?response_format=grid" -H "Content-Type: application/json" -d "{}" -o nade.png
```

## Performance

Measured through the API on an RTX 3050 Laptop GPU (4 GB):

| Task | Time |
| :--- | :--- |
| Diffusion image, 512×512, 20 steps | 3.6 s |
| DAAM map for an image that was just generated | under 0.1 s |
| GAN, autoencoder or VAE image | 10-30 ms |
| FVSBN / NADE image | about 500 / 100 ms |

Diffusion and the small models use separate locks, so the small ones keep working while an image is being
generated. The autoregressive models run on the CPU on purpose: they work pixel by pixel, which is faster there.

## Troubleshooting

| Problem | Fix |
| :--- | :--- |
| Diffusion takes minutes | PyTorch is probably CPU-only. `python -c "import torch; print(torch.cuda.is_available())"` must print `True` |
| "CUDA out of memory" | Close other programs that use the GPU, or set `DIFFUSION_OFFLOAD=1` |
| A model shows as missing | Its file is not in `Weights/`. `GET /models` shows the expected path |
| A model shows an error after changing its weights | The file does not match the class. The `error` field in `GET /models` says why |
| The frontend says the backend is offline | Start the backend on port 8000, or set `VITE_API_BASE` in `GUI/frontend/.env` |

## Contributing

Work on a branch and open a pull request into `main`. Keep datasets, weights and `.env` out of Git.

## License and credits

The code is released under the [MIT License](LICENSE). Stable Diffusion 1.5 and models made from it, including the LoRA
weights, are covered by the [CreativeML Open RAIL-M license](https://huggingface.co/spaces/CompVis/stable-diffusion-license),
which restricts some uses. The architecture figure belongs to its authors and is shown with attribution.
