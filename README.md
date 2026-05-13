# Cloud Removal from Satellite Images with LaMa Inpainting

This project removes clouds (or any other unwanted region) from satellite images using the **LaMa** (Large Mask Inpainting with Fourier Convolutions) network. The region to inpaint is defined by a binary mask, which you can draw interactively or supply as a file.

Two masking approaches are available:

- **Manual (primary):** Draw the mask directly on the image using the interactive notebook in `colab/`, then run LaMa. Works for one image at a time; no extra model needed.
- **Automated (optional):** Use the pre-trained U-Net to segment cloud pixels automatically and use that mask as input to LaMa. Useful for batch processing.

Based on the LaMa paper:
> *Resolution-robust Large Mask Inpainting with Fourier Convolutions* — Suvorov et al., WACV 2022  
> GitHub: https://github.com/advimman/lama

---

## Table of Contents

- [How It Works](#how-it-works)
- [Installation](#installation)
- [Mask Format](#mask-format)
- [Primary Workflow: Manual Mask + LaMa](#primary-workflow-manual-mask--lama)
  - [Option A — Interactive notebook](#option-a--interactive-notebook)
  - [Option B — CLI with a pre-made mask](#option-b--cli-with-a-pre-made-mask)
- [Training LaMa on Satellite Data](#training-lama-on-satellite-data)
- [Optional: Automated Cloud Masking with U-Net](#optional-automated-cloud-masking-with-u-net)
- [Project Structure](#project-structure)
- [References](#references)

---

## How It Works

```
Input satellite image  +  Binary mask (white = region to remove)
                                │
                                ▼
                       [LaMa inpainting]
                          (Fourier Conv)
                                │
                                ▼
                     Cloud-free output image
```

LaMa uses Fourier convolution-based inpainting, which generalises well to large, irregular masks — making it well-suited for cloud cover removal.

---

## Installation

One conda environment covers all scripts. A second environment is only needed for the optional U-Net stage.

### LaMa environment (required for all workflows)

```bash
conda create -n cloud-lama python=3.8
conda activate cloud-lama

pip install torch==1.9.0 torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu111
pip install hydra-core omegaconf kornia==0.5.0 webdataset==0.1 packaging joblib \
            numpy scipy scikit-image tqdm easydict scikit-learn opencv-python \
            tabulate pyyaml

# Fix OpenCV headless conflict (required by LaMa)
pip uninstall opencv-python-headless -y
pip install opencv-python-headless==4.1.2.30
```

### U-Net environment (only for the optional automated masking)

```bash
conda create -n cloud-unet python=3.8
conda activate cloud-unet
pip install tensorflow==2.6.0 keras opencv-python Pillow numpy natsort
```

---

## Mask Format

A mask is a grayscale PNG of the same spatial size as the input image:

- **White pixels (255):** region to inpaint (cloud, shadow, artefact)
- **Black pixels (0):** region to preserve

Mask filename must match the image with a `_mask` suffix in the same folder:

```
data_for_prediction/
├── scene_001.png           # input image
└── scene_001_mask.png      # corresponding mask (white = region to fill)
```

---

## Primary Workflow: Manual Mask + LaMa

### Option A — Interactive notebook

`colab/LaMa_inpainting.ipynb` lets you paint the cloud region directly on the image using a red brush tool, then automatically runs LaMa inpainting.

> **Requires:** Google Colab, or a local Jupyter server (the drawing tool relies on browser canvas + JavaScript via `google.colab.output`).

**Steps:**

1. Open `colab/LaMa_inpainting.ipynb` in [Google Colab](https://colab.research.google.com) or Jupyter.
2. **Cell 0** — setup:
   - *Google Colab:* uncomment the Drive mount and `%cd` lines; adjust the path to your project folder.
   - *Local Jupyter:* launch Jupyter from the `cloud_lama/` directory (`cd cloud_lama && jupyter notebook`); leave those lines commented out.
   - Run the cell to install dependencies and load the drawing interface.
3. **Cell 1** — inpainting:
   - Leave `fname = None` to trigger a file upload dialog, or set it to a local path (e.g., `fname = './data_for_prediction/Con_nubes_conv.png'`).
   - Paint over the cloud area with the red brush.
   - Click **Finish**.
   - The cell converts your strokes to a binary mask, displays a preview, and runs LaMa automatically.
   - The inpainted result is displayed and saved to `./output/`.

**Pre-trained checkpoint:** the notebook uses `satellite_model/best.ckpt` (included in the repository).

---

### Option B — CLI with a pre-made mask

If you already have a mask (drawn in QGIS, GIMP, or any raster editor), run inpainting directly.

```bash
conda activate cloud-lama

# Place the image and its mask together:
# data_for_prediction/
#   scene_001.png
#   scene_001_mask.png

PYTHONPATH=. TORCH_HOME=$(pwd) python bin/predict.py \
    model.path=./satellite_model \
    indir=./data_for_prediction \
    outdir=./output \
    model.checkpoint=best.ckpt \
    dataset.img_suffix=.png
```

Results are saved to `./output/` as `.tif` files.

**Other input formats:** set `dataset.img_suffix` to `.jpg` or `.jpeg` accordingly.

A sample image and mask are included in `data_for_prediction/` for a quick test.

---

## Training LaMa on Satellite Data

### Dataset structure

Prepare image–mask pairs. Masks can be real cloud masks or random masks generated automatically (see below).

```
training_data/
├── train/
│   ├── img_001.png            # satellite image chip
│   ├── img_001_mask001.png    # corresponding inpainting mask
│   └── ...
└── val/
    ├── img_101.png
    ├── img_101_mask001.png
    └── ...
```

### Generate random masks for training

LaMa is trained with randomly shaped masks. Generate them from your image chips:

```bash
conda activate cloud-lama

python bin/gen_mask_dataset.py \
    configs/data_gen/random_medium_256.yaml \
    --indir ./training_data/images \
    --outdir ./training_data/train
```

Available mask configs (in `configs/data_gen/`): `random_thin_256`, `random_medium_256`, `random_thick_256`. Use a mix for best generalisation.

### Run training

```bash
conda activate cloud-lama

PYTHONPATH=. python bin/train.py \
    -cn lama-fourier \
    location.data_root_dir=./training_data \
    location.out_root_dir=./experiments \
    trainer.gpus=1
```

Training configs are in `configs/training/`. `lama-fourier` is the recommended configuration — it uses Fourier convolutions and is the architecture in `satellite_model/`. To resume from the included checkpoint, add `model.checkpoint=best.ckpt`.

Training progress is logged to `./experiments/` and can be monitored with TensorBoard:

```bash
tensorboard --logdir ./experiments
```

---

## Optional: Automated Cloud Masking with U-Net

When manual masking is impractical (many images, batch processing), the U-Net can detect cloud pixels automatically.

```
Input satellite image
        │
        ▼
  [U-Net  (TF/Keras)]  ──►  Binary cloud mask
        │
        ▼ (image + mask)
  [LaMa  inpainting]   ──►  Cloud-free image
```

### Step 1 — Generate cloud mask with U-Net

```bash
conda activate cloud-unet

python U-Net/test.py <path/to/satellite_image.png> <path/to/output_masks/>
```

Outputs:
- `<output_masks>/<image_name>.png` — copy of the input image
- `<output_masks>/<image_name>_mask.png` — predicted binary cloud mask (white = cloud)

Pre-trained weights are loaded from `U-Net/mask_model.h5`.

### Step 2 — Inpaint with LaMa

```bash
conda activate cloud-lama

PYTHONPATH=. TORCH_HOME=$(pwd) python bin/predict.py \
    model.path=./satellite_model \
    indir=<path/to/output_masks> \
    outdir=./output \
    model.checkpoint=best.ckpt \
    dataset.img_suffix=.png
```

### Full automated pipeline example

```bash
# Step 1 — predict cloud mask
conda activate cloud-unet
python U-Net/test.py input/scene_001.png masks/

# Step 2 — inpaint
conda activate cloud-lama
PYTHONPATH=. TORCH_HOME=$(pwd) python bin/predict.py \
    model.path=./satellite_model \
    indir=./masks \
    outdir=./output \
    model.checkpoint=best.ckpt \
    dataset.img_suffix=.png
```

---

## Project Structure

```
cloud_lama/
├── colab/
│   └── LaMa_inpainting.ipynb   # Interactive mask-drawing notebook (primary workflow)
├── U-Net/
│   ├── network.py              # U-Net architecture (Keras/TF)
│   ├── test.py                 # Cloud mask prediction script
│   └── mask_model.h5           # Pre-trained U-Net weights
├── bin/
│   ├── predict.py              # LaMa inference
│   ├── train.py                # LaMa training
│   ├── gen_mask_dataset.py     # Random mask generation for training data
│   └── saicinpainting/         # LaMa model source (from advimman/lama)
├── configs/
│   ├── prediction/default.yaml # Inference configuration
│   ├── training/               # Training configurations (lama-fourier, big-lama, …)
│   └── data_gen/               # Mask generation configurations
├── satellite_model/
│   └── best.ckpt               # Pre-trained LaMa checkpoint for satellite imagery
└── data_for_prediction/        # Sample input: image + mask for quick testing
```

---

## Acknowledgements

Developed as part of research at the **Research and Development Centre in Aerospace Technologies** (Centro de Investigación y Desarrollo en Tecnologías Aeroespaciales - CITAE), Colombian Aerospace Force (*Fuerza Aeroespacial Colombiana*).

---

## References

1. Suvorov, R., et al. (2022). *Resolution-robust Large Mask Inpainting with Fourier Convolutions*. WACV 2022. https://arxiv.org/abs/2109.07161  
   GitHub: https://github.com/advimman/lama

2. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015. https://arxiv.org/abs/1505.04597
