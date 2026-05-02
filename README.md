# 🔍 DeepScan — Automated Structural Crack Detection

**Team:** Deepankar Hiwarale · Chinmay Krishna Deepak · Varad Padhye · Avinav Shekhar  
**Course project | IIT Bombay**

---

## Overview

DeepScan is a Transfer Learning-based binary classifier that detects structural
cracks in concrete surfaces (bridges, buildings, pavements). It adds:

- **Modern backbones** — ResNet-50, EfficientNet-B0/B3 (pre-trained on ImageNet)
- **Grad-CAM explanations** — Heatmap overlays that show *where* the model is
  looking, making results interpretable for structural engineers
- **Full evaluation suite** — Accuracy, F1, Precision, Recall, Confusion Matrix,
  ROC / PR curves, and inference speed benchmarks

---

## Project Structure

```
deepscan/
├── config.py          ← All hyperparameters & paths
├── dataset.py         ← DataLoaders + augmentation
├── model.py           ← ResNet50 / EfficientNet builder
├── train.py           ← Training loop + checkpointing
├── evaluate.py        ← Metrics, confusion matrix, ROC/PR
├── gradcam.py         ← Grad-CAM engine + visualisation
├── infer.py           ← Inference CLI (single image / folder)
├── main.py            ← Full pipeline orchestrator
├── requirements.txt
└── data/
    ├── train/
    │   ├── crack/
    │   └── no_crack/
    ├── val/
    │   ├── crack/
    │   └── no_crack/
    └── test/
        ├── crack/
        └── no_crack/
```

---

## Dataset Setup (SDNET2018)

1. Download SDNET2018 from https://digitalcommons.usu.edu/all_datasets/48/
2. Organise images into the folder structure above
3. Recommended split: **70% train · 15% val · 15% test**

---

## Installation

```bash
# 1. Clone / copy project files
cd deepscan

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Full pipeline (train → eval → Grad-CAM)
```bash
python main.py
```

### Train only
```bash
python main.py --mode train --backbone resnet50 --epochs 10 --batch 32 --lr 1e-4
```

### Evaluate a saved checkpoint
```bash
python main.py --mode eval --ckpt checkpoints/best_model.pth
```

### Grad-CAM visualisation
```bash
python main.py --mode gradcam --img_dir data/test/crack/ --n_gradcam 12
```

### Inference — single image
```bash
python infer.py --img path/to/image.jpg --gradcam
```

### Inference — batch folder
```bash
python infer.py --dir data/test/ --out predictions.json
```

---

## Config Reference (`config.py`)

| Parameter         | Default        | Description                              |
|-------------------|----------------|------------------------------------------|
| `BACKBONE`        | `resnet50`     | Model architecture                       |
| `IMG_SIZE`        | `224`          | Input resolution                         |
| `BATCH_SIZE`      | `32`           | Training batch size                      |
| `NUM_EPOCHS`      | `30`           | Total training epochs                    |
| `LR`              | `1e-4`         | Adam learning rate                       |
| `THRESHOLD`       | `0.5`          | Crack probability threshold              |
| `FREEZE_BACKBONE` | `False`        | Freeze conv layers (head-only training)  |
| `GRADCAM_LAYER`   | `layer4`       | Target layer for Grad-CAM                |

---

## Outputs

After training, the `results/` directory contains:

| File                    | Description                                |
|-------------------------|--------------------------------------------|
| `training_curves.png`   | Loss & accuracy over epochs                |
| `confusion_matrix.png`  | Test-set confusion matrix                  |
| `roc_pr_curves.png`     | ROC and Precision-Recall curves            |
| `history.json`          | Raw training metrics                       |
| `gradcam_*.png`         | Grad-CAM overlay images                    |

---

## Success Criteria

| Metric             | Target      |
|--------------------|-------------|
| Accuracy           | > 90%       |
| F1-Score           | > 0.90      |
| Inference speed    | < 10 ms/img (GPU) |

---

## Architecture Summary

```
Input (224×224×3)
    ↓
ResNet-50 backbone/EfficientNet (ImageNet pre-trained)
    ↓  layer4/last conv layer  ← Grad-CAM hook
Global Average Pooling
    ↓
Dropout(0.4) → Linear(2048→256) → ReLU → Dropout(0.3) → Linear(256→1) → Sigmoid
    ↓
P(crack) ∈ [0, 1]
```
