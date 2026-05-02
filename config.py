"""
DeepScan Configuration
======================
Central config for all hyperparameters, paths, and settings.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")          # root dataset directory
TRAIN_DIR   = os.path.join(DATA_DIR, "train")         # expects: train/crack/, train/no_crack/
VAL_DIR     = os.path.join(DATA_DIR, "val")
TEST_DIR    = os.path.join(DATA_DIR, "test")
CKPT_DIR    = os.path.join(BASE_DIR, "checkpoints")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(CKPT_DIR,    exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Dataset ────────────────────────────────────────────────────────────────────
IMG_SIZE    = 224          # resize all images to IMG_SIZE × IMG_SIZE
NUM_CLASSES = 1            # binary: crack / no crack  (sigmoid output)
CLASS_NAMES = ["no_crack", "crack"]

# ── Training ───────────────────────────────────────────────────────────────────
BATCH_SIZE  = 32
NUM_EPOCHS  = 10
LR          = 1e-4         # Adam learning rate
LR_STEP     = 10           # StepLR: decay every N epochs
LR_GAMMA    = 0.5          # StepLR: multiply LR by this factor
WEIGHT_DECAY = 1e-4
NUM_WORKERS  = 4
PIN_MEMORY   = True

# ── Model ──────────────────────────────────────────────────────────────────────
BACKBONE    = "efficientnet_b3"   # options: "resnet50" | "efficientnet_b0" | "efficientnet_b3"
PRETRAINED  = True
FREEZE_BACKBONE = False    # set True to train only the classifier head first

# ── Augmentation ───────────────────────────────────────────────────────────────
ROTATION_DEG    = 30
BRIGHTNESS      = 0.3
CONTRAST        = 0.3
SATURATION      = 0.2
HUE             = 0.1
HFLIP_PROB      = 0.5
VFLIP_PROB      = 0.3

# ── Inference / Grad-CAM ───────────────────────────────────────────────────────
# GRADCAM_LAYER   = "layer4"           # for ResNet-family
GRADCAM_LAYER = "features[-1]"       # for EfficientNet
THRESHOLD       = 0.5                # probability threshold for crack classification
INFER_IMG_SIZE  = 224

# ── Misc ───────────────────────────────────────────────────────────────────────
SEED        = 42
DEVICE      = "cuda"       # "cpu" or "cuda"
