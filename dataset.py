"""
DeepScan – Dataset
==================
ImageFolder-based dataset with strong augmentation for structural crack data.

Expected directory structure
-----------------------------
data/
  train/
    crack/      ← positive samples
    no_crack/   ← negative samples
  val/
    crack/
    no_crack/
  test/
    crack/
    no_crack/
"""

import os
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

import config


# ── Transforms ─────────────────────────────────────────────────────────────────

def get_train_transform():
    return transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=config.HFLIP_PROB),
        transforms.RandomVerticalFlip(p=config.VFLIP_PROB),
        transforms.RandomRotation(degrees=config.ROTATION_DEG),
        transforms.ColorJitter(
            brightness=config.BRIGHTNESS,
            contrast=config.CONTRAST,
            saturation=config.SATURATION,
            hue=config.HUE,
        ),
        transforms.RandomGrayscale(p=0.05),       # simulate worn/greyscale photos
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),  # ImageNet stats
    ])


def get_val_transform():
    return transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ── DataLoaders ────────────────────────────────────────────────────────────────

def get_loaders():
    """
    Returns (train_loader, val_loader, test_loader, class_names).
    """
    train_ds = datasets.ImageFolder(config.TRAIN_DIR, transform=get_train_transform())
    val_ds   = datasets.ImageFolder(config.VAL_DIR,   transform=get_val_transform())
    test_ds  = datasets.ImageFolder(config.TEST_DIR,  transform=get_val_transform())

    # Verify class ordering matches config.CLASS_NAMES
    print(f"[Dataset] Class mapping: {train_ds.class_to_idx}")

    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
    )

    return train_loader, val_loader, test_loader, train_ds.classes


# ── Single-image inference helper ─────────────────────────────────────────────

def load_single_image(img_path: str) -> torch.Tensor:
    """Load and preprocess one image for inference. Returns shape (1, 3, H, W)."""
    transform = get_val_transform()
    img = Image.open(img_path).convert("RGB")
    return transform(img).unsqueeze(0)
