"""
DeepScan – Model
================
Transfer-learning wrappers around ResNet-50 and EfficientNet-B0/B3.
All variants expose a single sigmoid output for binary crack classification.
"""

import torch
import torch.nn as nn
from torchvision import models

import config


# ── Factory ───────────────────────────────────────────────────────────────────

def build_model(backbone: str = config.BACKBONE,
                pretrained: bool = config.PRETRAINED,
                freeze_backbone: bool = config.FREEZE_BACKBONE) -> nn.Module:
    """
    Build a binary classifier on top of a pretrained backbone.

    Args:
        backbone        : "resnet50" | "efficientnet_b0" | "efficientnet_b3"
        pretrained      : Load ImageNet weights?
        freeze_backbone : Freeze convolutional layers (train head only)?

    Returns:
        nn.Module with a sigmoid-activated output node.
    """
    backbone = backbone.lower()

    if backbone == "resnet50":
        model = _build_resnet50(pretrained)
    elif backbone in ("efficientnet_b0", "efficientnet_b3"):
        model = _build_efficientnet(backbone, pretrained)
    else:
        raise ValueError(f"Unsupported backbone '{backbone}'. "
                         "Choose from: resnet50, efficientnet_b0, efficientnet_b3")

    if freeze_backbone:
        _freeze_backbone(model, backbone)

    return model


# ── ResNet-50 ─────────────────────────────────────────────────────────────────

def _build_resnet50(pretrained: bool) -> nn.Module:
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model   = models.resnet50(weights=weights)

    in_features = model.fc.in_features          # 2048
    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(256, 1),                      # single logit
        nn.Sigmoid(),
    )
    return model


# ── EfficientNet ──────────────────────────────────────────────────────────────

def _build_efficientnet(backbone: str, pretrained: bool) -> nn.Module:
    if backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model   = models.efficientnet_b0(weights=weights)
    else:
        weights = models.EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        model   = models.efficientnet_b3(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, 1),
        nn.Sigmoid(),
    )
    return model


# ── Freeze helper ─────────────────────────────────────────────────────────────

def _freeze_backbone(model: nn.Module, backbone: str):
    """Freeze all layers except the final classifier head."""
    if "resnet" in backbone:
        for name, param in model.named_parameters():
            if not name.startswith("fc"):
                param.requires_grad = False
    elif "efficientnet" in backbone:
        for name, param in model.named_parameters():
            if not name.startswith("classifier"):
                param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"[Model] Frozen backbone – trainable params: {trainable:,} / {total:,}")


# ── Quick sanity check ────────────────────────────────────────────────────────

if __name__ == "__main__":
    model = build_model("resnet50", pretrained=False)
    x     = torch.randn(2, 3, 224, 224)
    out   = model(x)
    print(f"[Model] Output shape: {out.shape}")   # (2, 1)
    assert out.shape == (2, 1), "Unexpected output shape"
    print("[Model] Sanity check passed ✓")
