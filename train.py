"""
DeepScan – Training
===================
Full training loop with:
  • Adam optimizer + StepLR scheduler
  • Binary cross-entropy loss
  • Per-epoch train / val metrics
  • Best-model checkpointing
  • Loss & accuracy curve export
"""

import os
import time
import copy
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from dataset import get_loaders
from model   import build_model


# ── Loss ──────────────────────────────────────────────────────────────────────

def get_criterion():
    """Binary cross-entropy (sigmoid output assumed)."""
    return nn.BCELoss()


# ── One epoch ─────────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, phase="train"):
    """
    Run one epoch.  Returns (avg_loss, accuracy).
    """
    is_train = phase == "train"
    model.train() if is_train else model.eval()

    running_loss    = 0.0
    running_correct = 0
    total           = 0

    with torch.set_grad_enabled(is_train):
        for imgs, labels in loader:
            imgs   = imgs.to(device)
            labels = labels.float().unsqueeze(1).to(device)   # (B, 1)

            preds = model(imgs)                                # (B, 1) sigmoid
            loss  = criterion(preds, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            predicted = (preds >= config.THRESHOLD).float()
            running_correct += (predicted == labels).sum().item()
            running_loss    += loss.item() * imgs.size(0)
            total           += imgs.size(0)

    avg_loss = running_loss / total
    accuracy = running_correct / total
    return avg_loss, accuracy


# ── Full training ──────────────────────────────────────────────────────────────

def train(model=None):
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"[Train] Using device: {device}")

    train_loader, val_loader, _, _ = get_loaders()

    if model is None:
        model = build_model()
    model = model.to(device)

    criterion = get_criterion()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LR,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = StepLR(optimizer, step_size=config.LR_STEP, gamma=config.LR_GAMMA)

    history = {"train_loss": [], "val_loss": [],
               "train_acc":  [], "val_acc":  []}

    best_val_acc   = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    best_ckpt_path = os.path.join(config.CKPT_DIR, "best_model.pth")

    print(f"\n{'Epoch':>6}  {'Train Loss':>10}  {'Train Acc':>10}  "
          f"{'Val Loss':>10}  {'Val Acc':>10}  {'LR':>10}")
    print("-" * 65)

    for epoch in range(1, config.NUM_EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = run_epoch(model, train_loader, criterion,
                                          optimizer, device, phase="train")
        val_loss,   val_acc   = run_epoch(model, val_loader,   criterion,
                                          None,      device, phase="val")
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        lr_now = scheduler.get_last_lr()[0]
        print(f"{epoch:>6}  {train_loss:>10.4f}  {train_acc:>10.4f}  "
              f"{val_loss:>10.4f}  {val_acc:>10.4f}  {lr_now:>10.2e}  "
              f"({time.time()-t0:.1f}s)")

        # Checkpoint best model
        if val_acc > best_val_acc:
            best_val_acc   = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), best_ckpt_path)
            print(f"  ✓ Best model saved  (val_acc={best_val_acc:.4f})")

        # Save latest checkpoint every 5 epochs
        if epoch % 5 == 0:
            ckpt = os.path.join(config.CKPT_DIR, f"epoch_{epoch:03d}.pth")
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "opt": optimizer.state_dict()}, ckpt)

    # Restore best weights
    model.load_state_dict(best_model_wts)

    # Save training history
    hist_path = os.path.join(config.RESULTS_DIR, "history.json")
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    _plot_history(history)
    print(f"\n[Train] Done. Best val accuracy: {best_val_acc:.4f}")
    return model, history


# ── Plotting ──────────────────────────────────────────────────────────────────

def _plot_history(history: dict):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, history["train_loss"], label="Train", linewidth=2)
    axes[0].plot(epochs, history["val_loss"],   label="Val",   linewidth=2)
    axes[0].set_title("Loss", fontsize=14)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train", linewidth=2)
    axes[1].plot(epochs, history["val_acc"],   label="Val",   linewidth=2)
    axes[1].set_title("Accuracy", fontsize=14)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("DeepScan Training Curves", fontsize=16, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(config.RESULTS_DIR, "training_curves.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[Train] Curves saved → {out}")


if __name__ == "__main__":
    train()
