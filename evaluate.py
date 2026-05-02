"""
DeepScan – Evaluation
=====================
Computes on the test split:
  • Accuracy, Precision, Recall, F1-Score
  • Full classification report
  • Confusion matrix (saved as PNG)
  • Inference speed benchmark
"""

import os
import time

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
)

import config
from dataset import get_loaders
from model   import build_model


# ── Core evaluation ───────────────────────────────────────────────────────────

def evaluate(model, loader, device, threshold=config.THRESHOLD):
    """
    Run model over a DataLoader and collect predictions + labels.

    Returns:
        all_preds  : np.ndarray of 0/1 predictions
        all_labels : np.ndarray of ground-truth labels
        all_probs  : np.ndarray of raw probabilities
        avg_ms     : average inference time per image (ms)
    """
    model.eval()
    all_probs  = []
    all_labels = []
    total_time = 0.0
    total_imgs = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            t0   = time.perf_counter()
            probs = model(imgs).squeeze(1)           # (B,)
            total_time += (time.perf_counter() - t0) * 1000  # ms
            total_imgs += imgs.size(0)

            all_probs.extend(probs.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds  = (all_probs >= threshold).astype(int)
    avg_ms     = total_time / total_imgs

    return all_preds, all_labels, all_probs, avg_ms


# ── Print + save report ───────────────────────────────────────────────────────

def full_evaluation(checkpoint_path: str = None, model=None):
    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"[Eval] Device: {device}")

    _, _, test_loader, class_names = get_loaders()

    if model is None:
        model = build_model()
        if checkpoint_path is None:
            checkpoint_path = os.path.join(config.CKPT_DIR, "best_model.pth")
        state = torch.load(checkpoint_path, map_location=device)
        # Handle both plain state_dict and checkpoint dicts
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state)
        print(f"[Eval] Loaded weights from {checkpoint_path}")

    model = model.to(device)

    preds, labels, probs, avg_ms = evaluate(model, test_loader, device)

    acc       = accuracy_score(labels, preds)
    f1        = f1_score(labels, preds, average="binary")
    precision = precision_score(labels, preds, average="binary")
    recall    = recall_score(labels, preds, average="binary")

    print("\n" + "=" * 50)
    print("  DeepScan – Test Set Results")
    print("=" * 50)
    print(f"  Accuracy    : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Precision   : {precision:.4f}")
    print(f"  Recall      : {recall:.4f}")
    print(f"  F1-Score    : {f1:.4f}")
    print(f"  Avg latency : {avg_ms:.2f} ms/image")
    print("=" * 50)
    print()
    print(classification_report(labels, preds,
                                 target_names=class_names, digits=4))

    # Confusion matrix
    _plot_confusion_matrix(labels, preds, class_names)

    # ROC / PR curve
    _plot_roc_pr(labels, probs)

    return {"accuracy": acc, "f1": f1, "precision": precision,
            "recall": recall, "avg_ms": avg_ms}


# ── Confusion matrix ──────────────────────────────────────────────────────────

def _plot_confusion_matrix(labels, preds, class_names):
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=1, linecolor="white", ax=ax,
        annot_kws={"size": 14},
    )
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label",      fontsize=13)
    ax.set_title("DeepScan – Confusion Matrix", fontsize=15, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(config.RESULTS_DIR, "confusion_matrix.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[Eval] Confusion matrix saved → {out}")


# ── ROC + Precision-Recall ────────────────────────────────────────────────────

def _plot_roc_pr(labels, probs):
    from sklearn.metrics import roc_curve, auc, precision_recall_curve

    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc     = auc(fpr, tpr)

    prec, rec, _ = precision_recall_curve(labels, probs)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ROC
    axes[0].plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False Positive Rate", fontsize=12)
    axes[0].set_ylabel("True Positive Rate",  fontsize=12)
    axes[0].set_title("ROC Curve", fontsize=14)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # PR
    axes[1].plot(rec, prec, lw=2, color="darkorange")
    axes[1].set_xlabel("Recall",    fontsize=12)
    axes[1].set_ylabel("Precision", fontsize=12)
    axes[1].set_title("Precision–Recall Curve", fontsize=14)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("DeepScan – Diagnostic Curves", fontsize=16, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(config.RESULTS_DIR, "roc_pr_curves.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[Eval] ROC/PR curves saved → {out}")


if __name__ == "__main__":
    full_evaluation()
