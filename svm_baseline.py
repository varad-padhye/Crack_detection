"""
DeepScan – SVM Baseline
========================
A classical SVM classifier using HOG (Histogram of Oriented Gradients)
features for comparison against the deep learning models.

Usage
-----
    python svm_baseline.py                  # train + evaluate
    python svm_baseline.py --img path.jpg   # predict single image
"""

import os
import argparse
import pickle
import time
from pathlib import Path

import numpy as np
from PIL import Image

# scikit-image for HOG
from skimage.feature import hog
from skimage import color, transform

# scikit-learn for SVM + metrics
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── Config (mirrors config.py values) ─────────────────────────────────────────
IMG_SIZE     = 64          # resize before HOG (smaller = faster)
HOG_ORIENT   = 9           # number of gradient orientation bins
HOG_PPC      = (8, 8)      # pixels per cell
HOG_CPB      = (2, 2)      # cells per block
DATA_DIR     = "data"
RESULTS_DIR  = "results"
MODEL_PATH   = os.path.join("checkpoints", "svm_model.pkl")
EXTENSIONS   = {".jpg", ".jpeg", ".png", ".bmp"}

os.makedirs(RESULTS_DIR,              exist_ok=True)
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)


# ── Feature Extraction ────────────────────────────────────────────────────────

def extract_hog(img_path: str) -> np.ndarray:
    """
    Load an image, convert to grayscale, resize, and extract HOG features.
    Returns a 1-D feature vector.
    """
    img = Image.open(img_path).convert("L")               # grayscale
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0

    features = hog(
        arr,
        orientations=HOG_ORIENT,
        pixels_per_cell=HOG_PPC,
        cells_per_block=HOG_CPB,
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return features


def load_split(split: str):
    """
    Load all images from data/<split>/crack/ and data/<split>/no_crack/.
    Returns (X, y) where X has shape (N, feature_dim) and y has shape (N,).
    """
    split_dir = os.path.join(DATA_DIR, split)
    X, y = [], []

    class_map = {"no_crack": 0, "crack": 1}

    for class_name, label in class_map.items():
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_dir):
            print(f"  [Warning] Missing directory: {class_dir}")
            continue

        paths = [
            str(p) for p in Path(class_dir).rglob("*")
            if p.suffix.lower() in EXTENSIONS
        ]

        print(f"  {split}/{class_name}: {len(paths)} images")
        for p in paths:
            try:
                feat = extract_hog(p)
                X.append(feat)
                y.append(label)
            except Exception as e:
                print(f"  [Skip] {p}: {e}")

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


# ── Build SVM Pipeline ────────────────────────────────────────────────────────

def build_svm() -> Pipeline:
    """
    StandardScaler → RBF-kernel SVM.
    C and gamma are solid defaults for HOG features.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm",    SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=True,      # enables predict_proba for ROC curves
            random_state=42,
        )),
    ])


# ── Train ─────────────────────────────────────────────────────────────────────

def train():
    print("\n[SVM] Extracting HOG features — train split...")
    t0 = time.time()
    X_train, y_train = load_split("train")
    print(f"  → {X_train.shape[0]} samples, {X_train.shape[1]} features each")
    print(f"  → Extraction took {time.time()-t0:.1f}s")

    print("\n[SVM] Training RBF-SVM ...")
    model = build_svm()
    t1 = time.time()
    model.fit(X_train, y_train)
    print(f"  → Training took {time.time()-t1:.1f}s")

    # Persist model
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"  → Model saved: {MODEL_PATH}")

    return model


# ── Evaluate ─────────────────────────────────────────────────────────────────

def evaluate(model: Pipeline, split: str = "test"):
    class_names = ["no_crack", "crack"]

    print(f"\n[SVM] Extracting HOG features — {split} split...")
    X_test, y_test = load_split(split)

    t0 = time.time()
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]     # P(crack)
    avg_ms = (time.time() - t0) * 1000 / len(y_test)

    acc       = accuracy_score(y_test, preds)
    f1        = f1_score(y_test, preds)
    precision = precision_score(y_test, preds)
    recall    = recall_score(y_test, preds)

    print("\n" + "=" * 50)
    print("  DeepScan SVM Baseline – Results")
    print("=" * 50)
    print(f"  Accuracy    : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Precision   : {precision:.4f}")
    print(f"  Recall      : {recall:.4f}")
    print(f"  F1-Score    : {f1:.4f}")
    print(f"  Avg latency : {avg_ms:.3f} ms/image")
    print("=" * 50)
    print()
    print(classification_report(y_test, preds,
                                 target_names=class_names, digits=4))

    _plot_confusion_matrix(y_test, preds, class_names)
    _plot_roc_pr(y_test, probs)

    return {"accuracy": acc, "f1": f1, "precision": precision,
            "recall": recall, "avg_ms": avg_ms}


# ── Plots ─────────────────────────────────────────────────────────────────────

def _plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                xticklabels=class_names, yticklabels=class_names,
                linewidths=1, linecolor="white", ax=ax,
                annot_kws={"size": 14})
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label",      fontsize=12)
    ax.set_title("SVM Baseline – Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "svm_confusion_matrix.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[SVM] Confusion matrix saved → {out}")


def _plot_roc_pr(y_true, probs):
    from sklearn.metrics import roc_curve, auc, precision_recall_curve

    fpr, tpr, _ = roc_curve(y_true, probs)
    roc_auc     = auc(fpr, tpr)
    prec, rec, _ = precision_recall_curve(y_true, probs)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(fpr, tpr, lw=2, color="darkorange",
                 label=f"AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(rec, prec, lw=2, color="steelblue")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision–Recall Curve")
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("SVM Baseline – Diagnostic Curves",
                 fontsize=15, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "svm_roc_pr_curves.png")
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[SVM] ROC/PR curves saved → {out}")


# ── Comparison Table ──────────────────────────────────────────────────────────

def print_comparison(svm_metrics: dict, dl_metrics: dict = None):
    """
    Print a side-by-side comparison of SVM vs Deep Learning results.
    dl_metrics can be loaded from results/history.json or passed directly.
    """
    print("\n" + "=" * 62)
    print(f"  {'Metric':<18} {'SVM (HOG+RBF)':>18} {'CNN (ResNet-50)':>18}")
    print("=" * 62)

    keys = [
        ("accuracy",  "Accuracy"),
        ("precision", "Precision"),
        ("recall",    "Recall"),
        ("f1",        "F1-Score"),
        ("avg_ms",    "Latency (ms/img)"),
    ]
    for key, label in keys:
        svm_val = svm_metrics.get(key, float("nan"))
        dl_val  = dl_metrics.get(key, "N/A") if dl_metrics else "N/A"
        if isinstance(dl_val, float):
            print(f"  {label:<18} {svm_val:>18.4f} {dl_val:>18.4f}")
        else:
            print(f"  {label:<18} {svm_val:>18.4f} {'N/A':>18}")
    print("=" * 62)


# ── Single-image inference ────────────────────────────────────────────────────

def predict_image(img_path: str, model: Pipeline) -> dict:
    feat  = extract_hog(img_path).reshape(1, -1)
    prob  = model.predict_proba(feat)[0, 1]
    label = "crack" if prob >= 0.5 else "no_crack"
    return {"image": img_path, "label": label, "probability": round(prob, 4)}


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="DeepScan SVM Baseline")
    parser.add_argument("--img",    type=str, help="Single image for prediction")
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip training and load existing model")
    args = parser.parse_args()

    if args.skip_train and os.path.exists(MODEL_PATH):
        print(f"[SVM] Loading saved model from {MODEL_PATH}")
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
    else:
        model = train()

    if args.img:
        result = predict_image(args.img, model)
        print(f"\n  Image : {result['image']}")
        print(f"  Label : {result['label'].upper()}")
        print(f"  P(crack) = {result['probability']:.4f}")
    else:
        svm_metrics = evaluate(model, split="test")
        print_comparison(svm_metrics)


if __name__ == "__main__":
    main()
