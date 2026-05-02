"""
DeepScan – Main Entry Point
============================
Orchestrates the full pipeline:
    1. Train
    2. Evaluate on test set
    3. Generate Grad-CAM samples

Usage
-----
    # Full pipeline
    python main.py

    # Only train
    python main.py --mode train

    # Only evaluate (loads best checkpoint)
    python main.py --mode eval

    # Only Grad-CAM on a sample directory
    python main.py --mode gradcam --img_dir data/test/crack/
"""

import os
import random
import argparse

import torch
import numpy as np

import config


def set_seed(seed: int = config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def main():
    parser = argparse.ArgumentParser(description="DeepScan Pipeline")
    parser.add_argument("--mode",
                        choices=["all", "train", "eval", "gradcam"],
                        default="all")
    parser.add_argument("--backbone", type=str, default=config.BACKBONE,
                        help="resnet50 | efficientnet_b0 | efficientnet_b3")
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--batch",  type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr",     type=float, default=config.LR)
    parser.add_argument("--ckpt",   type=str,
                        default=os.path.join(config.CKPT_DIR, "best_model.pth"))
    parser.add_argument("--img_dir", type=str,
                        default=os.path.join(config.TEST_DIR, "crack"),
                        help="Directory for Grad-CAM visualisation")
    parser.add_argument("--n_gradcam", type=int, default=8,
                        help="Number of images for Grad-CAM")
    args = parser.parse_args()

    # Apply CLI overrides to config
    config.BACKBONE    = args.backbone
    config.NUM_EPOCHS  = args.epochs
    config.BATCH_SIZE  = args.batch
    config.LR          = args.lr

    set_seed()
    print(f"\n{'='*55}")
    print(f"  DeepScan – Structural Crack Detection")
    print(f"  Backbone : {config.BACKBONE}")
    print(f"  Epochs   : {config.NUM_EPOCHS}")
    print(f"  Batch    : {config.BATCH_SIZE}")
    print(f"  LR       : {config.LR}")
    print(f"{'='*55}\n")

    # ── Train ──────────────────────────────────────────────────────────────────
    model = None
    if args.mode in ("all", "train"):
        from train import train
        model, history = train()

    # ── Evaluate ──────────────────────────────────────────────────────────────
    if args.mode in ("all", "eval"):
        from evaluate import full_evaluation
        ckpt = args.ckpt if args.mode == "eval" else None
        metrics = full_evaluation(checkpoint_path=ckpt, model=model)
        print(f"\n[Main] Final test accuracy : {metrics['accuracy']:.4f}")
        print(f"[Main] Final test F1-score : {metrics['f1']:.4f}")
        print(f"[Main] Inference latency   : {metrics['avg_ms']:.2f} ms/image")

    # ── Grad-CAM ───────────────────────────────────────────────────────────────
    if args.mode in ("all", "gradcam"):
        from gradcam import GradCAM, get_target_layer, visualize_batch
        from model   import build_model

        device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")

        if model is None:
            model = build_model()
            state = torch.load(args.ckpt, map_location=device)
            if isinstance(state, dict) and "model" in state:
                state = state["model"]
            model.load_state_dict(state)

        model = model.to(device)
        target_layer = get_target_layer(model, config.BACKBONE)
        gradcam      = GradCAM(model, target_layer)

        print(f"\n[Main] Generating Grad-CAM for {args.n_gradcam} images "
              f"from {args.img_dir}")
        visualize_batch(args.img_dir, model, gradcam, device, n=args.n_gradcam)

    print("\n[Main] Pipeline complete ✓")


if __name__ == "__main__":
    main()
