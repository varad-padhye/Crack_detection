"""
DeepScan – Inference
====================
Run predictions on a single image or a batch directory.

Examples
--------
    python infer.py --img path/to/concrete.jpg
    python infer.py --dir path/to/folder/ --gradcam
"""

import os
import argparse
import json
from pathlib import Path

import torch
from PIL import Image

import config
from dataset  import load_single_image
from model    import build_model
from gradcam  import GradCAM, get_target_layer, visualize_single


EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


# ── Single image ──────────────────────────────────────────────────────────────

def predict_single(img_path: str, model: torch.nn.Module,
                   device: torch.device) -> dict:
    tensor = load_single_image(img_path).to(device)

    with torch.no_grad():
        prob  = model(tensor).item()
    label = "crack" if prob >= config.THRESHOLD else "no_crack"
    return {"image": img_path, "label": label, "probability": round(prob, 4)}


# ── Batch ─────────────────────────────────────────────────────────────────────

def predict_folder(folder: str, model: torch.nn.Module,
                   device: torch.device, use_gradcam: bool = False,
                   gradcam_obj=None) -> list:
    results = []
    paths   = [
        str(p) for p in Path(folder).rglob("*")
        if p.suffix.lower() in EXTENSIONS
    ]
    paths.sort()

    for img_path in paths:
        result = predict_single(img_path, model, device)
        results.append(result)
        label = result["label"].upper()
        prob  = result["probability"]
        print(f"  {os.path.basename(img_path):<40}  {label:<10}  p={prob:.4f}")

        if use_gradcam and gradcam_obj is not None:
            visualize_single(img_path, model, gradcam_obj, device)

    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="DeepScan Inference")
    parser.add_argument("--img",     type=str, help="Single image path")
    parser.add_argument("--dir",     type=str, help="Directory of images")
    parser.add_argument("--ckpt",    type=str,
                        default=os.path.join(config.CKPT_DIR, "best_model.pth"))
    parser.add_argument("--gradcam", action="store_true",
                        help="Generate Grad-CAM overlays")
    parser.add_argument("--out",     type=str, default=None,
                        help="Save predictions to JSON file")
    args = parser.parse_args()

    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")

    # Load model
    model = build_model()
    state = torch.load(args.ckpt, map_location=device)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    model = model.to(device).eval()
    print(f"[Infer] Loaded checkpoint: {args.ckpt}")
    print(f"[Infer] Backbone        : {config.BACKBONE}")
    print(f"[Infer] Threshold       : {config.THRESHOLD}")

    # Optional Grad-CAM
    gradcam_obj = None
    if args.gradcam:
        target_layer = get_target_layer(model, config.BACKBONE)
        gradcam_obj  = GradCAM(model, target_layer)

    # Run inference
    if args.img:
        res = predict_single(args.img, model, device)
        print(f"\n  Result: {res['label'].upper()}  (p = {res['probability']:.4f})")
        if args.gradcam:
            visualize_single(args.img, model, gradcam_obj, device)
        results = [res]

    elif args.dir:
        print(f"\n[Infer] Scanning: {args.dir}\n")
        results = predict_folder(args.dir, model, device,
                                  use_gradcam=args.gradcam,
                                  gradcam_obj=gradcam_obj)
        cracks = sum(1 for r in results if r["label"] == "crack")
        print(f"\n  Total  : {len(results)}")
        print(f"  Cracks : {cracks}  ({100*cracks/len(results):.1f}%)")

    else:
        parser.print_help()
        return

    # Save JSON
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n[Infer] Predictions saved → {args.out}")


if __name__ == "__main__":
    main()
