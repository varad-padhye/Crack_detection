"""
DeepScan – Grad-CAM
====================
Gradient-weighted Class Activation Mapping (Grad-CAM) for visual explanation.

Usage
-----
    python gradcam.py --img path/to/image.jpg
    python gradcam.py --dir path/to/image_folder/ --n 12

References: Selvaraju et al. (2017) – https://arxiv.org/abs/1610.02391
"""

import os
import argparse

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

import config
from dataset import load_single_image
from model   import build_model


# ── Grad-CAM Engine ───────────────────────────────────────────────────────────

class GradCAM:
    """
    Hook-based Grad-CAM for any CNN model.

    Args:
        model       : trained PyTorch model (eval mode)
        target_layer: nn.Module — the convolutional layer to hook
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self._gradients   = None
        self._activations = None
        self._register_hooks()

    def _register_hooks(self):
        def fwd_hook(module, inp, out):
            self._activations = out.detach()

        def bwd_hook(module, grad_in, grad_out):
            self._gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(fwd_hook)
        self.target_layer.register_full_backward_hook(bwd_hook)

    @torch.enable_grad()
    def generate(self, img_tensor: torch.Tensor) -> tuple:
        """
        Args:
            img_tensor : (1, 3, H, W) tensor on the same device as model

        Returns:
            heatmap   : np.ndarray (H, W) in [0, 1]
            prob      : float – probability of "crack"
        """
        self.model.eval()
        img_tensor = img_tensor.requires_grad_(True)

        output = self.model(img_tensor)        # (1, 1) sigmoid
        prob   = output.item()

        self.model.zero_grad()
        output.backward()

        # Global Average Pooling of gradients → channel weights
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)
        cam     = (weights * self._activations).sum(dim=1).squeeze()  # (h, w)
        cam     = F.relu(cam)                                         # keep positive

        # Normalise to [0, 1]
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        heatmap = cam.cpu().numpy()
        return heatmap, prob


# ── Overlay helper ────────────────────────────────────────────────────────────

def overlay_heatmap(img_pil: Image.Image, heatmap: np.ndarray,
                    alpha: float = 0.45) -> Image.Image:
    """
    Superimpose a Jet-coloured Grad-CAM heatmap onto the original image.
    """
    img_arr = np.array(img_pil.resize(
        (config.INFER_IMG_SIZE, config.INFER_IMG_SIZE)
    )).astype(np.float32) / 255.0

    hm_resized = Image.fromarray((heatmap * 255).astype(np.uint8))
    hm_resized = np.array(hm_resized.resize(
        (config.INFER_IMG_SIZE, config.INFER_IMG_SIZE),
        resample=Image.BILINEAR
    )).astype(np.float32) / 255.0

    hm_color = cm.jet(hm_resized)[:, :, :3]   # (H, W, 3)  drop alpha channel

    blended = (1 - alpha) * img_arr + alpha * hm_color
    blended = np.clip(blended, 0, 1)
    return Image.fromarray((blended * 255).astype(np.uint8))


# ── Visualise one image ────────────────────────────────────────────────────────

def visualize_single(img_path: str, model: torch.nn.Module,
                     gradcam: GradCAM, device: torch.device,
                     save_path: str = None):
    img_tensor = load_single_image(img_path).to(device)
    heatmap, prob = gradcam.generate(img_tensor)

    original = Image.open(img_path).convert("RGB")
    overlay  = overlay_heatmap(original, heatmap)

    label   = "CRACK"   if prob >= config.THRESHOLD else "NO CRACK"
    colour  = "#d62728" if prob >= config.THRESHOLD else "#2ca02c"

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original.resize((224, 224)))
    axes[0].set_title("Original Image", fontsize=12)
    axes[0].axis("off")

    im = axes[1].imshow(heatmap, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM Heatmap", fontsize=12)
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(overlay)
    axes[2].set_title(f"Overlay | Pred: {label}\n(p = {prob:.4f})",
                      fontsize=12, color=colour, fontweight="bold")
    axes[2].axis("off")

    plt.suptitle("DeepScan – Grad-CAM Explanation",
                 fontsize=15, fontweight="bold")
    plt.tight_layout()

    if save_path is None:
        base = os.path.splitext(os.path.basename(img_path))[0]
        save_path = os.path.join(config.RESULTS_DIR, f"gradcam_{base}.png")

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[GradCAM] {label} (p={prob:.4f}) → {save_path}")
    return save_path


# ── Batch visualise ────────────────────────────────────────────────────────────

def visualize_batch(img_dir: str, model: torch.nn.Module,
                    gradcam: GradCAM, device: torch.device,
                    n: int = 12, extensions=(".jpg", ".jpeg", ".png")):
    """Visualise Grad-CAM for the first `n` images found in `img_dir`."""
    paths = [
        os.path.join(img_dir, f)
        for f in os.listdir(img_dir)
        if os.path.splitext(f)[1].lower() in extensions
    ][:n]

    if not paths:
        print(f"[GradCAM] No images found in {img_dir}")
        return

    for p in paths:
        visualize_single(p, model, gradcam, device)


# ── Get target layer ─────────────────────────────────────────────────────────

def get_target_layer(model: torch.nn.Module, backbone: str):
    """Return the last convolutional block for the chosen backbone."""
    backbone = backbone.lower()
    if "resnet" in backbone:
        return model.layer4[-1]          # last residual block
    elif "efficientnet" in backbone:
        return model.features[-1]        # last convolutional block
    else:
        raise ValueError(f"Unknown backbone for Grad-CAM: {backbone}")


# ── CLI entry-point ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="DeepScan Grad-CAM")
    parser.add_argument("--img",  type=str, help="Single image path")
    parser.add_argument("--dir",  type=str, help="Directory of images")
    parser.add_argument("--n",    type=int, default=12,
                        help="Max images to process from --dir")
    parser.add_argument("--ckpt", type=str,
                        default=os.path.join(config.CKPT_DIR, "best_model.pth"))
    args = parser.parse_args()

    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")

    model = build_model()
    state = torch.load(args.ckpt, map_location=device)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)
    model = model.to(device)

    target_layer = get_target_layer(model, config.BACKBONE)
    gradcam      = GradCAM(model, target_layer)

    if args.img:
        visualize_single(args.img, model, gradcam, device)
    elif args.dir:
        visualize_batch(args.dir, model, gradcam, device, n=args.n)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
