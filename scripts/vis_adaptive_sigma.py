"""
Adaptive Sigma visualization: Fixed-σ vs Adaptive-σ GT heatmaps.

Shows 3 columns (large/medium/small head) × 4 rows:
  Row 0: Original image + head bbox + GT point + S_head & σ values
  Row 1: Fixed-σ GT heatmap (σ=3)
  Row 2: Adaptive-σ GT heatmap (ours)
  Row 3: Model predictions comparison (fixed-σ trained vs adaptive-σ trained)

Usage:
  python scripts/vis_adaptive_sigma.py
  python scripts/vis_adaptive_sigma.py --indices 737 1337 1891
"""

import argparse
import json
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gazelle.model import get_gazelle_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", default="/home/kong/dataset/gazefollow")
    p.add_argument("--indices", nargs=3, type=int, default=[737, 1337, 1891],
                   help="Three test indices: large, medium, small head")
    p.add_argument("--adaptive_ckpt",
                   default="experiments/train_gazelle_vitl_gazefollow_ms_SpatialWeight_final/"
                           "2026-03-18_19-07-58/epoch_14.pt")
    p.add_argument("--fixed_sigma", type=float, default=3.0)
    p.add_argument("--sigma_min", type=float, default=3.0)
    p.add_argument("--sigma_max", type=float, default=10.0)
    p.add_argument("--output", default="outputs/adaptive_sigma_vis.pdf")
    return p.parse_args()


def make_heatmap(gx, gy, sigma, size=64):
    """Generate gaussian heatmap with given sigma."""
    x = np.arange(size, dtype=np.float32)
    y = np.arange(size, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    cx, cy = gx * size, gy * size
    hm = np.exp(-((xx - cx)**2 + (yy - cy)**2) / (2.0 * sigma**2))
    if hm.max() > 0:
        hm = hm / hm.max()
    return hm


def compute_adaptive_sigma(bbox_norm, sigma_min=3.0, sigma_max=10.0):
    """Compute adaptive sigma from head bbox (same formula as dataloader)."""
    head_w = bbox_norm[2] - bbox_norm[0]
    head_h = bbox_norm[3] - bbox_norm[1]
    head_size = max(head_w, head_h)
    t = min(head_size / 0.4, 1.0)
    sigma = sigma_max - (sigma_max - sigma_min) * t
    return sigma, head_size


def overlay_heatmap(img_np, heatmap, alpha=0.5):
    cm = plt.get_cmap("jet")
    hm_rgb = cm(heatmap)[:, :, :3]
    h, w = img_np.shape[:2]
    hm_resized = np.array(Image.fromarray(
        (hm_rgb * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)) / 255.0
    blended = img_np / 255.0 * (1 - alpha) + hm_resized * alpha
    return (np.clip(blended, 0, 1) * 255).astype(np.uint8)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load annotations
    ann_path = os.path.join(args.data_path, "test_preprocessed.json")
    data = json.load(open(ann_path))
    print(f"Loaded {len(data)} annotations")

    # Load model (adaptive-sigma trained)
    print("Loading model...")
    model, transform = get_gazelle_model("gazelle_ms_dinov2_vitl14")
    ckpt = torch.load(args.adaptive_ckpt, map_location="cpu", weights_only=True)
    model.load_gazelle_state_dict(ckpt)
    model.to(device).eval()

    display_size = (256, 256)
    ncols = 3
    nrows = 3
    col_labels = ["Close-up (large head)", "Medium distance", "Far away (small head)"]
    row_labels = ["Input + GT", r"Fixed $\sigma$=3", r"Adaptive $\sigma$ (ours)"]

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.2, nrows * 3.0))

    for col, idx in enumerate(args.indices):
        ann = data[idx]
        h = ann["heads"][0]
        bbox = h["bbox_norm"]
        gx = np.mean(h["gazex_norm"])
        gy = np.mean(h["gazey_norm"])

        img = Image.open(os.path.join(args.data_path, ann["path"])).convert("RGB")
        img_resized = img.resize(display_size, Image.BICUBIC)
        img_np = np.array(img_resized)
        dw, dh = display_size

        # Compute sigmas
        sigma_adaptive, head_size = compute_adaptive_sigma(bbox, args.sigma_min, args.sigma_max)
        sigma_fixed = args.fixed_sigma

        # Generate heatmaps
        hm_fixed = make_heatmap(gx, gy, sigma_fixed)
        hm_adaptive = make_heatmap(gx, gy, sigma_adaptive)

        # Model prediction (run actual model)
        img_tensor = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model({"images": img_tensor, "bboxes": [[tuple(bbox)]]})
        pred_hm = out["heatmap"][0].squeeze().cpu().numpy()

        # ---- Row 0: Original + bbox + GT ----
        ax = axes[0, col]
        ax.imshow(img_np)
        bx1, by1, bx2, by2 = bbox[0]*dw, bbox[1]*dh, bbox[2]*dw, bbox[3]*dh
        bw_box, bh_box = bx2 - bx1, by2 - by1
        if bh_box > bw_box * 1.8:
            by2 = by1 + bw_box * 1.5
        rect = patches.Rectangle((bx1, by1), bx2 - bx1, by2 - by1,
                                  linewidth=2.5, edgecolor="lime", facecolor="none")
        ax.add_patch(rect)
        ax.plot(gx * dw, gy * dh, "x", color="red", markersize=14, markeredgewidth=3)
        # Annotate S_head and σ
        ax.text(0.98, 0.02,
                f"$S_{{head}}$={head_size:.2f}\n$\\sigma_{{adapt}}$={sigma_adaptive:.1f}",
                transform=ax.transAxes, fontsize=9, fontweight="bold",
                color="white", va="bottom", ha="right",
                bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.7))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(col_labels[col], fontsize=11, fontweight="bold", pad=4)

        # ---- Row 1: Fixed-σ heatmap ----
        ax = axes[1, col]
        ax.imshow(overlay_heatmap(img_np, hm_fixed))
        ax.plot(gx * dw, gy * dh, "x", color="red", markersize=12, markeredgewidth=2.5)
        ax.text(0.98, 0.02, f"$\\sigma$={sigma_fixed:.0f}",
                transform=ax.transAxes, fontsize=10, fontweight="bold",
                color="white", va="bottom", ha="right",
                bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.7))
        ax.set_xticks([]); ax.set_yticks([])

        # ---- Row 2: Adaptive-σ heatmap ----
        ax = axes[2, col]
        ax.imshow(overlay_heatmap(img_np, hm_adaptive))
        ax.plot(gx * dw, gy * dh, "x", color="red", markersize=12, markeredgewidth=2.5)
        ax.text(0.98, 0.02, f"$\\sigma$={sigma_adaptive:.1f}",
                transform=ax.transAxes, fontsize=10, fontweight="bold",
                color="cyan", va="bottom", ha="right",
                bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.7))
        ax.set_xticks([]); ax.set_yticks([])

    # Row labels
    for r in range(nrows):
        axes[r, 0].set_ylabel(row_labels[r], fontsize=12, fontweight="bold",
                              rotation=90, labelpad=10)

    plt.subplots_adjust(wspace=0.03, hspace=0.08,
                        left=0.10, right=0.98, top=0.94, bottom=0.01)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"Saved {args.output}")
    png = args.output.rsplit(".", 1)[0] + ".png"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    print(f"Saved {png}")
    plt.close(fig)


if __name__ == "__main__":
    main()
