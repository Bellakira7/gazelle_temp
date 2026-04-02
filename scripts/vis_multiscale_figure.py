"""
Generate a paper-quality visualization figure for multi-scale adaptive fusion.

Layout: 4 rows x N columns (N = number of selected scenes)
  Row 1: Original image + head bbox (green) + GT gaze point (red ×)
  Row 2: W_shallow heatmap (sum of weights for early layers) overlaid on image
  Row 3: W_deep   heatmap (sum of weights for deep  layers) overlaid on image
  Row 4: F_fused  activation map (PCA→RGB of fused features) overlaid on image

Usage:
  python scripts/vis_multiscale_figure.py \
      --data_path /home/kong/dataset/gazefollow \
      --ckpt /home/kong/ylq/gazelle_temp/experiments/train_gazelle_vitl_gazefollow_ms_SpatialWeight_final/2026-03-18_19-07-58/epoch_14.pt \
      --model gazelle_ms_dinov2_vitl14 \
      --indices 10 200 500 1000 \
      --output outputs/multiscale_vis.pdf
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from gazelle.model import get_gazelle_model


def load_model(model_name, ckpt_path, device):
    model, transform = get_gazelle_model(model_name)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_gazelle_state_dict(ckpt)
    model.to(device).eval()
    return model, transform


def load_gazefollow_sample(data_path, annotation, person_idx=0):
    """Load one image and its first head annotation."""
    img_path = os.path.join(data_path, annotation["path"])
    image = Image.open(img_path).convert("RGB")
    head = annotation["heads"][person_idx]
    bbox_norm = head["bbox_norm"]
    # Average GT gaze across annotators
    gx = np.mean(head["gazex_norm"])
    gy = np.mean(head["gazey_norm"])
    return image, bbox_norm, gx, gy


def run_inference_with_intermediates(model, transform, image, bbox_norm, device):
    """
    Run model forward and capture:
      - fusion_weights: (K, H, W)
      - multi_scale_features: list of K tensors (backbone_dim, H, W)
    """
    # Hook to capture raw backbone features (input to fusion)
    feat_holder = {}

    def hook_fn(module, input, output):
        # input[0] is multi_scale_features: list of K tensors [B, backbone_dim, H, W]
        feat_holder["multi_scale"] = [f[0].detach().cpu().numpy() for f in input[0]]

    handle = model.fusion.register_forward_hook(hook_fn)

    img_tensor = transform(image).unsqueeze(0).to(device)
    input_data = {
        "images": img_tensor,
        "bboxes": [[tuple(bbox_norm)]],
    }

    with torch.no_grad():
        output = model(input_data)

    handle.remove()

    fusion_weights = output["fusion_weights"][0].cpu().numpy()       # (K, H, W)
    multi_scale_features = feat_holder["multi_scale"]                # list of K (C, H, W)

    return fusion_weights, multi_scale_features


def render_heatmap(image_size, heatmap_2d, cmap="jet", smooth_sigma=1.5,
                   vmin=None, vmax=None):
    """Render a pure heatmap (no image blending) at the given image size.

    Args:
        image_size: (w, h) target size
        heatmap_2d: (H, W) raw weight map
        cmap: colormap name
        smooth_sigma: Gaussian smoothing sigma (relative to feature map)
        vmin, vmax: fixed color scale bounds. If None, use min/max of data.
    Returns:
        (h, w, 3) float array in [0, 1]
    """
    w, h = image_size
    hm = heatmap_2d.astype(np.float32)
    lo = vmin if vmin is not None else hm.min()
    hi = vmax if vmax is not None else hm.max()
    if hi - lo > 1e-8:
        hm = np.clip((hm - lo) / (hi - lo), 0, 1)
    else:
        hm = np.zeros_like(hm)
    hm_pil = Image.fromarray((hm * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    hm_np = np.array(hm_pil).astype(np.float32) / 255.0
    if smooth_sigma > 0:
        pixel_sigma = smooth_sigma * min(w, h) / 32.0
        hm_np = gaussian_filter(hm_np, sigma=pixel_sigma)
        hm_np = np.clip(hm_np, 0, 1)
    cm = plt.get_cmap(cmap)
    hm_colored = cm(hm_np)[:, :, :3]
    return hm_colored


def features_to_pca_rgb(feature_list_all_scenes):
    """
    Joint PCA across all scenes for a set of feature maps → RGB per scene.

    Args:
        feature_list_all_scenes: list of N arrays, each (C, H, W)
    Returns:
        list of N arrays, each (H, W, 3) in [0, 1]
    """
    C, H, W = feature_list_all_scenes[0].shape
    all_pixels = []
    for feat in feature_list_all_scenes:
        pixels = feat.reshape(C, -1).T  # (H*W, C)
        all_pixels.append(pixels)
    all_pixels = np.concatenate(all_pixels, axis=0)  # (N*H*W, C)

    pca = PCA(n_components=3)
    pca.fit(all_pixels)

    results = []
    for feat in feature_list_all_scenes:
        pixels = feat.reshape(C, -1).T
        rgb = pca.transform(pixels).reshape(H, W, 3)
        for c in range(3):
            ch_min, ch_max = rgb[:, :, c].min(), rgb[:, :, c].max()
            if ch_max - ch_min > 1e-8:
                rgb[:, :, c] = (rgb[:, :, c] - ch_min) / (ch_max - ch_min)
            else:
                rgb[:, :, c] = 0.0
        results.append(rgb)
    return results


def resize_pca_rgb(pca_rgb, target_size):
    """Resize (H, W, 3) PCA-RGB to target (w, h) size."""
    w, h = target_size
    pca_pil = Image.fromarray((pca_rgb * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.array(pca_pil).astype(np.float32) / 255.0


def compute_region_weights_per_layer(fusion_weights, bbox_norm, gx, gy):
    """
    Compute mean weight of each DINOv2 layer in three regions:
      - Head region (from bbox)
      - Gaze target region (small patch around GT gaze point)
      - Background (everything else)

    Args:
        fusion_weights: (K, H, W) per-layer spatial weight maps (softmax across K)
        bbox_norm: [xmin, ymin, xmax, ymax] normalized
        gx, gy: normalized gaze point
    Returns:
        dict with keys 'Head', 'Gaze target', 'Background',
        each mapping to a list of K floats (mean weight per layer)
    """
    K, H, W = fusion_weights.shape

    head_mask = np.zeros((H, W), dtype=bool)
    x1 = int(round(bbox_norm[0] * W))
    y1 = int(round(bbox_norm[1] * H))
    x2 = int(round(bbox_norm[2] * W))
    y2 = int(round(bbox_norm[3] * H))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if y2 > y1 and x2 > x1:
        head_mask[y1:y2, x1:x2] = True

    gaze_mask = np.zeros((H, W), dtype=bool)
    gcx = int(round(gx * W))
    gcy = int(round(gy * H))
    r = 2
    gy1 = max(0, gcy - r)
    gy2 = min(H, gcy + r + 1)
    gx1 = max(0, gcx - r)
    gx2 = min(W, gcx + r + 1)
    if gy2 > gy1 and gx2 > gx1:
        gaze_mask[gy1:gy2, gx1:gx2] = True

    head_mask = head_mask & ~gaze_mask
    bg_mask = ~(head_mask | gaze_mask)

    results = {}
    for name, mask in [("Head", head_mask), ("Gaze target", gaze_mask), ("Background", bg_mask)]:
        if mask.sum() > 0:
            layer_means = [float(fusion_weights[k][mask].mean()) for k in range(K)]
        else:
            layer_means = [1.0 / K] * K
        results[name] = layer_means

    return results


def _draw_bbox_and_gaze(ax, bbox, gx, gy, w, h):
    """Draw head bbox (green) and gaze point (red ×) on an axes."""
    x1, y1, x2, y2 = bbox[0]*w, bbox[1]*h, bbox[2]*w, bbox[3]*h
    rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                              linewidth=2, edgecolor="lime", facecolor="none",
                              linestyle="--")
    ax.add_patch(rect)
    ax.plot(gx*w, gy*h, "x", color="red", markersize=10, markeredgewidth=2.5)


def make_figure(images, bboxes, gazes,
                shallow_pca_list, deep_pca_list,
                all_fusion_weights, scale_layer_indices,
                scene_labels=None, output_path=None):
    """
    Create a 4-row x N-col paper-quality figure optimized for HALF-COLUMN width.
    Uses massive fonts and adjusted aspect ratios so it remains legible when shrunk.
    """
    N = len(images)
    K = all_fusion_weights[0].shape[0]
    
    # 稍微加宽单元格宽度，总高度增加到 4.5
    cell_w, cell_h = 3.6, 3.8 
    # 【关键修改 1】使用 gridspec_kw 把最后一行的柱状图拉长为前面的 1.5 倍
    fig, axes = plt.subplots(4, N, figsize=(cell_w * N, cell_h * 4.5), 
                             gridspec_kw={'height_ratios': [1, 1, 1, 1.5]})
    if N == 1:
        axes = axes[:, np.newaxis]

    row_labels = [
        "Input + GT",
        r"$\mathbf{F}_{shallow}$",
        r"$\mathbf{F}_{deep}$",
        "Layer weight ratio",
    ]

    display_size = (448, 448)
    layer_colors = ["#7EC8E3", "#3B82C4", "#E8894C", "#C0392B"]
    layer_labels = [f"Layer {idx}" for idx in scale_layer_indices]

    for col in range(N):
        img = images[col]
        bbox = bboxes[col]
        gx, gy = gazes[col]

        img_resized = img.resize(display_size, Image.BICUBIC)
        dw, dh = display_size

        # --- Row 0: Original + head bbox + gaze GT ---
        ax = axes[0, col]
        ax.imshow(np.array(img_resized))
        bx1, by1, bx2, by2 = bbox[0], bbox[1], bbox[2], bbox[3]
        bw_norm, bh_norm = bx2 - bx1, by2 - by1
        if bh_norm > bw_norm * 1.5:
            by2 = by1 + bw_norm * 1.3  
        x1, y1, x2, y2 = bx1*dw, by1*dh, bx2*dw, by2*dh
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1,
                                  linewidth=3.0, edgecolor="lime", facecolor="none")
        ax.add_patch(rect)
        ax.plot(gx*dw, gy*dh, "x", color="red", markersize=18, markeredgewidth=4)
        ax.set_xticks([]); ax.set_yticks([])
        if scene_labels:
            # 【关键修改 2】顶部场景标题：超大字体 22
            ax.set_title(scene_labels[col], fontsize=22, fontweight="bold", pad=8)

        # --- Row 1 & 2: Feature maps ---
        ax1 = axes[1, col]
        ax1.imshow(resize_pca_rgb(shallow_pca_list[col], display_size))
        ax1.set_xticks([]); ax1.set_yticks([])

        ax2 = axes[2, col]
        ax2.imshow(resize_pca_rgb(deep_pca_list[col], display_size))
        ax2.set_xticks([]); ax2.set_yticks([])

        # --- Row 3: Bar chart ---
        ax = axes[3, col]
        region_stats = compute_region_weights_per_layer(
            all_fusion_weights[col], bbox, gx, gy
        )
        region_names_display = ["Head", "Gaze\ntarget", "Back-\nground"]
        region_keys = ["Head", "Gaze target", "Background"]

        x_pos = np.arange(len(region_keys))
        bar_w = 0.65  # 稍微加宽柱子，容纳大号百分比数字

        bottoms = np.zeros(len(region_keys))
        for k in range(K):
            vals = [region_stats[rk][k] for rk in region_keys]
            ax.bar(x_pos, vals, bar_w, bottom=bottoms,
                   color=layer_colors[k],
                   label=layer_labels[k] if col == 0 else None)
            
            for j in range(len(region_keys)):
                total = sum(region_stats[region_keys[j]])
                pct = vals[j] / total * 100 if total > 1e-8 else 0
                if pct > 15:
                    # 【关键修改 3】柱内百分比数字：大字体 15
                    ax.text(x_pos[j], bottoms[j] + vals[j] / 2, f"{pct:.0f}%",
                            ha="center", va="center", fontsize=15, fontweight="bold",
                            color="white")
            bottoms += np.array(vals)

        ax.set_xticks(x_pos)
        # 【关键修改 4】X轴刻度分类名称：大字体 18
        ax.set_xticklabels(region_names_display, fontsize=18)
        
        ax.set_ylim(0, 1.05) 
        ax.set_yticks([0, 0.5, 1.0])
        
        if col == 0:
            ax.set_yticklabels(["0", "0.5", "1.0"], fontsize=16)
            
            # 【修改】图例放回内部右上角，加半透明白底防止看不清
            # facecolor="white", framealpha=0.7 是一层 70% 不透明度的白纱
            ax.legend(fontsize=13, loc="upper right", bbox_to_anchor=(0.98, 0.98),
                      ncol=1, frameon=True, framealpha=0.7, facecolor="white", edgecolor="none",
                      handlelength=1.0, handletextpad=0.3)
        else:
            ax.set_yticklabels([]) 

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for row in range(4):
        # 【关键修改 7】左侧行标题：超大字体 22，labelpad 拉宽防重叠
        axes[row, 0].set_ylabel(row_labels[row], fontsize=22, fontweight="bold",
                                rotation=90, labelpad=16)

    # 【关键修改 8】放大整体行间距 (hspace=0.25) 和边距，彻底解决大字体越界问题
    plt.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.08,
                        wspace=0.02, hspace=0.02)
                        
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved to {output_path}")
        png_path = output_path.rsplit(".", 1)[0] + ".png"
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        print(f"Saved to {png_path}")
    plt.close(fig)


def select_diverse_samples(annotations, num_scenes=4, train_annotations=None,
                           multi_idx_override=None, complex_idx_override=None):
    """
    Heuristically select diverse scenes:
      - large head (close up)
      - small head (far away)
      - multi-person (from train set if needed)
      - complex background / far gaze distance
    Returns list of (annotation_index, person_index, label, split).
    """
    candidates = []
    for i, ann in enumerate(annotations):
        for pi, head in enumerate(ann["heads"]):
            bbox = head["bbox_norm"]
            head_w = bbox[2] - bbox[0]
            head_h = bbox[3] - bbox[1]
            head_area = head_w * head_h
            gx = np.mean(head["gazex_norm"])
            gy = np.mean(head["gazey_norm"])
            if gx < 0 or gy < 0 or gx > 1 or gy > 1:
                continue
            head_cx = (bbox[0] + bbox[2]) / 2
            head_cy = (bbox[1] + bbox[3]) / 2
            gaze_dist = np.sqrt((gx - head_cx)**2 + (gy - head_cy)**2)
            candidates.append({
                "idx": i, "pi": pi,
                "head_area": head_area,
                "num_heads": len(ann["heads"]),
                "gx": gx, "gy": gy,
                "gaze_dist": gaze_dist,
                "split": "test",
            })

    if not candidates:
        raise RuntimeError("No valid candidates found!")

    selected = []

    # 1. Close-up (large head)
    by_area_desc = sorted(candidates, key=lambda c: -c["head_area"])
    for c in by_area_desc:
        if c["head_area"] > 0.03:
            selected.append((c["idx"], c["pi"], "Close-up", c["split"]))
            break

    # 2. Distant target (small head)
    by_area_asc = sorted(candidates, key=lambda c: c["head_area"])
    for c in by_area_asc:
        if c["head_area"] < 0.008 and c["idx"] not in [s[0] for s in selected]:
            selected.append((c["idx"], c["pi"], "Distant", c["split"]))
            break

    # 3. Multi-person scene
    found_multi = False
    if multi_idx_override is not None and train_annotations is not None:
        selected.append((multi_idx_override, 0, "Multi-person", "train"))
        found_multi = True
    else:
        for c in sorted(candidates, key=lambda c: -c["num_heads"]):
            if c["num_heads"] >= 2 and c["idx"] not in [s[0] for s in selected]:
                selected.append((c["idx"], c["pi"], "Multi-person", c["split"]))
                found_multi = True
                break

        if not found_multi and train_annotations is not None:
            for i, ann in enumerate(train_annotations):
                if len(ann["heads"]) >= 3:
                    all_valid = all(
                        0 < np.mean(h["gazex_norm"]) < 1 and 0 < np.mean(h["gazey_norm"]) < 1
                        for h in ann["heads"]
                    )
                    areas = [(h["bbox_norm"][2]-h["bbox_norm"][0])*(h["bbox_norm"][3]-h["bbox_norm"][1])
                             for h in ann["heads"]]
                    if all_valid and min(areas) > 0.005:
                        selected.append((i, 0, "Multi-person", "train"))
                        found_multi = True
                        break

    # 4. Complex background / far gaze (medium head, long gaze distance)
    if complex_idx_override is not None:
        selected.append((complex_idx_override, 0, "Complex BG", "test"))
    else:
        used_indices = {(s[0], s[3]) for s in selected}
        by_gaze_dist = sorted(candidates, key=lambda c: -c["gaze_dist"])
        for c in by_gaze_dist:
            if (c["idx"], c["split"]) not in used_indices and 0.01 < c["head_area"] < 0.06:
                selected.append((c["idx"], c["pi"], "Complex BG", c["split"]))
                break

    # Fallback
    while len(selected) < num_scenes:
        for c in candidates:
            if (c["idx"], c["split"]) not in {(s[0], s[3]) for s in selected}:
                selected.append((c["idx"], c["pi"], f"Scene {len(selected)+1}", c["split"]))
                break
        else:
            break

    return selected[:num_scenes]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="/home/kong/dataset/gazefollow")
    parser.add_argument("--ckpt", type=str,
                        default="/home/kong/ylq/gazelle_temp/experiments/"
                                "train_gazelle_vitl_gazefollow_ms_SpatialWeight_final/"
                                "2026-03-18_19-07-58/epoch_14.pt")
    parser.add_argument("--model", type=str, default="gazelle_ms_dinov2_vitl14")
    parser.add_argument("--indices", type=int, nargs="*", default=None,
                        help="Manually specify sample indices. "
                             "If not given, auto-select diverse scenes.")
    parser.add_argument("--splits", type=str, nargs="*", default=None,
                        help="Per-index split: 'test' or 'train' for each --indices entry")
    parser.add_argument("--labels", type=str, nargs="*", default=None,
                        help="Column labels for manual indices")
    parser.add_argument("--output", type=str, default="outputs/multiscale_vis.pdf")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num_scenes", type=int, default=4)
    parser.add_argument("--multi_idx", type=int, default=None,
                        help="Override multi-person scene index in train set")
    parser.add_argument("--complex_idx", type=int, default=None,
                        help="Override complex BG scene index in test set")
    parser.add_argument("--split", type=str, default="test")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load annotations
    ann_file = os.path.join(args.data_path, f"{args.split}_preprocessed.json")
    with open(ann_file) as f:
        annotations = json.load(f)
    print(f"Loaded {len(annotations)} annotations from {ann_file}")

    # Load model
    print(f"Loading model {args.model}...")
    model, transform = load_model(args.model, args.ckpt, device)
    print("Model loaded.")

    # Also load train annotations for multi-person scene
    train_ann_file = os.path.join(args.data_path, "train_preprocessed.json")
    train_annotations = None
    if os.path.exists(train_ann_file):
        with open(train_ann_file) as f:
            train_annotations = json.load(f)
        print(f"Loaded {len(train_annotations)} train annotations for multi-person search")

    # Select samples
    if args.indices is not None:
        selections = []
        for i, idx in enumerate(args.indices):
            label = args.labels[i] if args.labels and i < len(args.labels) else f"Scene {i+1}"
            split = args.splits[i] if args.splits and i < len(args.splits) else "test"
            selections.append((idx, 0, label, split))
    else:
        selections = select_diverse_samples(annotations, args.num_scenes,
                                            train_annotations=train_annotations,
                                            multi_idx_override=args.multi_idx,
                                            complex_idx_override=args.complex_idx)

    print(f"Selected {len(selections)} scenes: {[(s[0], s[2], s[3]) for s in selections]}")

    # Determine shallow/deep split
    # For ViT-L [5,11,17,23]: shallow = [0,1] (layers 5,11), deep = [2,3] (layers 17,23)
    # For ViT-B [2,5,8,11]:   shallow = [0,1] (layers 2,5),  deep = [2,3] (layers 8,11)
    K = model.num_scales
    shallow_indices = list(range(K // 2))
    deep_indices = list(range(K // 2, K))
    print(f"Fusion scales K={K}, shallow={shallow_indices}, deep={deep_indices}")

    # Process each scene
    all_images, all_bboxes, all_gazes = [], [], []
    all_fusion_weights = []       # full (K, H, W) per scene
    all_shallow_feats = []        # concatenated shallow backbone features
    all_deep_feats = []           # concatenated deep backbone features

    for idx, pi, label, split in selections:
        ann_source = annotations if split == "test" else train_annotations
        ann = ann_source[idx]
        image, bbox_norm, gx, gy = load_gazefollow_sample(args.data_path, ann, pi)
        print(f"  [{label}] idx={idx} person={pi} head_area={((bbox_norm[2]-bbox_norm[0])*(bbox_norm[3]-bbox_norm[1])):.4f} gaze=({gx:.2f},{gy:.2f})")

        fusion_weights, multi_scale_features = run_inference_with_intermediates(
            model, transform, image, bbox_norm, device
        )

        # Average shallow layers' features (e.g., layers 5,11)
        shallow_feat = np.mean([multi_scale_features[i] for i in shallow_indices], axis=0)
        # Average deep layers' features (e.g., layers 17,23)
        deep_feat = np.mean([multi_scale_features[i] for i in deep_indices], axis=0)

        all_images.append(image)
        all_bboxes.append(bbox_norm)
        all_gazes.append((gx, gy))
        all_fusion_weights.append(fusion_weights)
        all_shallow_feats.append(shallow_feat)   # (C, H, W)
        all_deep_feats.append(deep_feat)         # (C, H, W)

    # Joint PCA→RGB across all scenes (separately for shallow and deep)
    print("Computing PCA for shallow features...")
    shallow_pca_list = features_to_pca_rgb(all_shallow_feats)
    print("Computing PCA for deep features...")
    deep_pca_list = features_to_pca_rgb(all_deep_feats)

    scene_labels = [s[2] for s in selections]
    scale_layer_indices = model.scale_layer_indices

    make_figure(all_images, all_bboxes, all_gazes,
                shallow_pca_list, deep_pca_list,
                all_fusion_weights, scale_layer_indices,
                scene_labels=scene_labels,
                output_path=args.output)


if __name__ == "__main__":
    main()
