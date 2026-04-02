"""
Temporal Decoder visualization: Static vs Temporal model comparison on VAT.

Shows per-frame static model fails on ambiguous frames,
while temporal decoder leverages neighboring frames for better predictions.

Layout: N video clips stacked vertically, each clip has 4 rows × T columns.

Usage:
  python scripts/vis_temporal_comparison.py
  python scripts/vis_temporal_comparison.py --seq_indices 1 105 2  0 155 3  2 15 2
"""

import argparse
import copy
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
from gazelle.utils import vat_l2


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", default="/home/kong/dataset/videoattentiontarget")
    p.add_argument("--static_ckpt",
                   default="experiments/train_gazelle_vitl_vat_ms_SpatialWeight_adaptivesigma_1of1/"
                           "2026-03-17_21-59-31/epoch_15.pt")
    p.add_argument("--temporal_ckpt",
                   default="experiments/train_gazelle_vitl_vat_mst_SpatialWeight_adaptivesigma_1of1_epoch16/"
                           "2026-03-18_13-29-34/epoch_15.pt")
    p.add_argument("--clip_length", type=int, default=7)
    p.add_argument("--sample_rate", type=int, default=5)
    p.add_argument("--display_frames", type=int, default=7,
                   help="Number of frames to display (= clip_length)")
    p.add_argument("--num_clips", type=int, default=3)
    p.add_argument("--seq_indices", nargs="+", type=int, default=None,
                   help="Triplets of (seq_idx, frame_idx, head_idx)")
    p.add_argument("--output", default="outputs/temporal_comparison.pdf")
    p.add_argument("--top_n_search", type=int, default=800)
    return p.parse_args()


def heatmap_to_gaze(hm):
    """Extract predicted gaze point (normalized 0-1) from heatmap via argmax."""
    h, w = hm.shape
    idx = np.argmax(hm)
    py, px = divmod(idx, w)
    return px / w, py / h


def make_gt_heatmap(gx, gy, size=64, sigma=3):
    if gx < 0 or gx > 1 or gy < 0 or gy > 1:
        return np.zeros((size, size))
    x, y = np.arange(size), np.arange(size)
    xx, yy = np.meshgrid(x, y)
    hm = np.exp(-((xx - gx * size)**2 + (yy - gy * size)**2) / (2 * sigma**2))
    return hm / (hm.max() + 1e-8)


def overlay_heatmap(img_np, heatmap, alpha=0.45):
    cm = plt.get_cmap("jet")
    hm_rgb = cm(heatmap)[:, :, :3]
    h, w = img_np.shape[:2]
    hm_resized = np.array(Image.fromarray(
        (hm_rgb * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)) / 255.0
    blended = img_np / 255.0 * (1 - alpha) + hm_resized * alpha
    return (np.clip(blended, 0, 1) * 255).astype(np.uint8)


def get_clip(seq, center_idx, head_idx, clip_length, sample_rate):
    frames = seq["frames"]
    half = clip_length // 2
    clip_frames, clip_heads = [], []
    for i in range(-half, half + 1):
        fi = max(0, min(center_idx + i * sample_rate, len(frames) - 1))
        clip_frames.append(frames[fi])
        heads = frames[fi]["heads"]
        if head_idx < len(heads):
            clip_heads.append(heads[head_idx])
        else:
            dummy = copy.deepcopy(frames[center_idx]["heads"][head_idx])
            dummy["inout"] = 0
            clip_heads.append(dummy)
    return clip_frames, clip_heads


def load_clip_images(clip_frames, data_path):
    images = []
    for cf in clip_frames:
        img = Image.open(os.path.join(data_path, cf["path"])).convert("RGB")
        images.append(img)
    return images


def run_static_all_frames(model, transform, images, bboxes, device):
    """Run static model on each frame independently → dict {t: heatmap}."""
    heatmaps = {}
    for t in range(len(images)):
        inp = {
            "images": transform(images[t]).unsqueeze(0).to(device),
            "bboxes": [[tuple(bboxes[t])]],
        }
        with torch.no_grad():
            out = model(inp)
        heatmaps[t] = out["heatmap"][0].squeeze().cpu().numpy()
    return heatmaps


def run_temporal_all_frames(model, transform, seq, head_idx,
                            frame_indices, clip_length, sample_rate, data_path, device):
    """Run temporal model for each displayed frame as center → dict {t: heatmap}.

    For each displayed frame t, constructs a clip centered on the corresponding
    original frame index and gets the middle-frame prediction.
    """
    heatmaps = {}
    for t, center_frame_idx in enumerate(frame_indices):
        cf, ch = get_clip(seq, center_frame_idx, head_idx, clip_length, sample_rate)
        imgs = load_clip_images(cf, data_path)
        bboxes = [h["bbox_norm"] for h in ch]
        img_tensors = torch.stack([transform(im) for im in imgs])
        bbox_tensor = torch.tensor(bboxes, dtype=torch.float32)
        inp = {
            "images": img_tensors.unsqueeze(0).to(device),
            "bboxes": bbox_tensor.unsqueeze(0).to(device),
        }
        with torch.no_grad():
            out = model(inp)
        heatmaps[t] = out["heatmap"][0].squeeze().cpu().numpy()
    return heatmaps


def search_best_clips(data, static_model, temporal_model, transform, args, device):
    """Sample clips broadly across sequences, find temporal >> static cases."""
    clip_length = args.clip_length
    sample_rate = args.sample_rate
    mid = clip_length // 2
    results = []
    count = 0

    # Sample broadly: iterate sequences in random order
    seq_order = list(range(len(data)))
    np.random.seed(42)
    np.random.shuffle(seq_order)

    for seq_idx in seq_order:
        seq = data[seq_idx]
        frames = seq["frames"]
        # Sample frame indices
        frame_indices = list(range(0, len(frames), sample_rate))
        np.random.shuffle(frame_indices)
        frame_indices = frame_indices[:8]  # limit per sequence

        for frame_idx in frame_indices:
            for head_idx in range(len(frames[frame_idx]["heads"])):
                head = frames[frame_idx]["heads"][head_idx]
                if head["inout"] != 1:
                    continue
                gx = np.mean(head["gazex_norm"])
                gy = np.mean(head["gazey_norm"])
                if not (0.02 < gx < 0.98 and 0.02 < gy < 0.98):
                    continue

                cf, ch = get_clip(seq, frame_idx, head_idx, clip_length, sample_rate)
                try:
                    imgs = load_clip_images(cf, args.data_path)
                except (FileNotFoundError, OSError):
                    continue
                bboxes = [h["bbox_norm"] for h in ch]

                # Static: single middle frame
                inp_s = {
                    "images": transform(imgs[mid]).unsqueeze(0).to(device),
                    "bboxes": [[tuple(bboxes[mid])]],
                }
                with torch.no_grad():
                    out_s = static_model(inp_s)
                hm_s = out_s["heatmap"][0].squeeze().cpu()

                # Temporal: full clip
                img_tensors = torch.stack([transform(im) for im in imgs])
                bbox_tensor = torch.tensor(bboxes, dtype=torch.float32)
                inp_t = {
                    "images": img_tensors.unsqueeze(0).to(device),
                    "bboxes": bbox_tensor.unsqueeze(0).to(device),
                }
                with torch.no_grad():
                    out_t = temporal_model(inp_t)
                hm_t = out_t["heatmap"][0].squeeze().cpu()

                sl2 = vat_l2(hm_s, gx, gy)
                tl2 = vat_l2(hm_t, gx, gy)

                results.append({
                    "seq_idx": seq_idx, "frame_idx": frame_idx,
                    "head_idx": head_idx,
                    "static_l2": sl2, "temporal_l2": tl2,
                    "delta_l2": sl2 - tl2,
                    "path": cf[mid]["path"],
                })
                count += 1
                if count % 100 == 0:
                    print(f"  Searched {count} clips...", flush=True)
                if count >= args.top_n_search:
                    break
            if count >= args.top_n_search:
                break
        if count >= args.top_n_search:
            break

    results.sort(key=lambda x: -x["delta_l2"])
    print(f"\nTop 15 (temporal wins):")
    for r in results[:15]:
        print(f"  seq={r['seq_idx']:3d} f={r['frame_idx']:4d} h={r['head_idx']} "
              f"S_L2={r['static_l2']:.3f} T_L2={r['temporal_l2']:.3f} "
              f"Δ={r['delta_l2']:+.3f}  ...{r['path'][-45:]}")
    return results


def make_figure(data, static_model, temporal_model, transform, clip_infos, args, device):
    clip_length = args.clip_length
    sample_rate = args.sample_rate
    mid = clip_length // 2
    T = min(args.display_frames, clip_length)

    num_clips = len(clip_infos)
    display_size = (224, 224)
    nrows = 2 * num_clips  # 2 rows per clip (Static, Temporal)
    ncols = T

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(T * 2.0, nrows * 1.9))
    if nrows == 1:
        axes = axes[np.newaxis, :]
    if ncols == 1:
        axes = axes[:, np.newaxis]

    row_labels = ["Static (per-frame)", "Temporal (ours)"]

    for ci, info in enumerate(clip_infos):
        seq = data[info["seq_idx"]]
        frames = seq["frames"]

        # Build the displayed clip (T frames centered on center_frame_idx)
        center_frame_idx = info["frame_idx"]
        half = T // 2
        # Actual frame indices in the sequence for each displayed position
        orig_frame_indices = []
        for i in range(-half, half + 1):
            fi = center_frame_idx + i * sample_rate
            fi = max(0, min(fi, len(frames) - 1))
            orig_frame_indices.append(fi)

        cf, ch = get_clip(seq, center_frame_idx, info["head_idx"], T, sample_rate)
        imgs = load_clip_images(cf, args.data_path)
        bboxes = [h["bbox_norm"] for h in ch]

        # Static: all frames
        static_hm = run_static_all_frames(static_model, transform, imgs, bboxes, device)

        # Temporal: each frame as center of its own clip
        temporal_hm = run_temporal_all_frames(
            temporal_model, transform, seq, info["head_idx"],
            orig_frame_indices, clip_length, sample_rate, args.data_path, device
        )

        base_row = ci * 2

        for t in range(T):
            img = imgs[t].resize(display_size, Image.BICUBIC)
            img_np = np.array(img)
            bbox = bboxes[t]
            head = ch[t]
            gx = np.mean(head["gazex_norm"])
            gy = np.mean(head["gazey_norm"])
            inout = head["inout"]
            dw, dh = display_size
            gt_visible = inout == 1 and 0 < gx < 1 and 0 < gy < 1

            # Helper: draw head bbox on ax
            def draw_bbox(ax):
                bx1, by1, bx2, by2 = bbox[0]*dw, bbox[1]*dh, bbox[2]*dw, bbox[3]*dh
                bw_b, bh_b = bx2 - bx1, by2 - by1
                if bh_b > bw_b * 1.8:
                    by2 = by1 + bw_b * 1.5
                rect = patches.Rectangle((bx1, by1), bx2 - bx1, by2 - by1,
                                          linewidth=1.5, edgecolor="lime",
                                          facecolor="none", zorder=4)
                ax.add_patch(rect)

            # ---- Row 0: Static heatmap + bbox + GT (red ×) + pred (yellow ●) ----
            ax = axes[base_row + 0, t]
            if ci == 0:
                ax.set_title(f"Frame {t}", fontsize=10, pad=3)
            hm = static_hm[t]
            ax.imshow(overlay_heatmap(img_np, hm))
            draw_bbox(ax)
            if gt_visible:
                ax.plot(gx * dw, gy * dh, "x", color="red",
                        markersize=12, markeredgewidth=3, zorder=5)
                px, py = heatmap_to_gaze(hm)
                ax.plot(px * dw, py * dh, "o", color="yellow",
                        markersize=8, markeredgewidth=2, markerfacecolor="none", zorder=5)
                l2 = vat_l2(torch.tensor(hm), gx, gy)
                ax.text(0.02, 0.98, f"L2={l2:.2f}", transform=ax.transAxes,
                        fontsize=8, fontweight="bold", color="yellow", va="top",
                        bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.7))
            ax.set_xticks([]); ax.set_yticks([])

            # ---- Row 1: Temporal (ours) heatmap + bbox + GT (red ×) + pred (cyan ●) ----
            ax = axes[base_row + 1, t]
            hm = temporal_hm[t]
            ax.imshow(overlay_heatmap(img_np, hm))
            draw_bbox(ax)
            if gt_visible:
                ax.plot(gx * dw, gy * dh, "x", color="red",
                        markersize=12, markeredgewidth=3, zorder=5)
                px, py = heatmap_to_gaze(hm)
                ax.plot(px * dw, py * dh, "o", color="cyan",
                        markersize=8, markeredgewidth=2, markerfacecolor="none", zorder=5)
                l2 = vat_l2(torch.tensor(hm), gx, gy)
                ax.text(0.02, 0.98, f"L2={l2:.2f}", transform=ax.transAxes,
                        fontsize=8, fontweight="bold", color="cyan", va="top",
                        bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.7))
            ax.set_xticks([]); ax.set_yticks([])

        # Row labels on left
        for r, label in enumerate(row_labels):
            axes[base_row + r, 0].set_ylabel(label, fontsize=11, fontweight="bold",
                                              rotation=90, labelpad=8)

    plt.subplots_adjust(wspace=0.02, hspace=0.06,
                        left=0.08, right=0.98, top=0.95, bottom=0.01)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"Saved {args.output}")
    png = args.output.rsplit(".", 1)[0] + ".png"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    print(f"Saved {png}")
    plt.close(fig)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data = json.load(open(os.path.join(args.data_path, "test_preprocessed.json")))
    print(f"Loaded {len(data)} sequences")

    print("Loading models...")
    static_model, temporal_model, transform = [None]*3
    static_model, _ = get_gazelle_model("gazelle_ms_dinov2_vitl14_inout")
    ckpt = torch.load(args.static_ckpt, map_location="cpu", weights_only=True)
    static_model.load_gazelle_state_dict(ckpt)
    static_model.to(device).eval()

    temporal_model, transform = get_gazelle_model("gazelle_mst_dinov2_vitl14_inout")
    ckpt = torch.load(args.temporal_ckpt, map_location="cpu", weights_only=True)
    temporal_model.load_gazelle_state_dict(ckpt)
    temporal_model.to(device).eval()

    if args.seq_indices is not None:
        assert len(args.seq_indices) % 3 == 0
        clip_infos = []
        for i in range(0, len(args.seq_indices), 3):
            clip_infos.append({
                "seq_idx": args.seq_indices[i],
                "frame_idx": args.seq_indices[i+1],
                "head_idx": args.seq_indices[i+2],
            })
    else:
        print("Searching for best clips...")
        results = search_best_clips(data, static_model, temporal_model, transform, args, device)
        clip_infos = []
        seen = set()
        for r in results:
            if r["seq_idx"] not in seen and r["delta_l2"] > 0.01:
                clip_infos.append(r)
                seen.add(r["seq_idx"])
            if len(clip_infos) >= args.num_clips:
                break

    print(f"\nGenerating figure with {len(clip_infos)} clips...")
    make_figure(data, static_model, temporal_model, transform, clip_infos, args, device)


if __name__ == "__main__":
    main()
