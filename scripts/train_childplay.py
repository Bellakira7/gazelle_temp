"""
ChildPlay Dataset Training Script (with P.Head metric)

支持两种训练模式:
  1. 静态模式 (--static): 逐帧训练, 使用 GazeDataset
  2. 时序模式 (默认):    clip 训练, 使用 GazeVideoDataset + TemporalAttentionLayer
"""

import argparse
from datetime import datetime
import numpy as np
import os
import random
from sklearn.metrics import average_precision_score, precision_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import math

import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from gazelle.dataloader import GazeDataset, GazeVideoDataset, collate_fn
from gazelle.model import get_gazelle_model
from gazelle.utils import vat_auc, vat_l2

parser = argparse.ArgumentParser()

parser.add_argument('--model', type=str, default="gazelle_mst_dinov2_vitb14_inout")
parser.add_argument('--init_model', type=str, default=None)
parser.add_argument('--init_ckpt', type=str, required=True)

parser.add_argument('--data_path', type=str, default='./data/childplay')
parser.add_argument('--train_split', type=str, default='train')
parser.add_argument('--eval_split', type=str, default='test')

parser.add_argument('--static', action='store_true', default=False)
parser.add_argument('--clip_length', type=int, default=7)
parser.add_argument('--sample_rate', type=int, default=5)
parser.add_argument('--frame_sample_every', type=int, default=3)

parser.add_argument('--ckpt_save_dir', type=str, default='./experiments')
parser.add_argument('--exp_name', type=str, default='train_childplay')
parser.add_argument('--max_epochs', type=int, default=3)
parser.add_argument('--batch_size', type=int, default=20)
parser.add_argument('--inout_loss_lambda', type=float, default=0.1)
parser.add_argument('--lr_non_inout', type=float, default=1e-5)
parser.add_argument('--lr_inout', type=float, default=1e-2)
parser.add_argument('--n_workers', type=int, default=8)
parser.add_argument('--accumulation_steps', type=int, default=1)

parser.add_argument('--temporal_consistency_lambda', type=float, default=0.5)
parser.add_argument('--tc_shift_threshold', type=float, default=0.05)

parser.add_argument('--balanced_sampling', action='store_true', default=False)
parser.add_argument('--no_balanced_sampling', dest='balanced_sampling', action='store_false')

args = parser.parse_args()


# =============================================================================
# DDP-compatible Weighted Sampler
# =============================================================================
class DistributedWeightedSampler(torch.utils.data.Sampler):
    def __init__(self, weights, num_samples, num_replicas=None, rank=None, seed=0):
        if num_replicas is None:
            num_replicas = dist.get_world_size()
        if rank is None:
            rank = dist.get_rank()
        self.weights = torch.as_tensor(weights, dtype=torch.float64)
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0
        self.total_size = int(math.ceil(num_samples / self.num_replicas)) * self.num_replicas
        self.num_samples_per_rank = self.total_size // self.num_replicas

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        indices = torch.multinomial(self.weights, self.total_size, replacement=True, generator=g).tolist()
        indices = indices[self.rank::self.num_replicas]
        return iter(indices)

    def __len__(self):
        return self.num_samples_per_rank

    def set_epoch(self, epoch):
        self.epoch = epoch


# =============================================================================
# Loss functions
# =============================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.6, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCELoss(reduction='none')

    def forward(self, inputs, targets):
        bce_loss = self.bce(inputs, targets)
        pt = torch.where(targets == 1.0, inputs, 1.0 - inputs)
        focal_weight = (1.0 - pt) ** self.gamma
        alpha_weight = torch.where(targets == 1.0, self.alpha, 1.0 - self.alpha)
        return (alpha_weight * focal_weight * bce_loss).mean()


# =============================================================================
# Temporal Consistency Loss
# =============================================================================
def compute_temporal_consistency_loss(heatmap_pred, gt_heatmaps, bboxes, inout,
                                       target_idx, shift_threshold=0.05):
    B, T = gt_heatmaps.shape[:2]
    target_inout = inout[:, target_idx]
    loss = 0.0
    count = 0
    for dt in [-1, 1]:
        t = target_idx + dt
        if t < 0 or t >= T:
            continue
        neighbor_inout = inout[:, t]
        both_valid = (target_inout > 0.5) & (neighbor_inout > 0.5)
        if not both_valid.any():
            continue
        neighbor_gt = gt_heatmaps[:, t]
        mid_center = (bboxes[:, target_idx, :2] + bboxes[:, target_idx, 2:]) / 2.0
        nbr_center = (bboxes[:, t, :2] + bboxes[:, t, 2:]) / 2.0
        head_shift = (mid_center - nbr_center).norm(dim=-1)
        smooth_weight = torch.sigmoid(-20.0 * (head_shift - shift_threshold))
        per_sample_l2 = ((heatmap_pred - neighbor_gt) ** 2).mean(dim=(1, 2))
        weighted_loss = (smooth_weight[both_valid] * per_sample_l2[both_valid]).mean()
        loss = loss + weighted_loss
        count += 1
    return loss / max(count, 1)


# =============================================================================
# P.Head metric
# =============================================================================
def point_in_any_bbox(px, py, bboxes_norm):
    """检查归一化坐标点 (px, py) 是否在任意一个归一化 bbox 内."""
    for b in bboxes_norm:
        if b[0] <= px <= b[2] and b[1] <= py <= b[3]:
            return True
    return False


def compute_phead_metric(eval_dataset, pred_points, gt_points, inout_gts, is_video):
    """
    P.Head: 预测注视点落在头部框内的精度.
    
    对每个 in-frame 样本:
      - pred_on_head: 预测注视点是否落在任意人的头部框内
      - gt_on_head:   GT 注视点是否落在任意人的头部框内
      - P.Head = precision(gt_on_head, pred_on_head)
    
    即: 当模型预测"注视点在某人头上"时, GT 也确实在头上的比例.
    
    Args:
        eval_dataset: GazeDataset 或 GazeVideoDataset 实例
        pred_points:  list of (px, py) 归一化预测注视点
        gt_points:    list of (gx, gy) 归一化 GT 注视点
        inout_gts:    list of int (0 or 1)
        is_video:     bool
    Returns:
        phead: float
    """
    pred_on_head_list = []
    gt_on_head_list = []
    
    sample_idx = 0
    for pred_pt, gt_pt, inout in zip(pred_points, gt_points, inout_gts):
        if inout != 1:
            sample_idx += 1
            continue
        
        # 从 dataset 查找该样本对应帧的所有头部框
        all_heads = []
        if sample_idx < len(eval_dataset.data_idxs):
            if is_video:
                seq_idx, frame_idx, head_idx = eval_dataset.data_idxs[sample_idx]
                frame_data = eval_dataset.data[seq_idx]['frames'][frame_idx]
            else:
                img_idx, head_idx = eval_dataset.data_idxs[sample_idx]
                frame_data = eval_dataset.data[img_idx]
            all_heads = frame_data.get('all_head_bboxes_norm', [])
        
        if len(all_heads) == 0:
            sample_idx += 1
            continue
        
        px, py = pred_pt
        gx, gy = gt_pt
        
        pred_on_head = point_in_any_bbox(px, py, all_heads)
        gt_on_head = point_in_any_bbox(gx, gy, all_heads)
        
        pred_on_head_list.append(int(pred_on_head))
        gt_on_head_list.append(int(gt_on_head))
        
        sample_idx += 1
    
    if len(pred_on_head_list) == 0 or sum(pred_on_head_list) == 0:
        return float('nan')
    
    return precision_score(gt_on_head_list, pred_on_head_list, zero_division=0)


# =============================================================================
# Build balanced sampler
# =============================================================================
def build_balanced_sampler(dataset, is_video, local_rank=0):
    inout_labels = []
    for i in range(len(dataset.data_idxs)):
        if is_video:
            seq_idx, frame_idx, head_idx = dataset.data_idxs[i]
            label = dataset.data[seq_idx]['frames'][frame_idx]['heads'][head_idx]['inout']
        else:
            img_idx, head_idx = dataset.data_idxs[i]
            label = dataset.data[img_idx]['heads'][head_idx]['inout']
        inout_labels.append(label)
    in_count = sum(inout_labels)
    out_count = len(inout_labels) - in_count
    if local_rank == 0:
        print(f"  Dataset stats: total={len(inout_labels)}, "
              f"in={in_count} ({in_count/max(len(inout_labels),1):.1%}), "
              f"out={out_count} ({out_count/max(len(inout_labels),1):.1%})")
    if out_count == 0 or in_count == 0:
        return [1.0] * len(inout_labels)
    return [1.0 / in_count if l == 1 else 1.0 / out_count for l in inout_labels]


# =============================================================================
# Training loops (unchanged)
# =============================================================================
def train_epoch_temporal(model, train_dl, optimizer, heatmap_loss_fn, inout_loss_fn,
                          local_rank, epoch, args):
    model.train()
    if local_rank == 0:
        iterator = tqdm(train_dl, desc=f"Train Epoch {epoch+1}/{args.max_epochs}")
    else:
        iterator = train_dl
    optimizer.zero_grad()

    for cur_iter, batch in enumerate(iterator):
        imgs, bboxes, gazex, gazey, inout, heights, widths, heatmaps = batch
        imgs = imgs.to(local_rank)
        bboxes = bboxes.to(local_rank)
        heatmaps = heatmaps.to(local_rank)
        inout_tensor = inout.to(local_rank)

        is_accumulating = (cur_iter + 1) % args.accumulation_steps != 0
        from contextlib import nullcontext
        sync_context = model.no_sync() if is_accumulating else nullcontext()

        with sync_context:
            preds = model({"images": imgs, "bboxes": bboxes})
            heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)
            inout_preds = torch.stack(preds['inout']).squeeze(dim=1)

            T = imgs.shape[1]
            target_idx = T // 2
            target_heatmaps = heatmaps[:, target_idx]
            target_inout = inout_tensor[:, target_idx]
            valid_mask = target_inout.bool()

            if valid_mask.any():
                safe_hm = torch.clamp(heatmap_preds[valid_mask], 1e-6, 1.0 - 1e-6)
                heatmap_loss = heatmap_loss_fn(safe_hm, target_heatmaps[valid_mask])
            else:
                heatmap_loss = heatmap_preds.sum() * 0.0

            inout_loss = inout_loss_fn(inout_preds, target_inout.float())
            loss = heatmap_loss + args.inout_loss_lambda * inout_loss

#######################创新点2时序一致性损失#############################
            if args.temporal_consistency_lambda > 0:
                tc_loss = compute_temporal_consistency_loss(
                    heatmap_preds, heatmaps, bboxes, inout_tensor,
                    target_idx, args.tc_shift_threshold)
                loss = loss + args.temporal_consistency_lambda * tc_loss

            loss = loss / args.accumulation_steps
            loss.backward()

        if not is_accumulating or (cur_iter + 1) == len(iterator):
            optimizer.step()
            optimizer.zero_grad()
            if local_rank == 0:
                iterator.set_postfix({'loss': f"{(loss.item() * args.accumulation_steps):.4f}"})


def train_epoch_static(model, train_dl, optimizer, heatmap_loss_fn, inout_loss_fn,
                        local_rank, epoch, args):
    model.train()
    if local_rank == 0:
        iterator = tqdm(train_dl, desc=f"Train Epoch {epoch+1}/{args.max_epochs}")
    else:
        iterator = train_dl
    optimizer.zero_grad()

    for cur_iter, batch in enumerate(iterator):
        imgs, bboxes, gazex, gazey, inout, heights, widths, heatmaps = batch
        is_accumulating = (cur_iter + 1) % args.accumulation_steps != 0
        from contextlib import nullcontext
        sync_context = model.no_sync() if is_accumulating else nullcontext()

        with sync_context:
            preds = model({"images": imgs.to(local_rank), "bboxes": [[b] for b in bboxes]})
            heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)
            inout_preds = torch.stack(preds['inout']).squeeze(dim=1)

            safe_hm = torch.clamp(heatmap_preds, 1e-6, 1.0 - 1e-6)
            safe_io = torch.clamp(inout_preds, 1e-6, 1.0 - 1e-6)

            inout_mask = inout.bool()
            if inout_mask.any():
                heatmap_loss = heatmap_loss_fn(safe_hm[inout_mask], heatmaps[inout_mask].to(local_rank))
            else:
                heatmap_loss = safe_hm.sum() * 0.0

            inout_loss = inout_loss_fn(safe_io, inout.float().to(local_rank))
            loss = heatmap_loss + args.inout_loss_lambda * inout_loss

            loss = loss / args.accumulation_steps
            loss.backward()

        if not is_accumulating or (cur_iter + 1) == len(iterator):
            optimizer.step()
            optimizer.zero_grad()
            if local_rank == 0:
                iterator.set_postfix({'loss': f"{(loss.item() * args.accumulation_steps):.4f}"})


# =============================================================================
# Eval loops (with P.Head support)
# =============================================================================
def eval_temporal(model_module, eval_dl, local_rank):
    l2s, aucs = [], []
    all_inout_preds, all_inout_gts = [], []
    all_pred_points, all_gt_points = [], []  # ★ for P.Head ★

    for batch in tqdm(eval_dl, desc="Eval"):
        imgs, bboxes, gazex, gazey, inout, heights, widths = batch
        T = imgs.shape[1]
        target_idx = T // 2

        with torch.no_grad():
            preds = model_module({
                "images": imgs.to(local_rank),
                "bboxes": bboxes.to(local_rank)
            })
        heatmap_preds = torch.stack(preds['heatmap']).squeeze(1)
        inout_preds = torch.stack(preds['inout']).squeeze(1)

        target_inout = inout[:, target_idx]
        target_gazex = gazex[:, target_idx]
        target_gazey = gazey[:, target_idx]

        for i in range(heatmap_preds.shape[0]):
            # ★ 获取预测注视点 (归一化坐标) ★
            hm = heatmap_preds[i]
            peak_idx = hm.flatten().argmax()
            pred_y = (peak_idx // hm.shape[1]).float() / hm.shape[0]
            pred_x = (peak_idx % hm.shape[1]).float() / hm.shape[1]
            all_pred_points.append((pred_x.item(), pred_y.item()))

            if target_inout[i] == 1:
                gx = target_gazex[i][0].item() if hasattr(target_gazex[i], '__len__') else target_gazex[i].item()
                gy = target_gazey[i][0].item() if hasattr(target_gazey[i], '__len__') else target_gazey[i].item()
                all_gt_points.append((gx, gy))
                try:
                    auc = vat_auc(hm, target_gazex[i][0], target_gazey[i][0])
                    aucs.append(auc)
                except (ValueError, IndexError):
                    pass
                l2 = vat_l2(hm, target_gazex[i][0], target_gazey[i][0])
                l2s.append(l2)
            else:
                all_gt_points.append((-1.0, -1.0))

            all_inout_preds.append(inout_preds[i].item())
            all_inout_gts.append(target_inout[i].item())

    return l2s, aucs, all_inout_preds, all_inout_gts, all_pred_points, all_gt_points


def eval_static(model_module, eval_dl, local_rank):
    l2s, aucs = [], []
    all_inout_preds, all_inout_gts = [], []
    all_pred_points, all_gt_points = [], []  # ★ for P.Head ★

    for batch in tqdm(eval_dl, desc="Eval"):
        imgs, bboxes, gazex, gazey, inout, heights, widths = batch

        with torch.no_grad():
            preds = model_module({
                "images": imgs.to(local_rank),
                "bboxes": [[b] for b in bboxes]
            })
        heatmap_preds = torch.stack(preds['heatmap']).squeeze(1)
        if preds['inout'] is not None:
            inout_preds = torch.stack(preds['inout']).squeeze(1)
        else:
            inout_preds = torch.ones(heatmap_preds.shape[0], device=heatmap_preds.device)

        for i in range(heatmap_preds.shape[0]):
            hm = heatmap_preds[i]
            peak_idx = hm.flatten().argmax()
            pred_y = (peak_idx // hm.shape[1]).float() / hm.shape[0]
            pred_x = (peak_idx % hm.shape[1]).float() / hm.shape[1]
            all_pred_points.append((pred_x.item(), pred_y.item()))

            if inout[i] == 1:
                gx = gazex[i][0] if isinstance(gazex[i], (list, tuple)) else gazex[i].item()
                gy = gazey[i][0] if isinstance(gazey[i], (list, tuple)) else gazey[i].item()
                if isinstance(gx, torch.Tensor):
                    gx = gx.item()
                if isinstance(gy, torch.Tensor):
                    gy = gy.item()
                all_gt_points.append((gx, gy))
                try:
                    auc = vat_auc(hm, gazex[i][0], gazey[i][0])
                    aucs.append(auc)
                except (ValueError, IndexError):
                    pass
                l2 = vat_l2(hm, gazex[i][0], gazey[i][0])
                l2s.append(l2)
            else:
                all_gt_points.append((-1.0, -1.0))

            all_inout_preds.append(inout_preds[i].item())
            all_inout_gts.append(inout[i].item() if isinstance(inout[i], torch.Tensor) else inout[i])

    return l2s, aucs, all_inout_preds, all_inout_gts, all_pred_points, all_gt_points


# =============================================================================
# Main
# =============================================================================
def main():
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    if local_rank == 0:
        mode_str = "static" if args.static else "temporal"
        exp_dir = os.path.join(
            args.ckpt_save_dir, args.exp_name,
            f"{mode_str}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        )
        os.makedirs(exp_dir, exist_ok=True)
        print(f"Experiment dir: {exp_dir}")

    # ====== 模型加载 ======
    if args.init_model and not args.static:
        base_model, transform = get_gazelle_model(args.init_model)
        base_model.load_gazelle_state_dict(
            torch.load(args.init_ckpt, map_location='cpu', weights_only=True))
        if local_rank == 0:
            print(f"Loaded base checkpoint: {args.init_ckpt} (model: {args.init_model})")
        model, _ = get_gazelle_model(args.model)
        model.load_gazelle_state_dict(base_model.get_gazelle_state_dict())
        del base_model
        if local_rank == 0:
            print(f"Transferred weights to temporal model: {args.model}")
    else:
        model, transform = get_gazelle_model(args.model)
        model.load_gazelle_state_dict(
            torch.load(args.init_ckpt, map_location='cpu', weights_only=True))
        if local_rank == 0:
            print(f"Loaded checkpoint: {args.init_ckpt} (model: {args.model})")

    model.to(local_rank)
    for param in model.backbone.parameters():
        param.requires_grad = False

    if local_rank == 0:
        print(f"Mode: {'static' if args.static else 'temporal'}")
        print(f"Learnable params: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # ====== 训练数据 ======
    if args.static:
        train_dataset = GazeDataset(
            dataset_name='childplay', path=args.data_path, split=args.train_split,
            transform=transform, in_frame_only=False, sample_rate=args.frame_sample_every)
        is_video = False
    else:
        train_dataset = GazeVideoDataset(
            dataset_name='childplay', path=args.data_path, split=args.train_split,
            transform=transform, clip_length=args.clip_length,
            sample_rate=args.sample_rate, in_frame_only=False)
        is_video = True

    if args.balanced_sampling:
        if local_rank == 0:
            print("Building class-balanced sampler...")
        weights = build_balanced_sampler(train_dataset, is_video, local_rank)
        train_sampler = DistributedWeightedSampler(weights=weights, num_samples=len(train_dataset))
    else:
        if local_rank == 0:
            print("Using standard DistributedSampler")
        train_sampler = DistributedSampler(train_dataset)

    train_dl = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=False,
        sampler=train_sampler, collate_fn=collate_fn, num_workers=args.n_workers)

    if local_rank == 0:
        print(f"Train dataset: {len(train_dataset)} samples")

    # ====== 评估数据 ======
    if local_rank == 0:
        if args.static:
            eval_dataset = GazeDataset(
                dataset_name='childplay', path=args.data_path, split=args.eval_split,
                transform=transform, in_frame_only=False, sample_rate=args.frame_sample_every)
        else:
            eval_dataset = GazeVideoDataset(
                dataset_name='childplay', path=args.data_path, split=args.eval_split,
                transform=transform, clip_length=args.clip_length,
                sample_rate=args.sample_rate, in_frame_only=False)
        eval_dl = torch.utils.data.DataLoader(
            eval_dataset, batch_size=args.batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=args.n_workers)
        print(f"Eval dataset: {len(eval_dataset)} samples")

    # ====== Loss ======
    heatmap_loss_fn = nn.BCELoss()
    inout_loss_fn = nn.BCELoss()

    # ====== Optimizer ======
    if args.static:
        param_groups = [
            {'params': [p for n, p in model.named_parameters()
                        if "inout" in n and p.requires_grad], 'lr': args.lr_inout},
            {'params': [p for n, p in model.named_parameters()
                        if "inout" not in n and p.requires_grad], 'lr': args.lr_non_inout},
        ]
    else:
        param_groups = [
            {'params': [p for n, p in model.named_parameters()
                        if "inout" in n and p.requires_grad], 'lr': args.lr_inout},
            {'params': [p for n, p in model.named_parameters()
                        if "temporal" in n and "inout" not in n and p.requires_grad],
             'lr': 1e-3, 'weight_decay': 1e-4},
            {'params': [p for n, p in model.named_parameters()
                        if "temporal" not in n and "inout" not in n and p.requires_grad],
             'lr': args.lr_non_inout},
        ]
    param_groups = [g for g in param_groups if len(g['params']) > 0]
    optimizer = torch.optim.Adam(param_groups)

    if local_rank == 0:
        for i, g in enumerate(param_groups):
            print(f"  Param group {i}: {len(g['params'])} params, lr={g['lr']}")

    # ====== 训练循环 ======
    best_l2 = float('inf')
    best_epoch = -1

    for epoch in range(args.max_epochs):
        train_sampler.set_epoch(epoch)

        if args.static:
            train_epoch_static(model, train_dl, optimizer, heatmap_loss_fn,
                               inout_loss_fn, local_rank, epoch, args)
        else:
            train_epoch_temporal(model, train_dl, optimizer, heatmap_loss_fn,
                                 inout_loss_fn, local_rank, epoch, args)

        if local_rank == 0:
            ckpt_path = os.path.join(exp_dir, f'epoch_{epoch}.pt')
            torch.save(model.module.get_gazelle_state_dict(), ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")

            if hasattr(model.module, 'temporal_attn'):
                import math as _math
                g = model.module.temporal_attn.gate.item()
                print(f"  Temporal gate: raw={g:.4f}, sigmoid={1/(1+_math.exp(-g)):.4f}")

            print(f"Running evaluation for Epoch {epoch+1}")
            model.eval()

            if args.static:
                l2s, aucs, io_preds, io_gts, pred_pts, gt_pts = eval_static(
                    model.module, eval_dl, local_rank)
                eval_is_video = False
            else:
                l2s, aucs, io_preds, io_gts, pred_pts, gt_pts = eval_temporal(
                    model.module, eval_dl, local_rank)
                eval_is_video = True

            epoch_l2 = np.mean(l2s) if l2s else float('nan')
            epoch_auc = np.mean(aucs) if aucs else float('nan')
            has_both = len(set(io_gts)) > 1
            epoch_ap = average_precision_score(io_gts, io_preds) if has_both else float('nan')

            # ★ P.Head metric ★
            epoch_phead = compute_phead_metric(
                eval_dataset, pred_pts, gt_pts,
                [int(g) for g in io_gts],
                is_video=eval_is_video
            )

            print(f"EVAL Epoch {epoch+1}: AUC={epoch_auc:.4f}, L2={epoch_l2:.4f}, "
                  f"AP={epoch_ap:.4f}, P.Head={epoch_phead:.4f}")

            if epoch_l2 < best_l2:
                best_l2 = epoch_l2
                best_epoch = epoch
                best_path = os.path.join(exp_dir, 'best.pt')
                torch.save(model.module.get_gazelle_state_dict(), best_path)
                print(f"  ★ New best L2={best_l2:.4f}, saved to {best_path}")

        dist.barrier()

    if local_rank == 0:
        print(f"\nCompleted. Best L2={best_l2:.4f} at epoch {best_epoch+1}")

    dist.destroy_process_group()


if __name__ == '__main__':
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    main()