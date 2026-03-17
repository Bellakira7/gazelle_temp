import argparse
from datetime import datetime
import numpy as np
import os
import random
from sklearn.metrics import average_precision_score
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys

import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)
from gazelle.dataloader import GazeDataset, collate_fn, GazeVideoDataset

from gazelle.model import get_gazelle_model
from gazelle.utils import vat_auc, vat_l2

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default="gazelle_mst_dinov2_vitb14_inout",
                    help='temporal model name')
parser.add_argument('--init_model', type=str, default="gazelle_ms_dinov2_vitb14",
                    help='static model name used for loading init_ckpt')
parser.add_argument('--init_ckpt', type=str, default='./checkpoints/gazelle_ms_dinov2_vitb14.pt',
                    help='checkpoint from Phase 1 (GazeFollow training)')
parser.add_argument('--data_path', type=str, default='./data/videoattentiontarget')
parser.add_argument('--frame_sample_every', type=int, default=6)
parser.add_argument('--ckpt_save_dir', type=str, default='./experiments')
parser.add_argument('--exp_name', type=str, default='train_vat_temporal')
parser.add_argument('--log_iter', type=int, default=10)
parser.add_argument('--max_epochs', type=int, default=8)
parser.add_argument('--batch_size', type=int, default=60)
parser.add_argument('--inout_loss_lambda', type=float, default=1.0)
parser.add_argument('--lr_non_inout', type=float, default=1e-5)
parser.add_argument('--lr_inout', type=float, default=1e-2)
parser.add_argument('--n_workers', type=int, default=8)
parser.add_argument('--clip_length', type=int, default=7, help='number of frames per clip')
parser.add_argument('--sample_rate', type=int, default=5, help='temporal stride between frames')
parser.add_argument('--accumulation_steps', type=int, default=1)

# ====== 思路一: 多尺度辅助注视方向损失 ======
parser.add_argument('--gaze_dir_lambda', type=float, default=0.5,
                    help='weight for auxiliary gaze direction loss (fused)')
parser.add_argument('--scale_dir_lambda', type=float, default=0.3,
                    help='total weight for scale-wise auxiliary gaze direction losses')
parser.add_argument('--scale_dir_weighting', type=str, default='inverse',
                    choices=['uniform', 'inverse', 'adaptive'],
                    help='how to weight per-scale direction losses')

# ====== 思路二: 融合权重正则化 ======
parser.add_argument('--entropy_lambda', type=float, default=0.01,
                    help='weight for fusion weight entropy regularization (anti-collapse)')
parser.add_argument('--diversity_lambda', type=float, default=0.005,
                    help='weight for batch diversity regularization on fusion weights')

args = parser.parse_args()


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.6, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCELoss(reduction='none')

    def forward(self, inputs, targets):
        bce_loss = self.bce(inputs, targets)
        pt = torch.where(targets == 1.0, inputs, 1.0 - inputs)
        focal_weight = (1.0 - pt) ** self.gamma
        alpha_weight = torch.where(targets == 1.0, self.alpha, 1.0 - self.alpha)
        loss = alpha_weight * focal_weight * bce_loss
        return torch.mean(loss)


# =============================================================================
# 思路一: 计算多尺度辅助注视方向损失
# =============================================================================
def compute_scale_wise_gaze_dir_loss(scale_gaze_dirs, gt_dir, valid_mask=None,
                                      weighting='inverse', fusion_weights=None):
    """
    计算逐尺度的辅助注视方向余弦损失。
    
    Args:
        scale_gaze_dirs: list of K tensors, each (B, 2) — 各尺度的方向预测
        gt_dir: (B, 2) — 归一化的GT注视方向
        valid_mask: (B,) bool — 哪些样本有效 (in-frame)
        weighting: str — 权重策略
        fusion_weights: (B, K, H, W) — 融合权重 (adaptive模式需要)
    
    Returns:
        loss: scalar
        per_scale_losses: list of K scalars
    """
    K = len(scale_gaze_dirs)
    per_scale_losses = []

    for k in range(K):
        pred_k = scale_gaze_dirs[k]  # (B, 2)
        if valid_mask is not None and valid_mask.any():
            cos_sim = (pred_k[valid_mask] * gt_dir[valid_mask]).sum(dim=-1)
        elif valid_mask is not None:
            per_scale_losses.append(torch.tensor(0.0, device=pred_k.device))
            continue
        else:
            cos_sim = (pred_k * gt_dir).sum(dim=-1)
        per_scale_losses.append((1.0 - cos_sim).mean())

    # 计算各尺度权重 beta_k
    if weighting == 'uniform':
        betas = [1.0 / K] * K

    elif weighting == 'inverse':
        # 反向加权: 浅层权重更大, 深层更小
        raw = [K - k for k in range(K)]
        total = sum(raw)
        betas = [r / total for r in raw]

    elif weighting == 'adaptive':
        # 自适应: 融合权重低的层给更强监督
        if fusion_weights is not None:
            with torch.no_grad():
                avg_fw = fusion_weights.mean(dim=(0, 2, 3))  # (K,)
                inv_fw = 1.0 / (avg_fw + 1e-6)
                betas_tensor = inv_fw / inv_fw.sum()
                betas = betas_tensor.tolist()
        else:
            raw = [K - k for k in range(K)]
            total = sum(raw)
            betas = [r / total for r in raw]
    else:
        betas = [1.0 / K] * K

    loss = sum(b * l for b, l in zip(betas, per_scale_losses))
    return loss, per_scale_losses


# =============================================================================
# 思路二: 融合权重 Batch 多样性正则化
# =============================================================================
def compute_fusion_diversity_loss(fusion_weights):
    """
    鼓励同一 batch 内不同样本的融合权重分布有差异。
    
    Args:
        fusion_weights: (B, K, H, W) — 归一化的融合权重
    
    Returns:
        diversity_loss: scalar
    """
    B = fusion_weights.shape[0]
    if B < 2:
        return torch.tensor(0.0, device=fusion_weights.device)

    # 空间平均得到每个样本的尺度分布: (B, K)
    w_dist = fusion_weights.mean(dim=(2, 3))
    w_dist = w_dist / (w_dist.sum(dim=1, keepdim=True) + 1e-8)

    # 计算 batch 内 cosine similarity
    w_norm = F.normalize(w_dist, dim=1)
    sim_matrix = torch.mm(w_norm, w_norm.t())

    mask = torch.triu(torch.ones(B, B, device=fusion_weights.device), diagonal=1).bool()
    pairwise_sim = sim_matrix[mask]

    # 最小化平均相似度 = 最大化多样性
    diversity_loss = pairwise_sim.mean()
    return diversity_loss


def compute_fusion_entropy_loss(fusion_weights):
    """
    思路二: 正熵正则 — 防止融合权重坍缩到单一层。
    
    Args:
        fusion_weights: (B, K, H, W)
    
    Returns:
        neg_entropy: scalar (最小化 = 最大化熵 = 防止坍缩)
    """
    eps = 1e-8
    entropy = -torch.sum(fusion_weights * torch.log(fusion_weights + eps), dim=1)
    neg_entropy = -entropy.mean()
    return neg_entropy


def main():
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    if local_rank == 0:
        exp_dir = os.path.join(args.ckpt_save_dir, args.exp_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        os.makedirs(exp_dir, exist_ok=True)

    # ====== 两阶段模型加载 ======
    base_model, transform = get_gazelle_model(args.init_model)
    base_model.load_gazelle_state_dict(
        torch.load(args.init_ckpt, map_location='cpu', weights_only=True)
    )
    if local_rank == 0:
        print(f"Loaded Phase 1 checkpoint from {args.init_ckpt} (model: {args.init_model})")

    model, _ = get_gazelle_model(args.model)
    if local_rank == 0:
        print(f"Created temporal model: {args.model}")

    model.load_gazelle_state_dict(base_model.get_gazelle_state_dict())
    del base_model

    if local_rank == 0:
        print("Transferred static weights to temporal model")
        print(f"  (temporal_attn + scale_gaze_dir_heads randomly initialized, rest from checkpoint)")

    model.to(local_rank)

    for param in model.backbone.parameters(): 
        param.requires_grad = False
        
    if local_rank == 0:
        print(f"Learnable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
        print(f"Scale-wise dir loss: weighting={args.scale_dir_weighting}, lambda={args.scale_dir_lambda}")
        print(f"Entropy lambda={args.entropy_lambda}, Diversity lambda={args.diversity_lambda}")

    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True) 

    train_dataset = GazeVideoDataset(
        dataset_name="videoattentiontarget", 
        path=args.data_path, 
        split="train", 
        transform=transform, 
        clip_length=args.clip_length,
        sample_rate=args.sample_rate,
        in_frame_only=False
    )
    
    train_sampler = DistributedSampler(train_dataset)
    train_dl = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=False, 
        sampler=train_sampler, collate_fn=collate_fn, num_workers=args.n_workers
    )
    
    if local_rank == 0:
        eval_dataset = GazeVideoDataset(
            dataset_name='videoattentiontarget', 
            path=args.data_path, 
            split='test', 
            transform=transform, 
            in_frame_only=False, 
            sample_rate=args.sample_rate,
            clip_length=args.clip_length
        )
        eval_dl = torch.utils.data.DataLoader(
            eval_dataset, batch_size=args.batch_size, shuffle=False,
            collate_fn=collate_fn, num_workers=args.n_workers
        )

    heatmap_loss_fn = nn.BCELoss()
    inout_loss_fn = FocalLoss(alpha=0.6, gamma=2.0)

    # 分组学习率: inout头 / 时序模块 / scale_gaze_dir头 / 其他
    param_groups = [
        {'params': [p for n, p in model.named_parameters() 
                    if "inout" in n and p.requires_grad], 
         'lr': args.lr_inout},
        {'params': [p for n, p in model.named_parameters() 
                    if "temporal" in n and "inout" not in n and p.requires_grad], 
         'lr': 1e-3,
         'weight_decay': 1e-4},
        # 思路一: scale_gaze_dir heads 使用中等学习率 (推理时丢弃, 可以激进一点)
        {'params': [p for n, p in model.named_parameters() 
                    if "scale_gaze_dir" in n and p.requires_grad], 
         'lr': 1e-3},
        {'params': [p for n, p in model.named_parameters() 
                    if "temporal" not in n and "inout" not in n 
                    and "scale_gaze_dir" not in n and p.requires_grad], 
         'lr': args.lr_non_inout},
    ]
    param_groups = [g for g in param_groups if len(g['params']) > 0]
    optimizer = torch.optim.Adam(param_groups)

    if local_rank == 0:
        for i, g in enumerate(param_groups):
            print(f"  Param group {i}: {len(g['params'])} params, lr={g['lr']}")

    for epoch in range(args.max_epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        
        if local_rank == 0:
            train_iterator = tqdm(train_dl, desc=f"Train Epoch {epoch+1}/{args.max_epochs}")
        else:
            train_iterator = train_dl

        optimizer.zero_grad()

        for cur_iter, batch in enumerate(train_iterator):
            imgs, bboxes, gazex, gazey, inout, heights, widths, heatmaps = batch
            
            imgs = imgs.to(local_rank)           # (B, T, C, H, W)
            bboxes = bboxes.to(local_rank)       # (B, T, 4)
            heatmaps = heatmaps.to(local_rank)   # (B, T, 64, 64)
            inout_tensor = inout.to(local_rank)  # (B, T)
            
            is_accumulating = (cur_iter + 1) % args.accumulation_steps != 0

            from contextlib import nullcontext
            sync_context = model.no_sync() if is_accumulating else nullcontext()

            with sync_context:
                preds = model({"images": imgs, "bboxes": bboxes})
                heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)  # (B, 64, 64)
                inout_preds = torch.stack(preds['inout']).squeeze(dim=1)      # (B,)

                T = imgs.shape[1] 
                target_idx = T // 2 
                target_heatmaps = heatmaps[:, target_idx]
                target_inout = inout_tensor[:, target_idx]

                valid_mask = target_inout.bool()
                
                if valid_mask.any():
                    heatmap_loss = heatmap_loss_fn(heatmap_preds[valid_mask], target_heatmaps[valid_mask])
                else:
                    heatmap_loss = heatmap_preds.sum() * 0.0

                inout_loss = inout_loss_fn(inout_preds, target_inout.float())
                loss = heatmap_loss + args.inout_loss_lambda * inout_loss

                # ============================================================
                # 计算 GT 注视方向 (思路一 & 原始辅助损失共用)
                # ============================================================
                bbox_mid = bboxes[:, target_idx]  # (B, 4)
                head_cx = (bbox_mid[:, 0] + bbox_mid[:, 2]) / 2.0
                head_cy = (bbox_mid[:, 1] + bbox_mid[:, 3]) / 2.0
                gt_gx = gazex[:, target_idx, 0].float().to(local_rank)
                gt_gy = gazey[:, target_idx, 0].float().to(local_rank)
                gt_dir = torch.stack([gt_gx - head_cx, gt_gy - head_cy], dim=-1)
                gt_dir = F.normalize(gt_dir, dim=-1)

                # --- 原始: 融合后的辅助注视方向损失 ---
                if preds.get('gaze_dir') is not None and valid_mask.any() and args.gaze_dir_lambda > 0:
                    gaze_dir_preds = torch.stack(preds['gaze_dir']).squeeze(dim=1)  # (B, 2)
                    cos_sim = (gaze_dir_preds[valid_mask] * gt_dir[valid_mask]).sum(dim=-1)
                    gaze_dir_loss = (1.0 - cos_sim).mean()
                    loss = loss + args.gaze_dir_lambda * gaze_dir_loss

                # ============================================================
                # 思路一: 多尺度辅助注视方向损失
                # ============================================================
                if preds.get('scale_gaze_dirs') is not None and args.scale_dir_lambda > 0:
                    scale_gaze_dirs = preds['scale_gaze_dirs']
                    if isinstance(scale_gaze_dirs[0], list):
                        scale_gaze_dirs = [torch.stack(s).squeeze(1) for s in scale_gaze_dirs]

                    fusion_w = preds.get('fusion_weights', None)

                    scale_dir_loss, per_scale_losses = compute_scale_wise_gaze_dir_loss(
                        scale_gaze_dirs=scale_gaze_dirs,
                        gt_dir=gt_dir,
                        valid_mask=valid_mask,  # VAT: 只对 in-frame 样本计算
                        weighting=args.scale_dir_weighting,
                        fusion_weights=fusion_w
                    )
                    loss = loss + args.scale_dir_lambda * scale_dir_loss

                # ============================================================
                # 思路二: 融合权重正则化 (熵 + batch 多样性)
                # ============================================================
                if preds.get('fusion_weights') is not None:
                    fusion_w = preds['fusion_weights']
                    # 处理时序模型可能返回 list 的情况
                    if isinstance(fusion_w, list):
                        fusion_w = torch.stack(fusion_w, dim=1)  # (B, T, K, H, W)
                        # 只取中间帧的融合权重来计算正则
                        fusion_w = fusion_w[:, target_idx]  # (B, K, H, W)

                    # (a) 熵正则: 防止坍缩
                    if args.entropy_lambda > 0:
                        entropy_loss = compute_fusion_entropy_loss(fusion_w)
                        loss = loss + args.entropy_lambda * entropy_loss

                    # (b) Batch 多样性正则
                    if args.diversity_lambda > 0:
                        diversity_loss = compute_fusion_diversity_loss(fusion_w)
                        loss = loss + args.diversity_lambda * diversity_loss

                loss = loss / args.accumulation_steps
                loss.backward()

            if not is_accumulating or (cur_iter + 1) == len(train_iterator):
                optimizer.step()
                optimizer.zero_grad() 

                if local_rank == 0:
                    train_iterator.set_postfix({'loss': f"{(loss.item() * args.accumulation_steps):.4f}"})

        # Save & Eval (only rank 0)
        if local_rank == 0:
            ckpt_path = os.path.join(exp_dir, 'epoch_{}.pt'.format(epoch))
            torch.save(model.module.get_gazelle_state_dict(), ckpt_path)
            print("Saved checkpoint to {}".format(ckpt_path))

            # Monitor temporal gate
            if hasattr(model.module, 'temporal_attn'):
                import math
                g = model.module.temporal_attn.gate.item()
                print(f"  Temporal gate: raw={g:.4f}, sigmoid={1/(1+math.exp(-g)):.4f}")

            # ====== 思路一/二 诊断: 融合权重统计 ======
            if preds.get('fusion_weights') is not None:
                with torch.no_grad():
                    fw = preds['fusion_weights']
                    if isinstance(fw, list):
                        fw = torch.stack(fw, dim=1)[:, target_idx]
                    fw_mean = fw.mean(dim=(0, 2, 3))
                    fw_std = fw.mean(dim=(2, 3)).std(dim=0)
                    print(f"  Fusion weights per scale (mean): {fw_mean.cpu().numpy().round(4)}")
                    print(f"  Fusion weights per scale (batch std): {fw_std.cpu().numpy().round(4)}")

            print(f"Running evaluation for Epoch {epoch+1}")
            model.eval()
            l2s = []
            aucs = []
            all_inout_preds = []
            all_inout_gts = []
            
            eval_iterator = tqdm(eval_dl, desc=f"Eval Epoch {epoch+1}")
            
            for cur_iter, batch in enumerate(eval_iterator):
                imgs, bboxes, gazex, gazey, inout, heights, widths = batch

                T = imgs.shape[1]
                target_idx = T // 2

                with torch.no_grad():
                    preds = model.module({
                        "images": imgs.to(local_rank),
                        "bboxes": bboxes.to(local_rank)
                    })

                heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)
                inout_preds = torch.stack(preds['inout']).squeeze(dim=1)
                
                target_inout = inout[:, target_idx]
                target_gazex = gazex[:, target_idx]
                target_gazey = gazey[:, target_idx]
                
                for i in range(heatmap_preds.shape[0]):
                    if target_inout[i] == 1: 
                        auc = vat_auc(heatmap_preds[i], target_gazex[i][0], target_gazey[i][0])
                        l2 = vat_l2(heatmap_preds[i], target_gazex[i][0], target_gazey[i][0])
                        aucs.append(auc)
                        l2s.append(l2)
                        
                    all_inout_preds.append(inout_preds[i].item())
                    all_inout_gts.append(target_inout[i].item())

            epoch_l2 = np.mean(l2s)
            epoch_auc = np.mean(aucs)
            epoch_inout_ap = average_precision_score(all_inout_gts, all_inout_preds)

            print("EVAL RESULT: AUC={}, L2={}, Inout AP={}".format(
                round(epoch_auc, 4), round(epoch_l2, 4), round(epoch_inout_ap, 4)))

        dist.barrier()

    dist.destroy_process_group()

if __name__ == '__main__':
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    main()