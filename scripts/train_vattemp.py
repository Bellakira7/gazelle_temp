import argparse
from datetime import datetime
import numpy as np
import os
import random
import urllib.request
import urllib.parse
from sklearn.metrics import average_precision_score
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

# ====== Innovation 3: Temporal Consistency Loss ======
parser.add_argument('--temporal_consistency_lambda', type=float, default=0.5,
                    help='weight for temporal consistency loss (0=disabled for ablation)')
parser.add_argument('--tc_shift_threshold', type=float, default=0.05,
                    help='head shift threshold above which consistency weight drops to ~0')

# ====== Innovation 3: Class-balanced sampling ======
parser.add_argument('--balanced_sampling', action='store_true', default=True,
                    help='use class-balanced sampling for in/out')
parser.add_argument('--no_balanced_sampling', dest='balanced_sampling', action='store_false',
                    help='disable class-balanced sampling (for ablation)')

args = parser.parse_args()


# =============================================================================
# DDP-compatible Weighted Sampler
# =============================================================================
class DistributedWeightedSampler(torch.utils.data.Sampler):
    """
    DDP 兼容的加权采样器。
    
    工作流程:
    1. 每个 epoch 用 (seed + epoch) 生成全局一致的随机数生成器
    2. 用 torch.multinomial 根据权重做有放回采样, 得到全局索引列表
    3. 按 rank 切片, 每个 GPU 拿到不重叠的子集
    4. set_epoch() 保证每个 epoch 采样不同
    """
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

        indices = torch.multinomial(
            self.weights, self.total_size, replacement=True, generator=g
        ).tolist()

        indices = indices[self.rank::self.num_replicas]
        assert len(indices) == self.num_samples_per_rank
        return iter(indices)

    def __len__(self):
        return self.num_samples_per_rank

    def set_epoch(self, epoch):
        self.epoch = epoch


# =============================================================================
# Loss functions
# =============================================================================
class FocalLoss(nn.Module):
    """Focal Loss for in/out classification."""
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
# Innovation 3: Temporal Consistency Loss
# =============================================================================
def compute_temporal_consistency_loss(heatmap_pred, gt_heatmaps, bboxes, inout,
                                       target_idx, shift_threshold=0.05):
    """
    时序一致性损失: 当头部几乎没动时, 中间帧的预测应与相邻帧的 GT 一致.
    """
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
# Build balanced sampler for GazeVideoDataset
# =============================================================================
def build_balanced_sampler_video(dataset, local_rank=0):
    """
    根据中间帧的 in/out 标签构建类别平衡的采样权重。
    
    GazeVideoDataset 的 data_idxs 结构:
      - 视频: (seq_idx, frame_idx, head_idx)
      - 静态图: (img_idx, head_idx)
    
    对于视频, 我们取中间帧 (即 frame_idx 对应的帧) 的 inout 标签作为该 clip 的类别。
    """
    inout_labels = []

    for i in range(len(dataset.data_idxs)):
        if dataset.is_video:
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
              f"in-frame={in_count} ({in_count/len(inout_labels):.1%}), "
              f"out-frame={out_count} ({out_count/len(inout_labels):.1%})")

    if out_count == 0 or in_count == 0:
        weights = [1.0] * len(inout_labels)
    else:
        weights = [1.0 / in_count if label == 1 else 1.0 / out_count
                   for label in inout_labels]

    return weights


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

    model.to(local_rank)

    for param in model.backbone.parameters():
        param.requires_grad = False

    if local_rank == 0:
        print(f"Learnable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
        print(f"Temporal consistency: lambda={args.temporal_consistency_lambda}, "
              f"shift_threshold={args.tc_shift_threshold}")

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

    # ★ Class-balanced sampling ★
    if args.balanced_sampling:
        if local_rank == 0:
            print("Building class-balanced sampler for video dataset...")
        weights = build_balanced_sampler_video(train_dataset, local_rank)
        train_sampler = DistributedWeightedSampler(
            weights=weights,
            num_samples=len(train_dataset),
        )
    else:
        if local_rank == 0:
            print("Using standard DistributedSampler (no balancing)")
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
################把第二个fn由bce换成了focalloss#############
    inout_loss_fn = FocalLoss(alpha=0.6, gamma=2.0)

    # 分组学习率: inout头 / 时序模块 / 其他
    param_groups = [
        {'params': [p for n, p in model.named_parameters()
                    if "inout" in n and p.requires_grad],
         'lr': args.lr_inout},
        {'params': [p for n, p in model.named_parameters()
                    if "temporal" in n and "inout" not in n and p.requires_grad],
         'lr': 1e-3,
         'weight_decay': 1e-4},
        {'params': [p for n, p in model.named_parameters()
                    if "temporal" not in n and "inout" not in n and p.requires_grad],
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
                    safe_hm = torch.clamp(heatmap_preds[valid_mask], min=1e-6, max=1.0 - 1e-6)
                    heatmap_loss = heatmap_loss_fn(safe_hm, target_heatmaps[valid_mask])
                else:
                    heatmap_loss = heatmap_preds.sum() * 0.0

                inout_loss = inout_loss_fn(inout_preds, target_inout.float())

                loss = heatmap_loss + args.inout_loss_lambda * inout_loss

                # ★ Temporal Consistency Loss ★
                if args.temporal_consistency_lambda > 0:
                    tc_loss = compute_temporal_consistency_loss(
                        heatmap_pred=heatmap_preds,
                        gt_heatmaps=heatmaps,
                        bboxes=bboxes,
                        inout=inout_tensor,
                        target_idx=target_idx,
                        shift_threshold=args.tc_shift_threshold
                    )
                    loss = loss + args.temporal_consistency_lambda * tc_loss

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

            if hasattr(model.module, 'temporal_attn'):
                import math as _math
                g = model.module.temporal_attn.gate.item()
                print(f"  Temporal gate: raw={g:.4f}, sigmoid={1/(1+_math.exp(-g)):.4f}")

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

            # Telegram notification
            try:
                msg = (f"[{args.exp_name}] Epoch {epoch+1}/{args.max_epochs}\n"
                       f"AUC={round(epoch_auc, 4)}, L2={round(epoch_l2, 4)}, "
                       f"Inout AP={round(epoch_inout_ap, 4)}")
                data = urllib.parse.urlencode({'chat_id': '5518723079', 'text': msg}).encode()
                urllib.request.urlopen(
                    'https://api.telegram.org/bot8785325062:AAEPSpRspqaRSCIfS4IiwlSGsxDuyomRZyQ/sendMessage',
                    data, timeout=10)
            except Exception:
                pass

        dist.barrier()

    dist.destroy_process_group()

if __name__ == '__main__':
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    main()