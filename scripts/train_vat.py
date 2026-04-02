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
import math

import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from gazelle.dataloader import GazeDataset, collate_fn
from gazelle.model import get_gazelle_model
from gazelle.utils import vat_auc, vat_l2

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default="gazelle_dinov2_vitb14_inout")
parser.add_argument('--init_ckpt', type=str, default='./checkpoints/gazelle_dinov2_vitb14.pt',
                    help='checkpoint for initialization (trained on GazeFollow)')
parser.add_argument('--data_path', type=str, default='./data/videoattentiontarget')
parser.add_argument('--frame_sample_every', type=int, default=6)
parser.add_argument('--ckpt_save_dir', type=str, default='./experiments')
parser.add_argument('--exp_name', type=str, default='train_vat')
parser.add_argument('--log_iter', type=int, default=10)
parser.add_argument('--max_epochs', type=int, default=8)
parser.add_argument('--batch_size', type=int, default=60)
parser.add_argument('--inout_loss_lambda', type=float, default=1.0)
parser.add_argument('--lr_non_inout', type=float, default=1e-5)
parser.add_argument('--lr_inout', type=float, default=1e-2)
parser.add_argument('--n_workers', type=int, default=8)
parser.add_argument('--accumulation_steps', type=int, default=1)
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

        # 向上对齐到 num_replicas 的倍数 (和 DistributedSampler 行为一致)
        self.total_size = int(math.ceil(num_samples / self.num_replicas)) * self.num_replicas
        self.num_samples_per_rank = self.total_size // self.num_replicas

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        # 有放回加权采样: 少数类会被重复采样
        indices = torch.multinomial(
            self.weights, self.total_size, replacement=True, generator=g
        ).tolist()

        # 按 rank 切片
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
# Build balanced sampler
# =============================================================================
def build_balanced_sampler(dataset):
    """
    根据 in/out 标签构建类别平衡的采样权重。
    
    in-frame  样本权重 = 1 / in_count
    out-frame 样本权重 = 1 / out_count
    → 每个 epoch 中两类被采到的期望次数相等
    """
    inout_labels = []
    for i in range(len(dataset.data_idxs)):
        img_idx, head_idx = dataset.data_idxs[i]
        label = dataset.data[img_idx]['heads'][head_idx]['inout']
        inout_labels.append(label)

    in_count = sum(inout_labels)
    out_count = len(inout_labels) - in_count

    if local_rank_global == 0:
        print(f"  Dataset stats: total={len(inout_labels)}, "
              f"in-frame={in_count} ({in_count/len(inout_labels):.1%}), "
              f"out-frame={out_count} ({out_count/len(inout_labels):.1%})")

    if out_count == 0 or in_count == 0:
        weights = [1.0] * len(inout_labels)
    else:
        weights = [1.0 / in_count if label == 1 else 1.0 / out_count
                   for label in inout_labels]

    return weights


# global for logging inside build_balanced_sampler
local_rank_global = 0


def main():
    global local_rank_global

    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ["LOCAL_RANK"])
    local_rank_global = local_rank
    torch.cuda.set_device(local_rank)

    if local_rank == 0:
        exp_dir = os.path.join(args.ckpt_save_dir, args.exp_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        os.makedirs(exp_dir, exist_ok=True)

    model, transform = get_gazelle_model(args.model)

    if local_rank == 0:
        print("Initializing from {}".format(args.init_ckpt))

    model.load_gazelle_state_dict(torch.load(args.init_ckpt, map_location='cpu', weights_only=True))
    model.to(local_rank)

    for param in model.backbone.parameters():
        param.requires_grad = False

    if local_rank == 0:
        print(f"Learnable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # ==================== 数据加载 ====================
    train_dataset = GazeDataset('videoattentiontarget', args.data_path, 'train', transform,adaptive_sigma=True,
                                 in_frame_only=False, sample_rate=args.frame_sample_every)

    # ★ Class-balanced sampling vs standard sampling ★
    if args.balanced_sampling:
        if local_rank == 0:
            print("Building class-balanced sampler...")
        weights = build_balanced_sampler(train_dataset)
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
        eval_dataset = GazeDataset('videoattentiontarget', args.data_path, 'test', transform,
                                    in_frame_only=False, sample_rate=args.frame_sample_every)
        eval_dl = torch.utils.data.DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False,
                                               collate_fn=collate_fn, num_workers=args.n_workers)

    heatmap_loss_fn = nn.BCELoss()
    inout_loss_fn = FocalLoss(alpha=0.5, gamma=2.0)

    param_groups = [
        {'params': [p for n, p in model.named_parameters() if "inout" in n and p.requires_grad],
         'lr': args.lr_inout},
        {'params': [p for n, p in model.named_parameters() if "inout" not in n and p.requires_grad],
         'lr': args.lr_non_inout}
    ]
    param_groups = [g for g in param_groups if len(g['params']) > 0]
    optimizer = torch.optim.Adam(param_groups)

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

            is_accumulating = (cur_iter + 1) % args.accumulation_steps != 0

            from contextlib import nullcontext
            sync_context = model.no_sync() if is_accumulating else nullcontext()

            with sync_context:
                preds = model({"images": imgs.to(local_rank), "bboxes": [[bbox] for bbox in bboxes]})
                heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)
                inout_preds = torch.stack(preds['inout']).squeeze(dim=1)

                safe_heatmap_preds = torch.clamp(heatmap_preds, min=1e-6, max=1.0 - 1e-6)
                safe_inout_preds = torch.clamp(inout_preds, min=1e-6, max=1.0 - 1e-6)

                inout_mask = inout.bool()
                if inout_mask.any():
                    heatmap_loss = heatmap_loss_fn(safe_heatmap_preds[inout_mask], heatmaps[inout_mask].to(local_rank))
                else:
                    heatmap_loss = safe_heatmap_preds.sum() * 0.0

                inout_loss = inout_loss_fn(safe_inout_preds, inout.float().to(local_rank))

                loss = heatmap_loss + args.inout_loss_lambda * inout_loss

                loss = loss / args.accumulation_steps
                loss.backward()

            if not is_accumulating or (cur_iter + 1) == len(train_iterator):
                optimizer.step()
                optimizer.zero_grad()

                if local_rank == 0:
                    real_loss = loss.item() * args.accumulation_steps
                    train_iterator.set_postfix({'loss': f"{real_loss:.4f}"})

        if local_rank == 0:
            ckpt_path = os.path.join(exp_dir, 'epoch_{}.pt'.format(epoch))
            torch.save(model.module.get_gazelle_state_dict(), ckpt_path)
            print("Saved checkpoint to {}".format(ckpt_path))

            print(f"Running evaluation for Epoch {epoch+1}")
            model.eval()
            l2s = []
            aucs = []
            all_inout_preds = []
            all_inout_gts = []

            eval_iterator = tqdm(eval_dl, desc=f"Eval Epoch {epoch+1}")

            for cur_iter, batch in enumerate(eval_iterator):
                imgs, bboxes, gazex, gazey, inout, heights, widths = batch

                with torch.no_grad():
                    preds = model.module({"images": imgs.to(local_rank), "bboxes": [[bbox] for bbox in bboxes]})

                heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)
                inout_preds = torch.stack(preds['inout']).squeeze(dim=1)

                for i in range(heatmap_preds.shape[0]):
                    if inout[i] == 1:
                        auc = vat_auc(heatmap_preds[i], gazex[i][0], gazey[i][0])
                        l2 = vat_l2(heatmap_preds[i], gazex[i][0], gazey[i][0])
                        aucs.append(auc)
                        l2s.append(l2)
                    all_inout_preds.append(inout_preds[i].item())
                    all_inout_gts.append(inout[i].item())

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