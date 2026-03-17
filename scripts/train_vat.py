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

# 🚀 DDP: 导入分布式训练所需的库
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

# 🚀 导入 tqdm 用于显示进度条
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from gazelle.dataloader import GazeDataset, collate_fn
from gazelle.model import get_gazelle_model
from gazelle.utils import vat_auc, vat_l2

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default="gazelle_dinov2_vitb14_inout")
parser.add_argument('--init_ckpt', type=str, default='./checkpoints/gazelle_dinov2_vitb14.pt', help='checkpoint for initialization (trained on GazeFollow)')
parser.add_argument('--data_path', type=str, default='./data/videoattentiontarget')
parser.add_argument('--frame_sample_every', type=int, default=6)
parser.add_argument('--ckpt_save_dir', type=str, default='./experiments')
parser.add_argument('--exp_name', type=str, default='train_vat')
parser.add_argument('--log_iter', type=int, default=10, help='how often to log loss during training')
parser.add_argument('--max_epochs', type=int, default=8)
parser.add_argument('--batch_size', type=int, default=60) # DDP下为单卡 batch_size
parser.add_argument('--inout_loss_lambda', type=float, default=1.0)
parser.add_argument('--lr_non_inout', type=float, default=1e-5)
parser.add_argument('--lr_inout', type=float, default=1e-2)
parser.add_argument('--n_workers', type=int, default=8)
parser.add_argument('--accumulation_steps', type=int, default=1, help='梯度累加步数')

# ====== 思路一: 多尺度辅助注视方向损失 ======
parser.add_argument('--gaze_dir_lambda', type=float, default=0.5, help='weight for auxiliary gaze direction loss (fused)')
parser.add_argument('--scale_dir_lambda', type=float, default=0.3, help='total weight for scale-wise auxiliary gaze direction losses')
parser.add_argument('--scale_dir_weighting', type=str, default='inverse', choices=['uniform', 'inverse', 'adaptive'], help='how to weight per-scale direction losses')

# ====== 思路二: 融合权重正则化 ======
parser.add_argument('--entropy_lambda', type=float, default=0.01, help='weight for fusion weight entropy regularization (anti-collapse)')
parser.add_argument('--diversity_lambda', type=float, default=0.005, help='weight for batch diversity regularization on fusion weights')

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


def compute_scale_wise_gaze_dir_loss(scale_gaze_dirs, gt_dir, valid_mask=None, weighting='inverse', fusion_weights=None):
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

    if weighting == 'uniform':
        betas = [1.0 / K] * K
    elif weighting == 'inverse':
        raw = [K - k for k in range(K)]
        total = sum(raw)
        betas = [r / total for r in raw]
    elif weighting == 'adaptive':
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


def compute_fusion_diversity_loss(fusion_weights):
    B = fusion_weights.shape[0]
    if B < 2:
        return torch.tensor(0.0, device=fusion_weights.device)

    w_dist = fusion_weights.mean(dim=(2, 3))
    w_dist = w_dist / (w_dist.sum(dim=1, keepdim=True) + 1e-8)

    w_norm = F.normalize(w_dist, dim=1)
    sim_matrix = torch.mm(w_norm, w_norm.t())

    mask = torch.triu(torch.ones(B, B, device=fusion_weights.device), diagonal=1).bool()
    pairwise_sim = sim_matrix[mask]

    diversity_loss = pairwise_sim.mean()
    return diversity_loss


def compute_fusion_entropy_loss(fusion_weights):
    eps = 1e-8
    entropy = -torch.sum(fusion_weights * torch.log(fusion_weights + eps), dim=1)
    neg_entropy = -entropy.mean()
    return neg_entropy


def main():
    # 🚀 DDP 1: 初始化分布式进程组
    dist.init_process_group(backend='nccl')
    
    # 🚀 DDP 2: 获取当前进程的 local_rank
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank) 

    # 🚀 DDP 3: 只有主进程才创建实验目录
    if local_rank == 0:
        exp_dir = os.path.join(args.ckpt_save_dir, args.exp_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        os.makedirs(exp_dir, exist_ok=True)

    model, transform = get_gazelle_model(args.model)
    
    # 只有主进程打印初始化信息
    if local_rank == 0:
        print("Initializing from {}".format(args.init_ckpt))
    
    # 加载权重
    model.load_gazelle_state_dict(torch.load(args.init_ckpt, map_location='cpu', weights_only=True)) 
    model.to(local_rank)

    # 冻结 Backbone
    for param in model.backbone.parameters(): 
        param.requires_grad = False
        
    if local_rank == 0:
        print(f"Learnable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    # 🚀 DDP 4: 包装模型为 DDP
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # ==================== 数据加载 ====================
    train_dataset = GazeDataset('videoattentiontarget', args.data_path, 'train', transform, in_frame_only=False, sample_rate=args.frame_sample_every)
    
    # 🚀 DDP 5: 加入 DistributedSampler
    train_sampler = DistributedSampler(train_dataset)
    train_dl = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=False, 
        sampler=train_sampler, collate_fn=collate_fn, num_workers=args.n_workers
    )
    
    if local_rank == 0:
        eval_dataset = GazeDataset('videoattentiontarget', args.data_path, 'test', transform, in_frame_only=False, sample_rate=args.frame_sample_every)
        eval_dl = torch.utils.data.DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=args.n_workers)

    heatmap_loss_fn = nn.BCELoss()
    inout_loss_fn = FocalLoss(alpha=0.6, gamma=2.0)  # 使用更新后的 FocalLoss
    
    # 分组学习率: 适配新增的多尺度相关模块
    param_groups = [
        {'params': [p for n, p in model.named_parameters() if "inout" in n and p.requires_grad], 'lr': args.lr_inout},
        {'params': [p for n, p in model.named_parameters() if "scale_gaze_dir" in n and p.requires_grad], 'lr': 1e-3},
        {'params': [p for n, p in model.named_parameters() if "inout" not in n and "scale_gaze_dir" not in n and p.requires_grad], 'lr': args.lr_non_inout}
    ]
    param_groups = [g for g in param_groups if len(g['params']) > 0]
    optimizer = torch.optim.Adam(param_groups)

    for epoch in range(args.max_epochs):
        # 🚀 DDP 6: 设置 epoch 种子
        train_sampler.set_epoch(epoch)
        
        # TRAIN EPOCH
        model.train()
        
        if local_rank == 0:
            train_iterator = tqdm(train_dl, desc=f"Train Epoch {epoch+1}/{args.max_epochs}")
        else:
            train_iterator = train_dl

        optimizer.zero_grad()

        for cur_iter, batch in enumerate(train_iterator):
            imgs, bboxes, gazex, gazey, inout, heights, widths, heatmaps = batch
            
            is_accumulating = (cur_iter + 1) % args.accumulation_steps != 0
            
            # 🚀 DDP 7: 梯度累加阶段不进行跨卡梯度同步，提升速度
            from contextlib import nullcontext
            sync_context = model.no_sync() if is_accumulating else nullcontext()

            with sync_context:
                preds = model({"images": imgs.to(local_rank), "bboxes": [[bbox] for bbox in bboxes]})
                heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)
                inout_preds = torch.stack(preds['inout']).squeeze(dim=1)

                # 🚀 钳制概率
                safe_heatmap_preds = torch.clamp(heatmap_preds, min=1e-6, max=1.0 - 1e-6)
                safe_inout_preds = torch.clamp(inout_preds, min=1e-6, max=1.0 - 1e-6)

                inout_mask = inout.bool()
                if inout_mask.any():
                    heatmap_loss = heatmap_loss_fn(safe_heatmap_preds[inout_mask], heatmaps[inout_mask].to(local_rank))
                else:
                    heatmap_loss = safe_heatmap_preds.sum() * 0.0

                # Focal Loss for inout
                inout_loss = inout_loss_fn(safe_inout_preds, inout.float().to(local_rank))
                
                loss = heatmap_loss + args.inout_loss_lambda * inout_loss

                # ============================================================
                # 计算静态图的 GT 注视方向
                # ============================================================
                bboxes_tensor = bboxes.to(local_rank) if torch.is_tensor(bboxes) else torch.tensor(bboxes, device=local_rank)
                head_cx = (bboxes_tensor[:, 0] + bboxes_tensor[:, 2]) / 2.0
                head_cy = (bboxes_tensor[:, 1] + bboxes_tensor[:, 3]) / 2.0

                # 适配 gazex/gazey 的数据类型
                if isinstance(gazex, list):
                    # 如果是列表，取每个样本的第一个标注点
                    gt_gx = torch.tensor([g[0] for g in gazex], device=local_rank).float()
                    gt_gy = torch.tensor([g[0] for g in gazey], device=local_rank).float()
                else:
                    # 如果是张量，形状通常是 (B, 1)，使用单维索引或 squeeze
                    gt_gx = gazex.squeeze().float().to(local_rank)
                    gt_gy = gazey.squeeze().float().to(local_rank)

                gt_dir = torch.stack([gt_gx - head_cx, gt_gy - head_cy], dim=-1)
                gt_dir = F.normalize(gt_dir, dim=-1)

                # --- 原始: 融合后的辅助注视方向损失 ---
                if preds.get('gaze_dir') is not None and inout_mask.any() and args.gaze_dir_lambda > 0:
                    gaze_dir_preds = torch.stack(preds['gaze_dir']).squeeze(dim=1)  # (B, 2)
                    cos_sim = (gaze_dir_preds[inout_mask] * gt_dir[inout_mask]).sum(dim=-1)
                    gaze_dir_loss = (1.0 - cos_sim).mean()
                    loss = loss + args.gaze_dir_lambda * gaze_dir_loss

                # ============================================================
                # 思路一: 多尺度辅助注视方向损失 (适配静态图)
                # ============================================================
                if preds.get('scale_gaze_dirs') is not None and args.scale_dir_lambda > 0:
                    scale_gaze_dirs = preds['scale_gaze_dirs']
                    if isinstance(scale_gaze_dirs[0], list):
                        scale_gaze_dirs = [torch.stack(s).squeeze(1) for s in scale_gaze_dirs]

                    fusion_w = preds.get('fusion_weights', None)

                    scale_dir_loss, per_scale_losses = compute_scale_wise_gaze_dir_loss(
                        scale_gaze_dirs=scale_gaze_dirs,
                        gt_dir=gt_dir,
                        valid_mask=inout_mask,
                        weighting=args.scale_dir_weighting,
                        fusion_weights=fusion_w
                    )
                    loss = loss + args.scale_dir_lambda * scale_dir_loss

                # ============================================================
                # 思路二: 融合权重正则化 (熵 + batch 多样性, 适配静态图)
                # ============================================================
                if preds.get('fusion_weights') is not None:
                    fusion_w = preds['fusion_weights']
                    if isinstance(fusion_w, list):
                        fusion_w = torch.stack(fusion_w, dim=1)  # (B, K, H, W)

                    if args.entropy_lambda > 0:
                        entropy_loss = compute_fusion_entropy_loss(fusion_w)
                        loss = loss + args.entropy_lambda * entropy_loss

                    if args.diversity_lambda > 0:
                        diversity_loss = compute_fusion_diversity_loss(fusion_w)
                        loss = loss + args.diversity_lambda * diversity_loss

                loss = loss / args.accumulation_steps
                loss.backward()

            if not is_accumulating or (cur_iter + 1) == len(train_iterator):
                optimizer.step()
                optimizer.zero_grad()

                if local_rank == 0:
                    real_loss = loss.item() * args.accumulation_steps
                    train_iterator.set_postfix({'loss': f"{real_loss:.4f}"})

        # 🚀 DDP 8: 只有主进程保存模型并进行验证
        if local_rank == 0:
            ckpt_path = os.path.join(exp_dir, 'epoch_{}.pt'.format(epoch))
            torch.save(model.module.get_gazelle_state_dict(), ckpt_path)
            print("Saved checkpoint to {}".format(ckpt_path))

            # ====== 诊断信息: 打印融合权重状态 ======
            if preds.get('fusion_weights') is not None:
                with torch.no_grad():
                    fw = preds['fusion_weights']
                    if isinstance(fw, list):
                        fw = torch.stack(fw, dim=1)
                    fw_mean = fw.mean(dim=(0, 2, 3))
                    fw_std = fw.mean(dim=(2, 3)).std(dim=0)
                    print(f"  Fusion weights per scale (mean): {fw_mean.cpu().numpy().round(4)}")
                    print(f"  Fusion weights per scale (batch std): {fw_std.cpu().numpy().round(4)}")

            # EVAL EPOCH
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
                    if inout[i] == 1: # in-frame
                        auc = vat_auc(heatmap_preds[i], gazex[i][0], gazey[i][0])
                        l2 = vat_l2(heatmap_preds[i], gazex[i][0], gazey[i][0])
                        aucs.append(auc)
                        l2s.append(l2)
                    all_inout_preds.append(inout_preds[i].item())
                    all_inout_gts.append(inout[i].item())

            epoch_l2 = np.mean(l2s)
            epoch_auc = np.mean(aucs)
            epoch_inout_ap = average_precision_score(all_inout_gts, all_inout_preds)

            print("EVAL RESULT: AUC={}, L2={}, Inout AP={}".format(round(epoch_auc, 4), round(epoch_l2, 4), round(epoch_inout_ap, 4)))

        # 🚀 DDP 9: 阻塞同步，确保下一轮 epoch 开始前主进程已完成 Eval
        dist.barrier()

    # 🚀 DDP 10: 清理资源
    dist.destroy_process_group()


if __name__ == '__main__':
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    main()