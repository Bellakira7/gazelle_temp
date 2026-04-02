# # import argparse
# # from datetime import datetime
# # import numpy as np
# # import os
# # import random
# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# # import sys

# # import torch.distributed as dist
# # from torch.utils.data.distributed import DistributedSampler
# # from torch.nn.parallel import DistributedDataParallel as DDP
# # from tqdm import tqdm

# # current_dir = os.path.dirname(os.path.abspath(__file__))
# # project_root = os.path.dirname(current_dir)
# # sys.path.insert(0, project_root)

# # from gazelle.dataloader import GazeDataset, collate_fn
# # from gazelle.model import get_gazelle_model
# # from gazelle.utils import gazefollow_auc, gazefollow_l2

# # parser = argparse.ArgumentParser()
# # parser.add_argument('--model', type=str, default="gazelle_dinov2_vitb14")
# # parser.add_argument('--data_path', type=str, default='./data/gazefollow')
# # parser.add_argument('--ckpt_save_dir', type=str, default='./experiments')
# # parser.add_argument('--exp_name', type=str, default='train_gazefollow')
# # parser.add_argument('--log_iter', type=int, default=10)
# # parser.add_argument('--max_epochs', type=int, default=15)
# # parser.add_argument('--batch_size', type=int, default=60)
# # parser.add_argument('--lr', type=float, default=1e-3)
# # parser.add_argument('--n_workers', type=int, default=8)
# # parser.add_argument('--accumulation_steps', type=int, default=1)

# # # ====== Innovation 3: Focal Heatmap Loss ======
# # parser.add_argument('--focal_heatmap_gamma', type=float, default=2.0,
# #                     help='gamma for focal heatmap loss (0=standard BCE for ablation)')

# # # ====== Resume ======
# # parser.add_argument('--resume', type=str, default=None,
# #                     help='Path to checkpoint dir to resume from')
# # args = parser.parse_args()


# # # =============================================================================
# # # Innovation 3: Focal Heatmap Loss
# # # =============================================================================
# # class FocalHeatmapLoss(nn.Module):
# #     """
# #     Focal BCE for heatmap prediction.
    
# #     64x64 heatmap 中 >95% 的像素是 easy negatives (背景).
# #     标准 BCE 的梯度被这些无信息像素主导.
# #     Focal reweighting 将梯度集中到注视点附近的 hard positives —
# #     这恰好是多尺度融合中浅层特征 (空间精度) 最能发挥作用的区域.
    
# #     gamma=0 退化为标准 BCE (用于消融实验).
# #     """
# #     def __init__(self, gamma=2.0):
# #         super().__init__()
# #         self.gamma = gamma

# #     def forward(self, pred, target):
# #         pred = torch.clamp(pred, 1e-6, 1.0 - 1e-6)
# #         bce = -target * torch.log(pred) - (1.0 - target) * torch.log(1.0 - pred)
# #         pt = torch.where(target > 0.5, pred, 1.0 - pred)
# #         focal_weight = (1.0 - pt) ** self.gamma
# #         return (focal_weight * bce).mean()


# # def main():
# #     dist.init_process_group(backend='nccl')
# #     local_rank = int(os.environ["LOCAL_RANK"])
# #     torch.cuda.set_device(local_rank)

# #     if args.resume:
# #         exp_dir = args.resume
# #         if local_rank == 0:
# #             print(f"Resuming from {exp_dir}")
# #     else:
# #         if local_rank == 0:
# #             exp_dir = os.path.join(args.ckpt_save_dir, args.exp_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
# #             os.makedirs(exp_dir, exist_ok=True)

# #     if local_rank == 0:
# #         exp_dir_list = [exp_dir]
# #     else:
# #         exp_dir_list = [None]
# #     dist.broadcast_object_list(exp_dir_list, src=0)
# #     exp_dir = exp_dir_list[0]

# #     model, transform = get_gazelle_model(args.model)
# #     model.to(local_rank)

# #     for param in model.backbone.parameters():
# #         param.requires_grad = False

# #     if local_rank == 0:
# #         print(f"Learnable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
# #         print(f"Focal heatmap gamma: {args.focal_heatmap_gamma}")

# #     model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

# #     train_dataset = GazeDataset('gazefollow', args.data_path, 'train', transform)
# #     train_sampler = DistributedSampler(train_dataset)
# #     train_dl = torch.utils.data.DataLoader(
# #         train_dataset, batch_size=args.batch_size, shuffle=False,
# #         sampler=train_sampler, collate_fn=collate_fn, num_workers=args.n_workers
# #     )

# #     if local_rank == 0:
# #         eval_dataset = GazeDataset('gazefollow', args.data_path, 'test', transform)
# #         eval_dl = torch.utils.data.DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=args.n_workers)

# #     # ★ Focal Heatmap Loss 替代标准 BCE ★
# #     loss_fn = nn.BCELoss()

# #     optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
# #     scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs, eta_min=1e-7)

# #     best_min_l2 = 1.0
# #     best_epoch = None
# #     start_epoch = 0

# #     if args.resume:
# #         ckpt_files = sorted([f for f in os.listdir(exp_dir) if f.startswith('epoch_') and f.endswith('.pt')])
# #         if ckpt_files:
# #             last_ckpt = max(ckpt_files, key=lambda f: int(f.split('_')[1].split('.')[0]))
# #             last_epoch = int(last_ckpt.split('_')[1].split('.')[0])
# #             ckpt_path = os.path.join(exp_dir, last_ckpt)

# #             if local_rank == 0:
# #                 print(f"Found checkpoint: {last_ckpt} (epoch {last_epoch})")

# #             ckpt = torch.load(ckpt_path, map_location=f'cuda:{local_rank}', weights_only=True)
# #             model.module.load_gazelle_state_dict(ckpt)

# #             training_state_path = os.path.join(exp_dir, 'training_state.pt')
# #             if os.path.exists(training_state_path):
# #                 training_state = torch.load(training_state_path, map_location=f'cuda:{local_rank}', weights_only=False)
# #                 optimizer.load_state_dict(training_state['optimizer'])
# #                 scheduler.load_state_dict(training_state['scheduler'])
# #                 best_min_l2 = training_state.get('best_min_l2', 1.0)
# #                 best_epoch = training_state.get('best_epoch', None)
# #                 if local_rank == 0:
# #                     print(f"Restored optimizer & scheduler state (best_min_l2={best_min_l2:.4f})")
# #             else:
# #                 if local_rank == 0:
# #                     print("No training_state.pt found, manually advancing scheduler")
# #                 for _ in range(last_epoch + 1):
# #                     scheduler.step()

# #             start_epoch = last_epoch + 1
# #             if local_rank == 0:
# #                 print(f"Resuming training from epoch {start_epoch}")
# #         else:
# #             if local_rank == 0:
# #                 print("WARNING: No checkpoint found in resume dir, training from scratch")

# #     for epoch in range(start_epoch, args.max_epochs):
# #         train_sampler.set_epoch(epoch)
# #         model.train()

# #         if local_rank == 0:
# #             train_iterator = tqdm(train_dl, desc=f"Train Epoch {epoch+1}/{args.max_epochs}")
# #         else:
# #             train_iterator = train_dl

# #         optimizer.zero_grad()

# #         for cur_iter, batch in enumerate(train_iterator):
# #             imgs, bboxes, gazex, gazey, inout, heights, widths, heatmaps = batch

# #             is_accumulating = (cur_iter + 1) % args.accumulation_steps != 0

# #             from contextlib import nullcontext
# #             sync_context = model.no_sync() if is_accumulating else nullcontext()

# #             with sync_context:
# #                 preds = model({"images": imgs.to(local_rank), "bboxes": [[bbox] for bbox in bboxes]})
# #                 heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)
# #                 safe_heatmap_preds = torch.clamp(heatmap_preds, min=1e-6, max=1.0 - 1e-6)

# #                 loss = loss_fn(safe_heatmap_preds, heatmaps.to(local_rank))

# #                 loss = loss / args.accumulation_steps
# #                 loss.backward()

# #             if not is_accumulating or (cur_iter + 1) == len(train_iterator):
# #                 optimizer.step()
# #                 optimizer.zero_grad()

# #                 if local_rank == 0:
# #                     real_loss = loss.item() * args.accumulation_steps
# #                     train_iterator.set_postfix({'loss': f"{real_loss:.4f}"})

# #         scheduler.step()

# #         if local_rank == 0:
# #             ckpt_path = os.path.join(exp_dir, 'epoch_{}.pt'.format(epoch))
# #             torch.save(model.module.get_gazelle_state_dict(), ckpt_path)

# #             training_state = {
# #                 'optimizer': optimizer.state_dict(),
# #                 'scheduler': scheduler.state_dict(),
# #                 'epoch': epoch,
# #                 'best_min_l2': best_min_l2,
# #                 'best_epoch': best_epoch,
# #             }
# #             torch.save(training_state, os.path.join(exp_dir, 'training_state.pt'))
# #             print(f"Saved checkpoint + training state for epoch {epoch}")

# #             print(f"Running evaluation for Epoch {epoch}")
# #             model.eval()
# #             avg_l2s = []
# #             min_l2s = []
# #             aucs = []

# #             eval_iterator = tqdm(eval_dl, desc=f"Eval Epoch {epoch}")

# #             for cur_iter, batch in enumerate(eval_iterator):
# #                 imgs, bboxes, gazex, gazey, inout, heights, widths = batch

# #                 with torch.no_grad():
# #                     preds = model.module({"images": imgs.to(local_rank), "bboxes": [[bbox] for bbox in bboxes]})

# #                 heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)
# #                 for i in range(heatmap_preds.shape[0]):
# #                     auc = gazefollow_auc(heatmap_preds[i], gazex[i], gazey[i], heights[i], widths[i])
# #                     avg_l2, min_l2 = gazefollow_l2(heatmap_preds[i], gazex[i], gazey[i])
# #                     aucs.append(auc)
# #                     avg_l2s.append(avg_l2)
# #                     min_l2s.append(min_l2)

# #             epoch_avg_l2 = np.mean(avg_l2s)
# #             epoch_min_l2 = np.mean(min_l2s)
# #             epoch_auc = np.mean(aucs)

# #             print("EVAL EPOCH {}: AUC={}, Min L2={}, Avg L2={}".format(
# #                 epoch, round(epoch_auc, 4), round(epoch_min_l2, 4), round(epoch_avg_l2, 4)))

# #             if epoch_min_l2 < best_min_l2:
# #                 best_min_l2 = epoch_min_l2
# #                 best_epoch = epoch

# #         dist.barrier()

# #     if local_rank == 0:
# #         print("Completed training. Best Min L2 of {} obtained at epoch {}".format(round(best_min_l2, 4), best_epoch))

# #     dist.destroy_process_group()

# # if __name__ == '__main__':
# #     random.seed(0)
# #     np.random.seed(0)
# #     torch.manual_seed(0)
# #     main()

# import argparse
# from datetime import datetime
# import numpy as np
# import os
# import random
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import sys

# import torch.distributed as dist
# from torch.utils.data.distributed import DistributedSampler
# from torch.nn.parallel import DistributedDataParallel as DDP
# from tqdm import tqdm

# current_dir = os.path.dirname(os.path.abspath(__file__))
# project_root = os.path.dirname(current_dir)
# sys.path.insert(0, project_root)

# from gazelle.dataloader import GazeDataset, collate_fn
# from gazelle.model import get_gazelle_model
# from gazelle.utils import gazefollow_auc, gazefollow_l2

# parser = argparse.ArgumentParser()
# parser.add_argument('--model', type=str, default="gazelle_dinov2_vitb14")
# parser.add_argument('--data_path', type=str, default='./data/gazefollow')
# parser.add_argument('--ckpt_save_dir', type=str, default='./experiments')
# parser.add_argument('--exp_name', type=str, default='train_gazefollow')
# parser.add_argument('--log_iter', type=int, default=10)
# parser.add_argument('--max_epochs', type=int, default=15)
# parser.add_argument('--batch_size', type=int, default=60)
# parser.add_argument('--lr', type=float, default=1e-3)
# parser.add_argument('--n_workers', type=int, default=8)
# parser.add_argument('--accumulation_steps', type=int, default=1)

# parser.add_argument('--resume', type=str, default=None,
#                     help='Path to checkpoint dir to resume from')
# args = parser.parse_args()


# def main():
#     dist.init_process_group(backend='nccl')
#     local_rank = int(os.environ["LOCAL_RANK"])
#     torch.cuda.set_device(local_rank)

#     # ====== 目录处理 ======
#     if args.resume:
#         exp_dir = args.resume
#         if local_rank == 0:
#             print(f"Resuming from {exp_dir}")
#     else:
#         if local_rank == 0:
#             exp_dir = os.path.join(args.ckpt_save_dir, args.exp_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
#             os.makedirs(exp_dir, exist_ok=True)

#     if local_rank == 0:
#         exp_dir_list = [exp_dir]
#     else:
#         exp_dir_list = [None]
#     dist.broadcast_object_list(exp_dir_list, src=0)
#     exp_dir = exp_dir_list[0]

#     model, transform = get_gazelle_model(args.model)
#     model.to(local_rank)

#     for param in model.backbone.parameters():
#         param.requires_grad = False

#     if local_rank == 0:
#         print(f"Learnable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

#     model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

#     train_dataset = GazeDataset('gazefollow', args.data_path, 'train', transform)
#     train_sampler = DistributedSampler(train_dataset)
#     train_dl = torch.utils.data.DataLoader(
#         train_dataset, batch_size=args.batch_size, shuffle=True,
#         sampler=train_sampler, collate_fn=collate_fn, num_workers=args.n_workers
#     )

#     if local_rank == 0:
#         eval_dataset = GazeDataset('gazefollow', args.data_path, 'test', transform)
#         eval_dl = torch.utils.data.DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=args.n_workers)

#     loss_fn = nn.BCELoss()
#     optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
#     scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs, eta_min=1e-7)

#     best_min_l2 = 1.0
#     best_epoch = None
#     start_epoch = 0

#     # ====== Resume ======
#     if args.resume:
#         ckpt_files = sorted([f for f in os.listdir(exp_dir) if f.startswith('epoch_') and f.endswith('.pt')])
#         if ckpt_files:
#             last_ckpt = max(ckpt_files, key=lambda f: int(f.split('_')[1].split('.')[0]))
#             last_epoch = int(last_ckpt.split('_')[1].split('.')[0])
#             ckpt_path = os.path.join(exp_dir, last_ckpt)

#             if local_rank == 0:
#                 print(f"Found checkpoint: {last_ckpt} (epoch {last_epoch})")

#             ckpt = torch.load(ckpt_path, map_location=f'cuda:{local_rank}', weights_only=True)
#             model.module.load_gazelle_state_dict(ckpt)

#             training_state_path = os.path.join(exp_dir, 'training_state.pt')
#             if os.path.exists(training_state_path):
#                 training_state = torch.load(training_state_path, map_location=f'cuda:{local_rank}', weights_only=False)
#                 optimizer.load_state_dict(training_state['optimizer'])
#                 scheduler.load_state_dict(training_state['scheduler'])
#                 best_min_l2 = training_state.get('best_min_l2', 1.0)
#                 best_epoch = training_state.get('best_epoch', None)
#                 if local_rank == 0:
#                     print(f"Restored optimizer & scheduler state (best_min_l2={best_min_l2:.4f})")
#             else:
#                 if local_rank == 0:
#                     print("No training_state.pt found, manually advancing scheduler")
#                 for _ in range(last_epoch + 1):
#                     scheduler.step()

#             start_epoch = last_epoch + 1
#             if local_rank == 0:
#                 print(f"Resuming training from epoch {start_epoch}")
#         else:
#             if local_rank == 0:
#                 print("WARNING: No checkpoint found in resume dir, training from scratch")

#     for epoch in range(start_epoch, args.max_epochs):
#         train_sampler.set_epoch(epoch)
#         model.train()

#         if local_rank == 0:
#             train_iterator = tqdm(train_dl, desc=f"Train Epoch {epoch+1}/{args.max_epochs}")
#         else:
#             train_iterator = train_dl

#         optimizer.zero_grad()

#         for cur_iter, batch in enumerate(train_iterator):
#             imgs, bboxes, gazex, gazey, inout, heights, widths, heatmaps = batch

#             is_accumulating = (cur_iter + 1) % args.accumulation_steps != 0

#             from contextlib import nullcontext
#             sync_context = model.no_sync() if is_accumulating else nullcontext()

#             with sync_context:
#                 preds = model({"images": imgs.to(local_rank), "bboxes": [[bbox] for bbox in bboxes]})
#                 heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)
#                 safe_heatmap_preds = torch.clamp(heatmap_preds, min=1e-6, max=1.0 - 1e-6)
#                 loss = loss_fn(safe_heatmap_preds, heatmaps.to(local_rank))

#                 loss = loss / args.accumulation_steps
#                 loss.backward()

#             if not is_accumulating or (cur_iter + 1) == len(train_iterator):
#                 optimizer.step()
#                 optimizer.zero_grad()

#                 if local_rank == 0:
#                     real_loss = loss.item() * args.accumulation_steps
#                     train_iterator.set_postfix({'loss': f"{real_loss:.4f}"})

#         scheduler.step()

#         if local_rank == 0:
#             ckpt_path = os.path.join(exp_dir, 'epoch_{}.pt'.format(epoch))
#             torch.save(model.module.get_gazelle_state_dict(), ckpt_path)

#             training_state = {
#                 'optimizer': optimizer.state_dict(),
#                 'scheduler': scheduler.state_dict(),
#                 'epoch': epoch,
#                 'best_min_l2': best_min_l2,
#                 'best_epoch': best_epoch,
#             }
#             torch.save(training_state, os.path.join(exp_dir, 'training_state.pt'))
#             print(f"Saved checkpoint + training state for epoch {epoch}")

#             # EVAL
#             print(f"Running evaluation for Epoch {epoch}")
#             model.eval()
#             avg_l2s = []
#             min_l2s = []
#             aucs = []

#             eval_iterator = tqdm(eval_dl, desc=f"Eval Epoch {epoch}")

#             for cur_iter, batch in enumerate(eval_iterator):
#                 imgs, bboxes, gazex, gazey, inout, heights, widths = batch

#                 with torch.no_grad():
#                     preds = model.module({"images": imgs.to(local_rank), "bboxes": [[bbox] for bbox in bboxes]})

#                 heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)
#                 for i in range(heatmap_preds.shape[0]):
#                     auc = gazefollow_auc(heatmap_preds[i], gazex[i], gazey[i], heights[i], widths[i])
#                     avg_l2, min_l2 = gazefollow_l2(heatmap_preds[i], gazex[i], gazey[i])
#                     aucs.append(auc)
#                     avg_l2s.append(avg_l2)
#                     min_l2s.append(min_l2)

#             epoch_avg_l2 = np.mean(avg_l2s)
#             epoch_min_l2 = np.mean(min_l2s)
#             epoch_auc = np.mean(aucs)

#             print("EVAL EPOCH {}: AUC={}, Min L2={}, Avg L2={}".format(epoch, round(epoch_auc, 4), round(epoch_min_l2, 4), round(epoch_avg_l2, 4)))

#             if epoch_min_l2 < best_min_l2:
#                 best_min_l2 = epoch_min_l2
#                 best_epoch = epoch

#         dist.barrier()

#     if local_rank == 0:
#         print("Completed training. Best Min L2 of {} obtained at epoch {}".format(round(best_min_l2, 4), best_epoch))

#     dist.destroy_process_group()

# if __name__ == '__main__':
#     random.seed(0)
#     np.random.seed(0)
#     torch.manual_seed(0)
#     main()

import argparse
from datetime import datetime
import numpy as np
import os
import random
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

from gazelle.dataloader import GazeDataset, collate_fn
from gazelle.model import get_gazelle_model
from gazelle.utils import gazefollow_auc, gazefollow_l2

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default="gazelle_dinov2_vitb14")
parser.add_argument('--data_path', type=str, default='./data/gazefollow')
parser.add_argument('--ckpt_save_dir', type=str, default='./experiments')
parser.add_argument('--exp_name', type=str, default='train_gazefollow')
parser.add_argument('--log_iter', type=int, default=10)
parser.add_argument('--max_epochs', type=int, default=15)
parser.add_argument('--batch_size', type=int, default=60)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--n_workers', type=int, default=8)
parser.add_argument('--accumulation_steps', type=int, default=1)

# ====== 思路一: 多尺度辅助注视方向损失 ======
parser.add_argument('--gaze_dir_lambda', type=float, default=0.5,
                    help='weight for auxiliary gaze direction loss (fused)')
parser.add_argument('--scale_dir_lambda', type=float, default=0.3,
                    help='total weight for scale-wise auxiliary gaze direction losses')
parser.add_argument('--scale_dir_weighting', type=str, default='inverse',
                    choices=['uniform', 'inverse', 'adaptive'],
                    help='how to weight per-scale direction losses: '
                         'uniform=equal, inverse=shallow layers get higher weight, '
                         'adaptive=inversely proportional to fusion weight')

# ====== 思路二: 融合权重正则化 ======
parser.add_argument('--entropy_lambda', type=float, default=0.01,
                    help='weight for fusion weight entropy regularization (anti-collapse)')
parser.add_argument('--diversity_lambda', type=float, default=0.005,
                    help='weight for batch diversity regularization on fusion weights')

# ====== Resume 参数 ======
parser.add_argument('--resume', type=str, default=None,
                    help='Path to checkpoint dir to resume from')
args = parser.parse_args()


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
        valid_mask: (B,) bool — 哪些样本有效 (可选, None表示全部有效)
        weighting: str — 权重策略
        fusion_weights: (B, K, H, W) — 融合权重 (adaptive模式需要)
    
    Returns:
        loss: scalar
        per_scale_losses: list of K scalars (用于logging)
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
        # 均匀权重
        betas = [1.0 / K] * K

    elif weighting == 'inverse':
        # 反向加权: 浅层权重更大, 深层更小
        # 例如 K=4: [0.4, 0.3, 0.2, 0.1]
        raw = [K - k for k in range(K)]  # [4, 3, 2, 1]
        total = sum(raw)
        betas = [r / total for r in raw]

    elif weighting == 'adaptive':
        # 自适应: 融合权重低的层给更强监督 ("扶弱"策略)
        if fusion_weights is not None:
            # fusion_weights: (B, K, H, W) -> 取空间和batch均值得到 (K,)
            with torch.no_grad():
                avg_fw = fusion_weights.mean(dim=(0, 2, 3))  # (K,)
                # 取倒数作为 beta, 融合权重越低监督越强
                inv_fw = 1.0 / (avg_fw + 1e-6)
                betas_tensor = inv_fw / inv_fw.sum()
                betas = betas_tensor.tolist()
        else:
            # fallback to inverse
            raw = [K - k for k in range(K)]
            total = sum(raw)
            betas = [r / total for r in raw]
    else:
        betas = [1.0 / K] * K

    # 加权求和
    loss = sum(b * l for b, l in zip(betas, per_scale_losses))
    return loss, per_scale_losses


# =============================================================================
# 思路二: 融合权重 Batch 多样性正则化
# =============================================================================
def compute_fusion_diversity_loss(fusion_weights):
    """
    鼓励同一 batch 内不同样本的融合权重分布有差异。
    惩罚 batch 内所有样本对之间融合权重分布过于相似。
    
    Args:
        fusion_weights: (B, K, H, W) — 归一化的融合权重
    
    Returns:
        diversity_loss: scalar (越小表示多样性越高, 我们要最小化此值)
    """
    B = fusion_weights.shape[0]
    if B < 2:
        return torch.tensor(0.0, device=fusion_weights.device)

    # 将空间维度平均, 得到每个样本的尺度分布: (B, K)
    w_dist = fusion_weights.mean(dim=(2, 3))  # (B, K)

    # 确保归一化 (沿K维 softmax, 如果还不是概率分布)
    w_dist = w_dist / (w_dist.sum(dim=1, keepdim=True) + 1e-8)

    # 计算 batch 内所有样本对之间的 cosine similarity
    # 如果所有样本的权重分布都一样, similarity=1, loss最大
    # 如果样本间权重分布有差异, similarity<1, loss更小
    w_norm = F.normalize(w_dist, dim=1)  # (B, K)
    sim_matrix = torch.mm(w_norm, w_norm.t())  # (B, B)

    # 只取上三角 (排除对角线)
    mask = torch.triu(torch.ones(B, B, device=fusion_weights.device), diagonal=1).bool()
    pairwise_sim = sim_matrix[mask]

    # 最小化平均相似度 = 最大化多样性
    diversity_loss = pairwise_sim.mean()
    return diversity_loss


def compute_fusion_entropy_loss(fusion_weights):
    """
    思路二: 正熵正则 — 防止融合权重坍缩到单一层。
    最大化熵 => 鼓励多层参与。
    
    Args:
        fusion_weights: (B, K, H, W) — 归一化的融合权重
    
    Returns:
        neg_entropy: scalar (最小化此值 = 最大化熵 = 防止坍缩)
    """
    eps = 1e-8
    # 沿 K 维计算熵: (B, H, W)
    entropy = -torch.sum(fusion_weights * torch.log(fusion_weights + eps), dim=1)
    # 负熵: 最小化 = 最大化熵
    neg_entropy = -entropy.mean()
    return neg_entropy


def main():
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank) 

    # ====== 目录处理 ======
    if args.resume:
        exp_dir = args.resume
        if local_rank == 0:
            print(f"Resuming from {exp_dir}")
    else:
        if local_rank == 0:
            exp_dir = os.path.join(args.ckpt_save_dir, args.exp_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
            os.makedirs(exp_dir, exist_ok=True)

    if local_rank == 0:
        exp_dir_list = [exp_dir]
    else:
        exp_dir_list = [None]
    dist.broadcast_object_list(exp_dir_list, src=0)
    exp_dir = exp_dir_list[0]

    model, transform = get_gazelle_model(args.model)
    model.to(local_rank)

    for param in model.backbone.parameters():
        param.requires_grad = False
        
    if local_rank == 0:
        print(f"Learnable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
        print(f"Scale-wise dir loss: weighting={args.scale_dir_weighting}, lambda={args.scale_dir_lambda}")
        print(f"Entropy lambda={args.entropy_lambda}, Diversity lambda={args.diversity_lambda}")

    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    train_dataset = GazeDataset('gazefollow', args.data_path, 'train', transform, adaptive_sigma=True, multi_annotator=False)
    train_sampler = DistributedSampler(train_dataset)
    train_dl = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=False, 
        sampler=train_sampler, collate_fn=collate_fn, num_workers=args.n_workers
    )
    
    if local_rank == 0:
        eval_dataset = GazeDataset('gazefollow', args.data_path, 'test', transform, adaptive_sigma=True, multi_annotator=False)
        eval_dl = torch.utils.data.DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=args.n_workers)

    loss_fn = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs, eta_min=1e-7)

    best_min_l2 = 1.0
    best_epoch = None
    start_epoch = 0

    # ====== Resume ======
    if args.resume:
        ckpt_files = sorted([f for f in os.listdir(exp_dir) if f.startswith('epoch_') and f.endswith('.pt')])
        if ckpt_files:
            last_ckpt = max(ckpt_files, key=lambda f: int(f.split('_')[1].split('.')[0]))
            last_epoch = int(last_ckpt.split('_')[1].split('.')[0])
            ckpt_path = os.path.join(exp_dir, last_ckpt)

            if local_rank == 0:
                print(f"Found checkpoint: {last_ckpt} (epoch {last_epoch})")

            ckpt = torch.load(ckpt_path, map_location=f'cuda:{local_rank}', weights_only=True)
            model.module.load_gazelle_state_dict(ckpt)

            training_state_path = os.path.join(exp_dir, 'training_state.pt')
            if os.path.exists(training_state_path):
                training_state = torch.load(training_state_path, map_location=f'cuda:{local_rank}', weights_only=False)
                optimizer.load_state_dict(training_state['optimizer'])
                scheduler.load_state_dict(training_state['scheduler'])
                best_min_l2 = training_state.get('best_min_l2', 1.0)
                best_epoch = training_state.get('best_epoch', None)
                if local_rank == 0:
                    print(f"Restored optimizer & scheduler state (best_min_l2={best_min_l2:.4f})")
            else:
                if local_rank == 0:
                    print("No training_state.pt found, manually advancing scheduler")
                for _ in range(last_epoch + 1):
                    scheduler.step()

            start_epoch = last_epoch + 1
            if local_rank == 0:
                print(f"Resuming training from epoch {start_epoch}")
        else:
            if local_rank == 0:
                print("WARNING: No checkpoint found in resume dir, training from scratch")

    for epoch in range(start_epoch, args.max_epochs):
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
                safe_heatmap_preds = torch.clamp(heatmap_preds, min=1e-6, max=1.0 - 1e-6)
                loss = loss_fn(safe_heatmap_preds, heatmaps.to(local_rank))

                # ============================================================
                # 计算 GT 注视方向 (思路一 & 原始辅助损失共用)
                # ============================================================
                head_cx = torch.tensor([(b[0]+b[2])/2.0 for b in bboxes], device=heatmap_preds.device)
                head_cy = torch.tensor([(b[1]+b[3])/2.0 for b in bboxes], device=heatmap_preds.device)
                gt_gx = torch.tensor([g[0] for g in gazex], dtype=torch.float, device=heatmap_preds.device)
                gt_gy = torch.tensor([g[0] for g in gazey], dtype=torch.float, device=heatmap_preds.device)
                gt_dir = torch.stack([gt_gx - head_cx, gt_gy - head_cy], dim=-1)
                gt_dir = F.normalize(gt_dir, dim=-1)

                # --- 原始: 融合后的辅助注视方向损失 ---
                if preds.get('gaze_dir') is not None and args.gaze_dir_lambda > 0:
                    gaze_dir_preds = torch.stack(preds['gaze_dir']).squeeze(dim=1)  # (B, 2)
                    cos_sim = (gaze_dir_preds * gt_dir).sum(dim=-1)
                    gaze_dir_loss = (1.0 - cos_sim).mean()
                    loss = loss + args.gaze_dir_lambda * gaze_dir_loss

                # ============================================================
                # 思路一: 多尺度辅助注视方向损失
                # ============================================================
                # 模型需返回 preds['scale_gaze_dirs']: list of K tensors (B, 2)
                if preds.get('scale_gaze_dirs') is not None and args.scale_dir_lambda > 0:
                    scale_gaze_dirs = preds['scale_gaze_dirs']
                    # 如果是 list of lists, stack 每个
                    if isinstance(scale_gaze_dirs[0], list):
                        scale_gaze_dirs = [torch.stack(s).squeeze(1) for s in scale_gaze_dirs]

                    fusion_w = preds.get('fusion_weights', None)

                    scale_dir_loss, per_scale_losses = compute_scale_wise_gaze_dir_loss(
                        scale_gaze_dirs=scale_gaze_dirs,
                        gt_dir=gt_dir,
                        valid_mask=None,  # GazeFollow: all samples valid
                        weighting=args.scale_dir_weighting,
                        fusion_weights=fusion_w
                    )
                    loss = loss + args.scale_dir_lambda * scale_dir_loss

                # ============================================================
                # 思路二: 融合权重正则化 (熵 + batch 多样性)
                # ============================================================
                if preds.get('fusion_weights') is not None:
                    fusion_w = preds['fusion_weights']  # (B, K, H, W)

                    # (a) 熵正则: 防止坍缩, 鼓励多层参与
                    if args.entropy_lambda > 0:
                        entropy_loss = compute_fusion_entropy_loss(fusion_w)
                        loss = loss + args.entropy_lambda * entropy_loss

                    # (b) Batch 多样性正则: 鼓励不同样本有不同的融合策略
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

        scheduler.step()

        if local_rank == 0:
            ckpt_path = os.path.join(exp_dir, 'epoch_{}.pt'.format(epoch))
            torch.save(model.module.get_gazelle_state_dict(), ckpt_path)

            training_state = {
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'epoch': epoch,
                'best_min_l2': best_min_l2,
                'best_epoch': best_epoch,
            }
            torch.save(training_state, os.path.join(exp_dir, 'training_state.pt'))
            print(f"Saved checkpoint + training state for epoch {epoch}")

            # ====== 思路一/二 诊断信息: 打印融合权重统计 ======
            if hasattr(model.module, 'multiscale_fusion'):
                with torch.no_grad():
                    if preds.get('fusion_weights') is not None:
                        fw = preds['fusion_weights']  # (B, K, H, W)
                        fw_mean = fw.mean(dim=(0, 2, 3))  # (K,)
                        fw_std_across_batch = fw.mean(dim=(2, 3)).std(dim=0)  # (K,)
                        print(f"  Fusion weights per scale (mean): {fw_mean.cpu().numpy().round(4)}")
                        print(f"  Fusion weights per scale (batch std): {fw_std_across_batch.cpu().numpy().round(4)}")

            # EVAL
            print(f"Running evaluation for Epoch {epoch}")
            model.eval()
            avg_l2s = []
            min_l2s = []
            aucs = []
            
            eval_iterator = tqdm(eval_dl, desc=f"Eval Epoch {epoch}")
            
            for cur_iter, batch in enumerate(eval_iterator):
                imgs, bboxes, gazex, gazey, inout, heights, widths = batch

                with torch.no_grad():
                    preds = model.module({"images": imgs.to(local_rank), "bboxes": [[bbox] for bbox in bboxes]})

                heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)
                for i in range(heatmap_preds.shape[0]):
                    auc = gazefollow_auc(heatmap_preds[i], gazex[i], gazey[i], heights[i], widths[i])
                    avg_l2, min_l2 = gazefollow_l2(heatmap_preds[i], gazex[i], gazey[i])
                    aucs.append(auc)
                    avg_l2s.append(avg_l2)
                    min_l2s.append(min_l2)

            epoch_avg_l2 = np.mean(avg_l2s)
            epoch_min_l2 = np.mean(min_l2s)
            epoch_auc = np.mean(aucs)

            print("EVAL EPOCH {}: AUC={}, Min L2={}, Avg L2={}".format(epoch, round(epoch_auc, 4), round(epoch_min_l2, 4), round(epoch_avg_l2, 4)))

            if epoch_min_l2 < best_min_l2:
                best_min_l2 = epoch_min_l2
                best_epoch = epoch

        dist.barrier()

    if local_rank == 0:
        print("Completed training. Best Min L2 of {} obtained at epoch {}".format(round(best_min_l2, 4), best_epoch))
        
    dist.destroy_process_group()

if __name__ == '__main__':
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    main()