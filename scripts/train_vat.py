import argparse
from datetime import datetime
import numpy as np
import os
import random
from sklearn.metrics import average_precision_score
import torch
import torch.nn as nn
import sys

# DDP: 导入分布式训练所需的库
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP

# 新增：导入 tqdm 用于显示进度条和剩余时间
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)
from gazelle.dataloader import GazeDataset, collate_fn, GazeVideoDataset
from gazelle.model import get_gazelle_model, GazeLLETemporal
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
parser.add_argument('--batch_size', type=int, default=60) # 注意：DDP下这是单卡的 batch_size
parser.add_argument('--inout_loss_lambda', type=float, default=1.0)
parser.add_argument('--lr_non_inout', type=float, default=1e-5)
parser.add_argument('--lr_inout', type=float, default=1e-2)
parser.add_argument('--n_workers', type=int, default=8)
parser.add_argument("--fusion_type", type=str, default="residual")
parser.add_argument('--accumulation_steps', type=int, default=1, help='梯度累加步数')
args = parser.parse_args()


def main():
    # DDP: 1. 初始化分布式进程组
    dist.init_process_group(backend='nccl')
    
    # DDP: 2. 获取当前进程的 local_rank (torchrun 会自动注入环境变量)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank) # 设定当前进程使用的 GPU

    # DDP: 只有主进程 (local_rank == 0) 才创建文件夹，避免多进程冲突
    if local_rank == 0:
        exp_dir = os.path.join(args.ckpt_save_dir, args.exp_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        os.makedirs(exp_dir, exist_ok=True)

    base_model, transform = get_gazelle_model(args.model)
    base_model.load_gazelle_state_dict(torch.load(args.init_ckpt, map_location='cpu', weights_only=True)) 
    model = GazeLLETemporal(base_model.backbone, clip_length=7, inout=True, fusion_type=args.fusion_type)
    if local_rank == 0:
        print("Initializing from {}".format(args.init_ckpt))
    
    # 初始化权重
    model.load_gazelle_state_dict(base_model.get_gazelle_state_dict())
    # DDP: 3. 将模型移动到对应的 local_rank 上
    model.to(local_rank)

    # 冻结骨干网络
    # for param in model.backbone.parameters(): 
    #     param.requires_grad = False
        
    if local_rank == 0:
        print(f"Learnable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    # DDP: 4. 包装模型为 DDP
    # find_unused_parameters=True 防止如果你模型里有不需要求导的分支导致 DDP 报错
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True) 

    train_dataset = GazeVideoDataset(
        dataset_name="videoattentiontarget", 
        path=args.data_path, 
        split="train", 
        transform=transform, 
        clip_length=7,     # 提取 7 帧
        sample_rate=5,     # 每 5 帧采样 1 帧
        in_frame_only=False
    )
    
    # DDP: 5. 训练集加入 DistributedSampler
    train_sampler = DistributedSampler(train_dataset)
    # DDP: 注意这里必须 shuffle=False，因为 sampler 会帮你打乱数据
    train_dl = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=False, 
        sampler=train_sampler, collate_fn=collate_fn, num_workers=args.n_workers
    )
    
    # Eval 数据集只在主进程 (local_rank == 0) 加载即可，节约内存
    if local_rank == 0:
        eval_dataset = GazeVideoDataset(
                    dataset_name='videoattentiontarget', 
                    path=args.data_path, 
                    split='test', 
                    transform=transform, 
                    in_frame_only=False, 
                    sample_rate=5,
                    clip_length=7  # 【新增】必须和模型初始化时的 clip_length 保持一致
                )
        eval_dl = torch.utils.data.DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=args.n_workers)

    heatmap_loss_fn = nn.BCELoss()
    inout_loss_fn = nn.BCELoss()
    backbone_params = []
    temporal_params = []
    inout_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue # 安全过滤掉不需要梯度的参数
            
        # 1. 归类时序和融合模块参数 (新模块，需要正常学习率)
        if "temporal" in name or "fusion" in name:
            temporal_params.append(param)
        # 2. 归类 Inout 模块参数 (没被训练过的分支，需要正常学习率)
        elif "inout" in name:
            inout_params.append(param)
        # 3. 剩下的全部归为原始空间网络参数 (已经满级，只需要极小学习率微调)
        else:
            backbone_params.append(param)

    if local_rank == 0:
        print(f"Param Groups: Backbone({len(backbone_params)}), Temporal({len(temporal_params)}), Inout({len(inout_params)})")

    param_groups = [
        # 空间网络：使用 5e-6，保护预训练的完美表征不被破坏
        {'params': backbone_params, 'lr': 5e-6},
        # 时序网络：使用 1e-4，逼迫它快速学习前后帧的运动逻辑
        {'params': temporal_params, 'lr': 1e-4},
        # Inout 网络：使用 1e-4 快速拟合 0/1 分类
        {'params': inout_params, 'lr': 1e-4}
    ]
    
    # 推荐使用 AdamW 替代 Adam，加上 weight_decay 泛化更好，能降低 L2 误差
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    # param_groups = [
    #     {'params': [param for name, param in model.named_parameters() if "inout" in name], 'lr': args.lr_inout},
    #     {'params': [param for name, param in model.named_parameters() if "inout" not in name], 'lr': args.lr_non_inout}
    # ]
    # optimizer = torch.optim.Adam(param_groups)

    for epoch in range(args.max_epochs):
        # DDP: 6. 每一个 epoch 必须打乱 sampler 的随机种子，否则每个 epoch 喂的数据顺序都一样
        train_sampler.set_epoch(epoch)
        
        # TRAIN EPOCH
        model.train()
        
        # 新增：只让主进程显示进度条
        if local_rank == 0:
            train_iterator = tqdm(train_dl, desc=f"Train Epoch {epoch+1}/{args.max_epochs}")
        else:
            train_iterator = train_dl

        # 【核心修改 1】在 Epoch 一开始清空梯度
        optimizer.zero_grad()

        for cur_iter, batch in enumerate(train_iterator):
            imgs, bboxes, gazex, gazey, inout, heights, widths, heatmaps = batch
            
            imgs = imgs.to(local_rank)
            heatmaps = heatmaps.to(local_rank)
            inout_tensor = inout.to(local_rank)
            
            # 判断当前 step 是否是需要累加的 step (即不进行更新的 step)
            is_accumulating = (cur_iter + 1) % args.accumulation_steps != 0

            # 【核心修改 2】DDP 高级技巧：累加阶段取消跨卡梯度同步，大幅提升训练速度！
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
                    heatmap_loss = heatmap_loss_fn(heatmap_preds[valid_mask], target_heatmaps[valid_mask])
                else:
                    heatmap_loss = heatmap_preds.sum() * 0.0

                inout_loss = inout_loss_fn(inout_preds, target_inout.float())
                
                # 计算总 Loss
                loss = heatmap_loss + args.inout_loss_lambda * inout_loss
                
                # 【核心修改 3】缩放 Loss，保证累加后的梯度量级与完整 Batch 一致
                loss = loss / args.accumulation_steps
                
                # 反向传播，累加梯度（注意：这里不再有 optimizer.zero_grad()）
                loss.backward()

            # 【核心修改 4】只有当达到累加步数，或者当前是本 epoch 的最后一个 batch 时，才更新参数
            if not is_accumulating or (cur_iter + 1) == len(train_iterator):
                optimizer.step()
                optimizer.zero_grad() # 更新完立刻清空，为下一轮累加做准备

                # 进度条更新 (为了直观，把 Loss 乘回来显示)
                if local_rank == 0:
                    train_iterator.set_postfix({'loss': f"{(loss.item() * args.accumulation_steps):.4f}"})

        # DDP: 只有主进程保存模型，并进行验证
        if local_rank == 0:
            ckpt_path = os.path.join(exp_dir, 'epoch_{}.pt'.format(epoch))
            # DDP: 注意这里需要加 .module，因为模型被 DDP 包装过一层
            torch.save(model.module.get_gazelle_state_dict(include_backbone=True), ckpt_path)
            print("Saved checkpoint to {}".format(ckpt_path))

            # EVAL EPOCH (仅在 Rank 0 执行)
            print(f"Running evaluation for Epoch {epoch+1}")
            model.eval()
            l2s = []
            aucs = []
            all_inout_preds = []
            all_inout_gts = []
            
            # 验证阶段进度条
            eval_iterator = tqdm(eval_dl, desc=f"Eval Epoch {epoch+1}")
            
            for cur_iter, batch in enumerate(eval_iterator):
                imgs, bboxes, gazex, gazey, inout, heights, widths = batch

                # ---------------------------------------------------------
                # 1. 确定中心帧索引
                # ---------------------------------------------------------
                T = imgs.shape[1]
                target_idx = T // 2

                # ---------------------------------------------------------
                # 2. 时序前向传播
                # ---------------------------------------------------------
                with torch.no_grad():
                    # 直接传入整个 [B, T, 4] 的 bboxes，不需要再包成 list
                    preds = model.module({"images": imgs.to(local_rank), "bboxes": bboxes})

                heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)
                inout_preds = torch.stack(preds['inout']).squeeze(dim=1)
                
                # ---------------------------------------------------------
                # 3. 提取中心帧真实标签
                # 原维度: gazex 是 [B, T, 1]
                # 切片后: target_gazex 是 [B, 1]
                # ---------------------------------------------------------
                target_inout = inout[:, target_idx]
                target_gazex = gazex[:, target_idx]
                target_gazey = gazey[:, target_idx]
                
                for i in range(heatmap_preds.shape[0]):
                    if target_inout[i] == 1: # in-frame (基于中心帧判断)
                        # target_gazex[i][0] 取出当前 batch 第 i 个样本的目标中心帧 X 坐标
                        auc = vat_auc(heatmap_preds[i], target_gazex[i][0], target_gazey[i][0])
                        l2 = vat_l2(heatmap_preds[i], target_gazex[i][0], target_gazey[i][0])
                        aucs.append(auc)
                        l2s.append(l2)
                        
                    all_inout_preds.append(inout_preds[i].item())
                    all_inout_gts.append(target_inout[i].item())

            epoch_l2 = np.mean(l2s)
            epoch_auc = np.mean(aucs)
            epoch_inout_ap = average_precision_score(all_inout_gts, all_inout_preds)

            print("EVAL RESULT: AUC={}, L2={}, Inout AP={}".format(round(epoch_auc, 4), round(epoch_l2, 4), round(epoch_inout_ap, 4)))

        # DDP: 7. 这一步非常关键！让其他 GPU 等待 Rank 0 验证/保存完毕，再一起进入下一个 Epoch
        dist.barrier()

    # DDP: 训练结束，销毁进程组
    dist.destroy_process_group()

if __name__ == '__main__':
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    main()