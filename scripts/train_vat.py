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
from gazelle.model import get_gazelle_model, GazeLLETemporal, GazeLLEGateMamba, GazeLLEHeatmapMamba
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

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.6, gamma=2.0):
        super(FocalLoss, self).__init__()
        # VAT数据集中 in-frame(1) 约占60%，out-frame(0) 约占40%
        # alpha 用于平衡正负样本权重，gamma 用于挖掘困难样本
        self.alpha = alpha
        self.gamma = gamma
        self.bce = nn.BCELoss(reduction='none')

    def forward(self, inputs, targets):
        # inputs: 经过 Sigmoid 的概率值 [0, 1]
        bce_loss = self.bce(inputs, targets)
        # 计算 pt: 如果 target=1 则 pt=inputs, 否则 pt=1-inputs
        pt = torch.where(targets == 1.0, inputs, 1.0 - inputs)
        # 计算 focal weight: (1 - pt)^gamma
        focal_weight = (1.0 - pt) ** self.gamma
        # 计算 alpha weight
        alpha_weight = torch.where(targets == 1.0, self.alpha, 1.0 - self.alpha)
        
        # 最终 loss: alpha * (1-pt)^gamma * BCE
        loss = alpha_weight * focal_weight * bce_loss
        return torch.mean(loss)
    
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
    model = GazeLLEHeatmapMamba(base_model.backbone, clip_length=7, inout=True)
    if local_rank == 0:
        print("Initializing from {}".format(args.init_ckpt))
    
    # 初始化权重
    model.load_gazelle_state_dict(base_model.get_gazelle_state_dict())
    # DDP: 3. 将模型移动到对应的 local_rank 上
    model.to(local_rank)
    # model.freeze_spatial_backbone()

    #冻结骨干网络
    for param in model.backbone.parameters(): 
        param.requires_grad = False
        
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
    inout_loss_fn = FocalLoss(alpha=0.6, gamma=2.0)
    # trainable_params = [p for p in model.parameters() if p.requires_grad]
    # optimizer = torch.optim.AdamW(trainable_params, lr=1e-3, weight_decay=1e-4)
    param_groups = [
        {'params': [param for name, param in model.named_parameters() if "inout" in name], 'lr': args.lr_inout},
        {'params': [param for name, param in model.named_parameters() if "inout" not in name], 'lr': args.lr_non_inout}
    ]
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
            
            imgs = imgs.to(local_rank)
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
                    heatmap_loss = heatmap_loss_fn(heatmap_preds[valid_mask], target_heatmaps[valid_mask])
                else:
                    heatmap_loss = heatmap_preds.sum() * 0.0

                inout_loss = inout_loss_fn(inout_preds, target_inout.float())
                
                loss = heatmap_loss + args.inout_loss_lambda * inout_loss
                loss = loss / args.accumulation_steps
                loss.backward()

            if not is_accumulating or (cur_iter + 1) == len(train_iterator):
                optimizer.step()
                optimizer.zero_grad() 

                if local_rank == 0:
                    train_iterator.set_postfix({'loss': f"{(loss.item() * args.accumulation_steps):.4f}"})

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

                T = imgs.shape[1]
                target_idx = T // 2

                with torch.no_grad():
                    preds = model.module({"images": imgs.to(local_rank), "bboxes": bboxes})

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

            print("EVAL RESULT: AUC={}, L2={}, Inout AP={}".format(round(epoch_auc, 4), round(epoch_l2, 4), round(epoch_inout_ap, 4)))

        dist.barrier()

    dist.destroy_process_group()

if __name__ == '__main__':
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    main()