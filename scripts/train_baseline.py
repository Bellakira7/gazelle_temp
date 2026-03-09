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

# 导入 tqdm 用于显示进度条
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from gazelle.dataloader import GazeDataset, collate_fn
from gazelle.model import get_gazelle_model
from gazelle.utils import vat_auc, vat_l2

parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str, default="gazelle_dinov2_vitb14_inout")
parser.add_argument('--init_ckpt', type=str, default='./checkpoints/gazelle_dinov2_vitb14.pt', help='checkpoint for initialization')
parser.add_argument('--data_path', type=str, default='./data/videoattentiontarget')
parser.add_argument('--frame_sample_every', type=int, default=6)
parser.add_argument('--ckpt_save_dir', type=str, default='./experiments')
parser.add_argument('--exp_name', type=str, default='train_vat_static')
parser.add_argument('--log_iter', type=int, default=10, help='how often to log loss during training')
parser.add_argument('--max_epochs', type=int, default=8)
parser.add_argument('--batch_size', type=int, default=60) 
parser.add_argument('--inout_loss_lambda', type=float, default=1.0)
parser.add_argument('--lr_non_inout', type=float, default=1e-5)
parser.add_argument('--lr_inout', type=float, default=1e-2)
parser.add_argument('--n_workers', type=int, default=8)
args = parser.parse_args()

def main():
    # DDP: 1. 初始化分布式进程组
    dist.init_process_group(backend='nccl')
    
    # DDP: 2. 获取 local_rank
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    # DDP: 只有主进程创建文件夹
    if local_rank == 0:
        exp_dir = os.path.join(args.ckpt_save_dir, args.exp_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        os.makedirs(exp_dir, exist_ok=True)

    # 加载基础模型
    model, transform = get_gazelle_model(args.model)
    if local_rank == 0:
        print("Initializing from {}".format(args.init_ckpt))
    
    # 加载权重
    model.load_gazelle_state_dict(torch.load(args.init_ckpt, map_location='cpu', weights_only=True))
    
    # DDP: 3. 移动模型到对应 GPU
    model.to(local_rank)

    # 冻结骨干网络
    for param in model.backbone.parameters(): 
        param.requires_grad = False
        
    if local_rank == 0:
        print(f"Learnable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    # DDP: 4. 包装模型为 DDP
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    # 加载静态图像数据集
    train_dataset = GazeDataset('videoattentiontarget', args.data_path, 'train', transform, in_frame_only=False, sample_rate=args.frame_sample_every)
    
    # DDP: 5. 训练集加入 DistributedSampler
    train_sampler = DistributedSampler(train_dataset)
    train_dl = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=False, 
        sampler=train_sampler, collate_fn=collate_fn, num_workers=args.n_workers
    )
    
    # Eval 数据集只在主进程加载
    if local_rank == 0:
        eval_dataset = GazeDataset('videoattentiontarget', args.data_path, 'test', transform, in_frame_only=False, sample_rate=args.frame_sample_every)
        eval_dl = torch.utils.data.DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=args.n_workers)

    heatmap_loss_fn = nn.BCELoss()
    inout_loss_fn = nn.BCELoss()
    
    # 注意：DDP 包装后参数名会多出 "module." 前缀
    param_groups = [
        {'params': [param for name, param in model.named_parameters() if "inout" in name], 'lr': args.lr_inout},
        {'params': [param for name, param in model.named_parameters() if "inout" not in name], 'lr': args.lr_non_inout}
    ]
    optimizer = torch.optim.Adam(param_groups)

    for epoch in range(args.max_epochs):
        train_sampler.set_epoch(epoch)
        
        # TRAIN EPOCH
        model.train()
        if local_rank == 0:
            train_iterator = tqdm(train_dl, desc=f"Train Epoch {epoch+1}/{args.max_epochs}")
        else:
            train_iterator = train_dl

        for cur_iter, batch in enumerate(train_iterator):
            imgs, bboxes, gazex, gazey, inout, heights, widths, heatmaps = batch

            optimizer.zero_grad()
            
            # 数据移动到对应 GPU
            imgs = imgs.to(local_rank)
            heatmaps = heatmaps.to(local_rank)
            inout_tensor = inout.to(local_rank)
            
            # 静态图版输入逻辑
            preds = model({"images": imgs, "bboxes": [[bbox] for bbox in bboxes]})
            heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)
            inout_preds = torch.stack(preds['inout']).squeeze(dim=1)

            # 只为在画面内的目标计算 heatmap loss
            valid_mask = inout_tensor.bool()
            if valid_mask.any():
                heatmap_loss = heatmap_loss_fn(heatmap_preds[valid_mask], heatmaps[valid_mask])
            else:
                heatmap_loss = torch.tensor(0.0, device=imgs.device, requires_grad=True)

            inout_loss = inout_loss_fn(inout_preds, inout_tensor.float())
            loss = heatmap_loss + args.inout_loss_lambda * inout_loss
            
            loss.backward()
            optimizer.step()

            if local_rank == 0:
                train_iterator.set_postfix({'loss': f"{loss.item():.4f}"})

        # 保存与评估
        if local_rank == 0:
            ckpt_path = os.path.join(exp_dir, 'epoch_{}.pt'.format(epoch))
            torch.save(model.module.get_gazelle_state_dict(), ckpt_path)
            print("Saved checkpoint to {}".format(ckpt_path))

            # EVAL EPOCH
            print(f"Running evaluation for Epoch {epoch+1}")
            model.eval()
            l2s, aucs = [], []
            all_inout_preds, all_inout_gts = [], []
            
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

        # DDP 同步
        dist.barrier()

    dist.destroy_process_group()

if __name__ == '__main__':
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    main()