import argparse
import torch
import os
import numpy as np
from sklearn.metrics import average_precision_score
from tqdm import tqdm

import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

# 导入我们写好的时序组件
from gazelle.model import get_gazelle_model, GazeLLETemporal, GazeLLEGateMamba
from gazelle.dataloader import GazeVideoDataset, collate_fn
from gazelle.utils import vat_auc, vat_l2

parser = argparse.ArgumentParser()
parser.add_argument("--data_path", type=str, default="./data/videoattentiontarget")
parser.add_argument("--model_name", type=str, default="gazelle_dinov2_vitb14_inout")
# 注意：这里的 ckpt_path 应该指向你 Phase 1 刚训出来的、带有时序参数的 .pt 文件
parser.add_argument("--ckpt_path", type=str, default="./experiments/train_vat/epoch_0.pt") 
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--clip_length", type=int, default=7)
parser.add_argument("--sample_rate", type=int, default=5)
# 新增融合开关配置，保持与训练一致
parser.add_argument("--fusion_type", type=str, default="residual")
args = parser.parse_args()


@torch.no_grad()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Running on {}".format(device))

    # 1. 实例化模型并套上时序包装器
    base_model, transform = get_gazelle_model(args.model_name)
    # base_model.load_gazelle_state_dict(torch.load(args.init_ckpt, map_location='cpu', weights_only=True)) 
    # model = GazeLLETemporal(
    #     base_model.backbone, 
    #     clip_length=args.clip_length, 
    #     inout=True, 
    #     fusion_type=args.fusion_type,
    # )
    model = GazeLLEGateMamba(base_model.backbone, clip_length=args.clip_length, inout=True)
    # 2. 加载你微调后的时序权重
    # print(f"Loading temporal weights from {args.ckpt_path}...")
    # model.load_gazelle_state_dict(torch.load(args.ckpt_path, map_location='cpu'))
    print(f"Loading weights via PyTorch native state_dict from {args.ckpt_path}...")
    ckpt = torch.load(args.ckpt_path, map_location='cpu')
    
    # 检查是否丢失了 BN 统计信息
    bn_buffers = [k for k in ckpt.keys() if 'running_mean' in k]
    if len(bn_buffers) == 0:
        print("🚨 严重警告: Checkpoint 中丢失了 BatchNorm 的 running_mean！这会导致单独测试性能崩溃！")
    
    # 使用 strict=False，因为 ckpt 只有 76 个参数（不包含冻结的骨干网络）
    missing_keys, unexpected_keys = model.load_state_dict(ckpt, strict=False)
    
    if len(unexpected_keys) > 0:
        print(f"❌ 警告：以下参数在文件中，但没加载进模型里: {unexpected_keys[:5]}...")
    else:
        print("✅ 时序参数已成功加载入模型！")
    model.to(device)
    model.eval()

    # 3. 使用我们写好的时序 Dataloader
    dataset = GazeVideoDataset(
        dataset_name='videoattentiontarget', 
        path=args.data_path, 
        split='test', 
        transform=transform, 
        in_frame_only=False, 
        sample_rate=args.sample_rate,
        clip_length=args.clip_length
    )
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=4)

    aucs = []
    l2s = []
    inout_preds = []
    inout_gts = []

    for _, batch in tqdm(enumerate(dataloader), desc="Evaluating", total=len(dataloader)):
        # 解包时序 batch
        imgs, bboxes, gazex, gazey, inout, heights, widths = batch

        imgs = imgs.to(device)
        bboxes = bboxes.to(device)

        # 4. 时序前向传播
        preds = model.forward({"images": imgs, "bboxes": bboxes})
        
        heatmap_preds = torch.stack(preds['heatmap']).squeeze(dim=1)
        inout_preds_batch = torch.stack(preds['inout']).squeeze(dim=1)

        # 5. 切片获取中心帧的 Ground Truth
        T = imgs.shape[1]
        target_idx = T // 2
        
        target_inout = inout[:, target_idx]
        target_gazex = gazex[:, target_idx]
        target_gazey = gazey[:, target_idx]

        # 6. 计算指标 (由于 GazeVideoDataset 已经展平了 head 维度，B 就代表所有有效的 target_head)
        for i in range(imgs.shape[0]):
            if target_inout[i] == 1: # in frame
                # gazex[i] 取出来是一个列表 [x_norm]，所以加上 [0]
                auc = vat_auc(heatmap_preds[i], target_gazex[i][0], target_gazey[i][0])
                l2 = vat_l2(heatmap_preds[i], target_gazex[i][0], target_gazey[i][0])
                aucs.append(auc)
                l2s.append(l2)
            
            inout_preds.append(inout_preds_batch[i].item())
            inout_gts.append(target_inout[i].item())

    print("\n" + "="*40)
    print("FINAL EVALUATION RESULTS:")
    print("AUC: {:.4f}".format(np.array(aucs).mean()))
    print("Avg L2: {:.4f}".format(np.array(l2s).mean()))
    print("Inout AP: {:.4f}".format(average_precision_score(inout_gts, inout_preds)))
    print("="*40 + "\n")

if __name__ == "__main__":
    main()