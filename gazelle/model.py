import torch
import torch.nn as nn
import torchvision
from timm.models.vision_transformer import Block
import math

import gazelle.utils as utils
from gazelle.backbone import DinoV2Backbone
from mamba_ssm import Mamba

class BiMambaTemporalBlock(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        # 前向 Mamba
        self.mamba_fwd = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        # 反向 Mamba
        self.mamba_bwd = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        # 融合层
        self.fusion = nn.Linear(dim * 2, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        # x shape: [B, T, D]
        # 前向扫描
        fwd_out = self.mamba_fwd(x)
        # 反向扫描 (沿时间轴翻转输入，计算后再翻转回来)
        x_reversed = torch.flip(x, dims=[1])
        bwd_out = torch.flip(self.mamba_bwd(x_reversed), dims=[1])
        
        # 拼接并融合，加上残差
        out = torch.cat([fwd_out, bwd_out], dim=-1)
        out = self.norm(self.fusion(out) + x)
        return out
    
class GazeLLE(nn.Module):
    def __init__(self, backbone, inout=False, dim=256, num_layers=3, in_size=(448, 448), out_size=(64, 64)):
        super().__init__()
        self.backbone = backbone
        self.dim = dim
        self.num_layers = num_layers
        self.featmap_h, self.featmap_w = backbone.get_out_size(in_size)
        self.in_size = in_size
        self.out_size = out_size
        self.inout = inout

        self.linear = nn.Conv2d(backbone.get_dimension(), self.dim, 1)
        self.head_token = nn.Embedding(1, self.dim)
        self.register_buffer("pos_embed", positionalencoding2d(self.dim, self.featmap_h, self.featmap_w).squeeze(dim=0).squeeze(dim=0))
        if self.inout: self.inout_token = nn.Embedding(1, self.dim)
        self.transformer = nn.Sequential(*[
            Block(
                dim=self.dim, 
                num_heads=8, 
                mlp_ratio=4, 
                drop_path=0.1)
                for i in range(num_layers)
                ])
        self.heatmap_head = nn.Sequential(
            nn.ConvTranspose2d(dim, dim, kernel_size=2, stride=2),
            nn.Conv2d(dim, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        if self.inout: 
            self.inout_head = nn.Sequential(
                nn.Linear(self.dim, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 1),
                nn.Sigmoid()
            )

    def forward(self, input):
        # input["images"]: [B, 3, H, W] tensor of images
        # input["bboxes"]: list of lists of bbox tuples [[(xmin, ymin, xmax, ymax)]] per image in normalized image coords

        num_ppl_per_img = [len(bbox_list) for bbox_list in input["bboxes"]]
        x = self.backbone.forward(input["images"])
        x = self.linear(x)
        x = x + self.pos_embed
        x = utils.repeat_tensors(x, num_ppl_per_img) # repeat image features along people dimension per image
        head_maps = torch.cat(self.get_input_head_maps(input["bboxes"]), dim=0).to(x.device) # [sum(N_p), 32, 32]
        head_map_embeddings = head_maps.unsqueeze(dim=1) * self.head_token.weight.unsqueeze(-1).unsqueeze(-1)
        x = x + head_map_embeddings
        x = x.flatten(start_dim=2).permute(0, 2, 1) # "b c h w -> b (h w) c"

        if self.inout:
            x = torch.cat([self.inout_token.weight.unsqueeze(dim=0).repeat(x.shape[0], 1, 1), x], dim=1)

        x = self.transformer(x)

        if self.inout:
            inout_tokens = x[:, 0, :] 
            inout_preds = self.inout_head(inout_tokens).squeeze(dim=-1)
            inout_preds = utils.split_tensors(inout_preds, num_ppl_per_img)
            x = x[:, 1:, :] # slice off inout tokens from scene tokens
        
        x = x.reshape(x.shape[0], self.featmap_h, self.featmap_w, x.shape[2]).permute(0, 3, 1, 2) # b (h w) c -> b c h w
        x = self.heatmap_head(x).squeeze(dim=1)
        x = torchvision.transforms.functional.resize(x, self.out_size)
        heatmap_preds = utils.split_tensors(x, num_ppl_per_img) # resplit per image

        return {"heatmap": heatmap_preds, "inout": inout_preds if self.inout else None}

    def get_input_head_maps(self, bboxes):
        # bboxes: [[(xmin, ymin, xmax, ymax)]] - list of list of head bboxes per image
        head_maps = []
        for bbox_list in bboxes:
            img_head_maps = []
            for bbox in bbox_list:
                if bbox is None: # no bbox provided, use empty head map
                    img_head_maps.append(torch.zeros(self.featmap_h, self.featmap_w))
                else:
                    xmin, ymin, xmax, ymax = bbox
                    width, height = self.featmap_w, self.featmap_h
                    xmin = round(xmin * width)
                    ymin = round(ymin * height)
                    xmax = round(xmax * width)
                    ymax = round(ymax * height)
                    head_map = torch.zeros((height, width))
                    head_map[ymin:ymax, xmin:xmax] = 1
                    img_head_maps.append(head_map)
            head_maps.append(torch.stack(img_head_maps))
        return head_maps
    
    def get_gazelle_state_dict(self, include_backbone=False):
        if include_backbone:
            return self.state_dict()
        else:
            return {k: v for k, v in self.state_dict().items() if not k.startswith("backbone")}
        
    def load_gazelle_state_dict(self, ckpt_state_dict, include_backbone=False):
        current_state_dict = self.state_dict()
        keys1 = current_state_dict.keys()
        keys2 = ckpt_state_dict.keys()

        if not include_backbone:
            keys1 = set([k for k in keys1 if not k.startswith("backbone")])
            keys2 = set([k for k in keys2 if not k.startswith("backbone")])
        else:
            keys1 = set(keys1)
            keys2 = set(keys2)

        if len(keys2 - keys1) > 0:
            print("WARNING unused keys in provided state dict: ", keys2 - keys1)
        if len(keys1 - keys2) > 0:
            print("WARNING provided state dict does not have values for keys: ", keys1 - keys2)

        for k in list(keys1 & keys2):
            current_state_dict[k] = ckpt_state_dict[k]
        
        self.load_state_dict(current_state_dict, strict=False)

class GazeLLETemporal(GazeLLE):
    def __init__(self, backbone, clip_length=7, inout=False, dim=256, num_layers=3, temporal_layers=2, in_size=(448, 448), out_size=(64, 64), fusion_type='residual'):
        # 初始化父类
        super().__init__(backbone, inout, dim, num_layers, in_size, out_size)
        self.clip_length = clip_length
        self.fusion_type = fusion_type # 【新增开关】：'residual' 或 'cat'
        
        # 1. 一维时序位置编码
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, clip_length, dim))
        nn.init.trunc_normal_(self.temporal_pos_embed, std=.02)
        
        # 2. 标准时序 Transformer 编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, 
            nhead=8, 
            dim_feedforward=dim * 4, 
            dropout=0.1, 
            batch_first=True
        )
        self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=temporal_layers)
        
        # ---------------------------------------------------------
        # 3. 根据开关选择融合模块架构
        # ---------------------------------------------------------
        if self.fusion_type == 'residual':
            # 残差模式：零初始化投影层
            self.temporal_proj = nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(dim)
            )
            nn.init.constant_(self.temporal_proj[1].weight, 0)
            nn.init.constant_(self.temporal_proj[1].bias, 0)
            print("=> Temporal Fusion Mode: Zero-Initialized Residual")
            
        elif self.fusion_type == 'cat':
            # 拼接模式：标准 1x1 卷积降维
            self.fusion_conv = nn.Sequential(
                nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(dim),
                nn.ReLU(inplace=True)
            )
            print("=> Temporal Fusion Mode: Concatenation + Conv")
        else:
            raise ValueError("fusion_type must be either 'residual' or 'cat'")

    def forward(self, input):
        """
        input["images"]: [B, T, 3, H, W] 视频片段
        input["bboxes"]: [B, T, 4] 当前人的连续 bounding box
        """
        B, T, C, H_img, W_img = input["images"].shape
        assert T == self.clip_length, f"Input temporal length {T} must match clip_length {self.clip_length}"
        
        # 1. 将 B 和 T 维度展平，伪装成单帧 Batch 送入空间主干网络
        images_flat = input["images"].reshape(B * T, C, H_img, W_img)
        
        # 将 [B, T, 4] 的 tensor 格式化为原版 GazeLLE 需要的 list of lists
        bboxes_flat = []
        for b in range(B):
            for t in range(T):
                bbox_t = input["bboxes"][b, t].tolist()
                bboxes_flat.append([tuple(bbox_t)]) 
        
        num_ppl_per_img = [len(b) for b in bboxes_flat] # 实际上都是 1

        # ---------------------------------------------------------
        # 2. 复用原版 GazeLLE 的空间前向传播逻辑 (直到 Transformer 输出)
        # ---------------------------------------------------------
        x = self.backbone.forward(images_flat)
        x = self.linear(x)
        x = x + self.pos_embed
        x = utils.repeat_tensors(x, num_ppl_per_img) 
        head_maps = torch.cat(self.get_input_head_maps(bboxes_flat), dim=0).to(x.device)
        head_map_embeddings = head_maps.unsqueeze(dim=1) * self.head_token.weight.unsqueeze(-1).unsqueeze(-1)
        x = x + head_map_embeddings
        x = x.flatten(start_dim=2).permute(0, 2, 1)

        if self.inout:
            x = torch.cat([self.inout_token.weight.unsqueeze(dim=0).repeat(x.shape[0], 1, 1), x], dim=1)

        x = self.transformer(x) # 提取完毕的 2D 空间特征序列

        if self.inout:
            inout_tokens = x[:, 0, :] 
            inout_preds_flat = self.inout_head(inout_tokens).squeeze(dim=-1)
            x = x[:, 1:, :] 
        
        # 恢复特征图的 2D 形状: [B*T, Dim, H_feat, W_feat]
        x = x.reshape(x.shape[0], self.featmap_h, self.featmap_w, x.shape[2]).permute(0, 3, 1, 2)

        # ---------------------------------------------------------
        # 3. 时序交互与中心帧目标解码 (Temporal Interaction & Fusion)
        # ---------------------------------------------------------
        # 全局平均池化，获取每帧的全局上下文表示: [B*T, Dim]
        pooled_x = x.mean(dim=[-2, -1])
        
        # 恢复时序形状: [B, T, Dim]
        seq_x = pooled_x.reshape(B, T, self.dim)
        seq_x = seq_x + self.temporal_pos_embed
        
        # 时序自注意力交互
        temporal_x = self.temporal_transformer(seq_x) # [B, T, Dim]
        
        # 获取中心目标帧 (Target Frame)
        target_idx = T // 2
        
        # 取出中心帧的 1D 时序特征 [B, Dim]
        target_temporal_feat = temporal_x[:, target_idx, :] 
        
        # 取出中心帧的 2D 空间特征 [B, Dim, H_feat, W_feat]
        x_spatial = x.reshape(B, T, self.dim, self.featmap_h, self.featmap_w)
        target_spatial_feat = x_spatial[:, target_idx, ...] 
        
        # Broadcast 时序特征: [B, Dim] -> [B, Dim, H_feat, W_feat]
        target_temporal_feat_exp = target_temporal_feat.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.featmap_h, self.featmap_w)
        
        # ---------------------------------------------------------
        # 【核心修改】：根据开关执行不同的前向传播逻辑
        # ---------------------------------------------------------
        if self.fusion_type == 'residual':
            temporal_residual = self.temporal_proj(target_temporal_feat_exp)
            final_feat = target_spatial_feat + temporal_residual
        elif self.fusion_type == 'cat':
            fused_feat = torch.cat([target_spatial_feat, target_temporal_feat_exp], dim=1) 
            final_feat = self.fusion_conv(fused_feat)
        
        # ---------------------------------------------------------
        # 4. 原版解码头输出 (只输出中心目标帧的结果)
        # ---------------------------------------------------------
        out_heatmap = self.heatmap_head(final_feat).squeeze(dim=1)
        out_heatmap = torchvision.transforms.functional.resize(out_heatmap, self.out_size)
        
        # 封装返回格式
        num_ppl_per_seq = [1] * B # 我们的 Dataloader 每个序列只有 1 个目标
        heatmap_preds = utils.split_tensors(out_heatmap, num_ppl_per_seq)
        
        ret_dict = {"heatmap": heatmap_preds}
        
        if self.inout:
            # 取出中心帧的 inout 预测
            inout_preds_seq = inout_preds_flat.reshape(B, T)
            target_inout = inout_preds_seq[:, target_idx]
            ret_dict["inout"] = utils.split_tensors(target_inout, num_ppl_per_seq)

        return ret_dict

    def freeze_spatial_backbone(self):
        """Phase 1 训练专用：冻结空间参数，放开时序和 Inout 头"""
        for name, param in self.named_parameters():
            # 兼容 'temporal_proj' (残差) 和 'fusion_conv' (拼接)
            if "temporal" in name or "fusion" in name or "inout" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

class GazeLLEGateMamba(GazeLLE):
    def __init__(self, backbone, clip_length=7, inout=True, dim=256, mamba_layers=2):
        super().__init__(backbone, inout, dim, num_layers=3, in_size=(448, 448), out_size=(64, 64))
        self.clip_length = clip_length
        
        # 1. 保留时序位置编码 (可选，Mamba的卷积其实包含了一定的位置信息)
        self.temporal_pos_embed = nn.Parameter(torch.zeros(1, clip_length, dim))
        nn.init.trunc_normal_(self.temporal_pos_embed, std=.02)
        
        # 2. 【核心替换】：使用我们刚写的 Bi-Mamba 堆叠
        self.temporal_mamba = nn.Sequential(
            *[BiMambaTemporalBlock(dim=dim) for _ in range(mamba_layers)]
        )
        
        # 3. 动态时间门控融合 (Gate Mechanism)
        # 学习一个权重矩阵来决定特征的流入量
        self.gate_fc = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )
        nn.init.constant_(self.gate_fc[0].bias, -3.0)
        self.temporal_proj = nn.Linear(dim, dim) # 投影对齐
        nn.init.constant_(self.temporal_proj.weight, 0)
        nn.init.constant_(self.temporal_proj.bias, 0)

    def forward(self, input):
        """
        input["images"]: [B, T, 3, H_img, W_img] 视频片段
        input["bboxes"]: [B, T, 4] 连续 bounding box
        """
        B, T, C, H_img, W_img = input["images"].shape
        assert T == self.clip_length, f"Input temporal length {T} must match clip_length {self.clip_length}"
        
        # 1. 展平 B 和 T，伪装成单帧 Batch 送入空间主干网络
        images_flat = input["images"].reshape(B * T, C, H_img, W_img)
        
        bboxes_flat = []
        for b in range(B):
            for t in range(T):
                bbox_t = input["bboxes"][b, t].tolist()
                bboxes_flat.append([tuple(bbox_t)]) 
        
        num_ppl_per_img = [len(b) for b in bboxes_flat] # 实际上都是 1

        # ---------------------------------------------------------
        # 2. 复用原版 GazeLLE 的空间前向传播逻辑
        # ---------------------------------------------------------
        x = self.backbone.forward(images_flat)
        x = self.linear(x)
        x = x + self.pos_embed
        x = utils.repeat_tensors(x, num_ppl_per_img) 
        head_maps = torch.cat(self.get_input_head_maps(bboxes_flat), dim=0).to(x.device)
        head_map_embeddings = head_maps.unsqueeze(dim=1) * self.head_token.weight.unsqueeze(-1).unsqueeze(-1)
        x = x + head_map_embeddings
        x = x.flatten(start_dim=2).permute(0, 2, 1)

        if self.inout:
            x = torch.cat([self.inout_token.weight.unsqueeze(dim=0).repeat(x.shape[0], 1, 1), x], dim=1)

        x = self.transformer(x) # 提取完毕的空间特征

        if self.inout:
            inout_tokens = x[:, 0, :] 
            inout_preds_flat = self.inout_head(inout_tokens).squeeze(dim=-1)
            x = x[:, 1:, :] 
        
        # 恢复特征图的 2D 形状: [B*T, Dim, H_feat, W_feat]
        x = x.reshape(x.shape[0], self.featmap_h, self.featmap_w, x.shape[2]).permute(0, 3, 1, 2)

        # ---------------------------------------------------------
        # 3. Bi-Mamba 时序扫描与动态门控融合 (核心创新点)
        # ---------------------------------------------------------
        # 全局池化获取序列上下文: [B*T, Dim]
        pooled_x = x.mean(dim=[-2, -1])
        
        # 恢复时序形状: [B, T, Dim]
        seq_x = pooled_x.reshape(B, T, self.dim)
        seq_x = seq_x + self.temporal_pos_embed
        
        # Mamba 提取丝滑的时空状态转移特征
        mamba_feat = self.temporal_mamba(seq_x) # [B, T, Dim]
        
        # 锁定目标中心帧
        target_idx = T // 2
        
        # 提取中心帧 Mamba 特征: [B, Dim]
        target_temporal_feat = mamba_feat[:, target_idx, :] 
        
        # 提取中心帧空间特征: [B, Dim, H_feat, W_feat]
        # ---------------------------------------------------------
        # 3. 像素级 Bi-Mamba 时空扫描与动态门控融合 (真正的 CVPR 级创新)
        # ---------------------------------------------------------
        # 提取的 2D 特征 x 形状为: [B*T, Dim, H_feat, W_feat]
        x_spatial = x.reshape(B, T, self.dim, self.featmap_h, self.featmap_w)

        # 【核心修正】：绝对不能做 Global Average Pooling！
        # 将特征维度变换为: [B, H_feat, W_feat, T, Dim] -> [B * H_feat * W_feat, T, Dim]
        # 让画面上的每一个像素位置，都拥有一条独立的时间序列送入 Mamba！
        seq_x = x_spatial.permute(0, 3, 4, 1, 2).reshape(B * self.featmap_h * self.featmap_w, T, self.dim)
        
        # 加上时序位置编码 (pos_embed 形状是 [1, T, Dim])
        seq_x = seq_x + self.temporal_pos_embed

        # 像素级并行送入 Mamba 获取丝滑时序特征
        mamba_feat = self.temporal_mamba(seq_x) # 形状: [B*H*W, T, Dim]

        # 还原回 5D 时空张量: [B, H_feat, W_feat, T, Dim] -> [B, T, Dim, H_feat, W_feat]
        mamba_feat_5d = mamba_feat.reshape(B, self.featmap_h, self.featmap_w, T, self.dim).permute(0, 3, 4, 1, 2)

        # 锁定目标中心帧
        target_idx = T // 2
        
        # 提取中心帧的 空间特征 和 Mamba特征
        target_spatial_feat = x_spatial[:, target_idx, ...]  # [B, Dim, H_feat, W_feat]
        target_temporal_feat = mamba_feat_5d[:, target_idx, ...] # [B, Dim, H_feat, W_feat] (不再需要 expand 复制了！)

        # --- 计算像素级空间-时序特征门控 (Pixel-wise Gate) ---
        gate_input = torch.cat([target_spatial_feat, target_temporal_feat], dim=1) # [B, 512, H, W]
        gate_input = gate_input.permute(0, 2, 3, 1) # [B, H, W, 512]
        
        # Gate 输出 0~1 的像素级软注意力权重
        gate = self.gate_fc(gate_input).permute(0, 3, 1, 2) # [B, 256, H, W]
        
        # 门控残差连接：投影对齐后融合
        temp_residual = target_temporal_feat.permute(0, 2, 3, 1) # [B, H, W, Dim]
        temp_residual = self.temporal_proj(temp_residual)        # 线性映射
        temp_residual = temp_residual.permute(0, 3, 1, 2)        # [B, Dim, H, W]
        
        # 终极融合：空间为主，时序门控残差为辅
        final_feat = target_spatial_feat + gate * temp_residual
        # x_spatial = x.reshape(B, T, self.dim, self.featmap_h, self.featmap_w)
        # target_spatial_feat = x_spatial[:, target_idx, ...] 
        
        # # 时序特征广播: [B, Dim] -> [B, Dim, H_feat, W_feat]
        # target_temporal_feat_exp = target_temporal_feat.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.featmap_h, self.featmap_w)
        
        # # --- 计算空间-时序特征门控 (Gate) ---
        # # 1. 拼接输入: [B, 512, H_feat, W_feat]
        # gate_input = torch.cat([target_spatial_feat, target_temporal_feat_exp], dim=1)
        
        # # 2. 轴变换以适应线性层计算: [B, H_feat, W_feat, 512]
        # gate_input = gate_input.permute(0, 2, 3, 1) 
        
        # # 3. 线性映射并用 Sigmoid 激活得到 0~1 的软注意力门控矩阵: [B, 256, H_feat, W_feat]
        # gate = self.gate_fc(gate_input).permute(0, 3, 1, 2) 
        
        # # 4. 门控残差连接：用 gate 矩阵动态过滤 Mamba 时序残差，防止破坏完美空间特征
        # temporal_residual = self.temporal_proj(target_temporal_feat).unsqueeze(-1).unsqueeze(-1)
        # final_feat = target_spatial_feat + gate * temporal_residual

        # ---------------------------------------------------------
        # 4. 解码输出
        # ---------------------------------------------------------
        out_heatmap = self.heatmap_head(final_feat).squeeze(dim=1)
        out_heatmap = torchvision.transforms.functional.resize(out_heatmap, self.out_size)
        
        num_ppl_per_seq = [1] * B 
        heatmap_preds = utils.split_tensors(out_heatmap, num_ppl_per_seq)
        
        ret_dict = {"heatmap": heatmap_preds}
        
        if self.inout:
            inout_preds_seq = inout_preds_flat.reshape(B, T)
            target_inout = inout_preds_seq[:, target_idx]
            ret_dict["inout"] = utils.split_tensors(target_inout, num_ppl_per_seq)

        return ret_dict

    def freeze_spatial_backbone(self):
        """Phase 1 训练专用：冻结空间参数，放开 Mamba 和门控层"""
        for name, param in self.named_parameters():
            if "mamba" in name or "gate" in name or "temporal_proj" in name or "inout" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

class GazeLLEHeatmapMamba(GazeLLE):
    def __init__(self, backbone, clip_length=7, inout=True, dim=256):
        super().__init__(backbone, inout, dim, num_layers=3, in_size=(448, 448), out_size=(64, 64))
        self.clip_length = clip_length
        
        # 展平后的热力图维度: 64 * 64 = 4096
        self.heatmap_dim = self.out_size[0] * self.out_size[1]
        
        # 1. 轻量级热力图 Mamba (只处理坐标概率分布，不处理笨重的图像特征)
        from mamba_ssm import Mamba
        self.heatmap_mamba = Mamba(
            d_model=self.heatmap_dim,
            d_state=16,
            d_conv=4,
            expand=2,
        )
        
        # 2. 零初始化残差投影层 (开局保底 0.935 的终极武器！)
        self.delta_proj = nn.Linear(self.heatmap_dim, self.heatmap_dim)
        nn.init.constant_(self.delta_proj.weight, 0)
        nn.init.constant_(self.delta_proj.bias, 0)

    def forward(self, input):
        B, T, C, H_img, W_img = input["images"].shape
        
        # --- 阶段 1: 独立处理每一帧，获取 Baseline 热力图 ---
        images_flat = input["images"].reshape(B * T, C, H_img, W_img)
        bboxes_flat = []
        for b in range(B):
            for t in range(T):
                bboxes_flat.append([tuple(input["bboxes"][b, t].tolist())]) 
        
        num_ppl_per_img = [len(b) for b in bboxes_flat]
        
        # DINOv2 空间提特征
        x = self.backbone.forward(images_flat)
        x = self.linear(x)
        x = x + self.pos_embed
        x = utils.repeat_tensors(x, num_ppl_per_img) 
        head_maps = torch.cat(self.get_input_head_maps(bboxes_flat), dim=0).to(x.device)
        head_map_embeddings = head_maps.unsqueeze(dim=1) * self.head_token.weight.unsqueeze(-1).unsqueeze(-1)
        x = x + head_map_embeddings
        x = x.flatten(start_dim=2).permute(0, 2, 1)

        if self.inout:
            x = torch.cat([self.inout_token.weight.unsqueeze(dim=0).repeat(x.shape[0], 1, 1), x], dim=1)

        x = self.transformer(x)

        if self.inout:
            inout_tokens = x[:, 0, :] 
            inout_preds_flat = self.inout_head(inout_tokens).squeeze(dim=-1)
            x = x[:, 1:, :] 
        
        # 拿到原始的高频特征并生成 Base Heatmap
        x = x.reshape(x.shape[0], self.featmap_h, self.featmap_w, x.shape[2]).permute(0, 3, 1, 2)
        base_heatmap = self.heatmap_head(x).squeeze(dim=1) # [B*T, 64, 64]
        # 缩放到最终输出尺寸 (64x64)
        base_heatmap = torchvision.transforms.functional.resize(base_heatmap, self.out_size)

        # --- 阶段 2: Mamba 时序残差修正 (开始计算梯度) ---
        # 展平 Heatmap 作为序列特征: [B, T, 4096]
        seq_heatmaps = base_heatmap.reshape(B, T, self.heatmap_dim)
        
        # Mamba 介入，结合前后帧的分布计算偏移量
        mamba_out = self.heatmap_mamba(seq_heatmaps)
        
        # 零初始化投影，输出修正量 Delta: [B, T, 4096]
        delta_heatmaps = self.delta_proj(mamba_out)
        
        # 核心创新：物理叠加！
        final_heatmaps = seq_heatmaps + delta_heatmaps
        final_heatmaps = torch.clamp(final_heatmaps, min=1e-6, max=1.0 - 1e-6)
        # 还原回 2D 形状: [B, T, 64, 64]
        final_heatmaps = final_heatmaps.reshape(B, T, self.out_size[0], self.out_size[1])
        
        # 锁定目标中心帧
        target_idx = T // 2
        target_heatmap = final_heatmaps[:, target_idx, :, :]
        
        ret_dict = {"heatmap": utils.split_tensors(target_heatmap, [1] * B)}
        
        if self.inout:
            inout_preds_seq = inout_preds_flat.reshape(B, T)
            ret_dict["inout"] = utils.split_tensors(inout_preds_seq[:, target_idx], [1] * B)

        return ret_dict

    def freeze_spatial_backbone(self):
        """只训练 Mamba 和 Delta 投影，其他全冻死！"""
        for name, param in self.named_parameters():
            if "mamba" in name or "delta_proj" in name or "inout" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

# From https://github.com/wzlxjtu/PositionalEncoding2D/blob/master/positionalembedding2d.py
def positionalencoding2d(d_model, height, width):
    """
    :param d_model: dimension of the model
    :param height: height of the positions
    :param width: width of the positions
    :return: d_model*height*width position matrix
    """
    if d_model % 4 != 0:
        raise ValueError("Cannot use sin/cos positional encoding with "
                         "odd dimension (got dim={:d})".format(d_model))
    pe = torch.zeros(d_model, height, width)
    # Each dimension use half of d_model
    d_model = int(d_model / 2)
    div_term = torch.exp(torch.arange(0., d_model, 2) *
                         -(math.log(10000.0) / d_model))
    pos_w = torch.arange(0., width).unsqueeze(1)
    pos_h = torch.arange(0., height).unsqueeze(1)
    pe[0:d_model:2, :, :] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[1:d_model:2, :, :] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[d_model::2, :, :] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
    pe[d_model + 1::2, :, :] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)

    return pe
    

# models
def get_gazelle_model(model_name):
    factory = {
        "gazelle_dinov2_vitb14": gazelle_dinov2_vitb14,
        "gazelle_dinov2_vitl14": gazelle_dinov2_vitl14,
        "gazelle_dinov2_vitb14_inout": gazelle_dinov2_vitb14_inout,
        "gazelle_dinov2_vitl14_inout": gazelle_dinov2_vitl14_inout,
    }
    assert model_name in factory.keys(), "invalid model name"
    return factory[model_name]()

def gazelle_dinov2_vitb14():
    backbone = DinoV2Backbone('dinov2_vitb14')
    transform = backbone.get_transform((448, 448))
    model = GazeLLE(backbone)
    return model, transform

def gazelle_dinov2_vitl14():
    backbone = DinoV2Backbone('dinov2_vitl14')
    transform = backbone.get_transform((448, 448))
    model = GazeLLE(backbone)
    return model, transform

def gazelle_dinov2_vitb14_inout():
    backbone = DinoV2Backbone('dinov2_vitb14')
    transform = backbone.get_transform((448, 448))
    model = GazeLLE(backbone, inout=True)
    return model, transform

def gazelle_dinov2_vitl14_inout():
    backbone = DinoV2Backbone('dinov2_vitl14')
    transform = backbone.get_transform((448, 448))
    model = GazeLLE(backbone, inout=True)
    return model, transform
