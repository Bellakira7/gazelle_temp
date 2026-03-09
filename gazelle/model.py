import torch
import torch.nn as nn
import torchvision
from timm.models.vision_transformer import Block
import math

import gazelle.utils as utils
from gazelle.backbone import DinoV2Backbone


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
