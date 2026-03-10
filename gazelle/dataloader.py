import torch
import json
import os
import copy
from PIL import Image
import numpy as np
import torchvision.transforms.functional as TF
import gazelle.utils as utils

def load_data_vat_sequence(file):
    sequences = json.load(open(file, "r"))
    return sequences

def load_data_vat(file, sample_rate):
    sequences = json.load(open(file, "r"))
    data = []
    for i in range(len(sequences)):
        for j in range(0, len(sequences[i]['frames']), sample_rate):
            data.append(sequences[i]['frames'][j])
    return data


def load_data_gazefollow(file):
    data = json.load(open(file, "r"))
    return data


class GazeDataset(torch.utils.data.dataset.Dataset):
    def __init__(self, dataset_name, path, split, transform, in_frame_only=True, sample_rate=1):
        self.dataset_name = dataset_name
        self.path = path
        self.split = split
        self.aug = self.split == "train"
        self.transform = transform
        self.in_frame_only = in_frame_only
        self.sample_rate = sample_rate
        
        if dataset_name == "gazefollow":
            self.data = load_data_gazefollow(os.path.join(self.path, "{}_preprocessed.json".format(split)))
        elif dataset_name == "videoattentiontarget":
            self.data = load_data_vat(os.path.join(self.path, "{}_preprocessed.json".format(split)), sample_rate=sample_rate)
        else:
            raise ValueError("Invalid dataset: {}".format(dataset_name))

        self.data_idxs = []
        for i in range(len(self.data)):
            for j in range(len(self.data[i]['heads'])):
                if not self.in_frame_only or self.data[i]['heads'][j]['inout'] == 1:
                    self.data_idxs.append((i, j))

    def __getitem__(self, idx):
        img_idx, head_idx = self.data_idxs[idx]
        img_data = self.data[img_idx]
        head_data = copy.deepcopy(img_data['heads'][head_idx])
        bbox_norm = head_data['bbox_norm']
        gazex_norm = head_data['gazex_norm']
        gazey_norm = head_data['gazey_norm']
        inout = head_data['inout']


        img_path = os.path.join(self.path, img_data['path'])
        img = Image.open(img_path)
        img = img.convert("RGB")
        width, height = img.size

        if self.aug:
            bbox = head_data['bbox']
            gazex = head_data['gazex']
            gazey = head_data['gazey']

            if np.random.sample() <= 0.5:
                img, bbox, gazex, gazey = utils.random_crop(img, bbox, gazex, gazey, inout)
            if np.random.sample() <= 0.5:
                img, bbox, gazex, gazey = utils.horiz_flip(img, bbox, gazex, gazey, inout)
            if np.random.sample() <= 0.5:
                bbox = utils.random_bbox_jitter(img, bbox)

            # update width and height and re-normalize
            width, height = img.size
            bbox_norm = [bbox[0] / width, bbox[1] / height, bbox[2] / width, bbox[3] / height]
            gazex_norm = [x / float(width) for x in gazex]
            gazey_norm = [y / float(height) for y in gazey]
        
        img = self.transform(img)
        
        if self.split == "train":
            heatmap = utils.get_heatmap(gazex_norm[0], gazey_norm[0], 64, 64) # note for training set, there is only one annotation
            return img, bbox_norm, gazex_norm, gazey_norm, torch.tensor(inout), height, width, heatmap
        else:
            return img, bbox_norm, gazex_norm, gazey_norm, torch.tensor(inout), height, width

    def __len__(self):
        return len(self.data_idxs)


def collate_fn(batch):
    transposed = list(zip(*batch))
    return tuple(
        torch.stack(items) if isinstance(items[0], torch.Tensor) else list(items)
        for items in transposed
    )

class GazeVideoDataset(torch.utils.data.dataset.Dataset):
    def __init__(self, dataset_name, path, split, transform, in_frame_only=True, sample_rate=1, clip_length=7):
        self.dataset_name = dataset_name
        self.path = path
        self.split = split
        self.aug = self.split == "train"
        self.transform = transform
        self.in_frame_only = in_frame_only
        self.sample_rate = sample_rate
        self.clip_length = clip_length # 【新增】视频片段的长度，通常为奇数，如 5, 7, 11
        
        if dataset_name == "gazefollow":
            # GazeFollow 是静态图，如果混训，可以让 T 个时间步都复制同一张图
            self.data = load_data_gazefollow(os.path.join(self.path, "{}_preprocessed.json".format(split)))
            self.is_video = False
        elif dataset_name == "videoattentiontarget":
            self.data = load_data_vat_sequence(os.path.join(self.path, "{}_preprocessed.json".format(split)))
            self.is_video = True
        else:
            raise ValueError("Invalid dataset: {}".format(dataset_name))

        self.data_idxs = []
        
        # 【修改点 2】索引构建：记录 (序列ID, 中心帧ID, 头部ID)
        if self.is_video:
            for seq_idx, seq in enumerate(self.data):
                frames = seq['frames']
                for frame_idx in range(0, len(frames), self.sample_rate):
                    # 假设我们以当前帧为目标帧，前后扩展构建 Clip
                    for head_idx in range(len(frames[frame_idx]['heads'])):
                        if not self.in_frame_only or frames[frame_idx]['heads'][head_idx]['inout'] == 1:
                            self.data_idxs.append((seq_idx, frame_idx, head_idx))
        else:
            for i in range(len(self.data)):
                for j in range(len(self.data[i]['heads'])):
                    if not self.in_frame_only or self.data[i]['heads'][j]['inout'] == 1:
                        self.data_idxs.append((i, j))

    def __getitem__(self, idx):
        if not self.is_video:
            # 兼容静态图数据集的逻辑：将单张图复制 clip_length 次模拟时序
            img_idx, head_idx = self.data_idxs[idx]
            img_data = self.data[img_idx]
            img_path = os.path.join(self.path, img_data['path'])
            # 这里简化处理：直接读取单帧并应用后续相同逻辑
            frames_data = [img_data] * self.clip_length
            head_data_list = [img_data['heads'][head_idx]] * self.clip_length
        else:
            seq_idx, center_frame_idx, head_idx = self.data_idxs[idx]
            seq_frames = self.data[seq_idx]['frames']
            
            # 【修改点 3】滑动窗口截取 Clip (带边缘 Padding)
            half_clip = self.clip_length // 2
            frames_data = []
            head_data_list = []
            
            for i in range(-half_clip, half_clip + 1):
                # 按照 sample_rate 进行跳帧采样
                f_idx = center_frame_idx + i * self.sample_rate
                # 越界处理：Clamp 到序列边缘 (Edge Padding)
                f_idx = max(0, min(f_idx, len(seq_frames) - 1))
                
                frames_data.append(seq_frames[f_idx])
                
                # ---------------------------------------------------------
                # 【新增防御逻辑】防止相邻帧人物丢失导致 IndexError
                # ---------------------------------------------------------
                heads_in_frame = seq_frames[f_idx]['heads']
                if head_idx < len(heads_in_frame):
                    # 正常情况：该帧中存在对应的头部标注
                    head_data_list.append(heads_in_frame[head_idx])
                else:
                    # 异常情况：人物在相邻帧离开画面或未被标注
                    # 策略：深拷贝目标中心帧的头部数据作为 Dummy 占位符
                    dummy_head = copy.deepcopy(seq_frames[center_frame_idx]['heads'][head_idx])
                    
                    # 可选优化：因为人物已经不在当前画面中了，我们强制将其当做"看画面外"
                    # 以防止模型学习到错误的视线特征
                    dummy_head['inout'] = 0 
                    
                    head_data_list.append(dummy_head)

        # 准备存储整个 Clip 的数据
        clip_imgs = []
        clip_bboxes = []
        clip_gazex = []
        clip_gazey = []
        clip_inout = []
        clip_heatmaps = []

        # 【核心警告】视频数据增强必须保持一致！
        # 为了防止画面抖动，我们在第一帧决定随机种子或增强参数，然后在整个 Clip 中应用
        do_crop = np.random.sample() <= 0.5 if self.aug else False
        do_flip = np.random.sample() <= 0.5 if self.aug else False
        do_jitter = np.random.sample() <= 0.5 if self.aug else False

        do_color = np.random.sample() <= 0.8 if self.aug else False # 80%概率颜色抖动
        do_gray = np.random.sample() <= 0.2 if self.aug else False  # 20%概率变灰度图
        do_autocontrast = np.random.sample() <= 0.2 if self.aug else False # 20%概率自动对比度
        do_sharpness = np.random.sample() <= 0.2 if self.aug else False # 20%概率锐化

        if do_color:
            # 提前生成整个 Clip 共享的随机抖动系数
            b_factor = np.random.uniform(0.7, 1.3) # 亮度
            c_factor = np.random.uniform(0.7, 1.3) # 对比度
            s_factor = np.random.uniform(0.7, 1.3) # 饱和度
            h_factor = np.random.uniform(-0.1, 0.1) # 色相 (注意色相的浮动范围很小)
            
        if do_sharpness:
            sharpness_factor = np.random.uniform(1.5, 2.5) # 锐化系数
        if do_crop:
            # 读取第一帧获取宽高 (假设一个 clip 内分辨率不变)
            tmp_img_path = os.path.join(self.path, frames_data[0]['path'])
            tmp_width, tmp_height = Image.open(tmp_img_path).size
            
            clip_bboxes = [h['bbox'] for h in head_data_list]
            clip_gazexs = [h['gazex'] for h in head_data_list]
            clip_gazeys = [h['gazey'] for h in head_data_list]
            clip_inouts = [h['inout'] for h in head_data_list]
            
            crop_params = utils.get_clip_crop_params(
                clip_bboxes, clip_gazexs, clip_gazeys, clip_inouts, tmp_width, tmp_height
            )

        if do_jitter:
            jitter_ratios = utils.get_jitter_params()

        # 2. 第二步：在 T 帧循环中，严格应用相同的参数
        clip_imgs, clip_bboxes, clip_gazex, clip_gazey, clip_inout, clip_heatmaps = [], [], [], [], [], []

        for t in range(self.clip_length):
            frame_data = frames_data[t]
            head_data = copy.deepcopy(head_data_list[t])
            
            img_path = os.path.join(self.path, frame_data['path'])
            img = Image.open(img_path).convert("RGB")
            
            bbox = head_data['bbox']
            gazex = head_data['gazex']
            gazey = head_data['gazey']
            inout = head_data['inout']

            # ---------------- 核心应用 ----------------
            if self.aug:
                if do_crop:
                    img, bbox, gazex, gazey = utils.apply_crop(img, bbox, gazex, gazey, crop_params)
                if do_flip:
                    # 原来的 horiz_flip 没有内部随机数，直接调用即可
                    img, bbox, gazex, gazey = utils.horiz_flip(img, bbox, gazex, gazey, inout)
                if do_jitter:
                    bbox = utils.apply_bbox_jitter(img, bbox, jitter_ratios)

                if do_color:
                    img = TF.adjust_brightness(img, b_factor)
                    img = TF.adjust_contrast(img, c_factor)
                    img = TF.adjust_saturation(img, s_factor)
                    img = TF.adjust_hue(img, h_factor)
                if do_gray:
                    img = TF.to_grayscale(img, num_output_channels=3) # 保持3通道
                if do_autocontrast:
                    img = TF.autocontrast(img)
                if do_sharpness:
                    img = TF.adjust_sharpness(img, sharpness_factor)
            # ------------------------------------------

            width, height = img.size
            bbox_norm = [bbox[0] / width, bbox[1] / height, bbox[2] / width, bbox[3] / height]
            gazex_norm = [x / float(width) for x in gazex]
            gazey_norm = [y / float(height) for y in gazey]

            # 图片转换为 Tensor (C, H, W)
            img_tensor = self.transform(img)
            
            clip_imgs.append(img_tensor)
            clip_bboxes.append(torch.tensor(bbox_norm))
            clip_gazex.append(torch.tensor(gazex_norm))
            clip_gazey.append(torch.tensor(gazey_norm))
            clip_inout.append(torch.tensor(inout))

            if self.split == "train":
                heatmap = utils.get_heatmap(gazex_norm[0], gazey_norm[0], 64, 64)
                clip_heatmaps.append(torch.tensor(heatmap))

        # 将 List 堆叠成时序 Tensor
        # 输出形状: images: (T, C, H, W), bboxes: (T, 4), inout: (T,)
        clip_imgs = torch.stack(clip_imgs)
        clip_bboxes = torch.stack(clip_bboxes)
        clip_gazex = torch.stack(clip_gazex)
        clip_gazey = torch.stack(clip_gazey)
        clip_inout = torch.stack(clip_inout)
        
        if self.split == "train":
            clip_heatmaps = torch.stack(clip_heatmaps)
            return clip_imgs, clip_bboxes, clip_gazex, clip_gazey, clip_inout, height, width, clip_heatmaps
        else:
            return clip_imgs, clip_bboxes, clip_gazex, clip_gazey, clip_inout, height, width

    def __len__(self):
        return len(self.data_idxs)

