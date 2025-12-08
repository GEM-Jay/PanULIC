# -*- coding: utf-8 -*-
# dataset/licdataset.py

from typing import Sequence, Dict, Union
import time

import numpy as np
from PIL import Image
import torch
import torch.utils.data as data

from utils.resize import ResizeToWidth64x
from utils.file import load_file_list
from utils.image import center_crop_arr, augment, random_crop_arr, random_crop_arr_256
from utils.pano_prompt import PanoPromptDB


class LICDataset(data.Dataset):

    def __init__(
            self,
            file_list: str,
            out_size: int,
            crop_type: str,
            use_hflip: bool,
            use_rot: bool,
            resize_cfg: dict = None,
            prompt_json: str = None,  # 全景图描述性 prompt JSON 文件
            use_panorama_shift: bool = False,  # 全景图数据增强：随机水平循环移位
            enable_semantic: bool = True,  # 控制是否启用语义
    ) -> "LICDataset":
        super(LICDataset, self).__init__()
        self.file_list = file_list
        self.paths = load_file_list(file_list)
        self.out_size = out_size
        self.crop_type = crop_type
        assert self.crop_type in ["none", "center", "random"]
        self.use_hflip = use_hflip
        self.use_rot = use_rot
        self.use_panorama_shift = use_panorama_shift  # 全景图水平循环移位

        # 可选的宽度对齐下采样（等比例缩放高度）
        self.resize = None
        if resize_cfg and resize_cfg.get("enabled", False):
            target_w = int(resize_cfg.get("target_w", 1024))
            assert target_w % 64 == 0, "resize_cfg.target_w 必须是 64 的倍数"
            self.resize = ResizeToWidth64x(target_w)

        # 全景图描述数据库 - 只有在 enable_semantic=True 时才加载
        self.prompt_db = None
        if enable_semantic and prompt_json is not None:
            self.prompt_db = PanoPromptDB(prompt_json)

        
        # 打印 prompt 加载信息
        print(f"\n{'='*70}")
        if enable_semantic:
            if self.prompt_db is not None:
                try:
                    prompt_count = len(self.prompt_db.db) if hasattr(self.prompt_db, 'db') else 'N/A'
                except:
                    prompt_count = 'N/A'
                print(f"✅ [1/3] Dataset 语义模块已启用！")
                print(f"   - Prompt 文件: {prompt_json}")
                print(f"   - Prompt 数量: {prompt_count}")
            else:
                print(f"⚠️  [1/3] Dataset 语义模块配置为启用，但未提供 prompt 文件")
                print(f"   - enable_semantic: True")
                print(f"   - prompt_json: {prompt_json}")
        else:
            print(f"❌ [1/3] Dataset 语义模块已禁用")
            print(f"   - 原因: enable_semantic=False")
        print(f"{'='*70}\n")
    def __getitem__(self, index: int) -> Dict[str, Union[np.ndarray, str]]:
        # load gt image
        # Shape: (h, w, c); channel order: BGR; image range: [0, 1], float32.
        gt_path = self.paths[index]
        success = False
        for _ in range(3):
            try:
                pil_img = Image.open(gt_path).convert("RGB")
                success = True
                break
            except Exception:
                time.sleep(1)
        assert success, f"failed to load image {gt_path}"

        # 裁剪（如果想用整图，crop_type 设为 "none"）
        if self.crop_type == "center":
            pil_img_gt = center_crop_arr(pil_img, self.out_size)
        elif self.crop_type == "random":
            if self.out_size == 256:
                pil_img_gt = random_crop_arr_256(pil_img, self.out_size)
            else:
                pil_img_gt = random_crop_arr(pil_img, self.out_size)
        else:
            pil_img_gt = np.array(pil_img)  # HWC, uint8

        # 可选：按宽度下采样到 64x 对齐
        if self.resize is not None:
            img_t = torch.from_numpy(pil_img_gt).permute(2, 0, 1).float() / 255.0  # [C,H,W], 0..1
            img_t = self.resize(img_t)
            pil_img_gt = (img_t.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)

        # hwc, [0, 255] to [0, 1], float32
        img_gt = (pil_img_gt / 255.0).astype(np.float32)

        # 全景图数据增强：随机水平循环移位（在 hflip/rotation 之前）
        if self.use_panorama_shift:
            H, W, C = img_gt.shape
            # 随机移位量：[0, W)
            shift = np.random.randint(0, W)
            img_gt = np.roll(img_gt, shift, axis=1)  # 沿宽度方向循环移位

        # random horizontal flip / rotation
        img_gt = augment(img_gt, hflip=self.use_hflip, rotation=self.use_rot, return_status=False)

        # [-1, 1]
        target = (img_gt * 2 - 1).astype(np.float32)

        # 构造返回字典
        result = {
            "jpg": target,
            "file_path": gt_path,
        }

        # 添加 txt 字段（Stage1 使用空字符串，Stage2 使用实际 prompt）
        if self.prompt_db is not None:
            pano_prompt = self.prompt_db.get_full_prompt(gt_path)
            result["txt"] = pano_prompt
        else:
            result["txt"] = ""  # Stage1 使用空 prompt，模型会使用无条件编码

        return result

    def __len__(self) -> int:
        return len(self.paths)
