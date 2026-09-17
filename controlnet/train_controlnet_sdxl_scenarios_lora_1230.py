#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and

import argparse
import functools
import gc
import logging
import math
import os, re
import random
import shutil
from contextlib import nullcontext
from pathlib import Path
import pickle
import json
import accelerate
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedType, ProjectConfiguration, set_seed
from datasets import load_dataset
from huggingface_hub import create_repo, upload_folder
from packaging import version
from PIL import Image
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PretrainedConfig
from torch.utils.data import Dataset
import lmdb
import albumentations as A

from peft import LoraConfig, set_peft_model_state_dict
import diffusers
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDPMScheduler,
    StableDiffusionXLControlNetPipeline,
    UNet2DConditionModel,
    UniPCMultistepScheduler,
)
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version, is_wandb_available, make_image_grid
from diffusers.utils.hub_utils import load_or_create_model_card, populate_model_card
from diffusers.utils.import_utils import is_torch_npu_available, is_xformers_available
from diffusers.utils.torch_utils import is_compiled_module


##
import re
from pypinyin import lazy_pinyin # 您需要先安装这个库: pip install pypinyin
from utils import prompt_parser, extra_networks
from compel import CompelForSDXL, Compel, ReturnedEmbeddingsType


def is_chinese_char(char_val):
    """检查一个字符是否是中文字符"""
    return '\u4e00' <= char_val <= '\u9fff'

def get_filename_abbreviation(filename):
    """
    根据规则为文件名生成缩写。
    """
    # 1. 去除文件扩展名
    basename, _ = os.path.splitext(filename)
    if not basename:
        return ""

    # 2. 使用 '-' 或 '_'作为分隔符来分割文件名
    # re.split r'[-_]+' 会处理连续的分隔符，并用列表推导式去除空字符串
    parts = [p for p in re.split(r'[-_]+', basename) if p]
    
    abbreviated_components = []

    for part_str in parts:
        current_part_abbreviation = ""
        
        # 检查当前部分是否包含中文字符
        has_chinese = any(is_chinese_char(c) for c in part_str)
        
        if has_chinese:
            # 规则：如果是中文的（部分），则取各个字拼音的首字母（对中文字符），英文字符则取其本身
            for char_code in part_str:
                if is_chinese_char(char_code):
                    # 获取拼音首字母并转为大写
                    current_part_abbreviation += lazy_pinyin(char_code)[0][0].upper()
                elif 'a' <= char_code.lower() <= 'z': # 如果是英文字母
                    current_part_abbreviation += char_code.upper()
                # 其他字符（如数字、符号）在此中文主导的部分中被忽略
        else:
            # 规则：如果是英文的（部分），则直接取第一个字母
            # 这意味着这部分没有中文字符
            first_english_char_found = False
            for char_code in part_str:
                if 'a' <= char_code.lower() <= 'z': # 如果是英文字母
                    current_part_abbreviation = char_code.upper()
                    first_english_char_found = True
                    break 
            # 如果这个纯英文部分没有英文字母（例如，只是 "123"），则 current_part_abbreviation 保持为空
            
        if current_part_abbreviation: # 只有当生成了有效的缩写时才添加
            abbreviated_components.append(current_part_abbreviation)
            
    return "".join(abbreviated_components)

def process_directory_filenames(directory_path):
    """
    处理指定目录下所有文件的文件名，并打印其缩写。
    """
    res = {}
    if not os.path.isdir(directory_path):
        print(f"错误：'{directory_path}' 不是一个有效的目录。")
        return

    # print(f"正在处理目录: {directory_path}")
    for item_name in os.listdir(directory_path):
        item_full_path = os.path.join(directory_path, item_name)
        if os.path.isdir(item_full_path): # 只处理文件
            abbreviation = get_filename_abbreviation(item_name)
            # print(f"文件名: '{item_name}' -> 缩写: '{abbreviation}'")
            res[item_name] = abbreviation.lower()
            # print(abbreviation)
    return res
def cvt_gpt_to_templates(cur_gpt_caption, cur_path, scenario_name):
    matches = [m.strip() for m in re.findall(r"\*\*(.*?)\*\*", cur_gpt_caption)]
    matches.insert(0, scenario_name)
    if len(matches) != 11:
        print(cur_path)
        return None
    template = "An image of <{}> in <{}> mode, with {} background and {} foreground, in {} distribution and with {} layout. The {} instances in this image exhibit {} structure and {} texture, with {} size and {} edges."
    result = template.format(*matches)
    return result
# def process_gpt_captions(captions_path):
#     # old version, for json in gpt.py
#     prefix = "/vepfs/fs_uniaims/em/dataset/collect_data/scenario/"
#     pre_length = len(prefix)
#     with open(captions_path, encoding='utf-8') as f:
#         strs = f.read()
#         captions = json.loads(strs)
#     lists_1k = np.load('/internfs/yiming/concept_customization/controlnet/1k_names.npy')
#     res = []
#     names = []
#     for item in captions:
#         cur_path = item["img_path"]
#         relative_path = cur_path[pre_length:]
#         target_folder = relative_path.split('/')[0]
#         abbrev = get_filename_abbreviation(target_folder).lower()

#         if cur_path in lists_1k:
#             cur_gpt_caption = item["img_prompt"]
#             cur_prompts = cvt_gpt_to_templates(cur_gpt_caption, cur_path, abbrev)
#             res.append(cur_prompts)
#             names.append(cur_path)
#     return res, names
def process_gpt_captions(metadata_root):

    metadata = []
    with open(metadata_root, 'r') as f:
        for line in f:
            metadata.append(json.loads(line))
    
    res = []
    names = []

    for item in metadata:
        name = item["file_name"]
        prompt = item["text"]
        names.append(name)
        res.append(prompt)

    return res, names

####lmdb数据集###

import fastremap
import cv2
def get_seg_diameters(masks):
    """
    Calculate the diameters of the objects in the given masks.

    Parameters:
    masks (ndarray): masks (0=no cells, 1=first cell, 2=second cell,...)

    """
    uniq, counts = fastremap.unique(masks.astype("int32"), return_counts=True)
    uniq = uniq[1:]
    counts = counts[1:]
    md = np.median(counts**0.5) # generates runtime error
    if np.isnan(md):
        md = 0
    md /= (np.pi**0.5) / 2
    return md, counts**0.5, uniq

def get_masks_around_random_diameter(masks, filter_diameter_range=None):
    _, diameters, uniq = get_seg_diameters(masks)
    diameter = np.random.choice(diameters)
    if filter_diameter_range is None:
        return masks, diameter
    range = [diameter * filter_diameter_range[0], diameter * filter_diameter_range[1]]
    maskid_within_range = uniq[np.logical_and(diameters >= range[0], diameters <= range[1])]
    masks_within_range = np.zeros_like(masks)
    for maskid in maskid_within_range:
        masks_within_range[masks == maskid] = maskid
    return masks_within_range, diameter


def get_masks_around_median_diameter(masks, filter_diameter_range=None):
    median, diameters, uniq = get_seg_diameters(masks)
    diameter = median
    if filter_diameter_range is None:
        return masks, diameter
    range = [filter_diameter_range[0], filter_diameter_range[1]]
    maskid_within_range = uniq[np.logical_and(diameters >= range[0], diameters <= range[1])]
    masks_within_range = np.zeros_like(masks)
    for maskid in maskid_within_range:
        masks_within_range[masks == maskid] = maskid
    return masks_within_range, diameter

class DiameterAffineTransform():
    def __init__(
        self, 
        diam_target=32, 
        filter_diameter_range=None, 
        mode='median', 
        do_flip=True, 
        do_rotate=True, 
        do_rescale=True,
        rescale_range=1.0,
        crop_size=(224, 224)
    ):
        super().__init__()
        self.diam_target = diam_target
        self.filter_diameter_range = filter_diameter_range
        self.mode = mode
        self.do_flip = do_flip
        self.do_rotate = do_rotate
        self.do_rescale = do_rescale
        self.rescale_range = max(0, min(2, float(rescale_range)))
        self.crop_size = crop_size
        self.pre_crop = False
        # self.A_transform = self.get_albumentations_transform()

    def apply_image(self, image):
        pass

    def apply_coords(self, coords):
        pass
    
    def get_albumentations_transform(self):
        A_transform = [
            #A.RandomScale(scale_limit=0.5, p=0.4),
            #A.PadIfNeeded(min_height=512, min_width=512),
            #A.RandomCrop(width=512, height=512,p=1),
            #A.HorizontalFlip(p=0.5),
            #A.VerticalFlip(p=0.5),
            #A.Rotate(limit=45, p=0.2),
            A.GaussNoise(p=0.2),
            # A.OneOf(
            #     [
            #         A.CLAHE(p=1),
            #         A.RandomBrightnessContrast(p=1),
            #         A.RandomGamma(p=1),
            #     ],
            #     p=0.1,
            # ),
            A.OneOf(
                [
                    A.Sharpen(p=1),
                    A.Blur(blur_limit=3, p=1),
                    A.MotionBlur(blur_limit=3, p=1),
                ],
                p=0.1,
            ),
            # A.OneOf(
            #     [
            #         A.RandomBrightnessContrast(p=1),
            #         A.HueSaturationValue(p=1),
            #     ],
            #     p=0.1,
            # ),
        ]
        return A.Compose(A_transform)

    def apply_image_mask_flow_pair(self, image, mask, flow):
        if self.pre_crop:
            fixed_size_crop = FixedSizeCrop((896, 896), pad=False)
            crop = fixed_size_crop.get_transform(image=image)
            image = crop.apply_image(image)
            mask = crop.apply_image(mask)
            flow = crop.apply_image(flow.transpose(1, 2, 0)).transpose(2, 0, 1)

        if self.mode == 'median':
            mask, diameter = get_masks_around_median_diameter(mask, self.filter_diameter_range)
        elif self.mode == 'random':
            mask, diameter = get_masks_around_random_diameter(mask, self.filter_diameter_range)
        else:
            raise ValueError(f"Invalid diameter selection mode: {self.mode}")
        if diameter < 5:
            diameter = 5
        
        Ly, Lx = image.shape[:2]
        if self.do_rescale and diameter > 0:
            scale = (1 - self.rescale_range / 2) + self.rescale_range * np.random.rand()
            scale *= self.diam_target / diameter
        else:
            scale = 1.0

        dxy = np.maximum(0, np.array([Lx * scale - self.crop_size[1],
                                        Ly * scale - self.crop_size[0]]))
        dxy = (np.random.rand(2,) - .5) * dxy

        # create affine transform
        flip = np.random.rand() > .5
        theta = np.random.rand() * np.pi * 2 if self.do_rotate else 0.
        cc = np.array([Lx / 2, Ly / 2])
        cc1 = cc - np.array([Lx - self.crop_size[1], Ly - self.crop_size[0]]) / 2 + dxy 
        pts1 = np.float32([cc, cc + np.array([1, 0]), cc + np.array([0, 1])])
        pts2 = np.float32([
            cc1,
            cc1 + scale * np.array([np.cos(theta), np.sin(theta)]),
            cc1 + scale * np.array([np.cos(np.pi / 2 + theta), np.sin(np.pi / 2 + theta)])
        ])
        M = cv2.getAffineTransform(pts1, pts2)

        if flip and self.do_flip:
            if image.shape[-1] <=4:
                image = image[..., ::-1, :]
            else:
                image = image[..., ::-1]
            if mask is not None:
                mask = mask[..., ::-1]
            if flow is not None:
                flow = flow[..., ::-1] # [cn, h, w]
                flow[-1] = - flow[-1] # [y_flow, x_flow] -> [y_flow, -x_flow]
        
        image = cv2.warpAffine(image, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_LINEAR) # left top crop？
        mask = cv2.warpAffine(mask, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_NEAREST) 
        if flow is not None:
            new_flow = np.zeros((flow.shape[0], self.crop_size[0], self.crop_size[1]), dtype=np.float32)
            for i in range(flow.shape[0]):
                new_flow[i] = cv2.warpAffine(flow[i], M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_LINEAR)
            v1 = new_flow[-1].copy()
            v2 = new_flow[-2].copy()
            new_flow[-2] = (-v1 * np.sin(-theta) + v2 * np.cos(-theta))
            new_flow[-1] = (v1 * np.cos(-theta) + v2 * np.sin(-theta))
            flow = new_flow
        # image = self.A_transform(image=image)["image"]
        return image, mask, flow


class ControlNetDataset(Dataset):
    def __init__(
        self,
        instance_data_root,
        added_embeddings=None,
        caption_names=None,
        empty_embeddings_dict = None, 
        caption_column = None, 
    ):
        # self.env = lmdb.open(
        #         str(instance_data_root),
        #         readonly=True,
        #         lock=False,
        #         meminit=False
        #     )
        # with self.env.begin() as txn:
        #     self._length = pickle.loads(txn.get(b'length'))

        self.instance_data_root = instance_data_root
        self.empty_embeddings_dict = empty_embeddings_dict
        annotations = []
        with open(args.metadata_root, 'r', encoding='utf-8') as f:
            for line in f:
                annotations.append(json.loads(line))
        # with self.env.begin() as txn:
        #     self._length = pickle.loads(txn.get(b'length'))
        self.annotations = annotations

        self._length = len(self.annotations)
        print('数据集总长度：', self._length)

        self.train_transforms = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )
        self.mask_value = [0,0,0,2, 127, 127] if args.multi_condition else [0,0,0]
        self.image_transforms = self.get_training_augmentation()
        # self.image_transforms = DiameterAffineTransform(
        #             diam_target=30,
        #             filter_diameter_range=None,
        #             mode='median',
        #             do_flip=True,
        #             do_rotate=False,
        #             do_rescale=False,
        #             rescale_range=0.5 ,
        #             crop_size=[args.resolution, args.resolution]
        #         )
        self.embeddings = added_embeddings
        self.caption_column=caption_column
        self.caption_names=caption_names
        
        self.prefix = "/vepfs/fs_uniaims/em/dataset/collect_data/scenario/"
        self.only_resize_scenarios = ['s_单个纳米碳管', '雄蕊细胞']

    def get_training_augmentation(self):
        train_transform = [
            A.RandomScale(scale_limit=0.1, p=0.6),
            A.PadIfNeeded(min_height=args.resolution, min_width=args.resolution, border_mode = cv2.BORDER_CONSTANT, value = [0,0,0], mask_value=self.mask_value),
            # A.RandomCrop(width=args.resolution, height=args.resolution,p=1),
            A.CropNonEmptyMaskIfExists(width=args.resolution, height=args.resolution,p=1),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            # A.Rotate(limit=45, p=0.3),
            # A.GaussNoise(p=0.2),
            # A.OneOf(
            #     [
            #         A.CLAHE(p=1),
            #         A.RandomBrightnessContrast(p=1),
            #         A.RandomGamma(p=1),
            #     ],
            #     p=0.2,
            # ),
            # A.OneOf(
            #     [
            #         A.Sharpen(p=1),
            #         A.Blur(blur_limit=3, p=1),
            #         A.MotionBlur(blur_limit=3, p=1),
            #     ],
            #     p=0.2,
            # ),
            # A.OneOf(
            #     [
            #         A.RandomBrightnessContrast(p=1),
            #         A.HueSaturationValue(p=1),
            #     ],
            #     p=0.2,
            # ),
        ]
        return A.Compose(train_transform)
    def encode_instance_map(self, instance_map, max_dist_clip=50.0):
        """
        将单通道实例分割图转换为三通道 ControlNet 编码图。

        Args:
            instance_map (np.array): 输入的二维整数数组 (H, W)，0表示背景，其他整数表示实例ID。
                                    ID可以是任意整数，无需连续。
            max_dist_clip (float): 距离归一化的截断阈值。超过这个距离像素值的设为255。
                                根据颗粒大小调整，通常设为颗粒平均半径的一半或三分之一。
                                如果不希望截断，设为 None。

        Returns:
            np.array: 三通道图像 (H, W, 3)，格式为 RGB (uint8)。
                    Channel R: Distance Map (距离变换)
                    Channel G: Binary Mask (二值掩码)
                    Channel B: Boundary Map (边界图)
        """

        # 确保输入是 int 类型
        instance_map = instance_map.astype(np.int32)
        H, W = instance_map.shape

        # ===============================
        # 1. 生成 G 通道: Binary Mask
        # ===============================
        # 所有非0区域即为前景
        binary_mask = (instance_map > 0).astype(np.uint8) * 255

        # ===============================
        # 2. 生成 B 通道: Boundary Map
        # ===============================
        # 使用形态学梯度处理 ID 图，可以一次性找到所有实例之间的边界
        # 即使 ID 是 1 和 100 紧挨着，数值跃变也会被检测到
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

        # 膨胀和腐蚀处理。为了防止ID数值溢出影响计算，先转float或保持int32
        # 这里巧妙利用：边界处的像素，在膨胀后取邻域最大ID，腐蚀后取邻域最小ID
        # 只要 dilated != eroded，说明该像素处于数值变化的边缘
        dilated = cv2.dilate(instance_map.astype(np.float32), kernel)
        eroded = cv2.erode(instance_map.astype(np.float32), kernel)

        # 只要膨胀和腐蚀结果不同，就是边界 (包含了实例内部边界和外部轮廓)
        boundary = np.abs(dilated - eroded) > 0
        boundary_map = boundary.astype(np.uint8) * 255

        # ===============================
        # 3. 生成 R 通道: Distance Map
        # ===============================
        # 关键技巧：在计算距离之前，先用 boundary_map 把 binary_mask "切开"
        # 这样紧挨着的颗粒之间会有一条 0 值缝隙，distance transform 就不会把它们算成一个物体
        separated_mask = binary_mask.copy()

        # 将边界处设为背景 (0)，从而物理隔离粘连颗粒
        separated_mask[boundary_map > 0] = 0

        # 计算距离变换 (L2 Norm)
        dist_map = cv2.distanceTransform(separated_mask, cv2.DIST_L2, 5)

        # 归一化逻辑
        if max_dist_clip is not None:
            # 截断式归一化：让中心区域迅速达到255，增加对比度
            dist_norm = np.clip(dist_map / max_dist_clip, 0, 1) * 255
        else:
            # 全局最大值归一化：最大颗粒中心为255
            mx = dist_map.max()
            if mx > 0:
                dist_norm = (dist_map / mx) * 255
            else:
                dist_norm = dist_map

        dist_map_uint8 = dist_norm.astype(np.uint8)

        combined_img = np.dstack((dist_map_uint8, binary_mask, boundary_map))

        return combined_img

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        example = {}
        # with self.env.begin() as txn:
        #     data = pickle.loads(txn.get(f'{index}'.encode()))
        # image = data['image']
        # mask_gt = data['mask_gt']
        # flow_gt = data['flow_gt']
        img_name = self.annotations[index]["file_name"]
        image = cv2.imread(os.path.join(self.instance_data_root, img_name))
        flow_gt = cv2.imread(os.path.join(self.instance_data_root, img_name.replace('.png', '_flowmap.png')))
        instance_gt = np.load(os.path.join(self.instance_data_root, img_name.replace('.png', '.npy')))
        instance_num = instance_gt.max()

        
        h,w = image.shape[0], image.shape[1]
        cls = img_name.split('/')[0]
        if cls in self.only_resize_scenarios:
            scale = 512 / min(h, w)
            new_w = round(w * scale)
            new_h = round(h * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            flow_gt = cv2.resize(flow_gt, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            instance_gt = cv2.resize(instance_gt, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            h, w = new_h, new_w  # 更新高度和宽度

        if min(h, w) > 768 and instance_num < 250:
            scale = 768 / min(h, w)
            new_w = round(w * scale)
            new_h = round(h * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            flow_gt = cv2.resize(flow_gt, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            instance_gt = cv2.resize(instance_gt, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            h, w = new_h, new_w  # 更新高度和宽度

        if args.multi_condition:
            instance_img = self.encode_instance_map(instance_gt)
            c_img = np.concatenate((instance_img, flow_gt), 2)
            sample = self.image_transforms(image=image, mask=c_img)
            image, c_img = sample["image"], sample["mask"]
            c_img = transforms.ToTensor()(c_img)
        else:
            instance_img = self.encode_instance_map(instance_gt)
            c_img = instance_img
            sample = self.image_transforms(image=image, mask=c_img)
            image, c_img = sample["image"], sample["mask"]
            c_img = transforms.ToTensor()(c_img)

        example["conditioning_pixel_values"] = c_img
        image = self.train_transforms(image)
        example["pixel_values"] = image

        # relative_path = data['file_name'][len(self.prefix):]
        # target_folder = relative_path.split('/')[0]
        # abbrev = get_filename_abbreviation(target_folder).lower()
        name_index = self.caption_names.index(img_name)

        if args.drop:
            example["prompt"] = self.caption_column[name_index]
            example['prompt_embeds'] = self.empty_embeddings_dict['prompt_embeds']
            example['text_embeds'] = self.empty_embeddings_dict['text_embeds']
            example['time_ids'] = self.empty_embeddings_dict['time_ids']
        else:
            example["prompt"] = self.caption_column[name_index]
            example['prompt_embeds'] = self.embeddings['prompt_embeds'][name_index]
            example['text_embeds'] = self.embeddings['text_embeds'][name_index]
            example['time_ids'] = self.embeddings['time_ids'][name_index]
        return example

# if is_wandb_available():
#     import wandb

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
# check_min_version("0.33.0")

logger = get_logger(__name__)
if is_torch_npu_available():
    torch.npu.config.allow_internal_format = False


def log_validation(vae, unet, controlnet, args, accelerator, weight_dtype, step, is_final_validation=False):
    logger.info("Running validation... ")

    if not is_final_validation:
        controlnet = accelerator.unwrap_model(controlnet)
        pipeline = StableDiffusionXLControlNetPipeline.from_pretrained(
            args.pretrained_model_name_or_path,
            vae=vae,
            unet=unet,
            controlnet=controlnet,
            revision=args.revision,
            variant=args.variant,
            torch_dtype=weight_dtype,
        )
    else:
        controlnet = ControlNetModel.from_pretrained(args.output_dir, torch_dtype=weight_dtype)
        if args.pretrained_vae_model_name_or_path is not None:
            vae = AutoencoderKL.from_pretrained(args.pretrained_vae_model_name_or_path, torch_dtype=weight_dtype)
        else:
            vae = AutoencoderKL.from_pretrained(
                args.pretrained_model_name_or_path, subfolder="vae", torch_dtype=weight_dtype
            )

        pipeline = StableDiffusionXLControlNetPipeline.from_pretrained(
            args.pretrained_model_name_or_path,
            vae=vae,
            controlnet=controlnet,
            revision=args.revision,
            variant=args.variant,
            torch_dtype=weight_dtype,
        )

    pipeline.scheduler = UniPCMultistepScheduler.from_config(pipeline.scheduler.config)
    pipeline = pipeline.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)

    if args.enable_xformers_memory_efficient_attention:
        pipeline.enable_xformers_memory_efficient_attention()

    if args.seed is None:
        generator = None
    else:
        generator = torch.Generator(device=accelerator.device).manual_seed(args.seed)

    if len(args.validation_image) == len(args.validation_prompt):
        validation_images = args.validation_image
        validation_prompts = args.validation_prompt
    elif len(args.validation_image) == 1:
        validation_images = args.validation_image * len(args.validation_prompt)
        validation_prompts = args.validation_prompt
    elif len(args.validation_prompt) == 1:
        validation_images = args.validation_image
        validation_prompts = args.validation_prompt * len(args.validation_image)
    else:
        raise ValueError(
            "number of `args.validation_image` and `args.validation_prompt` should be checked in `parse_args`"
        )

    image_logs = []
    if is_final_validation or torch.backends.mps.is_available():
        autocast_ctx = nullcontext()
    else:
        autocast_ctx = torch.autocast(accelerator.device.type)

    for validation_prompt, validation_image in zip(validation_prompts, validation_images):
        validation_image = Image.open(validation_image).convert("RGB")
        validation_image = validation_image.resize((args.resolution, args.resolution))

        images = []

        for _ in range(args.num_validation_images):
            with autocast_ctx:
                image = pipeline(
                    prompt=validation_prompt, image=validation_image, num_inference_steps=20, generator=generator
                ).images[0]
            images.append(image)

        image_logs.append(
            {"validation_image": validation_image, "images": images, "validation_prompt": validation_prompt}
        )

    tracker_key = "test" if is_final_validation else "validation"
    for tracker in accelerator.trackers:
        if tracker.name == "tensorboard":
            for log in image_logs:
                images = log["images"]
                validation_prompt = log["validation_prompt"]
                validation_image = log["validation_image"]

                formatted_images = [np.asarray(validation_image)]

                for image in images:
                    formatted_images.append(np.asarray(image))

                formatted_images = np.stack(formatted_images)

                tracker.writer.add_images(validation_prompt, formatted_images, step, dataformats="NHWC")
        elif tracker.name == "wandb":
            formatted_images = []

            for log in image_logs:
                images = log["images"]
                validation_prompt = log["validation_prompt"]
                validation_image = log["validation_image"]

                formatted_images.append(wandb.Image(validation_image, caption="Controlnet conditioning"))

                for image in images:
                    image = wandb.Image(image, caption=validation_prompt)
                    formatted_images.append(image)

            tracker.log({tracker_key: formatted_images})
        else:
            logger.warning(f"image logging not implemented for {tracker.name}")

        del pipeline
        gc.collect()
        torch.cuda.empty_cache()

        return image_logs


def import_model_class_from_model_name_or_path(
    pretrained_model_name_or_path: str, revision: str, subfolder: str = "text_encoder"
):
    text_encoder_config = PretrainedConfig.from_pretrained(
        pretrained_model_name_or_path, subfolder=subfolder, revision=revision
    )
    model_class = text_encoder_config.architectures[0]

    if model_class == "CLIPTextModel":
        from transformers import CLIPTextModel

        return CLIPTextModel
    elif model_class == "CLIPTextModelWithProjection":
        from transformers import CLIPTextModelWithProjection

        return CLIPTextModelWithProjection
    else:
        raise ValueError(f"{model_class} is not supported.")


def save_model_card(repo_id: str, image_logs=None, base_model=str, repo_folder=None):
    img_str = ""
    if image_logs is not None:
        img_str = "You can find some example images below.\n\n"
        for i, log in enumerate(image_logs):
            images = log["images"]
            validation_prompt = log["validation_prompt"]
            validation_image = log["validation_image"]
            validation_image.save(os.path.join(repo_folder, "image_control.png"))
            img_str += f"prompt: {validation_prompt}\n"
            images = [validation_image] + images
            make_image_grid(images, 1, len(images)).save(os.path.join(repo_folder, f"images_{i}.png"))
            img_str += f"![images_{i})](./images_{i}.png)\n"

    model_description = f"""
# controlnet-{repo_id}

These are controlnet weights trained on {base_model} with new type of conditioning.
{img_str}
"""

    model_card = load_or_create_model_card(
        repo_id_or_path=repo_id,
        from_training=True,
        license="openrail++",
        base_model=base_model,
        model_description=model_description,
        inference=True,
    )

    tags = [
        "stable-diffusion-xl",
        "stable-diffusion-xl-diffusers",
        "text-to-image",
        "diffusers",
        "controlnet",
        "diffusers-training",
    ]
    model_card = populate_model_card(model_card, tags=tags)

    model_card.save(os.path.join(repo_folder, "README.md"))


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Simple example of a ControlNet training script.")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--pretrained_vae_model_name_or_path",
        type=str,
        default=None,
        help="Path to an improved VAE to stabilize training. For more details check out: https://github.com/huggingface/diffusers/pull/4038.",
    )
    parser.add_argument(
        "--controlnet_model_name_or_path",
        type=str,
        default=None,
        help="Path to pretrained controlnet model or model identifier from huggingface.co/models."
        " If not specified controlnet weights are initialized from unet.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="Pretrained tokenizer name or path if not the same as model_name",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="controlnet-model",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where the downloaded models and datasets will be stored.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help=(
            "The resolution for input images, all the images in the train/validation dataset will be resized to this"
            " resolution"
        ),
    )
    parser.add_argument(
        "--crops_coords_top_left_h",
        type=int,
        default=0,
        help=("Coordinate for (the height) to be included in the crop coordinate embeddings needed by SDXL UNet."),
    )
    parser.add_argument(
        "--crops_coords_top_left_w",
        type=int,
        default=0,
        help=("Coordinate for (the height) to be included in the crop coordinate embeddings needed by SDXL UNet."),
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=4, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. Checkpoints can be used for resuming training via `--resume_from_checkpoint`. "
            "In the case that the checkpoint is better than the final trained model, the checkpoint can also be used for inference."
            "Using a checkpoint for inference requires separate loading of the original pipeline and the individual checkpointed model components."
            "See https://huggingface.co/docs/diffusers/main/en/training/dreambooth#performing-inference-using-a-saved-checkpoint for step by step"
            "instructions."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-6,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of hard resets of the lr in cosine_with_restarts scheduler.",
    )
    parser.add_argument("--lr_power", type=float, default=1.0, help="Power factor of the polynomial scheduler.")
    parser.add_argument(
        "--use_8bit_adam", action="store_true", help="Whether or not to use 8-bit Adam from bitsandbytes."
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--enable_xformers_memory_efficient_attention", action="store_true", help="Whether or not to use xformers."
    )
    parser.add_argument(
        "--enable_npu_flash_attention", action="store_true", help="Whether or not to use npu flash attention."
    )
    parser.add_argument(
        "--set_grads_to_none",
        action="store_true",
        help=(
            "Save more memory by using setting grads to None instead of zero. Be aware, that this changes certain"
            " behaviors, so disable this argument if it causes any problems. More info:"
            " https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html"
        ),
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help=(
            "The name of the Dataset (from the HuggingFace hub) to train on (could be your own, possibly private,"
            " dataset). It can also be a path pointing to a local copy of a dataset in your filesystem,"
            " or to a folder containing files that 🤗 Datasets can understand."
        ),
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The config of the Dataset, leave as None if there's only one config.",
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default=None,
        help=(
            "A folder containing the training data. Folder contents must follow the structure described in"
            " https://huggingface.co/docs/datasets/image_dataset#imagefolder. In particular, a `metadata.jsonl` file"
            " must exist to provide the captions for the images. Ignored if `dataset_name` is specified."
        ),
    )
    parser.add_argument(
        "--image_column", type=str, default="image", help="The column of the dataset containing the target image."
    )
    parser.add_argument(
        "--conditioning_image_column",
        type=str,
        default="conditioning_image",
        help="The column of the dataset containing the controlnet conditioning image.",
    )
    parser.add_argument(
        "--caption_column",
        type=str,
        default="text",
        help="The column of the dataset containing a caption or a list of captions.",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help=(
            "For debugging purposes or quicker training, truncate the number of training examples to this "
            "value if set."
        ),
    )
    parser.add_argument(
        "--proportion_empty_prompts",
        type=float,
        default=0,
        help="Proportion of image prompts to be replaced with empty strings. Defaults to 0 (no prompt replacement).",
    )
    parser.add_argument(
        "--validation_prompt",
        type=str,
        default=None,
        nargs="+",
        help=(
            "A set of prompts evaluated every `--validation_steps` and logged to `--report_to`."
            " Provide either a matching number of `--validation_image`s, a single `--validation_image`"
            " to be used with all prompts, or a single prompt that will be used with all `--validation_image`s."
        ),
    )
    parser.add_argument(
        "--validation_image",
        type=str,
        default=None,
        nargs="+",
        help=(
            "A set of paths to the controlnet conditioning image be evaluated every `--validation_steps`"
            " and logged to `--report_to`. Provide either a matching number of `--validation_prompt`s, a"
            " a single `--validation_prompt` to be used with all `--validation_image`s, or a single"
            " `--validation_image` that will be used with all `--validation_prompt`s."
        ),
    )
    parser.add_argument(
        "--num_validation_images",
        type=int,
        default=4,
        help="Number of images to be generated for each `--validation_image`, `--validation_prompt` pair",
    )
    parser.add_argument(
        "--validation_steps",
        type=int,
        default=100,
        help=(
            "Run validation every X steps. Validation consists of running the prompt"
            " `args.validation_prompt` multiple times: `args.num_validation_images`"
            " and logging the images."
        ),
    )
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="sd_xl_train_controlnet",
        help=(
            "The `project_name` argument passed to Accelerator.init_trackers for"
            " more information see https://huggingface.co/docs/accelerate/v0.17.0/en/package_reference/accelerator#accelerate.Accelerator"
        ),
    )
    parser.add_argument(
        "--with_lora",
        default=None,
        help="Whether or not to load and freeze lora parameters",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=64,
        help=("The dimension of the LoRA update matrices."),
    )
    parser.add_argument(
        "--use_dora",
        action="store_true",
        default=False,
        help=(
            "Wether to train a DoRA as proposed in- DoRA: Weight-Decomposed Low-Rank Adaptation https://arxiv.org/abs/2402.09353. "
            "Note: to use DoRA you need to install peft from main, `pip install git+https://github.com/huggingface/peft.git`"
        ),
    )
    parser.add_argument(
        "--metadata_root",
        type=str,
        default="/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0710_img_SD_prompt/sd_prompt_subset.jsonl",
        help=(
            "--train_data_dir save the root dir of dataset, and --metadata_root saves the relative path of each images and prompts"
        ),
    )
    parser.add_argument(
        "--multi_condition",
        default=False,
        action="store_true",
        help="Flag to use multi_condition (distance map, mask map, edge map), if not, only use flow map as condition",
    )
    parser.add_argument(
        "--drop",
        default=False,
        action="store_true",
        help="Flag to drop prompt during training",
    )
    parser.add_argument(
        "--mask_weight",
        type=float,
        default=0.0,
        help=("The weight of mask region."),
    )
    parser.add_argument(
        "--chunk_count",
        type=int,
        default=2,
        help=("The default chunk_count num."),
    )

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    if args.dataset_name is None and args.train_data_dir is None:
        raise ValueError("Specify either `--dataset_name` or `--train_data_dir`")

    if args.proportion_empty_prompts < 0 or args.proportion_empty_prompts > 1:
        raise ValueError("`--proportion_empty_prompts` must be in the range [0, 1].")

    if args.validation_prompt is not None and args.validation_image is None:
        raise ValueError("`--validation_image` must be set if `--validation_prompt` is set")

    if args.validation_prompt is None and args.validation_image is not None:
        raise ValueError("`--validation_prompt` must be set if `--validation_image` is set")

    if (
        args.validation_image is not None
        and args.validation_prompt is not None
        and len(args.validation_image) != 1
        and len(args.validation_prompt) != 1
        and len(args.validation_image) != len(args.validation_prompt)
    ):
        raise ValueError(
            "Must provide either 1 `--validation_image`, 1 `--validation_prompt`,"
            " or the same number of `--validation_prompt`s and `--validation_image`s"
        )

    if args.resolution % 8 != 0:
        raise ValueError(
            "`--resolution` must be divisible by 8 for consistently sized encoded images between the VAE and the controlnet encoder."
        )

    return args


def get_train_dataset(args, accelerator):
    # Get the datasets: you can either provide your own training and evaluation files (see below)
    # or specify a Dataset from the hub (the dataset will be downloaded automatically from the datasets Hub).

    # In distributed training, the load_dataset function guarantees that only one local process can concurrently
    # download the dataset.
    if args.dataset_name is not None:
        # Downloading and loading a dataset from the hub.
        dataset = load_dataset(
            args.dataset_name,
            args.dataset_config_name,
            cache_dir=args.cache_dir,
            data_dir=args.train_data_dir,
        )
    else:
        if args.train_data_dir is not None:
            dataset = load_dataset(
                args.train_data_dir,
                cache_dir=args.cache_dir,
            )
        # See more about loading custom images at
        # https://huggingface.co/docs/datasets/v2.0.0/en/dataset_script

    # Preprocessing the datasets.
    # We need to tokenize inputs and targets.
    column_names = dataset["train"].column_names

    # 6. Get the column names for input/target.
    if args.image_column is None:
        image_column = column_names[0]
        logger.info(f"image column defaulting to {image_column}")
    else:
        image_column = args.image_column
        if image_column not in column_names:
            raise ValueError(
                f"`--image_column` value '{args.image_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
            )

    if args.caption_column is None:
        caption_column = column_names[1]
        logger.info(f"caption column defaulting to {caption_column}")
    else:
        caption_column = args.caption_column
        if caption_column not in column_names:
            raise ValueError(
                f"`--caption_column` value '{args.caption_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
            )

    if args.conditioning_image_column is None:
        conditioning_image_column = column_names[2]
        logger.info(f"conditioning image column defaulting to {conditioning_image_column}")
    else:
        conditioning_image_column = args.conditioning_image_column
        if conditioning_image_column not in column_names:
            raise ValueError(
                f"`--conditioning_image_column` value '{args.conditioning_image_column}' not found in dataset columns. Dataset columns are: {', '.join(column_names)}"
            )

    with accelerator.main_process_first():
        train_dataset = dataset["train"].shuffle(seed=args.seed)
        if args.max_train_samples is not None:
            train_dataset = train_dataset.select(range(args.max_train_samples))
    return train_dataset


# from modules import devices, shared
class PromptChunk:
    """
    This object contains token ids, weight (multipliers:1.4) and textual inversion embedding info for a chunk of prompt.
    If a prompt is short, it is represented by one PromptChunk, otherwise, multiple are necessary.
    Each PromptChunk contains an exact amount of tokens - 77, which includes one for start and end token,
    so just 75 tokens from prompt.
    """

    def __init__(self):
        self.tokens = []
        self.multipliers = []
        self.fixes = []



def get_web_ui_chunk_prompt(tokenized):
    # copy from modules.sd_hijack_clip tokenize_line()
    chunks = []
    chunk = PromptChunk()
    token_count = 0
    last_comma = -1

    def next_chunk(is_last=False):
        """puts current chunk into the list of results and produces the next one - empty;
        if is_last is true, tokens <end-of-text> tokens at the end won't add to token_count"""
        nonlocal token_count
        nonlocal last_comma
        nonlocal chunk

        if is_last:
            token_count += len(chunk.tokens)
        else:
            token_count += 75

        to_add = 75 - len(chunk.tokens)
        if to_add > 0:
            chunk.tokens += [49407] * to_add
            chunk.multipliers += [1.0] * to_add

        chunk.tokens = [49406] + chunk.tokens + [49407]
        chunk.multipliers = [1.0] + chunk.multipliers + [1.0]

        last_comma = -1
        chunks.append(chunk)
        chunk = PromptChunk()
    
    for tokens in tokenized:
        position = 0
        while position < len(tokens):
            token = tokens[position]

            if token == 267:  #self.comma_token
                last_comma = len(chunk.tokens)

            # this is when we are at the end of alloted 75 tokens for the current chunk, and the current token is not a comma. opts.comma_padding_backtrack
            # is a setting that specifies that if there is a comma nearby, the text after the comma should be moved out of this chunk and into the next.
            elif  len(chunk.tokens) == 75 and last_comma != -1 and len(chunk.tokens) - last_comma <= 20:
                break_location = last_comma + 1

                reloc_tokens = chunk.tokens[break_location:]
                reloc_mults = chunk.multipliers[break_location:]

                chunk.tokens = chunk.tokens[:break_location]
                chunk.multipliers = chunk.multipliers[:break_location]

                next_chunk()
                chunk.tokens = reloc_tokens
                chunk.multipliers = reloc_mults

            if len(chunk.tokens) == 75:
                next_chunk()
            chunk.tokens.append(token)
            position += 1
            continue
    if len(chunk.tokens) > 0 or len(chunks) == 0:
            next_chunk(is_last=True)
    final_tokens = []
    for idc,chunkii in enumerate(chunks):
        final_tokens.append(chunkii.tokens) 
    return final_tokens, token_count

# Adapted from pipelines.StableDiffusionXLPipeline.encode_prompt for prompts more than 77 tokens, adapted from SD WebUI
def encode_prompt_over77(prompt_batch, text_encoders, tokenizers, proportion_empty_prompts, is_train=True):
    empty_chunks = [[tokenizers[0].bos_token_id] + [tokenizers[0].eos_token_id] * 76,  [tokenizers[1].bos_token_id] + [tokenizers[1].eos_token_id] + [0] * 75]

    prompt_embeds_list = []

    captions = []
    for caption in prompt_batch:
        if random.random() < proportion_empty_prompts:
            captions.append("")
        elif isinstance(caption, str):
            captions.append(caption)
        elif isinstance(caption, (list, np.ndarray)):
            # take a random caption if there are multiple
            captions.append(random.choice(caption) if is_train else caption[0])
    bs = len(captions)
    with torch.no_grad():
        for tokenizer, text_encoder, empty_chunk in zip(tokenizers, text_encoders, empty_chunks):
            batch_chunks = []
            for x in captions:
                x, _ = extra_networks.parse_prompts([x])
                parsed_x = prompt_parser.parse_prompt_attention(x[0])

                #tokenized = self.wrapped.tokenizer(texts, truncation=False, add_special_tokens=False)["input_ids"]
                x_seq = []
                for text, _ in parsed_x:
                    x_seq.append(tokenizer.encode(text, truncation=False, add_special_tokens=False))

                
                x_seq, x_num = get_web_ui_chunk_prompt(x_seq)
                batch_chunks.append(x_seq)

            
            chunk_count = max([len(x) for x in batch_chunks])
            chunk_count = max(chunk_count, args.chunk_count)
            zs=[]
            batch_stacks = []
            pooled_batch_stacks = []
            for i in range(chunk_count):

                batch_chunk = [chunks[i] if i < len(chunks) else empty_chunk for chunks in batch_chunks]


                prompt_embeds = text_encoder(
                        torch.tensor(batch_chunk, device=text_encoder.device, dtype=torch.long), #torch.Tensor(batch_chunk).to(text_encoder.device, dtype=torch.long),
                        output_hidden_states=True,
                    )
                
                # We are only ALWAYS interested in the pooled output of the final text encoder
                pooled_prompt_embeds = prompt_embeds[0]
                '''method 1: use all the chunked pooled_prompt_embeds of OPENCLIP to obtain a mean pooled_prompt_embeds'''
                # pooled_batch_stacks.append(pooled_prompt_embeds.unsqueeze(1))
                '''method 2: only use the first chunked pooled_prompt_embeds of OPENCLIP as final pooled_prompt_embeds'''
                pooled_batch_stacks.append(pooled_prompt_embeds)

                prompt_embeds = prompt_embeds.hidden_states[-2]
                bs_embed, seq_len, _ = prompt_embeds.shape
                prompt_embeds = prompt_embeds.view(bs, seq_len, -1)
                batch_stacks.append(prompt_embeds)
            
            prompt_embeds_batch_stacks = torch.concat(batch_stacks, dim=1)
            prompt_embeds_list.append(prompt_embeds_batch_stacks)

            
            '''method 1: use all the chunked pooled_prompt_embeds to obtain a mean pooled_prompt_embeds'''
            # pooled_prompt_embeds_batch_stacks = torch.concat(pooled_batch_stacks, dim=1)
            # tmp_pooled_prompt_embeds = torch.mean(pooled_prompt_embeds_batch_stacks, dim=1, keepdim=False)
            '''method 2: only use the first chunked pooled_prompt_embeds of OPENCLIP as final pooled_prompt_embeds'''
            tmp_pooled_prompt_embeds = pooled_batch_stacks[0]

    prompt_embeds = torch.concat(prompt_embeds_list, dim=-1)
    pooled_prompt_embeds = tmp_pooled_prompt_embeds.view(bs, -1)
    return prompt_embeds, pooled_prompt_embeds

# Adapted from pipelines.StableDiffusionXLPipeline.encode_prompt
def encode_prompt_compel(prompt_batch, compel, proportion_empty_prompts, is_train=True):
    prompt_embeds_list = []

    captions = []
    for caption in prompt_batch:
        if random.random() < proportion_empty_prompts:
            captions.append("")
        elif isinstance(caption, str):
            captions.append(caption)
        elif isinstance(caption, (list, np.ndarray)):
            # take a random caption if there are multiple
            captions.append(random.choice(caption) if is_train else caption[0])

    with torch.no_grad():
        # prompt_embeds, pooled_prompt_embeds = compel(captions)

        conditioning = compel(captions)
        
        prompt_embeds=conditioning.embeds
        pooled_prompt_embeds=conditioning.pooled_embeds


    #     for tokenizer, text_encoder in zip(tokenizers, text_encoders):
    #         text_inputs = tokenizer(
    #             captions,
    #             padding="max_length",
    #             max_length=tokenizer.model_max_length,
    #             truncation=True,
    #             return_tensors="pt",
    #         )
    #         text_input_ids = text_inputs.input_ids
    #         prompt_embeds = text_encoder(
    #             text_input_ids.to(text_encoder.device),
    #             output_hidden_states=True,
    #         )

    #         # We are only ALWAYS interested in the pooled output of the final text encoder
    #         pooled_prompt_embeds = prompt_embeds[0]
    #         prompt_embeds = prompt_embeds.hidden_states[-2]
    #         bs_embed, seq_len, _ = prompt_embeds.shape
    #         prompt_embeds = prompt_embeds.view(bs_embed, seq_len, -1)
    #         prompt_embeds_list.append(prompt_embeds)

    # prompt_embeds = torch.concat(prompt_embeds_list, dim=-1)
    # pooled_prompt_embeds = pooled_prompt_embeds.view(bs_embed, -1)
    return prompt_embeds, pooled_prompt_embeds

# Adapted from pipelines.StableDiffusionXLPipeline.encode_prompt
def encode_prompt(prompt_batch, text_encoders, tokenizers, proportion_empty_prompts, is_train=True):
    prompt_embeds_list = []

    captions = []
    for caption in prompt_batch:
        if random.random() < proportion_empty_prompts:
            captions.append("")
        elif isinstance(caption, str):
            captions.append(caption)
        elif isinstance(caption, (list, np.ndarray)):
            # take a random caption if there are multiple
            captions.append(random.choice(caption) if is_train else caption[0])

    with torch.no_grad():
        for tokenizer, text_encoder in zip(tokenizers, text_encoders):
            text_inputs = tokenizer(
                captions,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            text_input_ids = text_inputs.input_ids
            prompt_embeds = text_encoder(
                text_input_ids.to(text_encoder.device),
                output_hidden_states=True,
            )

            # We are only ALWAYS interested in the pooled output of the final text encoder
            pooled_prompt_embeds = prompt_embeds[0]
            prompt_embeds = prompt_embeds.hidden_states[-2]
            bs_embed, seq_len, _ = prompt_embeds.shape
            prompt_embeds = prompt_embeds.view(bs_embed, seq_len, -1)
            prompt_embeds_list.append(prompt_embeds)

    prompt_embeds = torch.concat(prompt_embeds_list, dim=-1)
    pooled_prompt_embeds = pooled_prompt_embeds.view(bs_embed, -1)
    return prompt_embeds, pooled_prompt_embeds

def prepare_train_dataset(dataset, accelerator):
    image_transforms = transforms.Compose(
        [
            transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(args.resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    conditioning_image_transforms = transforms.Compose(
        [
            transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(args.resolution),
            transforms.ToTensor(),
        ]
    )

    def preprocess_train(examples):
        images = [image.convert("RGB") for image in examples[args.image_column]]
        images = [image_transforms(image) for image in images]

        conditioning_images = [image.convert("RGB") for image in examples[args.conditioning_image_column]]
        conditioning_images = [conditioning_image_transforms(image) for image in conditioning_images]

        examples["pixel_values"] = images
        examples["conditioning_pixel_values"] = conditioning_images

        return examples

    with accelerator.main_process_first():
        dataset = dataset.with_transform(preprocess_train)

    return dataset


def collate_fn(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()

    conditioning_pixel_values = torch.stack([example["conditioning_pixel_values"] for example in examples])
    conditioning_pixel_values = conditioning_pixel_values.to(memory_format=torch.contiguous_format).float()

    prompt_ids = torch.stack([torch.tensor(example["prompt_embeds"]) for example in examples])
    prompts = [example["prompt"] for example in examples]
    add_text_embeds = torch.stack([torch.tensor(example["text_embeds"]) for example in examples])
    add_time_ids = torch.stack([torch.tensor(example["time_ids"]) for example in examples])

    return {
        "pixel_values": pixel_values,
        "prompts": prompts,
        "conditioning_pixel_values": conditioning_pixel_values,
        "prompt_ids": prompt_ids,
        "unet_added_conditions": {"text_embeds": add_text_embeds, "time_ids": add_time_ids},
    }


def main(args):
    # caption_column = process_gpt_captions('/vepfs/fs_users/wn/code/characterization/dataset-generation/dataset/gpt_api/from_yiming/img_prompt.json')
    if args.report_to == "wandb" and args.hub_token is not None:
        raise ValueError(
            "You cannot use both --report_to=wandb and --hub_token due to a security risk of exposing your token."
            " Please use `huggingface-cli login` to authenticate with the Hub."
        )

    logging_dir = Path(args.output_dir, args.logging_dir)

    if torch.backends.mps.is_available() and args.mixed_precision == "bf16":
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )

    # Disable AMP for MPS.
    if torch.backends.mps.is_available():
        accelerator.native_amp = False

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

        if args.push_to_hub:
            repo_id = create_repo(
                repo_id=args.hub_model_id or Path(args.output_dir).name, exist_ok=True, token=args.hub_token
            ).repo_id

    # Load the tokenizers
    tokenizer_one = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="tokenizer",
        revision=args.revision,
        use_fast=False,
    )
    tokenizer_two = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="tokenizer_2",
        revision=args.revision,
        use_fast=False,
    )

    # import correct text encoder classes
    text_encoder_cls_one = import_model_class_from_model_name_or_path(
        args.pretrained_model_name_or_path, args.revision
    )
    text_encoder_cls_two = import_model_class_from_model_name_or_path(
        args.pretrained_model_name_or_path, args.revision, subfolder="text_encoder_2"
    )

    # Load scheduler and models
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    text_encoder_one = text_encoder_cls_one.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision, variant=args.variant
    )
    text_encoder_two = text_encoder_cls_two.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder_2", revision=args.revision, variant=args.variant
    )
    vae_path = (
        args.pretrained_model_name_or_path
        if args.pretrained_vae_model_name_or_path is None
        else args.pretrained_vae_model_name_or_path
    )
    vae = AutoencoderKL.from_pretrained(
        vae_path,
        subfolder="vae" if args.pretrained_vae_model_name_or_path is None else None,
        revision=args.revision,
        variant=args.variant,
    )
    unet = UNet2DConditionModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="unet", revision=args.revision, variant=args.variant
    )

    if args.controlnet_model_name_or_path:
        logger.info("Loading existing controlnet weights")
        controlnet = ControlNetModel.from_pretrained(args.controlnet_model_name_or_path)
    else:
        logger.info("Initializing controlnet weights from unet")
        controlnet = ControlNetModel.from_unet(unet) if not args.multi_condition else ControlNetModel.from_unet(unet, conditioning_channels = 6)

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    # def get_lora_config(rank, use_dora, target_modules):
    #     base_config = {
    #         "r": rank,
    #         "lora_alpha": rank,
    #         "init_lora_weights": "gaussian",
    #         "target_modules": target_modules,
    #     }
    #     if use_dora:
    #         if is_peft_version("<", "0.9.0"):
    #             raise ValueError(
    #                 "You need `peft` 0.9.0 at least to use DoRA-enabled LoRAs. Please upgrade your installation of `peft`."
    #             )
    #         else:
    #             base_config["use_dora"] = True

    #     return LoraConfig(**base_config)
    # `accelerate` 0.16.0 will have better support for customized saving
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
        def save_model_hook(models, weights, output_dir):
            if accelerator.is_main_process:
                i = len(weights) - 1

                while len(weights) > 0:
                    weights.pop()
                    model = models[i]

                    sub_dir = "controlnet"
                    model.save_pretrained(os.path.join(output_dir, sub_dir))

                    i -= 1

        def load_model_hook(models, input_dir):
            while len(models) > 0:
                # pop models so that they are not loaded again
                model = models.pop()

                # load diffusers style into model
                load_model = ControlNetModel.from_pretrained(input_dir, subfolder="controlnet")
                model.register_to_config(**load_model.config)

                model.load_state_dict(load_model.state_dict())
                del load_model

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    if args.with_lora is not None:
        # unet_target_modules = ["to_k", "to_q", "to_v", "to_out.0"]
        # unet_lora_config = get_lora_config(rank=args.rank, use_dora=args.use_dora, target_modules=unet_target_modules)
        # unet.add_adapter(unet_lora_config)
        if  len(args.with_lora)>10:
            unet.load_lora_adapter(args.with_lora, weight_name="pytorch_lora_weights.safetensors", prefix='unet',adapter_name="my_adapter")

    vae.requires_grad_(False)
    unet.requires_grad_(False)
    text_encoder_one.requires_grad_(False)
    text_encoder_two.requires_grad_(False)
    controlnet.train()

    if args.enable_npu_flash_attention:
        if is_torch_npu_available():
            logger.info("npu flash attention enabled.")
            unet.enable_npu_flash_attention()
        else:
            raise ValueError("npu flash attention requires torch_npu extensions and is supported only on npu devices.")

    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers

            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.warning(
                    "xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17. See https://huggingface.co/docs/diffusers/main/en/optimization/xformers for more details."
                )
            unet.enable_xformers_memory_efficient_attention()
            controlnet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Make sure it is installed correctly")

    if args.gradient_checkpointing:
        controlnet.enable_gradient_checkpointing()
        unet.enable_gradient_checkpointing()

    # Check that all trainable models are in full precision
    low_precision_error_string = (
        " Please make sure to always have all model weights in full float32 precision when starting training - even if"
        " doing mixed precision training, copy of the weights should still be float32."
    )

    if unwrap_model(controlnet).dtype != torch.float32:
        raise ValueError(
            f"Controlnet loaded as datatype {unwrap_model(controlnet).dtype}. {low_precision_error_string}"
        )

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # Use 8-bit Adam for lower memory usage or to fine-tune the model in 16GB GPUs
    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
            )

        optimizer_class = bnb.optim.AdamW8bit
    else:
        optimizer_class = torch.optim.AdamW

    # Optimizer creation
    params_to_optimize = controlnet.parameters()
    optimizer = optimizer_class(
        params_to_optimize,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # For mixed precision training we cast the text_encoder and vae weights to half-precision
    # as these models are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Move vae, unet and text_encoder to device and cast to weight_dtype
    # The VAE is in float32 to avoid NaN losses.
    if args.pretrained_vae_model_name_or_path is not None:
        vae.to(accelerator.device, dtype=weight_dtype)
    else:
        vae.to(accelerator.device, dtype=torch.float32)
    unet.to(accelerator.device, dtype=weight_dtype)
    text_encoder_one.to(accelerator.device, dtype=weight_dtype)
    text_encoder_two.to(accelerator.device, dtype=weight_dtype)

    # Here, we compute not just the text embeddings but also the additional embeddings
    # needed for the SD XL UNet to operate.
    def compute_embeddings(batch, proportion_empty_prompts, text_encoders, tokenizers, is_train=True, compel = None):
        original_size = (args.resolution, args.resolution)
        target_size = (args.resolution, args.resolution)
        crops_coords_top_left = (args.crops_coords_top_left_h, args.crops_coords_top_left_w)
        
        prompt_batch = batch[args.caption_column]
        batch_size = 200
        if len(prompt_batch)>batch_size:
            # 初始化空列表存储结果
            all_prompt_embeds = []
            all_pooled_prompt_embeds = []

            # 分批处理
            for i in range(0, len(prompt_batch), batch_size):
                # 获取当前batch
                batch_slice = prompt_batch[i:i + batch_size]
                
                # 编码当前batch
                prompt_embeds, pooled_prompt_embeds = encode_prompt_over77(
                    batch_slice, text_encoders, tokenizers, proportion_empty_prompts, is_train
                )
                # prompt_embeds, pooled_prompt_embeds = encode_prompt_compel(
                #     batch_slice, compel, proportion_empty_prompts, is_train
                # ) # 1, 154, 2048  1,1280
                
                # 保存结果
                all_prompt_embeds.append(prompt_embeds)
                all_pooled_prompt_embeds.append(pooled_prompt_embeds)

            # 拼接所有结果
            prompt_embeds = torch.cat(all_prompt_embeds, dim=0)
            pooled_prompt_embeds = torch.cat(all_pooled_prompt_embeds, dim=0)

            add_text_embeds = pooled_prompt_embeds
        else:
            
            prompt_embeds, pooled_prompt_embeds = encode_prompt_over77(
                prompt_batch, text_encoders, tokenizers, proportion_empty_prompts, is_train
            ) # 1, 154, 2048  1,1280
            # prompt_embeds, pooled_prompt_embeds = encode_prompt_compel(
            #     prompt_batch, compel, proportion_empty_prompts, is_train
            # ) # 1, 154, 2048  1,1280
            add_text_embeds = pooled_prompt_embeds

        # Adapted from pipeline.StableDiffusionXLPipeline._get_add_time_ids
        add_time_ids = list(original_size + crops_coords_top_left + target_size)
        add_time_ids = torch.tensor([add_time_ids])

        prompt_embeds = prompt_embeds.to(accelerator.device)
        add_text_embeds = add_text_embeds.to(accelerator.device)
        add_time_ids = add_time_ids.repeat(len(prompt_batch), 1)
        add_time_ids = add_time_ids.to(accelerator.device, dtype=prompt_embeds.dtype)

        # unet_added_cond_kwargs = {"text_embeds": add_text_embeds[0], "time_ids": add_time_ids[0]}##索引0保证维度对齐
        unet_added_cond_kwargs = {"text_embeds": add_text_embeds, "time_ids": add_time_ids}
        return {"prompt_embeds": prompt_embeds, **unet_added_cond_kwargs}

        # return {"prompt_embeds": prompt_embeds[0], **unet_added_cond_kwargs} ##索引0保证维度对齐

    # Let's first compute all the embeddings so that we can free up the text encoders
    # from memory.
    text_encoders = [text_encoder_one, text_encoder_two]
    tokenizers = [tokenizer_one, tokenizer_two]
    
    # compel = Compel(tokenizer=tokenizers , text_encoder=text_encoders, returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED, requires_pooled=[False, True])
    # pipeline = StableDiffusionXLControlNetPipeline.from_pretrained(
    #         args.pretrained_model_name_or_path,
    #         vae=vae,
    #         controlnet=controlnet,
    #         revision=args.revision,
    #         variant=args.variant,
    #         torch_dtype=weight_dtype,
    #     ).to(accelerator.device)
    # compel = CompelForSDXL(pipeline)
    compel = None


    # train_dataset = get_train_dataset(args, accelerator).select(range(100))
    with accelerator.main_process_first():
        # scenario_names = process_directory_filenames('/vepfs/fs_uniaims/em/dataset/collect_data/scenario/')
        caption_column, caption_names = process_gpt_captions(args.metadata_root)
        # caption_column = []
        # for name in scenario_names:
        #     # caption_column.append('A highly detailed microscopic image of ' + name + ' particles')
        #     caption_column.append('An image of ' + name)
        if not args.drop:
            added_embeddings = compute_embeddings({args.caption_column: caption_column}, args.proportion_empty_prompts, text_encoders, tokenizers, is_train=True, compel = compel)
        else:
            added_embeddings = None

            
    if args.drop:
        empty_embeddings, add_empty_embeddings = encode_prompt(
                    [""], text_encoders, tokenizers, 0, is_train=True
                )
        original_size = (args.resolution, args.resolution)
        target_size = (args.resolution, args.resolution)
        crops_coords_top_left = (args.crops_coords_top_left_h, args.crops_coords_top_left_w)

        add_time_ids = list(original_size + crops_coords_top_left + target_size)
        add_time_ids = np.array([add_time_ids])


        # unet_added_cond_kwargs = {"text_embeds": add_text_embeds[0], "time_ids": add_time_ids[0]}##索引0保证维度对齐
        empty_embeddings_dict = {"prompt_embeds": empty_embeddings[0].cpu().numpy(), "text_embeds": add_empty_embeddings[0].cpu().numpy(),"time_ids": add_time_ids}
    else:
        empty_embeddings_dict = None
        for k,v in added_embeddings.items():
            added_embeddings[k] = added_embeddings[k].cpu().numpy()     # dataset多进程中初始化tensor回出现问题
    

    train_dataset = ControlNetDataset(args.train_data_dir, added_embeddings, caption_names, empty_embeddings_dict, caption_column)
    # compute_embeddings_fn = functools.partial(
    #     compute_embeddings,
    #     text_encoders=text_encoders,
    #     tokenizers=tokenizers,
    #     proportion_empty_prompts=args.proportion_empty_prompts,
    # )
    # with accelerator.main_process_first():
    #     from datasets.fingerprint import Hasher

    #     # fingerprint used by the cache for the other processes to load the result
    #     # details: https://github.com/huggingface/diffusers/pull/4038#discussion_r1266078401
    #     new_fingerprint = Hasher.hash(args)
    #     train_dataset = train_dataset.map(compute_embeddings_fn, batched=True, new_fingerprint=new_fingerprint)

    del text_encoders, tokenizers
    gc.collect()
    torch.cuda.empty_cache()

    # Then get the training dataset ready to be passed to the dataloader.
    # train_dataset = prepare_train_dataset(train_dataset, accelerator)

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=collate_fn,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
    )

    # Scheduler and math around the number of training steps.
    # Check the PR https://github.com/huggingface/diffusers/pull/8312 for detailed explanation.
    num_warmup_steps_for_scheduler = args.lr_warmup_steps * accelerator.num_processes
    if args.max_train_steps is None:
        len_train_dataloader_after_sharding = math.ceil(len(train_dataloader) / accelerator.num_processes)
        num_update_steps_per_epoch = math.ceil(len_train_dataloader_after_sharding / args.gradient_accumulation_steps)
        num_training_steps_for_scheduler = (
            args.num_train_epochs * num_update_steps_per_epoch * accelerator.num_processes
        )
    else:
        num_training_steps_for_scheduler = args.max_train_steps * accelerator.num_processes

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps_for_scheduler,
        num_training_steps=num_training_steps_for_scheduler,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    # Prepare everything with our `accelerator`.
    controlnet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        controlnet, optimizer, train_dataloader, lr_scheduler
    )

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        if num_training_steps_for_scheduler != args.max_train_steps * accelerator.num_processes:
            logger.warning(
                f"The length of the 'train_dataloader' after 'accelerator.prepare' ({len(train_dataloader)}) does not match "
                f"the expected length ({len_train_dataloader_after_sharding}) when the learning rate scheduler was created. "
                f"This inconsistency may result in the learning rate scheduler not functioning properly."
            )
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_config = dict(vars(args))

        # tensorboard cannot handle list types for config
        tracker_config.pop("validation_prompt")
        tracker_config.pop("validation_image")

        accelerator.init_trackers(args.tracker_project_name, config=tracker_config)

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
            global_step = int(path.split("-")[1])

            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch
    else:
        initial_global_step = 0

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    image_logs = None
    for epoch in range(first_epoch, args.num_train_epochs):
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(controlnet):
                # Convert images to latent space
                if args.pretrained_vae_model_name_or_path is not None:
                    pixel_values = batch["pixel_values"].to(dtype=weight_dtype)
                else:
                    pixel_values = batch["pixel_values"]
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor
                if args.pretrained_vae_model_name_or_path is None:
                    latents = latents.to(weight_dtype)

                # Sample noise that we'll add to the latents
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]

                # Sample a random timestep for each image
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device)
                timesteps = timesteps.long()

                # Add noise to the latents according to the noise magnitude at each timestep
                # (this is the forward diffusion process)
                noisy_latents = noise_scheduler.add_noise(latents.float(), noise.float(), timesteps).to(
                    dtype=weight_dtype
                )
                if args.drop:
                    all_embeds = compute_embeddings({args.caption_column: batch["prompts"]}, args.proportion_empty_prompts, [text_encoder_one, text_encoder_two], [tokenizer_one, tokenizer_two], is_train=True, compel = compel)
                    unet_added_conditions = {"text_embeds": all_embeds["text_embeds"], "time_ids": all_embeds["time_ids"]}
                    prompt_inputs = all_embeds["prompt_embeds"]
                else:
                    unet_added_conditions = batch["unet_added_conditions"]
                    prompt_inputs = batch["prompt_ids"]

                # ControlNet conditioning.
                controlnet_image = batch["conditioning_pixel_values"].to(dtype=weight_dtype)
                down_block_res_samples, mid_block_res_sample = controlnet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=prompt_inputs, #batch["prompt_ids"], # 1,77,2048
                    added_cond_kwargs=unet_added_conditions, #batch["unet_added_conditions"], # 1,1208  1,6
                    controlnet_cond=controlnet_image, # 1,3,512,512
                    return_dict=False,
                )

                # Predict the noise residual
                model_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=batch["prompt_ids"],
                    added_cond_kwargs=batch["unet_added_conditions"],
                    down_block_additional_residuals=[
                        sample.to(dtype=weight_dtype) for sample in down_block_res_samples
                    ],
                    mid_block_additional_residual=mid_block_res_sample.to(dtype=weight_dtype),
                    return_dict=False,
                )[0]

                # Get the target for loss depending on the prediction type
                if noise_scheduler.config.prediction_type == "epsilon":
                    target = noise
                elif noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(latents, noise, timesteps)
                else:
                    raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")
                loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
                if args.mask_weight > 0:
                    mask = controlnet_image[:,2:3,:,:]
                    mask_resize = torch.nn.functional.interpolate(mask, (noisy_latents.shape[2], noisy_latents.shape[3]), mode='nearest')
                    mask_weighted_loss = args.mask_weight * F.mse_loss((model_pred*mask_resize).float(), (target*mask_resize).float(), reduction="mean")
                    loss += mask_weighted_loss
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    params_to_clip = controlnet.parameters()
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=args.set_grads_to_none)

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                # DeepSpeed requires saving weights on every device; saving weights only on the main process would cause issues.
                if accelerator.distributed_type == DistributedType.DEEPSPEED or accelerator.is_main_process:
                    if global_step % args.checkpointing_steps == 0:
                        # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                        if args.checkpoints_total_limit is not None:
                            checkpoints = os.listdir(args.output_dir)
                            checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

                            # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                            if len(checkpoints) >= args.checkpoints_total_limit:
                                num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                                removing_checkpoints = checkpoints[0:num_to_remove]

                                logger.info(
                                    f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                                )
                                logger.info(f"removing checkpoints: {', '.join(removing_checkpoints)}")

                                for removing_checkpoint in removing_checkpoints:
                                    removing_checkpoint = os.path.join(args.output_dir, removing_checkpoint)
                                    shutil.rmtree(removing_checkpoint)

                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")

                    if args.validation_prompt is not None and global_step % args.validation_steps == 0:
                        image_logs = log_validation(
                            vae=vae,
                            unet=unet,
                            controlnet=controlnet,
                            args=args,
                            accelerator=accelerator,
                            weight_dtype=weight_dtype,
                            step=global_step,
                        )

            logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break

    # Create the pipeline using using the trained modules and save it.
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        controlnet = unwrap_model(controlnet)
        controlnet.save_pretrained(args.output_dir)

        # Run a final round of validation.
        # Setting `vae`, `unet`, and `controlnet` to None to load automatically from `args.output_dir`.
        image_logs = None
        # if args.validation_prompt is not None:
        #     image_logs = log_validation(
        #         vae=None,
        #         unet=None,
        #         controlnet=None,
        #         args=args,
        #         accelerator=accelerator,
        #         weight_dtype=weight_dtype,
        #         step=global_step,
        #         is_final_validation=True,
        #     )

        if args.push_to_hub:
            save_model_card(
                repo_id,
                image_logs=image_logs,
                base_model=args.pretrained_model_name_or_path,
                repo_folder=args.output_dir,
            )
            upload_folder(
                repo_id=repo_id,
                folder_path=args.output_dir,
                commit_message="End of training",
                ignore_patterns=["step_*", "epoch_*"],
            )

    accelerator.end_training()


if __name__ == "__main__":
    args = parse_args()
    main(args)
