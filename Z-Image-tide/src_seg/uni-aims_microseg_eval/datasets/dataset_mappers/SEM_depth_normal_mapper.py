# Copyright (c) Facebook, Inc. and its affiliates.
import copy
import logging
import random

import numpy as np
import torch
import cv2

from detectron2.data import transforms as T
from detectron2.config import configurable
from detectron2.data import MetadataCatalog
from detectron2.data.transforms import FixedSizeCrop
from models.utils.cellpose_tools.transforms import pad_image_ND
import albumentations as A
# a timer wrapper for apply_image_mask_pair
from .utils import percentile_normalize, AffineTransform

# 修改类名为 SEMDepthNormalMapper，并移除 LMDB 相关参数
class SEMDepthNormalMapper:
    """
    A callable which takes a dataset dict in Detectron2 Dataset format,
    and map it into a format used by models for depth and normal estimation.
    """

    @configurable
    def __init__(
        self,
        is_train=True,
        *,
        augmentations,
        image_format,
        size_divisibility,
    ):
        self.is_train = is_train
        self.tfm_gens = augmentations
        self.img_format = image_format
        self.size_divisibility = size_divisibility

    @classmethod
    def from_config(cls, cfg, is_train=True, dataset_name='no'):
        cfg_input = cfg['Nebula_SEM']['INPUT']
        # Build augmentation
        augs = []
        if cfg_input['AffineTransform']['ENABLED']:
            aug_cfg = cfg_input['AffineTransform']
            augs.append(
                AffineTransform(
                    do_flip=aug_cfg['DO_FLIP'],
                    do_rotate=aug_cfg['DO_ROTATE'],
                    do_rescale=aug_cfg['DO_RESCALE'],
                    rescale_range=aug_cfg['RESCALE_RANGE'],
                    crop_size=aug_cfg['CROP_SIZE']
                )
            )

        # Assume always applies to the training set.
        dataset_names = cfg['DATASETS']['TRAIN']
        if dataset_name=='no':
            meta = MetadataCatalog.get(dataset_names[0])
        else:
            meta = MetadataCatalog.get(dataset_name)

        ret = {
            "is_train": is_train,
            "augmentations": augs,
            "image_format": cfg_input['FORMAT'],
            "size_divisibility": cfg_input['SIZE_DIVISIBILITY'],
            # "dataset_name": dataset_name,
        }
        return ret

    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        
        # 从文件路径加载 SEM 图像、深度图和法向量图
        import cv2
        from datasets.utils.datautils import read_file
        
        sem_path = dataset_dict["file_name"]
        depth_path = dataset_dict.get("depth_name")
        normal_path = dataset_dict.get("normal_name")
        mask_path = dataset_dict.get("mask_name")
        
        image = read_file(sem_path, channel_to_3=True, range_to_255=False).astype(np.float32)
        image = percentile_normalize(image)
        image = cv2.resize(image, (1000, 1000), interpolation=cv2.INTER_LINEAR)
        
        depth = None
        if depth_path:
            if depth_path.suffix == '.npy':
                depth = np.load(depth_path).astype(np.float32)
            else:
                depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
            if depth.ndim == 2:
                depth = depth[..., None]  # 添加通道维度
            depth = depth / 255.0
        
        normal = None
        if normal_path:
            normal = cv2.imread(str(normal_path)).astype(np.float32) / 255.0 * 2  - 1# 假设归一化到 [-1,1]
            normal[..., 0] = 1 + normal[...,  0]
            normal[..., -1] =  - normal[..., -1]

        mask = None
        if mask_path:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED).astype(np.uint16)
        
        # 应用变换（假设变换适用于图像、深度和法向量）
        if self.is_train:
            for aug in self.tfm_gens:
                image, mask, depth, normal = aug.apply_image_mask_depth_normal_pair(image, mask, depth, normal)

        pad_info = None
       
        # 填充以匹配 size_divisibility
        if self.size_divisibility > 0:
            padded_image, ysub_img, xsub_img = pad_image_ND(
                image.transpose(2,0,1), 
                div=self.size_divisibility, 
                extra=0
                )
            image = padded_image.transpose(1,2,0)
            
            pad_info = {
                "y0": int(ysub_img[0]),
                "x0": int(xsub_img[0]),
                "h": int(len(ysub_img)),
                "w": int(len(xsub_img)),
            }
            
            if depth is not None:
                padded_depth, _, _ = pad_image_ND(depth.transpose(2,0,1) if depth.ndim == 3 else depth[None,...], div=self.size_divisibility, extra=0)
                depth = padded_depth.transpose(1,2,0)
            if normal is not None:
                padded_normal, _, _ = pad_image_ND(normal.transpose(2,0,1), div=self.size_divisibility, extra=0)
                normal = padded_normal.transpose(1,2,0)
            if mask is not None:
                padded_mask, _, _ = pad_image_ND(mask[None, ...], div=self.size_divisibility, extra=0)
                mask = padded_mask.squeeze(0)
        
        # 转换为 Tensor
        dataset_dict["image"] = torch.from_numpy(image.transpose(2,0,1))
        if pad_info is not None:
            dataset_dict["pad_info"] = pad_info
        if depth is not None:
            dataset_dict["depth"] = torch.from_numpy(depth.transpose(2,0,1) if depth.ndim == 3 else depth[None,...])
        if normal is not None:
            normal = normal.transpose(2,0,1)
            normal = normal[[1, 2, 0], ...] # [z, y, x] -> [y, x, z]  important!
            dataset_dict["normal"] = torch.from_numpy(normal)
        if mask is not None:
            dataset_dict["mask"] = torch.from_numpy(mask.astype(np.int32))

        dataset_dict["width"] = image.shape[1]
        dataset_dict["height"] = image.shape[0]
        return dataset_dict

if __name__ == "__main__":
    import line_profiler
    lp = line_profiler.LineProfiler(SEMDepthNormalMapper.__call__)
    from datasets.build import build_train_dataloader
    from detectron2.config import get_cfg, LazyConfig
    cfg = get_cfg()
    cfg = LazyConfig.load("./configs/SEM_scenario.yaml")
    dataloader = build_train_dataloader(cfg)
    lp.enable()
    for i, data in enumerate(dataloader): 
        if i >10:
            break
    lp.disable()
    lp.print_stats()