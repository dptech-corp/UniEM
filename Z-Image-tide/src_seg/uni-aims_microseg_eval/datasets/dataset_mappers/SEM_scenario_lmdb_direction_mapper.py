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
from datasets.utils.datautils import get_masks_around_random_diameter, get_masks_around_median_diameter
from models.utils.cellpose_tools.transforms import pad_image_ND
import lmdb
import pickle
from datasets.utils.datautils import flow_to_angle_bins
import albumentations as A
from .utils import percentile_normalize, DiameterAffineTransform, CopyPasteTransform, ImageStitchingTransform
from .SEM_scenario_lmdb_mapper import SEMScenarioLMDBMapper
class SEMDirectionLMDBMapper(SEMScenarioLMDBMapper):
    def __call__(self, dataset_dict):
        """
        继承并修改变量名为 direction_ 前缀的版本
        """
        dataset_dict = copy.deepcopy(dataset_dict)

        with self._get_env(dataset_dict).begin(write=False) as txn:
            data = pickle.loads(txn.get(f'{dataset_dict["idx"]}'.encode()))
        
        dataset_dict["original_image"] = data["image"].copy()
        image = percentile_normalize(data["image"].astype(np.float32))
        
       
        direction_mask_gt = data["mask_gt"]
        multi_mask_gt = data.get('multi_mask_gt', None) 
        direction_flow_gt = data["flow_gt"].astype(np.float32)

        
        paste_image, paste_mask, paste_flow = self._get_copy_paste_sample() if self.copy_paste_enabled else (None, None, None)
        additional_samples = self._get_additional_samples(self.stitching_samples) if self.image_stitching_enabled else []

        if self.is_train:
            for aug in self.tfm_gens:
                if isinstance(aug, CopyPasteTransform) and paste_image is not None:
                    # 使用新的变量名 direction_mask_gt 和 direction_flow_gt
                    image, direction_mask_gt, direction_flow_gt = aug.apply_image_mask_flow_pair(
                        image, direction_mask_gt, direction_flow_gt, 
                        paste_image=paste_image, 
                        paste_mask=paste_mask, 
                        paste_flow=paste_flow
                    )
                elif isinstance(aug, ImageStitchingTransform) and len(additional_samples) > 0:
                    image, direction_mask_gt, direction_flow_gt = aug.apply_image_mask_flow_pair(
                        image, direction_mask_gt, direction_flow_gt,
                        additional_samples=additional_samples
                    )
                else:
                    image, direction_mask_gt, direction_flow_gt = aug.apply_image_mask_flow_pair(
                        image, direction_mask_gt, direction_flow_gt
                    )

        image = np.ascontiguousarray(image.transpose(2, 0, 1))
        if direction_mask_gt is not None:
            direction_mask_gt = direction_mask_gt[None, ...]

        pad_info = None
        if self.is_train and self.size_divisibility > 0:
            image, ysub_img, xsub_img = pad_image_ND(image, div=self.size_divisibility, extra=0)
            if direction_mask_gt is not None:
                direction_mask_gt, _, _ = pad_image_ND(direction_mask_gt, div=self.size_divisibility, extra=0)
            if direction_flow_gt is not None:
                direction_flow_gt, _, _ = pad_image_ND(direction_flow_gt, div=self.size_divisibility, extra=0)
            pad_info = {
                "y0": int(ysub_img[0]),
                "x0": int(xsub_img[0]),
                "h": int(len(ysub_img)),
                "w": int(len(xsub_img)),
            }

        dataset_dict["image"] = torch.Tensor(image)
        if pad_info is not None:
            dataset_dict["pad_info"] = pad_info
        
        # 将计算后的结果存入 dataset_dict，Key 名对应你 Head 中的要求
        if direction_mask_gt is not None:
            dataset_dict["direction_mask_gt"] = torch.Tensor(direction_mask_gt.astype(np.int32))
        if direction_flow_gt is not None:
            dataset_dict["direction_flow_gt"] = torch.Tensor(direction_flow_gt)
            
        if not self.is_train and multi_mask_gt is not None:
            dataset_dict["multi_mask_gt"] = torch.Tensor(multi_mask_gt.astype(np.int32))
        
        dataset_dict["width"] = image.shape[-1]
        dataset_dict["height"] = image.shape[-2]
        dataset_dict["file_name"] = data["file_name"]

        # 处理多尺度和 Bin Flow
        if self.get_multi_scale_masks:
            # 内部调用父类方法，传入重命名后的变量
            dataset_dict["multi_scale_masks"], dataset_dict["multi_scale_flows"] = self._get_multi_scale_masks(
                direction_mask_gt, direction_flow_gt
            )
        if self.get_bin_flows:
            dataset_dict["bin_flows"] = torch.Tensor(flow_to_angle_bins(direction_flow_gt, onehot=False))
       

        return dataset_dict