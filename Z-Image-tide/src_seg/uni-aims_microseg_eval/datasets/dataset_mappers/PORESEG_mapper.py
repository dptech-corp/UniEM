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
from .utils import percentile_normalize, AffineTransform
    
class BaseSegMapper:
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
    def from_config(cls, cfg, is_train=True, config_section='PORESEG'):
        cfg_input = cfg[config_section]['INPUT']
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
            
        # # Assume always applies to the training set.
        # dataset_names = cfg['DATASETS']['TRAIN']
        # if dataset_name=='no':
        #     meta = MetadataCatalog.get(dataset_names[0])
        # else:
        #     meta = MetadataCatalog.get(dataset_name)
            
        ret = {
            "is_train": is_train,
            "augmentations": augs,
            "image_format": cfg_input['FORMAT'],
            "size_divisibility": cfg_input['SIZE_DIVISIBILITY'],
            # "dataset_name": dataset_name,
        }
        return ret
    
    def _get_image(self, dataset_dict):
        raise NotImplementedError
    
    def _get_mask(self, dataset_dict, image_shape):
        raise NotImplementedError

    def __call__(self, dataset_dict, dataset_name=None):
        dataset_dict = copy.deepcopy(dataset_dict)
        
        image = self._get_image(dataset_dict)
        image = percentile_normalize(image)
        if image.ndim ==2:
            image = np.stack([image] * 3, axis=-1)
        elif image.ndim ==3:
            if image.shape[2] == 1:
                image = np.repeat(image, 3, axis=2)
            elif image.shape[2] != 3:
                raise ValueError(f"Image should have 3 channels, but got {image.shape[2]} channels. Shape: {image.shape}")
        else:
            raise ValueError(f"Image should be 2D or 3D, but got {image.ndim}D. Shape: {image.shape}")

        mask = self._get_mask(dataset_dict, image.shape)
        
        if self.is_train:
            for aug in self.tfm_gens:
                image, mask = aug.apply_image_mask_pair(image, mask)

        pad_info = None
        
        if self.size_divisibility > 0:
            # 对图像进行填充，并记录原始图像在填充后图像中的位置
            padded_img, ysub_img, xsub_img = pad_image_ND(
                image.transpose(2, 0, 1),
                div=self.size_divisibility,
                extra=0
            )
            image = padded_img.transpose(1, 2, 0)
            # 记录 padding 信息，方便后续在 evaluator 中裁剪回原始尺寸
            # ysub/xsub 表示原始图像在 padded 图像中的索引范围
            pad_info = {
                "y0": int(ysub_img[0]),
                "x0": int(xsub_img[0]),
                "h": int(len(ysub_img)),
                "w": int(len(xsub_img)),
            }

            if mask is not None:
                padded_mask, _, _ = pad_image_ND(
                    mask[None, ...],
                    div=self.size_divisibility,
                    extra=0
                )
                mask = padded_mask.squeeze(0)
        
        dataset_dict["image"] = torch.from_numpy(image.transpose(2,0,1))
        if pad_info is not None:
            # 保存 padding 信息到 dataset_dict，供 evaluator 使用
            dataset_dict["pad_info"] = pad_info
        if mask is not None:
            dataset_dict["mask"] = torch.from_numpy(mask.astype(np.int32))
            # 将 mask 归一化到 0/1：如果值 > 0 则为 1.0，否则为 0.0
            # 这样可以处理 0/255 或 0/65535 的情况
            mask_gt = (mask > 0).astype(np.float32)
            if dataset_name == 'PoreSeg':
                dataset_dict["pore_gt"] = torch.from_numpy(mask_gt)
            elif dataset_name == 'ParticleSeg':
                dataset_dict["particle_gt"] = torch.from_numpy(mask_gt)
            else:
                dataset_dict["mask_gt"] = torch.from_numpy(mask_gt)
            
        dataset_dict["width"] = image.shape[1]
        dataset_dict["height"] = image.shape[0]
        return dataset_dict
    
    
class PoreSegMapper(BaseSegMapper):
    @classmethod
    def from_config(cls, cfg, is_train=True):
        return super().from_config(cfg, is_train=is_train, config_section='PORESEG')

    def _get_image(self, dataset_dict):
        # 从文件路径加载 SEM 图像、深度图和法向量图
        import cv2
        from datasets.utils.datautils import read_file
        
        img_path = dataset_dict["file_name"]
        
        image = read_file(img_path, channel_to_3=True, range_to_255=False).astype(np.float32)

        return image
        
    def _get_mask(self, dataset_dict, image_shape):
        mask_path = dataset_dict.get("mask_name")
        if not mask_path:
            return None
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            return None
        mask = mask.astype(np.uint16)

        if mask.ndim ==3:
            if mask.shape[2] == 1:
                mask = mask.squeeze(2)
            elif mask.shape[2] ==3:
                mask =  mask[:, :, 0]
            else:
                raise ValueError(f"Mask should have 1 or 3 channels, but got {mask.shape[2]} channels. Shape: {mask.shape}")
        elif mask.ndim != 2:
            raise ValueError(f"Mask should be 2D or 3D, but got {mask.ndim}D. Shape: {mask.shape}")
        return mask
    
    def __call__(self, dataset_dict, dataset_name='PoreSeg'):
        return super().__call__(dataset_dict, dataset_name='PoreSeg')
    
class ParticleSegMapper(BaseSegMapper):
    @classmethod
    def from_config(cls, cfg, is_train=True):
        return super().from_config(cfg, is_train=is_train, config_section='PARTICLESEG')
    
    def _get_image(self, dataset_dict):
        import cv2
        from datasets.utils.datautils import read_file
        img_path = dataset_dict["file_name"]
        image = read_file(img_path, channel_to_3=True, range_to_255=False).astype(np.float32)
        return image
    
    def _get_mask(self, dataset_dict, image_shape):
        mask_name = dataset_dict.get('mask_name')
        if mask_name is not None:
            mask = cv2.imread(str(mask_name), cv2.IMREAD_UNCHANGED)
            if mask is None:
                return None
            mask = mask.astype(np.uint16)
            if mask.ndim ==3:
                if mask.shape[2] == 1:
                    mask = mask.squeeze(2)
                elif mask.shape[2] ==3:
                    mask =  mask[:, :, 0]
                else:
                    raise ValueError(f"Mask should have 1 or 3 channels, but got {mask.shape[2]} channels. Shape: {mask.shape}")
            elif mask.ndim != 2:
                raise ValueError(f"Mask should be 2D or 3D, but got {mask.ndim}D. Shape: {mask.shape}")

            return mask
        
        else:
            mask_list = dataset_dict.get('json_name')
            if not mask_list:
                return None
            mask = np.zeros((image_shape[0], image_shape[1]), dtype = np.uint16)    

            for shape in mask_list:
                pts = np.array(shape['points'], dtype=np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv2.fillPoly(mask, [pts], 1)
            return mask
    
    def __call__(self, dataset_dict, dataset_name='ParticleSeg'):
        return super().__call__(dataset_dict, dataset_name='ParticleSeg')