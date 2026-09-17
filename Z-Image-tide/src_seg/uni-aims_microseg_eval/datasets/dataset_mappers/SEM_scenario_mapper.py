# Copyright (c) Facebook, Inc. and its affiliates.
import copy
import logging

import numpy as np
import torch
import cv2

from detectron2.data import detection_utils as d2utils
from detectron2.data import transforms as T
from detectron2.config import configurable
from detectron2.data import MetadataCatalog
from datasets.utils.datautils import json_load, labelmejson_to_mask, read_file, get_masks_around_random_diameter, get_masks_around_median_diameter
from models.utils.cellpose_tools.transforms import pad_image_ND, normalize99

# a timer wrapper for apply_image_mask_pair
import time
def timer(cls_name):
    def timer_wrapper(func):
        def wrapper(*args, **kwargs):
            start_time = time.time()
            result = func(*args, **kwargs)
            end_time = time.time()
            print(f"{cls_name}.{func.__name__} Time taken: {end_time - start_time:.4f} seconds")
            return result
        return wrapper
    return timer_wrapper

class Normalize99Transform(T.Transform):
    def __init__(self, percentile=[1., 99.]):
        self.percentile = percentile

    def apply_image(self, image):
        pass

    def apply_coords(self, coords):
        pass

    #@timer(cls_name="Normalize99Transform")
    def apply_image_mask_pair(self, image, mask):
        image = image.astype(float)
        if image.ndim == 2:
            image = normalize99(image, lower=self.percentile[0], upper=self.percentile[1])
        elif image.ndim == 3:
            for i in range(image.shape[2]):
                image[:, :, i] = normalize99(image[:, :, i], lower=self.percentile[0], upper=self.percentile[1])
        return image, mask

class DiameterAffineTransform(T.Transform):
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

    def apply_image(self, image):
        pass

    def apply_coords(self, coords):
        pass

    def _apply_image_mask_pair(self, image, mask):
        image = cv2.resize(image, (self.crop_size[1], self.crop_size[0]))
        mask = cv2.resize(mask, (self.crop_size[1], self.crop_size[0]))
        return image, mask
    
    #@timer(cls_name="DiameterAffineTransform")
    def apply_image_mask_pair(self, image, mask):
        if self.mode == 'median':
            mask, diameter = get_masks_around_median_diameter(mask, self.filter_diameter_range)
        elif self.mode == 'random':
            mask, diameter = get_masks_around_random_diameter(mask, self.filter_diameter_range)
        else:
            raise ValueError(f"Invalid diameter selection mode: {self.mode}")
        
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
        # min = cc - [Lx - self.crop_size[1], Ly - self.crop_size[0]]/2  - [Lx * scale - crop_size[1], Ly*scale - crop_size[0]]/2
        #     = cc - [Lx , Ly]*(1+scale)/2 + self.crop_size = self.crop_size - [Lx/2, Ly/2]*scale
        # max = cc - [Lx - self.crop_size[1], Ly - self.crop_size[0]]/2  + [Lx * scale - crop_size[1], Ly*scale - crop_size[0]]/2 
        #     = cc - [Lx , Ly]*(1-scale)/2  = [Lx/2, Ly/2]*scale
        # center = self.crop_size / 2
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
            mask = mask[..., ::-1]
        
        image = cv2.warpAffine(image, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_LINEAR) # left top crop？
        mask = cv2.warpAffine(mask, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_NEAREST) 

        return image, mask
    

#import line_profiler

class SEMScenarioDatasetMapper:
    """
    A callable which takes a dataset dict in Detectron2 Dataset format,
    and map it into a format used by MaskFormer for panoptic segmentation.

    The callable currently does the following:

    1. Read the image from "file_name"
    2. Applies geometric transforms to the image and annotation
    3. Find and applies suitable cropping to the image and annotation
    4. Prepare image and annotation to Tensors
    """
    @configurable
    def __init__(
        self,
        is_train=True,
        *,
        augmentations,
        image_format,
        ignore_label,
        size_divisibility,
    ):
        """
        NOTE: this interface is experimental.
        Args:
            is_train: for training or inference
            augmentations: a list of augmentations or deterministic transforms to apply
            image_format: an image format supported by :func:`detection_utils.read_image`.
            ignore_label: the label that is ignored to evaluation
            size_divisibility: pad image size to be divisible by this value
        """
        self.is_train = is_train
        self.tfm_gens = augmentations
        self.img_format = image_format
        self.ignore_label = ignore_label
        self.size_divisibility = size_divisibility

        logger = logging.getLogger(__name__)
        mode = "training" if is_train else "inference"
        logger.info(f"[{self.__class__.__name__}] Augmentations used in {mode}: {augmentations}")

    @classmethod
    def from_config(cls, cfg, is_train=True, dataset_name='no'):
        cfg_input = cfg['SEM_SCENARIO']['INPUT']
        # Build augmentation
        augs = []
        if cfg_input['NORMALIZE99Transform']['ENABLED']:
            aug_cfg = cfg_input['NORMALIZE99Transform']
            augs.append(
                Normalize99Transform(
                    percentile=aug_cfg['PERCENTILE']
                )
            )
        if cfg_input['DiameterAffineTransform']['ENABLED']:
            aug_cfg = cfg_input['DiameterAffineTransform']
            augs.append(
                DiameterAffineTransform(
                    diam_target=aug_cfg['DIAMETER_TARGET'],
                    filter_diameter_range=aug_cfg['FILTER_DIAMETER_RANGE'],
                    mode=aug_cfg['DIAMETER_MODE'],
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
        ignore_label = meta.ignore_label

        ret = {
            "is_train": is_train,
            "augmentations": augs,
            "image_format": cfg_input['FORMAT'],
            "ignore_label": ignore_label,
            "size_divisibility": cfg_input['SIZE_DIVISIBILITY'],
            # "dataset_name": dataset_name,
        }
        return ret

    #@line_profiler.profile
    def __call__(self, dataset_dict):
        """
        Args:
            dataset_dict (dict): Metadata of one image, in Detectron2 Dataset format.

        Returns:
            dict: a format that builtin models in detectron2 accept
        """
        dataset_dict = copy.deepcopy(dataset_dict)  # it will be modified by code below
        #image = d2utils.read_image(dataset_dict["file_name"], format=self.img_format)

        if "image" in dataset_dict and dataset_dict["image"] is not None:
            image = dataset_dict["image"]   
        else:
            image = read_file(dataset_dict["file_name"], channel_to_3=True, range_to_255=False)
        d2utils.check_image_size(dataset_dict, image)

        # semantic segmentation
        if "mask_gt" in dataset_dict and dataset_dict["mask_gt"] is not None:
            mask_gt = dataset_dict["mask_gt"]
        elif "mask_name" in dataset_dict and dataset_dict["mask_name"] is not None:
            # PyTorch transformation not implemented for uint16, so converting it to double first
            mask_gt = d2utils.read_image(dataset_dict.pop("mask_name")).astype("double")
        elif "json_name" in dataset_dict and dataset_dict["json_name"] is not None:
            json_gt = json_load(dataset_dict["json_name"])
            mask_gt = labelmejson_to_mask(json_gt)
        else:
            mask_gt = None

        # aug_input = T.AugInput(image, sem_seg=mask_gt)
        # aug_input, transforms = T.apply_transform_gens(self.tfm_gens, aug_input)
        # image = aug_input.image
        # if mask_gt is not None:
        #     mask_gt = aug_input.sem_seg
        
        for aug in self.tfm_gens:
            image, mask_gt = aug.apply_image_mask_pair(image, mask_gt)

        image = np.ascontiguousarray(image.transpose(2, 0, 1))
        if mask_gt is not None:
            mask_gt =  mask_gt[None, ...]
            
        pad_info = None
        
        if self.size_divisibility > 0:
            image, ysub_img, xsub_img = pad_image_ND(image, div=self.size_divisibility, extra=0)
            if mask_gt is not None:
                mask_gt, _, _ = pad_image_ND(mask_gt, div=self.size_divisibility, extra=0)

            pad_info = {
                "y0": int(ysub_img[0]),
                "x0": int(xsub_img[0]),
                "h": int(len(ysub_img)),
                "w": int(len(xsub_img)),
            }
            
        # Pytorch's dataloader is efficient on torch.Tensor due to shared-memory,
        # but not efficient on large generic data structures due to the use of pickle & mp.Queue.
        # Therefore it's important to use torch.Tensor.
        dataset_dict["image"] = torch.Tensor(image)
        if pad_info is not None:
            dataset_dict["pad_info"] = pad_info
        if mask_gt is not None:
            # flows = masks_to_flows(mask_gt.astype(np.int32)) #masks_to_flows_gpu(mask_gt.astype(np.int32))
            # dataset_dict["flow_gt"] = torch.Tensor(flows[0])
            dataset_dict["mask_gt"] = torch.Tensor(mask_gt.astype(np.int32))
            # dataset_dict["mask_gt"] = mask_gt.astype(np.int32)

        return dataset_dict
    

if __name__ == "__main__":
    import line_profiler
    lp = line_profiler.LineProfiler(SEMScenarioDatasetMapper.__call__)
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