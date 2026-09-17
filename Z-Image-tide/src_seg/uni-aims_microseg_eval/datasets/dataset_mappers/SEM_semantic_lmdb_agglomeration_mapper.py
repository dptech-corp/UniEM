from .SEM_scenario_lmdb_mapper import SEMScenarioLMDBMapper
from .utils import CopyPasteTransform, ImageStitchingTransform, DiameterAffineTransform, percentile_normalize
from detectron2.data import MetadataCatalog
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

class SEMAgglomerationLMDBMapper(SEMScenarioLMDBMapper):
    @classmethod
    def from_config(cls, cfg, is_train=True, dataset_name='no'):
        cfg_input = cfg['Agglomeration']['INPUT']
        # Build augmentation
        augs = []
        # Add CopyPasteTransform if enabled
        copy_paste_enabled = False
        if 'CopyPasteTransform' in cfg_input and cfg_input['CopyPasteTransform']['ENABLED']:
            aug_cfg = cfg_input['CopyPasteTransform']
            augs.append(
                CopyPasteTransform(
                    blend=aug_cfg.get('BLEND', True),
                    sigma=aug_cfg.get('SIGMA', 3),
                    p=aug_cfg.get('PROBABILITY', 0.5),
                    pct_objects_paste=aug_cfg.get('PCT_OBJECTS_PASTE', 0.5),
                    max_paste_objects=aug_cfg.get('MAX_PASTE_OBJECTS', None),
                    empty_only=aug_cfg.get('EMPTY_ONLY', True),
                    enabled_if_occ_under=aug_cfg.get('ENABLEED_IF_OCC_UNDER', 0.7)
                )
            )
            copy_paste_enabled = True
            
        # Add ImageStitchingTransform if enabled
        image_stitching_enabled = False
        stitching_samples = 3  # Default number of additional samples
        if 'ImageStitchingTransform' in cfg_input and cfg_input['ImageStitchingTransform']['ENABLED']:
            aug_cfg = cfg_input['ImageStitchingTransform']
            augs.append(
                ImageStitchingTransform(
                    p=aug_cfg.get('PROBABILITY', 0.5),
                    grid_mode=aug_cfg.get('GRID_MODE', 'random')
                )
            )
            image_stitching_enabled = True
            stitching_samples = aug_cfg.get('NUM_SAMPLES', 3)
              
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
            
        get_multi_scale_masks = cfg_input['GET_MULTI_SCALE_MASKS']['ENABLED'] if 'GET_MULTI_SCALE_MASKS' in cfg_input else False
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
            "get_multi_scale_masks": get_multi_scale_masks,
            "copy_paste_enabled": copy_paste_enabled,
            "image_stitching_enabled": image_stitching_enabled,
            "stitching_samples": stitching_samples,
            # "dataset_name": dataset_name,
        }
        return ret
    def _get_copy_paste_sample(self):
        """Get a random sample from the copy-paste database"""
        if not self.copy_paste_enabled:
            return None, None
            
        #try:
        env = self._get_env()
        if env is None:
            return None, None
            
        # Get database stats to know how many samples are available
        with env.begin(write=False) as txn:
            num_samples = pickle.loads(txn.get(b'length'))
            #num_samples = int(txn.get('num_samples'.encode()))
            if num_samples <= 0:
                return None, None
                
            # Choose a random sample
            idx = random.randint(0, num_samples - 1)
            data = pickle.loads(txn.get(f'{idx}'.encode()))
            
            # Extract image, mask and flow
            paste_image = data["image"].astype(np.float32)
            paste_mask = data["mask_gt"]
            
            
                
            return paste_image, paste_mask
        # except Exception as e:
        #     # Log error but continue without copy-paste
        #     logging.getLogger(__name__).warning(f"Error loading copy-paste sample: {e}")
        #     return None, None, None
            
    def _get_additional_samples(self, num_samples=3):
        """Get additional random samples for image stitching"""
        if not self.image_stitching_enabled or num_samples <= 0:
            return []
            
        additional_samples = []
        env = self._get_env()
        if env is None:
            return []
            
        try:
            # Get database stats to know how many samples are available
            with env.begin(write=False) as txn:
                num_total_samples = pickle.loads(txn.get(b'length'))
                if num_total_samples <= 0:
                    return []
                    
                # Choose random samples
                for _ in range(num_samples):
                    idx = random.randint(0, num_total_samples - 1)
                    data = pickle.loads(txn.get(f'{idx}'.encode()))
                    
                    # Extract image, mask and flow
                    image = data["image"].astype(np.float32)
                    mask = data["mask_gt"]
                    
                        
                    additional_samples.append((image, mask))
        except Exception as e:
            logging.getLogger(__name__).warning(f"Error loading additional samples: {e}")
            
        return additional_samples
    
    #@line_profiler.profile
    def __call__(self, dataset_dict):
        """
        Args:
            dataset_dict (dict): Metadata of one image, in Detectron2 Dataset format.

        Returns:
            dict: a format that builtin models in detectron2 accept
        """
        # time0 = time.time()
        dataset_dict = copy.deepcopy(dataset_dict)  # it will be modified by code below
        #image = d2utils.read_image(dataset_dict["file_name"], format=self.img_format)

        with self._get_env(dataset_dict).begin(write=False) as txn:
            data = pickle.loads(txn.get(f'{dataset_dict["idx"]}'.encode()))
        
        dataset_dict["original_image"] = data["image"].copy()
        image = percentile_normalize(data["image"].astype(np.float32))
        agglomeration_gt = data["mask_gt"]
        multi_mask_gt = data.get('multi_mask_gt', None) # 兼容老版本lmdb
        

        # Get copy-paste sample if enabled
        paste_image, paste_mask = self._get_copy_paste_sample() if self.copy_paste_enabled else (None, None)
        
        # Get additional samples for image stitching if enabled
        additional_samples = self._get_additional_samples(self.stitching_samples) if self.image_stitching_enabled else []

        # aug_input = T.AugInput(image, sem_seg=mask_gt)
        # aug_input, transforms = T.apply_transform_gens(self.tfm_gens, aug_input)
        # image = aug_input.image
        # if mask_gt is not None:
        #     mask_gt = aug_input.sem_seg
        # time2 = time.time()
        if self.is_train:
            for aug in self.tfm_gens:
                if isinstance(aug, CopyPasteTransform) and paste_image is not None:
                    image, agglomeration_gt,_ = aug.apply_image_mask_flow_pair(
                        image, agglomeration_gt,None,  
                        paste_image=paste_image, 
                        paste_mask=paste_mask, 
                        paste_flow=None,
                        
                    )
                elif isinstance(aug, ImageStitchingTransform) and len(additional_samples) > 0:
                    image, agglomeration_gt,_ = aug.apply_image_mask_flow_pair(
                        image, agglomeration_gt,None,
                        additional_samples=additional_samples
                    )
                else:
                    image, agglomeration_gt,_ = aug.apply_image_mask_flow_pair(image, agglomeration_gt,None)

        # time3 = time.time()
        image = np.ascontiguousarray(image.transpose(2, 0, 1))
        if agglomeration_gt is not None:
            agglomeration_gt =  agglomeration_gt[None, ...]

        pad_info = None
        
        if self.is_train and self.size_divisibility > 0:
            image, ysub_img, xsub_img = pad_image_ND(image, div=self.size_divisibility, extra=0)
            if agglomeration_gt is not None:
                agglomeration_gt, _, _ = pad_image_ND(agglomeration_gt, div=self.size_divisibility, extra=0)

            pad_info = {
                "y0": int(ysub_img[0]),
                "x0": int(xsub_img[0]),
                "h": int(len(ysub_img)),
                "w": int(len(xsub_img)),
            }
            
        # time4 = time.time()
        # Pytorch's dataloader is efficient on torch.Tensor due to shared-memory,
        # but not efficient on large generic data structures due to the use of pickle & mp.Queue.
        # Therefore it's important to use torch.Tensor.
        dataset_dict["image"] = torch.Tensor(image)
        if pad_info is not None:
            dataset_dict["pad_info"] = pad_info
        if agglomeration_gt is not None:
            dataset_dict["agglomeration_gt"] = torch.Tensor(agglomeration_gt.astype(np.int32))
        
        if not self.is_train and multi_mask_gt is not None:
            dataset_dict["multi_mask_gt"] = torch.Tensor(multi_mask_gt.astype(np.int32))
        dataset_dict["width"] = image.shape[-1]
        dataset_dict["height"] = image.shape[-2]
        dataset_dict["file_name"] = data["file_name"]

        if self.get_multi_scale_masks:
            dataset_dict["multi_scale_masks"] = self._get_multi_scale_masks(agglomeration_gt)
        
        # time6 = time.time()

        # print(f"copy:{time1-time0:.4f}s, load:{time2-time1:.4f}s, aug:{time3-time2:.4f}s, pad:{time4-time3:.4f}s, to_tensor:{time6-time4:.4f}s")
        return dataset_dict
    
    def _get_multi_scale_masks(self, mask_gt,  scales=[1, 4, 16], diam_ranges=[(0, 99999), (16, 999999), (64, 99999)]):
        masks = []
        
        for scale, diam_range in zip(scales, diam_ranges):
            mask, _ = get_masks_around_median_diameter(mask_gt, diam_range)
            mask = mask.transpose(1, 2, 0)
            mask = cv2.resize(mask, (mask_gt.shape[2] // scale, mask_gt.shape[1] // scale), interpolation=cv2.INTER_NEAREST)
            mask = mask[None, ...]
            #mask = mask.transpose(2, 0, 1)
            masks.append(torch.Tensor(mask.astype(int)))
            
        return masks