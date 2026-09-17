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
from datasets.utils.datautils import get_masks_around_random_diameter, get_masks_around_median_diameter, get_masks_around_specified_diameter
from models.utils.cellpose_tools.transforms import pad_image_ND
import lmdb
import pickle
from datasets.utils.datautils import flow_to_angle_bins
import albumentations as A
from .utils import percentile_normalize, CopyPasteTransform, ImageStitchingTransform
# CopyPasteTransform and ImageStitchingTransform are not adapted for patchSAM, disabled by default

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
        self.pre_crop = False
        self.A_transform = self.get_albumentations_transform()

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

    def apply_image_mask_flow_pair(self, image, mask, multi_mask_gt, flow, overlap_free_flow):

        if self.pre_crop:
            fixed_size_crop = FixedSizeCrop((896, 896), pad=False)
            crop = fixed_size_crop.get_transform(image=image)
            image = crop.apply_image(image)
            mask = crop.apply_image(mask)
            multi_mask_gt = crop.apply_image(multi_mask_gt) if multi_mask_gt is not None else None
            flow = crop.apply_image(flow.transpose(1, 2, 0)).transpose(2, 0, 1)
            overlap_free_flow = crop.apply_image(overlap_free_flow.transpose(1, 2, 0)).transpose(2, 0, 1) if overlap_free_flow is not None else None

        if self.mode == 'median':
            mask, diameter = get_masks_around_median_diameter(mask, self.filter_diameter_range)
        elif self.mode == 'random':
            mask, diameter = get_masks_around_random_diameter(mask, self.filter_diameter_range)
        else:
            raise ValueError(f"Invalid diameter selection mode: {self.mode}")
        if multi_mask_gt is not None:
            multi_mask_gt, diameter = get_masks_around_specified_diameter(multi_mask_gt, diameter, self.filter_diameter_range, self.mode)
        if diameter < 5:
            diameter = 5
        
        Ly, Lx = image.shape[:2]
        if self.do_rescale and diameter > 0:
            scale = (1 - self.rescale_range / 2) + self.rescale_range * np.random.rand()
            # if diameter > 1:
            #     scale *= self.diam_target / diameter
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
            if multi_mask_gt is not None:
                multi_mask_gt = multi_mask_gt[..., ::-1, :]
            if flow is not None:
                flow = flow[..., ::-1] # [cn, h, w]
                flow[-1] = - flow[-1] # [y_flow, x_flow] -> [y_flow, -x_flow]
            if overlap_free_flow is not None:
                overlap_free_flow = overlap_free_flow[..., ::-1]
                overlap_free_flow[-1] = - overlap_free_flow[-1]
        
        image = cv2.warpAffine(image, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_LINEAR) # left top crop？
        mask = cv2.warpAffine(mask, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_NEAREST) 
        if multi_mask_gt is not None:
            multi_mask_gt = cv2.warpAffine(multi_mask_gt, M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_NEAREST)
        if flow is not None:
            new_flow = np.zeros((flow.shape[0], self.crop_size[0], self.crop_size[1]), dtype=np.float32)
            for i in range(flow.shape[0]):
                new_flow[i] = cv2.warpAffine(flow[i], M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_LINEAR)
            v1 = new_flow[-1].copy()
            v2 = new_flow[-2].copy()
            new_flow[-2] = (-v1 * np.sin(-theta) + v2 * np.cos(-theta))
            new_flow[-1] = (v1 * np.cos(-theta) + v2 * np.sin(-theta))
            flow = new_flow
        if overlap_free_flow is not None:
            new_overlap_free_flow = np.zeros((overlap_free_flow.shape[0], self.crop_size[0], self.crop_size[1]), dtype=np.float32)
            for i in range(overlap_free_flow.shape[0]):
                new_overlap_free_flow[i] = cv2.warpAffine(overlap_free_flow[i], M, (self.crop_size[1], self.crop_size[0]), flags=cv2.INTER_LINEAR)
            v1 = new_overlap_free_flow[-1].copy()
            v2 = new_overlap_free_flow[-2].copy()
            new_overlap_free_flow[-2] = (-v1 * np.sin(-theta) + v2 * np.cos(-theta))
            new_overlap_free_flow[-1] = (v1 * np.cos(-theta) + v2 * np.sin(-theta))
            overlap_free_flow = new_overlap_free_flow
        image = self.A_transform(image=image)["image"]
        
        return image, mask, multi_mask_gt, flow, overlap_free_flow

class SEMScenarioLMDBPatchSAMMapper:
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
        get_multi_scale_masks,
        get_bin_flows=True,
        copy_paste_enabled=False,
        image_stitching_enabled=False,
        stitching_samples=3,
        use_multi_mask_gt=True,
    ):
        """
        NOTE: this interface is experimental.
        Args:
            is_train: for training or inference
            augmentations: a list of augmentations or deterministic transforms to apply
            image_format: an image format supported by :func:`detection_utils.read_image`.
            ignore_label: the label that is ignored to evaluation
            size_divisibility: pad image size to be divisible by this value
            get_multi_scale_masks: whether to generate multi-scale masks
            get_bin_flows: whether to generate binned flows
            copy_paste_enabled: whether to enable copy-paste augmentation
            image_stitching_enabled: whether to enable image stitching augmentation
            stitching_samples: number of additional samples to fetch for stitching
        """
        self.is_train = is_train
        self.tfm_gens = augmentations
        self.img_format = image_format
        self.ignore_label = ignore_label
        self.size_divisibility = size_divisibility
        self.get_multi_scale_masks = get_multi_scale_masks
        self.get_bin_flows = get_bin_flows
        self.env = None
        self.copy_paste_enabled = copy_paste_enabled
        self.image_stitching_enabled = image_stitching_enabled
        self.stitching_samples = stitching_samples
        self.use_multi_mask_gt = use_multi_mask_gt

        logger = logging.getLogger(__name__)
        self.logger = logger
        mode = "training" if is_train else "inference"
        if is_train:
            logger.info(f"[{self.__class__.__name__}] Augmentations used in {mode}: {augmentations}")
            if copy_paste_enabled:
                logger.info(f"[{self.__class__.__name__}] Copy-Paste augmentation enabled with db")
            if image_stitching_enabled:
                logger.info(f"[{self.__class__.__name__}] Image Stitching augmentation enabled")

    @classmethod
    def from_config(cls, cfg, is_train=True, dataset_name='no'):
        cfg_input = cfg['SEM_SCENARIO']['INPUT']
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

    def _get_env(self, dataset_dict=None):
        if self.env is None:
            if dataset_dict is None:
                raise ValueError("Cannot find lmdb path from dataset_dict")
            self.env = lmdb.open(
                str(dataset_dict["lmdb_path"]), 
                #map_size=min(self.max_map_size * 1024 * 1024 * 1024, db_size),
                readonly=True, 
                lock=False,
            )
        return self.env
        
    def _get_copy_paste_sample(self):
        """Get a random sample from the copy-paste database"""
        if not self.copy_paste_enabled:
            return None, None, None
            
        #try:
        env = self._get_env()
        if env is None:
            return None, None, None
            
        # Get database stats to know how many samples are available
        with env.begin(write=False) as txn:
            num_samples = pickle.loads(txn.get(b'length'))
            #num_samples = int(txn.get('num_samples'.encode()))
            if num_samples <= 0:
                return None, None, None
                
            # Choose a random sample
            idx = random.randint(0, num_samples - 1)
            data = pickle.loads(txn.get(f'{idx}'.encode()))
            
            # Extract image, mask and flow
            paste_image = data["image"].astype(np.float32)
            paste_mask = data["mask_gt"]
            paste_flow = data.get("flow_gt", None)
            if paste_flow is not None:
                paste_flow = paste_flow.astype(np.float32)
                
            return paste_image, paste_mask, paste_flow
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
                    flow = data.get("flow_gt", None)
                    if flow is not None:
                        flow = flow.astype(np.float32)
                        
                    additional_samples.append((image, mask, flow))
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
        mask_gt = data["mask_gt"]
        multi_mask_gt = data.get('multi_mask_gt', None) # 兼容老版本lmdb
        flow_gt = data["flow_gt"].astype(np.float32)
        overlap_free_flow_gt = data.get("overlap_free_flow_gt", None)
        if overlap_free_flow_gt is not None:
            overlap_free_flow_gt = overlap_free_flow_gt.astype(np.float32)

        # Get copy-paste sample if enabled
        paste_image, paste_mask, paste_flow = self._get_copy_paste_sample() if self.copy_paste_enabled else (None, None, None)
        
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
                    image, mask_gt, flow_gt = aug.apply_image_mask_flow_pair(
                        image, mask_gt, flow_gt, 
                        paste_image=paste_image, 
                        paste_mask=paste_mask, 
                        paste_flow=paste_flow
                    )
                elif isinstance(aug, ImageStitchingTransform) and len(additional_samples) > 0:
                    image, mask_gt, flow_gt = aug.apply_image_mask_flow_pair(
                        image, mask_gt, flow_gt,
                        additional_samples=additional_samples
                    )
                else:
                    image, mask_gt, multi_mask_gt, flow_gt, overlap_free_flow_gt = aug.apply_image_mask_flow_pair(image, mask_gt, multi_mask_gt, flow_gt, overlap_free_flow_gt)

        # time3 = time.time()
        image = np.ascontiguousarray(image.transpose(2, 0, 1))
        if mask_gt is not None:
            mask_gt =  mask_gt[None, ...]
        if multi_mask_gt is not None:
            if len(multi_mask_gt.shape) == 2:
                multi_mask_gt = multi_mask_gt[None, ...]
            elif len(multi_mask_gt.shape) == 3:
                multi_mask_gt = np.ascontiguousarray(multi_mask_gt.transpose(2, 0, 1))

        pad_info = None

        if self.is_train and self.size_divisibility > 0:
            image, ysub_img, xsub_img = pad_image_ND(image, div=self.size_divisibility, extra=0)
            if mask_gt is not None:
                mask_gt, _, _ = pad_image_ND(mask_gt, div=self.size_divisibility, extra=0)
            if multi_mask_gt is not None:
                multi_mask_gt, _, _ = pad_image_ND(multi_mask_gt, div=self.size_divisibility, extra=0)
            if flow_gt is not None:
                flow_gt, _, _ = pad_image_ND(flow_gt, div=self.size_divisibility, extra=0)
            if overlap_free_flow_gt is not None:
                overlap_free_flow_gt, _, _ = pad_image_ND(overlap_free_flow_gt, div=self.size_divisibility, extra=0)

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
        if mask_gt is not None:
            dataset_dict["mask_gt"] = torch.Tensor(mask_gt.astype(np.int32))
        if flow_gt is not None:
            dataset_dict["flow_gt"] = torch.Tensor(flow_gt)
        if overlap_free_flow_gt is not None:
            dataset_dict["overlap_free_flow_gt"] = torch.Tensor(overlap_free_flow_gt)
        if (self.use_multi_mask_gt or not self.is_train) and multi_mask_gt is not None:
            dataset_dict["multi_mask_gt"] = torch.Tensor(multi_mask_gt.astype(np.int32)).permute(1, 2, 0)
        dataset_dict["width"] = image.shape[-1]
        dataset_dict["height"] = image.shape[-2]
        dataset_dict["file_name"] = data["file_name"]

        if self.get_multi_scale_masks:
            dataset_dict["multi_scale_masks"], dataset_dict["multi_scale_flows"] = self._get_multi_scale_masks(mask_gt, flow_gt)
        if self.get_bin_flows:
            dataset_dict["bin_flows"] =  torch.Tensor(flow_to_angle_bins(flow_gt, onehot=False))
        # time6 = time.time()

        # print(f"copy:{time1-time0:.4f}s, load:{time2-time1:.4f}s, aug:{time3-time2:.4f}s, pad:{time4-time3:.4f}s, to_tensor:{time6-time4:.4f}s")
        return dataset_dict
    
    def _get_multi_scale_masks(self, mask_gt, flow_gt, scales=[1, 4, 16], diam_ranges=[(0, 99999), (16, 999999), (64, 99999)]):
        masks = []
        flows = []
        flow_gt = flow_gt.transpose(1, 2, 0)
        for scale, diam_range in zip(scales, diam_ranges):
            mask, _ = get_masks_around_median_diameter(mask_gt, diam_range)
            mask = mask.transpose(1, 2, 0)
            mask = cv2.resize(mask, (mask_gt.shape[2] // scale, mask_gt.shape[1] // scale), interpolation=cv2.INTER_NEAREST)
            mask = mask[None, ...]
            #mask = mask.transpose(2, 0, 1)
            masks.append(torch.Tensor(mask.astype(int)))
            flow = cv2.resize(flow_gt, (mask_gt.shape[2] // scale, mask_gt.shape[1] // scale), interpolation=cv2.INTER_LINEAR)
            flow = flow.transpose(2, 0, 1)
            flow = flow * (mask > 0.5)
            flows.append(torch.Tensor(flow.astype(float)))
        return masks, flows
    
    def _get_flow_prompt_from_2points(self, canvas, point_head, point_tail):
        # canvas: [2, h, w]
        # point_head: [2] (x1, y1)
        # point_tail: [2] (x2, y2)
        # return: [2, h, w]
        norm_x, norm_y = point_head[0] - point_tail[0], point_head[1] - point_tail[1]
        norm_x = norm_x / (np.sqrt(norm_x**2 + norm_y**2) + 1e-6)
        norm_y = norm_y / (np.sqrt(norm_x**2 + norm_y**2) + 1e-6)
        line_mask = np.zeros((canvas.shape[1], canvas.shape[2]), dtype=np.float32)
        cv2.line(line_mask, point_head, point_tail, 1, 1)
        canvas[0] = canvas[0] * (1-line_mask) + norm_x * line_mask
        canvas[1] = canvas[1] * (1-line_mask) + norm_y * line_mask
        return canvas

    def close(self):
        """Explicitly close the LMDB environment to release memory."""
        if self.env is not None:
            self.env.close()
            self.env = None
            self.logger.info("LMDB environment closed and memory released.")

if __name__ == "__main__":
    import line_profiler
    lp = line_profiler.LineProfiler(SEMScenarioLMDBPatchSAMMapper.__call__)
    from datasets.build import build_train_dataloader
    from detectron2.config import get_cfg, LazyConfig
    cfg = get_cfg()
    cfg = LazyConfig.load("./configs/dptneck_patchSAM_config.yaml")
    dataloader = build_train_dataloader(cfg)
    lp.enable()
    for i, data in enumerate(dataloader): 
        if i >10:
            break
    lp.disable()
    lp.print_stats()