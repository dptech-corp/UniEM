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
from datasets.utils.datautils import flow_to_angle_bins
import lmdb
import pickle
import threading
import albumentations as A
import fastremap
# a timer wrapper for apply_image_mask_pair
from .utils import DiameterAffineTransform, CopyPasteTransform, ImageStitchingTransform

class SEMScenarioLMDBPromptMapper:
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

        logger = logging.getLogger(__name__)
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
        
    def _get_copy_paste_sample(self, scene_name=None):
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

            while scene_name is not None and scene_name == self._get_scene_from_path(data["file_name"]):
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
    
    @staticmethod
    def _get_scene_from_path(path):
        scene_name = path.split("/")[-4]
        return scene_name
    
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
        image = data["image"].astype(np.float32)
        mask_gt = data["mask_gt"]
        flow_gt = data["flow_gt"].astype(np.float32)
        scene_now = self._get_scene_from_path(data["file_name"])

        # Get copy-paste sample if enabled
        paste_image, paste_mask, paste_flow = self._get_copy_paste_sample(scene_now) if self.copy_paste_enabled else (None, None, None)
        
        # Get additional samples for image stitching if enabled
        additional_samples = self._get_additional_samples(self.stitching_samples) if self.image_stitching_enabled else []

        # aug_input = T.AugInput(image, sem_seg=mask_gt)
        # aug_input, transforms = T.apply_transform_gens(self.tfm_gens, aug_input)
        # image = aug_input.image
        # if mask_gt is not None:
        #     mask_gt = aug_input.sem_seg
        # time2 = time.time()
        index_group_copy_paste = None
        index_group_stitching = None
        if self.is_train:
            for aug in self.tfm_gens:
                if isinstance(aug, CopyPasteTransform):
                    if paste_image is not None:
                        image, mask_gt, flow_gt, index_group_copy_paste = aug.apply_image_mask_flow_pair(
                            image, mask_gt, flow_gt, 
                            paste_image=paste_image, 
                            paste_mask=paste_mask, 
                            paste_flow=paste_flow
                        )
                elif isinstance(aug, ImageStitchingTransform):
                    if len(additional_samples) > 0:
                        image, mask_gt, flow_gt, index_group_stitching = aug.apply_image_mask_flow_pair(
                            image, mask_gt, flow_gt,
                            additional_samples=additional_samples
                        )
                else:
                    image, mask_gt, flow_gt = aug.apply_image_mask_flow_pair(image, mask_gt, flow_gt)

        def merge_index_group(index_group_1, index_group_2):
            if not index_group_1:
                return index_group_2
            if not index_group_2:
                return index_group_1
            
            if index_group_1[0][1] >= index_group_2[-1][1]:
                index_group = index_group_2 + index_group_1[1:] 
            elif index_group_1[-1][1] <= index_group_2[0][1]:
                index_group = index_group_1 + index_group_2[1:]
            else:
                raise ValueError(f"Cannot merge index groups: {index_group_1} and {index_group_2}")
            return index_group
        
        
        index_group = [(0, np.max(mask_gt) + 5e4)] # 经过旋转后，mask_gt的max可能变小
        if index_group_copy_paste is not None:
            index_group = merge_index_group(index_group, index_group_copy_paste)
        if index_group_stitching is not None:
            index_group = merge_index_group(index_group, index_group_stitching)
        dataset_dict["index_group"] = index_group
        
        ### gen prompt ###
        dataset_dict["prompt"] = [None, None, None]
        prompt_ins_mask = mask_gt > 0

        #prompt_type = random.choice(["point", "box", "arrow"])
        prompt_type = random.choice(["none", "point", "box"])
        #prompt_type = random.choice(["box"])

        if prompt_type == "none":
            pass
        else:
            # sample pos and neg group
            shrink_mask = self._shrink_mask(mask_gt)
            pos_group_list, pos_id_list, neg_group_list, neg_id_list = self._sample_pos_neg_group(index_group, shrink_mask)

            if prompt_type == "point":
                prompt, pos_mask, prompt_ins_mask_point = self._gen_point_prompt(pos_group_list, pos_id_list, neg_group_list, neg_id_list, shrink_mask, mask_gt)
                dataset_dict["prompt"] = [prompt, None, None]
                prompt_ins_mask = prompt_ins_mask_point if prompt_ins_mask_point is not None else prompt_ins_mask
                #dataset_dict["prompt_ins_mask"] = torch.Tensor(prompt_ins_mask)
            elif prompt_type == "box":
                prompt, pos_mask, prompt_ins_mask_box = self._gen_box_prompt(pos_group_list, pos_id_list, neg_group_list, neg_id_list, shrink_mask, mask_gt)
                dataset_dict["prompt"] = [None, prompt, None]
                prompt_ins_mask = prompt_ins_mask_box if prompt_ins_mask_box is not None else prompt_ins_mask
                #dataset_dict["prompt_ins_mask"] = torch.Tensor(prompt_ins_mask)
            
            if pos_mask is not None:
                mask_gt *= (pos_mask > 0)
                flow_gt[0] *= (pos_mask > 0)
                flow_gt[1] *= (pos_mask > 0)

        #################
        
        # time3 = time.time()
        image = np.ascontiguousarray(image.transpose(2, 0, 1))
        if mask_gt is not None:
            mask_gt =  mask_gt[None, ...]
        if prompt_ins_mask is not None:
            prompt_ins_mask = prompt_ins_mask[None, ...]

        pad_info = None

        if self.is_train and self.size_divisibility > 0:
            image, ysub_img, xsub_img = pad_image_ND(image, div=self.size_divisibility, extra=0)
            if mask_gt is not None:
                mask_gt, _, _ = pad_image_ND(mask_gt, div=self.size_divisibility, extra=0)
            if flow_gt is not None:
                flow_gt, _, _ = pad_image_ND(flow_gt, div=self.size_divisibility, extra=0)
            if prompt_ins_mask is not None:
                prompt_ins_mask, _, _ = pad_image_ND(prompt_ins_mask, div=self.size_divisibility, extra=0)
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
        if prompt_ins_mask is not None:
            dataset_dict["prompt_ins_mask"] = torch.Tensor(prompt_ins_mask)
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
    
    def _shrink_mask(self, mask, iter=5): 
        size = (3, 3)
        shape = cv2.MORPH_RECT
        kernel = cv2.getStructuringElement(shape, size)
        assert mask.dtype == np.uint16 or mask.dtype == np.int32, f"mask {mask.dtype}"
        minfilter = cv2.erode(mask.astype(np.uint16), kernel, iterations=iter)
        maxfilter = cv2.dilate(mask.astype(np.uint16), kernel, iterations=iter)
        equal_regions = (minfilter == maxfilter)
        shrink_mask = (equal_regions) * mask 
        return shrink_mask

    def _sample_pos_neg_group(self, index_group, shrink_mask):
        MAX_POS_NUM = 10
        MAX_NEG_NUM = 5

        group_object_ids = []
        group_ids_has_object = []

        for gid, group in enumerate(index_group):
            group_mask = np.logical_and(shrink_mask > group[0], shrink_mask <= group[1])
            uq = fastremap.unique((shrink_mask * group_mask).astype(np.uint16))
            #print("unique:", uq)
            group_object_ids.append(uq[1:])
            if len(uq) > 1:
                group_ids_has_object.append(gid)
                
        if len(group_ids_has_object) == 0:
            return [], [], [], []
        
        # sample positive object
        rand_group_id = random.choice(group_ids_has_object)
        pos_group_list = index_group[rand_group_id]
        rand_size = min(len(group_object_ids[rand_group_id]), MAX_POS_NUM)
        rand_size = np.random.randint(1, rand_size + 1)

        pos_id_list = np.random.choice(group_object_ids[rand_group_id], size=rand_size, replace=False)
        if len(group_ids_has_object) == 1:
            return [pos_group_list], [pos_id_list], [], []
        
        neg_group_list = []
        neg_id_list = []
        for gid in group_ids_has_object:
            if gid == rand_group_id:
                continue

            rand_size = min(len(group_object_ids[gid]), MAX_NEG_NUM)
            rand_size = np.random.randint(0, rand_size + 1)
            neg_group_list.append(index_group[gid])
            neg_id_list.append(np.random.choice(group_object_ids[gid], size=rand_size, replace=False))
            
        return [pos_group_list], [pos_id_list], neg_group_list, neg_id_list

    def _gen_point_prompt(self, pos_group_list, pos_id_list, neg_group_list, neg_id_list, shrink_mask, mask_gt):
        if not pos_group_list:
            return None, None, None
        
        pos_mask = np.zeros_like(mask_gt)
        prompt_instance_mask = np.zeros_like(mask_gt)
        coord_list = []
        label_list = []
        for group, object_ids in zip(pos_group_list, pos_id_list):
            group_mask = np.logical_and(shrink_mask > group[0], shrink_mask <= group[1])
            pos_mask = np.logical_or(pos_mask, np.logical_and(mask_gt > group[0], mask_gt <= group[1]))
            for object_id in object_ids:
                prompt_instance_mask = np.logical_or(prompt_instance_mask, mask_gt == object_id)
                coordinates = np.where((shrink_mask * group_mask) == object_id)
                indices = np.random.choice(
                    coordinates[0].shape[0], size=1
                )
                coord_list.append([coordinates[0][indices][0], coordinates[1][indices][0]])
                label_list.append(1)

        if neg_group_list:
            for group, object_ids in zip(neg_group_list, neg_id_list):
                group_mask = np.logical_and(shrink_mask > group[0], shrink_mask <= group[1])
                for object_id in object_ids:
                    prompt_instance_mask = np.logical_or(prompt_instance_mask, mask_gt == object_id)
                    coordinates = np.where((shrink_mask * group_mask) == object_id)
                    indices = np.random.choice(
                        coordinates[0].shape[0], size=1
                    )
                    coord_list.append([coordinates[0][indices][0], coordinates[1][indices][0]])
                    label_list.append(0)      

        return (torch.Tensor(np.array(coord_list)).unsqueeze(0), torch.Tensor(np.array(label_list)).unsqueeze(0)), pos_mask, prompt_instance_mask


    def _gen_box_prompt(self, pos_group_list, pos_id_list, neg_group_list, neg_id_list, shrink_mask, mask_gt):
        if not pos_group_list:
            return None, None, None
        
        pos_mask = np.zeros_like(mask_gt)
        prompt_instance_mask = np.zeros_like(mask_gt)
        coord_list = []
        label_list = []
        for group, object_ids in zip(pos_group_list, pos_id_list):
            group_mask = np.logical_and(shrink_mask > group[0], shrink_mask <= group[1])
            pos_mask = np.logical_or(pos_mask, np.logical_and(mask_gt > group[0], mask_gt <= group[1]))
            for object_id in object_ids:
                prompt_instance_mask = np.logical_or(prompt_instance_mask, mask_gt == object_id)
                coordinates = np.where((shrink_mask * group_mask) == object_id)
                min_y, min_x, max_y, max_x = np.min(coordinates[0]), np.min(coordinates[1]), np.max(coordinates[0]), np.max(coordinates[1])
                # Add 10% noise to the box coordinates

                noise_scale = 0.1
                width = max_x - min_x
                height = max_y - min_y
                min_x += np.random.uniform(-width * noise_scale, width * noise_scale)
                min_y += np.random.uniform(-height * noise_scale, height * noise_scale)
                max_x += np.random.uniform(-width * noise_scale, width * noise_scale)
                max_y += np.random.uniform(-height * noise_scale, height * noise_scale)

                coord_list.append([min_x, min_y, max_x, max_y])
                label_list.append(1)

        if neg_group_list:
            for group, object_ids in zip(neg_group_list, neg_id_list):
                group_mask = np.logical_and(shrink_mask > group[0], shrink_mask <= group[1])
                for object_id in object_ids:
                    prompt_instance_mask = np.logical_or(prompt_instance_mask, mask_gt == object_id)
                    coordinates = np.where((shrink_mask * group_mask) == object_id)
                    min_y, min_x, max_y, max_x = np.min(coordinates[0]), np.min(coordinates[1]), np.max(coordinates[0]), np.max(coordinates[1])

                    noise_scale = 0.1
                    width = max_x - min_x
                    height = max_y - min_y
                    min_x += np.random.uniform(-width * noise_scale, width * noise_scale)
                    min_y += np.random.uniform(-height * noise_scale, height * noise_scale)
                    max_x += np.random.uniform(-width * noise_scale, width * noise_scale)
                    max_y += np.random.uniform(-height * noise_scale, height * noise_scale)

                    coord_list.append([min_x, min_y, max_x, max_y])
                    label_list.append(0)
                      
        return (torch.Tensor(np.array(coord_list)).unsqueeze(0), torch.Tensor(np.array(label_list)).unsqueeze(0)), pos_mask, prompt_instance_mask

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
    
    def __del__(self):
        if self.env is not None:
            self.env.close()
            self.env = None