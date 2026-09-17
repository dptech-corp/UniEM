from .registry import register_postprocessor
import torch
@register_postprocessor
def get_flow2mask_postprocessor(config):
    return Agglomerate_Postprocessor(config)

import numpy as np
import cv2


def generate_dual_instance_masks(mask_agglomeration, mask_instance, overlap_threshold=0.5):
    # --- 1. 基础数据准备 ---
    mask_clump_bin = (mask_agglomeration > 0).astype(np.uint8)
    max_id = np.max(mask_instance)
    # 边界情况处理：如果没有实例
    if max_id == 0:
        num_labels, clump_inst = cv2.connectedComponents(mask_clump_bin, connectivity=8)
        return clump_inst, np.zeros_like(mask_instance)
    # --- 2. 计算重叠率 ---
    instance_areas = np.bincount(mask_instance.flatten(), minlength=max_id+1)
    intersection_mask = mask_instance.copy()
    intersection_mask[mask_clump_bin == 0] = 0 
    intersection_areas = np.bincount(intersection_mask.flatten(), minlength=max_id+1)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratios = intersection_areas / instance_areas
        ratios = np.nan_to_num(ratios)
    # 筛选出“普通颗粒”的 ID
    independent_ids = np.where(ratios < overlap_threshold)[0]
    independent_ids = independent_ids[independent_ids > 0] # 去掉背景
    # 找到所有属于普通颗粒的像素位置 
    is_independent_pixel = np.isin(mask_instance, independent_ids)
    clean_instance_mask = np.zeros_like(mask_instance, dtype=mask_instance.dtype)
    # 保留原始 ID
    clean_instance_mask[is_independent_pixel] = mask_instance[is_independent_pixel]
    clean_clump_bin = mask_clump_bin.copy()
    # 凡是普通颗粒存在的地方，团聚 mask置 0
    clean_clump_bin[is_independent_pixel] = 0 
    # 连通域分析，从语义分割转实例分割，生成实例 ID
    num_labels, agglomeration_instance_mask = cv2.connectedComponents(clean_clump_bin, connectivity=8)
    return agglomeration_instance_mask, clean_instance_mask

class Agglomerate_Postprocessor:
    def __init__(self, config, **kwargs):
        self.config = config
        self.kwargs = kwargs
    def __call__(self, input_dict, results_dict, device):
        raw_mask_a = results_dict['agglomeration_head']['agglomeration_head_prob_mask']
        raw_mask_b = results_dict['flow2mask']['instance_mask']
        if raw_mask_a is not None and raw_mask_b is not None:
            if isinstance(raw_mask_a, torch.Tensor):
                mask_a_np = raw_mask_a.detach().cpu().numpy().squeeze()
            else:
                mask_a_np = raw_mask_a # 已经是 numpy

            if isinstance(raw_mask_b, torch.Tensor):
                mask_b_np = raw_mask_b.detach().cpu().numpy().squeeze()
            else:
                mask_b_np = raw_mask_b
          
            agglomerate_inst, clean_inst = generate_dual_instance_masks(mask_a_np, mask_b_np)

            # 4. 返回两个独立的 Mask
            return {
                'agglomerate': {
                    'agglomerate_instance_mask': agglomerate_inst,  # 团聚态实例图
                    'clean_instance_mask': clean_inst   # 普通颗粒实例图
                }
            }

        