from .registry import register_postprocessor
import torch
@register_postprocessor
def get_growth_direction_postprocessor(config):
    return Direction_Postprocessor(config)

import numpy as np
import cv2
import math

def process_masks(large_semantic_mask, small_instance_mask):
    # 1. 大颗粒处理
    num_large, labels_large = cv2.connectedComponents(large_semantic_mask.astype(np.uint8))
    
    # 2. 小颗粒 ID
    labels_small = small_instance_mask
    unique_ids = np.unique(labels_small)
    unique_ids = unique_ids[unique_ids > 0]

    # 3. 预计算大颗粒中心
    large_info = {}
    for j in range(1, num_large):
        m_b = (labels_large == j).astype(np.uint8)
        cnts, _ = cv2.findContours(m_b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            (xb, yb), _ = cv2.minEnclosingCircle(cnts[0])
            large_info[j] = np.array([xb, yb])

    angles_results = {}
    box_points_results = {}

    for s_id in unique_ids:
        s_id_int = int(s_id)
        mask_a = (labels_small == s_id).astype(np.uint8)
        
        # 计算外接矩形
        cnts_a, _ = cv2.findContours(mask_a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not cnts_a:
            # 只有当这个 ID 的像素完全消失时才会到这里（极罕见）
            angles_results[s_id_int] = -1.0
            box_points_results[s_id_int] = [] # 返回空列表总比 None 强
            continue

        # 计算矩形并存入字典
        rect = cv2.minAreaRect(cnts_a[0])
        box_points = cv2.boxPoints(rect)
        box_points_results[s_id_int] = np.int0(box_points).tolist()

        # 处理角度匹配 ---
        overlap = labels_large[mask_a > 0]
        non_zero_overlap = overlap[overlap > 0]
        
        # 如果没有交集，只记录角度为 -1
        if non_zero_overlap.size == 0:
            angles_results[s_id_int] = -1.0
            continue
            
        target_b_idx = np.bincount(non_zero_overlap).argmax()
        if target_b_idx not in large_info:
            angles_results[s_id_int] = -1.0
            continue

        # 计算 P, Q 和夹角
        P = large_info[target_b_idx]
        (xa, ya), (w, h), angle_deg = rect
        Q = np.array([xa, ya])

        theta = math.radians(angle_deg)
        v_L1 = np.array([math.cos(theta), math.sin(theta)]) if w > h else np.array([-math.sin(theta), math.cos(theta)])
        
        v_PQ = P - Q
        mag_PQ = np.linalg.norm(v_PQ)
        if mag_PQ < 1e-6:
            angles_results[s_id_int] = 0.0
        else:
            cos_val = np.clip(np.dot(v_PQ, v_L1) / (mag_PQ * np.linalg.norm(v_L1)), -1.0, 1.0)
            deg = math.degrees(math.acos(cos_val))
            angles_results[s_id_int] = deg if deg <= 90 else 180 - deg
            
    return {
        "angles": angles_results,
        "box_points": box_points_results
    }
class Direction_Postprocessor:
    def __init__(self, config, **kwargs):
        self.config = config
        self.kwargs = kwargs
    def __call__(self, input_dict, results_dict, device):
        output_dict = {}
        
        raw_mask_a = results_dict['particle_head']['particle_head_instance_mask']
        raw_mask_b = results_dict['flow2mask']['instance_mask']
        
        final_results = {
            "angles": {},
            "box_points": {}
        }
        if raw_mask_a is not None and raw_mask_b is not None:
           
            mask_a_np = raw_mask_a.cpu().numpy() if hasattr(raw_mask_a, 'cpu') else raw_mask_a
            mask_b_np = raw_mask_b.cpu().numpy() if hasattr(raw_mask_b, 'cpu') else raw_mask_b
            
            processed_result = process_masks(mask_a_np, mask_b_np)
            final_results["angles"] = processed_result["angles"]
            final_results["box_points"] = processed_result["box_points"]
        else:
            
            print(f"Warning: Direction_Postprocessor missed input! A exists: {raw_mask_a is not None}, B exists: {raw_mask_b is not None}")
        
        return {
            'growth_direction':final_results
        }

        