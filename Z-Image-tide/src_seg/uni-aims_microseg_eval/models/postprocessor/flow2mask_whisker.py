from .registry import register_postprocessor
from ..utils.cellpose_tools import transforms
from ..utils import dynamics, dynamics_skl
import numpy as np
import cv2
@register_postprocessor
def get_flow2mask_postprocessor(config):
    return Flow2Mask_Whisker_Postprocessor(config)
    


class Flow2Mask_Whisker_Postprocessor:
    def __init__(self, config, **kwargs):
        # super(Flow2Mask_Postprocessor, self).__init__()
        self.config = config
        self.kwargs = kwargs
        self.flow_type = self.config.get('TYPE', 'cellpose')

    def __call__(self, input_dict, results_dict, device):
        filtered_dict = {}
        for key, value in results_dict.items():
            if key in self.config['PRECURSOR']:
                filtered_dict.update(value) 
        
        mask = self.run_flow2mask(filtered_dict['flow_pred'], filtered_dict['prob_pred'], input_dict['image'].shape[1:3], device)
        
        return {'flow2mask_whisker': {'instance_mask': mask}}
    
    def _filter_masks(self, masks, top_k=25, weights=(0.3, 0.4, 0.3)):
        """
        内部筛选函数：筛选出靠近中心、像长方形且面积大的 Top K 实例
        """
        instance_ids = np.unique(masks)
        instance_ids = instance_ids[instance_ids != 0]
        
        if len(instance_ids) <= top_k:
            return masks, instance_ids

        h, w = masks.shape
        center_y, center_x = h / 2, w / 2
        max_dist = np.sqrt(center_y**2 + center_x**2)

        scores = []
        
        for uid in instance_ids:
            binary_mask = (masks == uid).astype(np.uint8)
            area = np.sum(binary_mask)
            
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours: continue
            cnt = contours[0]
            
            # 1. 距离分数
            M = cv2.moments(cnt)
            if M["m00"] == 0: continue
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            dist = np.sqrt((cX - center_x)**2 + (cY - center_y)**2)
            
            # 2. 长方形度分数
            rect = cv2.minAreaRect(cnt)
            box_area = rect[1][0] * rect[1][1]
            rectangularity = area / box_area if box_area > 0 else 0
                
            scores.append({'id': uid, 'area': area, 'dist': dist, 'rect': rectangularity})
        
        if not scores: return np.zeros_like(masks), []

        # 归一化处理
        areas = np.array([s['area'] for s in scores])
        dists = np.array([s['dist'] for s in scores])
        rects = np.array([s['rect'] for s in scores])
        
        norm_area = (areas - areas.min()) / (areas.max() - areas.min() + 1e-5)
        norm_dist = 1 - (dists / max_dist) # 距离越小分越高
        norm_rect = rects 
        
        # 综合评分
        w_dist, w_rect, w_area = weights
        final_scores = (w_dist * norm_dist) + (w_rect * norm_rect) + (w_area * norm_area)
        
        # 筛选
        top_indices = np.argsort(final_scores)[::-1][:top_k]
        selected_ids = [scores[i]['id'] for i in top_indices]
        
        # 重建 Mask
        new_mask = np.zeros_like(masks)
        for new_id, uid in enumerate(selected_ids, start=1):
            new_mask[masks == uid] = new_id 
            
        
            
        return new_mask, selected_ids
    
    def run_flow2mask(self, flow_pred, prob_pred, image_shape, device):
        resample = self.config['RESAMPLE']
        niter = self.config['NITER']
        cellprob_threshold = self.config['CELLPROB_THRESHOLD']
        flow_threshold = self.config['FLOW_THRESHOLD']
        interp = self.config['INTERP']
        min_size = self.config['MIN_SIZE']

        flow = flow_pred
        prob = prob_pred
        if resample:
            # should be chan-last
            flow = transforms.resize_image(flow.transpose(1, 2, 0), image_shape[-2], image_shape[-1])
            prob = transforms.resize_image(prob.transpose(1, 2, 0), image_shape[-2], image_shape[-1])
            flow = flow.transpose(2, 0, 1)
            #prob = prob.transpose(2, 0, 1)
            #print(flow.shape, prob.shape, image_shape)
        resize = [image_shape[-2], image_shape[-1]] if (not resample) else None
        
        if self.flow_type == "cellpose":
            resize_and_compute_masks = dynamics.resize_and_compute_masks
        elif self.flow_type == "skeleton":
            resize_and_compute_masks = dynamics_skl.resize_and_compute_masks
        else:
            raise ValueError(f"Invalid flow type: {self.flow_type}")

        # should be chan-first
        outputs = resize_and_compute_masks(
            flow,
            prob,
            niter=niter,
            cellprob_threshold=cellprob_threshold,
            flow_threshold=flow_threshold,
            interp=interp,
            resize=resize,
            min_size=min_size,  # turn off for 3D stitching
            device=device)
        mask = outputs[0].squeeze()
       
        # p = outputs[1]
        if hasattr(mask, 'cpu'): mask = mask.cpu().numpy()
        if hasattr(mask, 'get'): mask = mask.get() # Handle CuPy if needed
        if not isinstance(mask, np.ndarray): mask = np.array(mask)

        # ==========================================
        # [新增步骤] 调用筛选函数
        # ==========================================
        # 权重设置: (距离权重, 形状权重, 面积权重) -> 可根据需求微调
        mask, _ = self._filter_masks(mask, top_k=25, weights=(0.5, 0.25, 0.25))

       

        return mask