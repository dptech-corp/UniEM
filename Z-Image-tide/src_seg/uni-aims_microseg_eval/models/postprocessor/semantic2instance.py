import numpy as np
from .registry import register_postprocessor
import cv2

class Semantic2Instance_Postprocessor:
    """
    通用的语义mask转实例分割结果后处理器，通过连通区域分析将二值mask转换为实例标签
    支持处理多个head，可以从prob_pred或已有的mask开始处理
    配置示例:
        SEMANTIC2INSTANCE:
          PRECURSOR: [particle_head]  # 或 [prob2mask] 等已生成语义mask的后处理器
          THRESHOLD: [0.5, 0.5]  # 可选，如果precursor是head且有prob_pred时需要
          MIN_SIZE: 15  # 可选，最小连通域大小，默认15
          KEEP_MAIN_PARTICLE: true  # 默认为false，保留所有连通域；如果为true，则保留面积最大连通域作为主颗粒
    """
    def __init__(self, config, **kwargs):
        self.config = config
        self.kwargs = kwargs
        
        # 处理PRECURSOR：转换为Python列表
        precursor = config['PRECURSOR']
        if hasattr(precursor, '__iter__') and not isinstance(precursor, (str, bytes)):
            self.precursor_list = list(precursor)
        else:
            self.precursor_list = [precursor]
        
        # 处理THRESHOLD：转换为Python列表（可选）
        threshold = config.get('THRESHOLD', None)
        if threshold is not None:
            if hasattr(threshold, '__iter__') and not isinstance(threshold, (str, bytes)):
                threshold_list = list(threshold)
                if len(threshold_list) == 1 and len(self.precursor_list) > 1:
                    self.threshold = [float(threshold_list[0])] * len(self.precursor_list)
                else:
                    self.threshold = [float(t) for t in threshold_list]
            else:
                self.threshold = [float(threshold)] * len(self.precursor_list)
            
            # 验证THRESHOLD列表长度是否匹配
            if len(self.threshold) != len(self.precursor_list):
                raise ValueError(
                    f"the length of THRESHOLD({len(self.threshold)}) must match the length of PRECURSOR({len(self.precursor_list)})"
                )
        else:
            self.threshold = [None] * len(self.precursor_list)
        
        # 处理MIN_SIZE：最小连通域大小
        self.min_size = config.get('MIN_SIZE', 15)
        self.keep_main_particle = config['KEEP_MAIN_PARTICLE']

    def __call__(self, input_dict, results_dict, device):
        """
        对每个precursor进行处理，将语义mask转换为实例分割结果
        支持两种输入：
        1. 如果precursor有prob_pred，先阈值化生成二值mask
        2. 如果precursor已有mask（如从prob2mask来的），直接使用
        """
        final_output_dict = {}
        
        for head_name, threshold in zip(self.precursor_list, self.threshold):
            if head_name not in results_dict:
                raise ValueError(f"Precursor '{head_name}' not found in results_dict")
            
            # 尝试获取mask（可能来自其他后处理器）
            mask = None
            
            # 优先查找已有的mask（可能是从prob2mask等后处理器来的）
            for key in results_dict[head_name].keys():
                if 'prob_mask' in key.lower():
                    mask = results_dict[head_name][key]
                    break
            
            # 如果没有找到mask，尝试从prob_pred生成
            if mask is None:
                if 'prob_pred' not in results_dict[head_name]:
                    raise ValueError(
                        f"Precursor '{head_name}' does not have 'prob_pred' key and no mask found. "
                        f"Available keys: {list(results_dict[head_name].keys())}"
                    )
                
                if threshold is None:
                    raise ValueError(
                        f"THRESHOLD is required when processing prob_pred from '{head_name}'"
                    )
                
                # 从prob_pred生成二值mask
                prob_map_logits_numpy = results_dict[head_name]['prob_pred']
                prob_map_logits_numpy_2d = prob_map_logits_numpy.squeeze()
                prob_map_logits_numpy_2d = prob_map_logits_numpy_2d.clip(min=-5, max=5)
                prob_map_numpy_2d = 1 / (1 + np.exp(-prob_map_logits_numpy_2d))
                mask = (prob_map_numpy_2d > float(threshold)).astype(np.uint8)
            
            # 确保mask是2D的uint8类型
            mask = mask.squeeze().astype(np.uint8)
            
            # 调用mask2item将二值mask转换为实例分割结果
            instance_mask = self.semantic2instance(mask)
            
            # 将结果添加到输出字典中
            if head_name not in final_output_dict:
                final_output_dict[head_name] = {}
            final_output_dict[head_name][f'{head_name}_instance_mask'] = instance_mask
        
        return final_output_dict

    def semantic2instance(self, mask):
        """
        通过连通性分析将语义mask转换为实例分割结果，去除小连通域
        
        Args:
            mask: 二值mask (uint8), 0表示背景，非0表示前景
        
        Returns:
            labels: 实例标签mask (int32), 0表示背景，1,2,3...表示不同的实例
        """
        # 确保mask是二值的
        binary_mask = (mask > 0).astype(np.uint8)
        
        # 连通域分析
        num_labels, labels = cv2.connectedComponents(binary_mask)
        labels = labels.astype(np.int32)  # 0表示背景，1..num_labels-1表示不同实例
        
        if self.keep_main_particle:
            # 找到面积最大的连通域
            max_area = 0
            max_label = 0
            for label_id in range(1, num_labels):
                area = np.sum(labels == label_id)
                if area > max_area:
                    max_area = area
                    max_label = label_id

            # 只保留最大连通域，其余设为 0
            # 注意：cv2.connectedComponents 的输入必须是 8-bit 单通道图像
            binary_main = (labels == max_label).astype(np.uint8)
            _, labels_new = cv2.connectedComponents(binary_main)
            labels = labels_new.astype(np.int32)
            return labels
        
        # 去除小连通域，如果所有区域都小于min_size，则返回原mask
        elif self.min_size > 0 and num_labels > 1:
            all_small = True
            labels_to_remove = []
            
            # 一次遍历：检查是否all_small，同时记录需要过滤的区域
            for label_id in range(1, num_labels):
                area = np.sum(labels == label_id)
                if area < self.min_size:
                    labels_to_remove.append(label_id)
                else:
                    all_small = False
            
            # 如果所有区域都小于min_size，返回原mask（保留所有小区域）
            if all_small:
                return labels
            
            # 否则，过滤掉小于min_size的区域
            for label_id in labels_to_remove:
                labels[labels == label_id] = 0
        
        # 重新编号，确保标签连续（1, 2, 3, ...）
        # 使用连通域分析重新编号
        binary_mask_after_filter = (labels > 0).astype(np.uint8)
        _, labels_new = cv2.connectedComponents(binary_mask_after_filter)
        labels = labels_new.astype(np.int32)  # 0表示背景，1..num_labels_new-1表示不同实例
        
        return labels


@register_postprocessor
def get_semantic2instance_postprocessor(config):
    """注册mask2item后处理器"""
    return Semantic2Instance_Postprocessor(config)