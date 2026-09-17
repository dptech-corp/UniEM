import numpy as np
from .registry import register_postprocessor

class Prob2Mask_Postprocessor:
    """
    通用的概率图转mask后处理器，支持处理多个head
    配置示例:
        PROB2MASK:
          PRECURSOR: [pore_head, particle_head]
          THRESHOLD: [0.5, 0.5]  # 可以是列表（对应每个head）或单个值（应用到所有head）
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
        
        # 处理THRESHOLD：转换为Python列表
        threshold = config['THRESHOLD']
        
        # 检查是否是列表类型（包括ListConfig, list, tuple, np.ndarray等）
        if hasattr(threshold, '__iter__') and not isinstance(threshold, (str, bytes)):
            # 转换为Python列表并确保每个元素都是float
            threshold_list = list(threshold)
            if len(threshold_list) == 1 and len(self.precursor_list) > 1:
                # 如果只有一个值但有多个precursor，复制该值
                self.threshold = [float(threshold_list[0])] * len(self.precursor_list)
            else:
                self.threshold = [float(t) for t in threshold_list]
        else:
            # 单个值，复制到所有precursor
            self.threshold = [float(threshold)] * len(self.precursor_list)
        
        # 验证THRESHOLD列表长度是否匹配
        if len(self.threshold) != len(self.precursor_list):
            raise ValueError(
                f"the length of THRESHOLD({len(self.threshold)}) must match the length of PRECURSOR({len(self.precursor_list)})"
            )
  
    def __call__(self, input_dict, results_dict, device):
        """
        对每个precursor head进行处理，将概率图转换为mask
        """
        final_output_dict = {}
        
        for head_name, threshold in zip(self.precursor_list, self.threshold):
            if head_name not in results_dict:
                raise ValueError(f"Head '{head_name}' not found in results_dict")
            
            if 'prob_pred' not in results_dict[head_name]:
                raise ValueError(f"Head '{head_name}' does not have 'prob_pred' key")
            
            # 确保threshold是标量值
            threshold = float(threshold)
            
            prob_map_logits_numpy = results_dict[head_name]['prob_pred']
            
            prob_map_logits_numpy_2d = prob_map_logits_numpy.squeeze()
            prob_map_numpy_2d = 1 / (1 + np.exp(-prob_map_logits_numpy_2d))
            mask = (prob_map_numpy_2d > threshold).astype(np.uint8)
            
            # 将结果添加到输出字典中
            if head_name not in final_output_dict:
                
                final_output_dict[head_name] = {}
            final_output_dict[head_name][f'{head_name}_prob_mask'] = mask
        
        return final_output_dict


@register_postprocessor
def get_prob2mask_postprocessor(config):
    """注册通用的prob2mask后处理器"""
    return Prob2Mask_Postprocessor(config)