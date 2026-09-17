from .registry import register_head
import torch
from torch import nn

from typing import Callable, Dict, List, Optional, Tuple, Union
from loguru import logger
import time
from .flow_prob_head import FLowProbHead
from ..utils import configurable
from ..utils.helmholtz import torch_fft_integral


class DirectionFlowProbHead(FLowProbHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 修改 require_gt_keys 字段
        self.require_gt_keys = ['direction_flow_gt', 'direction_mask_gt']

    def forward(self, features, data_dict=None):
        
        res = super().forward(features, data_dict)
        
        #  修改返回的 key 
        if not self.training and 'flow_prob_head' in res:
            return {'direction_head': res['flow_prob_head']}
        return res

    def get_gt_flow_prob(self, data_dict, device):
        # 3. 修改获取 GT 的 key
        flow_gt = [x['direction_flow_gt'] for x in data_dict]
        flow_gt = torch.stack(flow_gt).to(device)
        probs = [x['direction_mask_gt'] for x in data_dict]
        probs = torch.stack(probs).to(device)
        return flow_gt, probs

    def get_loss_seg(self, data_dict, flow_pred, prob_pred, device):
        # 调用父类计算原始 loss 字典
        loss_dict = super().get_loss_seg(data_dict, flow_pred, prob_pred, device)
        
        # 为所有 loss key 添加 'direction_' 前缀
        direction_loss_dict = {
            f"direction_{k}": v for k, v in loss_dict.items()
        }
        return direction_loss_dict

@register_head
def get_direction_flow_prob_head(cfg, *args, **kwargs):
    return DirectionFlowProbHead(cfg, *args, **kwargs)