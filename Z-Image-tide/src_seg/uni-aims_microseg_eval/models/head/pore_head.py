from .registry import register_head
from typing import Callable, Dict, List, Optional, Tuple, Union
from loguru import logger
import time
import torch
from torch import nn
from ..utils import configurable
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        loss = self.alpha * (1-pt)**self.gamma * BCE_loss
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss
    
class PoreHead(nn.Module):
    @configurable
    def __init__(
        self, 
        nin: int, 
        nchannels: List[int], 
        pore_loss_config: dict, 
        writer = None,
    ):
        super().__init__()
        logger.info(f"Building PoreHead pore_loss: {pore_loss_config}")
        self.pore_loss_config = pore_loss_config
        # 只提取 FocalLoss 需要的参数，排除 WEIGHT 等
        pore_loss_kwargs = {
            'alpha': pore_loss_config.get('ALPHA', 0.25),
            'gamma': pore_loss_config.get('GAMMA', 2.0),
            'reduction': pore_loss_config.get('REDUCTION', 'mean')
        }
        self.pore_loss = FocalLoss(**pore_loss_kwargs)
        self.nin = nin
        nchannels = [nin] + nchannels
        self.nchannels = nchannels
        self.processed_features = None
        self.pore_head = []
        for i in range(len(nchannels) - 1):
            self.pore_head.append(nn.Conv2d(nchannels[i], nchannels[i+1], 1))
            self.pore_head.append(nn.ReLU(inplace=True))
        self.pore_head.append(nn.Conv2d(nchannels[-1], 1, 1))
        self.pore_head = nn.Sequential(*self.pore_head)

        self.writer = writer
        self.global_step = 0
        self.require_gt_keys = ['pore_gt']
        
    @classmethod
    def from_config(cls, cfg):
        NIN = cfg.get('NIN', None) # using last_feature_dim
        NCHANNELS = cfg['NCHANNELS']
        PORE_LOSS_CFG = cfg.get('PORE_LOSS', {})
        return {
            'nin': NIN,
            'nchannels': NCHANNELS,
            'pore_loss_config': PORE_LOSS_CFG,
        }
    
    def forward_network(self, features):
        pore_pred = self.pore_head(features)
        return pore_pred
    
    def forward(self, features, data_dict=None):
        features = features['feature']
        if self.training:
            pore_pred = self.forward_network(features)
            loss = self.get_loss_seg(data_dict, pore_pred, features.device)
            return loss
        with torch.no_grad():
            prob_pred = self.forward_network(features)
            return {'pore_head': { 'prob_pred': prob_pred}}

    def check_gt_keys(self, data_dict):
        # 检查整个 batch 中是否所有样本都包含所需的键
        # 这样可以处理 JOINT loader 混合不同数据集数据的情况
        # 如果 batch 中只有部分样本有键，返回 False，避免后续处理出错
        for key in self.require_gt_keys:
            # 检查 batch 中是否所有样本都包含该键
            if not all(key in x for x in data_dict['listed_input']):
                return False
        return True

    def get_loss_seg(self, data_dict, pore_pred, device):
        if not self.check_gt_keys(data_dict):
            return {}
        pore_lbl = self.get_gt_pore(data_dict, device)
        if pore_lbl is None:
            return {}  # 如果没有对应的标签，不计算loss
        # 统一形状：pore_pred 是 (N, 1, H, W)，需要 squeeze 到 (N, H, W)
        pore_pred_squeezed = pore_pred.squeeze(1)  # (N, 1, H, W) -> (N, H, W)
        # 确保 pore_lbl 也是 (N, H, W)
        if pore_lbl.dim() == 4:
            pore_lbl = pore_lbl.squeeze(1)
        pore_lbl = pore_lbl.float()
        
        loss = self.pore_loss(pore_pred_squeezed, pore_lbl)
        # 应用配置中的权重
        weighted_loss = loss * self.pore_loss_config.get('WEIGHT', 1.0)
        return {'pore_loss': weighted_loss}
    
    def get_gt_pore(self, data_dict, device):
        # check_gt_keys 已经确保 pore_gt 存在，所以可以直接获取
        pores = [x['pore_gt'] for x in data_dict['listed_input']]
        pores = torch.stack(pores).to(device)
        return pores
    
@register_head
def get_pore_head(cfg, *args, **kwargs):
    return PoreHead(cfg, *args, **kwargs)


