from .registry import register_head
from typing import Callable, Dict, List, Optional, Tuple, Union
from loguru import logger
import time
import torch
from torch import nn
from ..utils import configurable
import torch.nn.functional as F

class ParticleHead(nn.Module):
    @configurable
    def __init__(
        self, 
        nin: int, 
        nchannels: List[int], 
        particle_loss_config: dict, 
        writer = None,
    ):
        super().__init__()
        logger.info(f"Building ParticleHead particle_loss: {particle_loss_config}")
        self.particle_loss_config = particle_loss_config
        self.particle_loss = nn.BCEWithLogitsLoss()
        self.nin = nin
        nchannels = [nin] + nchannels
        self.nchannels = nchannels
        self.processed_features = None
        self.particle_head = []
        for i in range(len(nchannels) - 1):
            self.particle_head.append(nn.Conv2d(nchannels[i], nchannels[i+1], 1))
            self.particle_head.append(nn.ReLU(inplace=True))
        self.particle_head.append(nn.Conv2d(nchannels[-1], 1, 1))
        self.particle_head = nn.Sequential(*self.particle_head)

        self.writer = writer
        self.global_step = 0
        self.require_gt_keys = ['particle_gt']
        
    @classmethod
    def from_config(cls, cfg):
        NIN = cfg.get('NIN', None) # using last_feature_dim
        NCHANNELS = cfg['NCHANNELS']
        PARTICLE_LOSS_CFG = cfg.get('PARTICLE_LOSS', {})
        return {
            'nin': NIN,
            'nchannels': NCHANNELS,
            'particle_loss_config': PARTICLE_LOSS_CFG,
        }
    
    def forward_network(self, features):
        particle_pred = self.particle_head(features)
        return particle_pred
    
    def forward(self, features, data_dict=None):
        features = features['feature']
        if self.training:
            particle_pred = self.forward_network(features)
            loss = self.get_loss_seg(data_dict, particle_pred, features.device)
            return loss
        with torch.no_grad():
            prob_pred = self.forward_network(features)
            return {'particle_head': { 'prob_pred': prob_pred}}

    def check_gt_keys(self, data_dict):
        # 检查整个 batch 中是否所有样本都包含所需的键
        # 这样可以处理 JOINT loader 混合不同数据集数据的情况
        # 如果 batch 中只有部分样本有键，返回 False，避免后续处理出错
        for key in self.require_gt_keys:
            # 检查 batch 中是否所有样本都包含该键
            if not all(key in x for x in data_dict['listed_input']):
                return False
        return True

    def get_loss_seg(self, data_dict, particle_pred, device):
        if not self.check_gt_keys(data_dict):
            return {}
        particle_lbl = self.get_gt_particle(data_dict, device)
        if particle_lbl is None:
            return {}  # 如果没有对应的标签，不计算loss
        # 统一形状：particle_pred 是 (N, 1, H, W)，需要 squeeze 到 (N, H, W)
        particle_pred_squeezed = particle_pred.squeeze(1)  # (N, 1, H, W) -> (N, H, W)
        # 确保 particle_lbl 也是 (N, H, W)
        if particle_lbl.dim() == 4:
            particle_lbl = particle_lbl.squeeze(1)
        particle_lbl = particle_lbl.float()
        
        loss = self.particle_loss(particle_pred_squeezed, particle_lbl)
        # 应用配置中的权重
        weighted_loss = loss * self.particle_loss_config.get('WEIGHT', 1.0)
        return {'particle_loss': weighted_loss}
    
    def get_gt_particle(self, data_dict, device):
        # check_gt_keys 已经确保 particle_gt 存在，所以可以直接获取
        particles = [x['particle_gt'] for x in data_dict['listed_input']]
        particles = torch.stack(particles).to(device)
        return particles
    
@register_head
def get_particle_head(cfg, *args, **kwargs):
    return ParticleHead(cfg, *args, **kwargs)
