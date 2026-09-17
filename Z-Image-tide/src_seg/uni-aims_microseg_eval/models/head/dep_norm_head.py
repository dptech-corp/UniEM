from .registry import register_head
from typing import Callable, Dict, List, Optional, Tuple, Union
from loguru import logger
import time
import torch
from torch import nn
from ..utils import configurable
from .loss.depth_loss import MSELoss, GradientLoss, ScaleAndShiftInvariantLoss, TrimmedMAELoss, TrimmedProcrustesLoss, normalize_prediction_robust

class DepNormHead(nn.Module):
    @configurable
    def __init__(
        self,
        nin: int,
        nchannels: List[int],
        depth_loss_config: dict,
        normal_loss_config: dict,
        writer = None,
    ):
        super().__init__()
        self.depth_loss_config = depth_loss_config
        self.normal_loss_config = normal_loss_config
        depth_kwars = {}
        for k, v in self.depth_loss_config.items():
            if k not in ['TYPE', 'WEIGHT']:
                depth_kwars[k.lower()] = v
        self.depth_loss = eval(self.depth_loss_config['TYPE'])(**depth_kwars)
        normal_kwars = {}
        for k, v in self.normal_loss_config.items():
            if k not in ['TYPE', 'WEIGHT']:
                normal_kwars[k.lower()] = v
        self.normal_loss = eval(self.normal_loss_config['TYPE'])(**normal_kwars)

        self.nin = nin
        nchannels = [nin] + nchannels
        self.nchannels = nchannels
        self.processed_features = None

        self.depth_head = []
        self.normal_head = []
        for i in range(len(nchannels) - 1):
            self.depth_head.append(nn.Conv2d(nchannels[i], nchannels[i+1], 1))
            self.depth_head.append(nn.ReLU(inplace=True))
            self.normal_head.append(nn.Conv2d(nchannels[i], nchannels[i+1], 1))
            self.normal_head.append(nn.ReLU(inplace=True))
        self.depth_head.append(nn.Conv2d(nchannels[-1], 1, 1))
        self.normal_head.append(nn.Conv2d(nchannels[-1], 3, 1))
        self.depth_head = nn.Sequential(*self.depth_head)
        self.normal_head = nn.Sequential(*self.normal_head)


        logger.info(f"Building DepNormHead depth_loss: {depth_loss_config}, normal_loss: {normal_loss_config}")
        self.require_gt_keys = ['depth', 'normal', 'mask']

    @classmethod
    def from_config(cls, cfg):
        NIN = cfg.get('NIN', None) # using last_feature_dim
        NCHANNELS = cfg['NCHANNELS']
        DEPTH_LOSS_CFG = cfg.get('DEPTH_LOSS', {})
        NORMAL_LOSS_CFG = cfg.get('NORMAL_LOSS', {})
        return {
            'nin': NIN,
            'nchannels': NCHANNELS,
            'depth_loss_config': DEPTH_LOSS_CFG,
            'normal_loss_config': NORMAL_LOSS_CFG,
        }
    
    def forward_network(self, features):
        depth_pred = self.depth_head(features)
        normal_pred = self.normal_head(features)
        return depth_pred, normal_pred

    def forward(self, features, data_dict=None):
        features = features['feature']
        if self.training:
            depth_pred, normal_pred = self.forward_network(features)
            loss = self.get_loss(data_dict, depth_pred, normal_pred)
            return loss
        with torch.no_grad():
            depth_pred, normal_pred = self.forward_network(features)
            depth_pred = normalize_prediction_robust(depth_pred, None)
            return {'dep_norm_head': {'depth_pred': depth_pred, 'normal_pred': normal_pred}}
    
    def check_gt_keys(self, data_dict):
        for key in self.require_gt_keys:
            if key not in data_dict['listed_input'][0]:
                return False
        return True

    def get_loss(self, data_dict, depth_pred, normal_pred):
        if not self.check_gt_keys(data_dict):
            return {}#{'depth_loss': torch.tensor(0.).to(depth_pred.device), 'normal_loss': torch.tensor(0.).to(normal_pred.device)}

        depth_gt, normal_gt, mask = self.get_gt_dep_norm(data_dict['listed_input'], depth_pred.device)
        depth_loss = self.depth_loss(depth_pred, depth_gt, mask) * self.depth_loss_config.get('WEIGHT')
        normal_loss = self.normal_loss(normal_pred, normal_gt, mask) * self.normal_loss_config.get('WEIGHT')
        return {'depth_loss': depth_loss, 'normal_loss': normal_loss}

    def get_gt_dep_norm(self, data_dict, device):
        depth_gt = [x['depth'] for x in data_dict]
        depth_gt = torch.stack(depth_gt).to(device)
        normal_gt = [x['normal'] for x in data_dict]
        normal_gt = torch.stack(normal_gt).to(device)
        mask = [x['mask']>0 for x in data_dict]
        mask = torch.stack(mask).to(device)
        mask = mask.unsqueeze(1)
        return depth_gt, normal_gt, mask
    

@register_head
def get_dep_norm_head(cfg, *args, **kwargs):
    return DepNormHead(cfg, *args, **kwargs)
