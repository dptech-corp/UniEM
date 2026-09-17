from .registry import register_head
from typing import Callable, Dict, List, Optional, Tuple, Union
from loguru import logger
import time
import torch
import torch.nn.functional as F
from torch import nn
from ..utils import configurable
from .loss.depth_loss import MSELoss, GradientLoss, ScaleAndShiftInvariantLoss, TrimmedMAELoss, TrimmedProcrustesLoss

class BCELoss(nn.Module):
    def forward(self, pred, gt, mask=None):
        loss = F.binary_cross_entropy_with_logits(pred, gt, reduction='none')
        if mask is not None:
            loss = loss * mask
            loss = loss.sum() / mask.sum()
        else:
            loss = loss.mean()
        return loss

class MlineEdgeHead(nn.Module):
    @configurable
    def __init__(
        self,
        nin: int,
        nchannels: List[int],
        mline_loss_config,
        edge_loss_config,
        writer = None,
    ):
        super().__init__()
        self.nin = nin
        nchannels = [nin] + nchannels
        self.nchannels = nchannels
        self.processed_features = None

        self.mline_head = []
        self.edge_head = []
        for i in range(len(nchannels) - 1):
            self.mline_head.append(nn.Conv2d(nchannels[i], nchannels[i+1], 1))
            self.mline_head.append(nn.ReLU(inplace=True))
            self.edge_head.append(nn.Conv2d(nchannels[i], nchannels[i+1], 1))
            self.edge_head.append(nn.ReLU(inplace=True))
        self.mline_head.append(nn.Conv2d(nchannels[-1], 1, 1))
        self.edge_head.append(nn.Conv2d(nchannels[-1], 1, 1))
        self.mline_head = nn.Sequential(*self.mline_head)
        self.edge_head = nn.Sequential(*self.edge_head)

        self.mline_loss_config = mline_loss_config
        self.edge_loss_config = edge_loss_config
        self.mline_loss = self.build_loss(mline_loss_config)
        self.edge_loss = self.build_loss(edge_loss_config)

        logger.info(f"Building MlineEdgeHead mline_loss: {mline_loss_config}, edge_loss: {edge_loss_config}")
        self.require_gt_keys = ['normal', 'mask']

    def build_loss(self, config):
        loss_type = config.get('TYPE', 'BCE')
        if loss_type == 'BCE':
            return BCELoss()
        if loss_type == 'MSE':
            return MSELoss()
        if loss_type == 'Gradient':
            return GradientLoss()
        if loss_type == 'ScaleAndShiftInvariant':
            return ScaleAndShiftInvariantLoss()
        if loss_type == 'TrimmedMAE':
            return TrimmedMAELoss()
        if loss_type == 'TrimmedProcrustes':
            return TrimmedProcrustesLoss()
        raise ValueError(f"Unknown loss type: {loss_type}")

    @classmethod
    def from_config(cls, cfg):
        NIN = cfg.get('NIN', None) # using last_feature_dim
        NCHANNELS = cfg['NCHANNELS']
        MLINE_LOSS_CFG = cfg.get('MLINE_LOSS', {})
        EDGE_LOSS_CFG = cfg.get('EDGE_LOSS', {})
        return {
            'nin': NIN,
            'nchannels': NCHANNELS,
            'mline_loss_config': MLINE_LOSS_CFG,
            'edge_loss_config': EDGE_LOSS_CFG,
        }

    def forward_network(self, features):
        mline_pred = self.mline_head(features)
        edge_pred = self.edge_head(features)
        return mline_pred, edge_pred

    def forward(self, features, data_dict=None):
        features = features['feature']
        if self.training:
            mline_pred, edge_pred = self.forward_network(features)
            loss = self.get_loss(data_dict, mline_pred, edge_pred)
            return loss
        with torch.no_grad():
            mline_pred, edge_pred = self.forward_network(features)
            return {'mline_edge_head': {'mline_pred': mline_pred, 'edge_pred': edge_pred}}

    def check_gt_keys(self, data_dict):
        for key in self.require_gt_keys:
            if key not in data_dict['listed_input'][0]:
                return False
        return True

    def get_loss(self, data_dict, mline_pred, edge_pred):
        if not self.check_gt_keys(data_dict):
            return {}#{'mline_loss': torch.tensor(0.).to(mline_pred.device), 'edge_loss': torch.tensor(0.).to(edge_pred.device)}

        mline_gt, edge_gt, mask = self.get_gt_mline_edge(data_dict['listed_input'], mline_pred.device)
        # mline_loss = self.mline_loss(mline_pred, mline_gt, mask) * self.mline_loss_config.get('WEIGHT')
        # edge_loss = self.edge_loss(edge_pred, edge_gt, mask) * self.edge_loss_config.get('WEIGHT')
        mline_loss = self.mline_loss(mline_pred, mline_gt) * self.mline_loss_config.get('WEIGHT')
        edge_loss = self.edge_loss(edge_pred, edge_gt) * self.edge_loss_config.get('WEIGHT')
        return {'mline_loss': mline_loss, 'edge_loss': edge_loss}

    def get_gt_mline_edge(self, data_dict, device):
        normal_gt = [x['normal'] for x in data_dict]
        normal_gt = torch.stack(normal_gt).to(device)
        mask_gt = [x['mask']>0 for x in data_dict]
        mask_gt = torch.stack(mask_gt).to(device)
        mask_gt = mask_gt.unsqueeze(1)
        mask_id = [x['mask'] for x in data_dict]
        mask_id = torch.stack(mask_id).to(device)
        mask_id = mask_id.unsqueeze(1)
        mline_gt = get_midline(normal_gt, mask_gt)
        edge_gt = get_edge_mask(mask_id)
        return mline_gt, edge_gt, mask_gt

@register_head
def get_mline_edge_head(cfg, *args, **kwargs):
    return MlineEdgeHead(cfg, *args, **kwargs)

def get_edge_mask(mask):
    kernel_size = 3
    padding = kernel_size // 2
    mask = mask.float()
    minfilter = -F.max_pool2d(-mask, kernel_size=kernel_size, stride=1, padding=padding)
    maxfilter = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=padding)
    equal_regions = ((minfilter - maxfilter).abs() < 1e-6).float()
    object_mask = equal_regions * (mask > 1e-6).float()
    edge = (mask > 1e-6).float() - object_mask
    return edge

def get_midline(norm, mask, th=1e-3):
    midline = (torch.abs(norm)[:, 0:1] < th).float() * (mask > 0).float()
    return midline