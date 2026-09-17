from .registry import register_head
from typing import Callable, Dict, List, Optional, Tuple, Union
from loguru import logger
import time
import torch
from torch import nn
from ..utils import configurable

def dice_loss(pred_probs, target_mask, smooth=1e-6):
    """
    计算 Dice Loss。
    Args:
        pred_probs (torch.Tensor): 预测概率图 (Sigmoid 输出), 形状 (N, H, W)
        target_mask (torch.Tensor): 真实掩码 (0或1), 形状 (N, H, W)
        smooth (float): 平滑因子
    Returns:
        torch.Tensor: Dice Loss (标量)
    """
    # 确保 target_mask 是 float 类型 (你的已经是了)
    target_mask = target_mask.float()

    # 扁平化 H, W 维度
    pred_flat = pred_probs.view(pred_probs.shape[0], -1)
    target_flat = target_mask.view(target_mask.shape[0], -1)

    intersection = (pred_flat * target_flat).sum(1)
    pred_sum = pred_flat.sum(1)
    target_sum = target_flat.sum(1)

    dice_coefficient = (2. * intersection + smooth) / (pred_sum + target_sum + smooth)
    loss = 1. - dice_coefficient
    return loss.mean()
    
class CrackHead(nn.Module):
    @configurable
    def __init__(
        self,
        nin: int,
        nchannels: List[int],
        binary_loss_config: dict,
        writer = None,
    ):
        """
        Args
            input_shape: shapes (channels and stride) of the input features
            num_classes: number of classes to predict
            pixel_decoder: the pixel decoder module
            loss_weight: loss weight
            ignore_value: category id to be ignored during training.
            transformer_predictor: the transformer decoder that makes prediction
            transformer_in_feature: input feature name to the transformer_predictor
        """
        super().__init__()
        logger.info(f"Building FlowProbHead , binary_loss: {binary_loss_config}")
        self.binary_loss_config = binary_loss_config
        self.binary_loss = getattr(nn, self.binary_loss_config['TYPE'])(reduction="none")
        self.nin = nin
        nchannels = [nin] + nchannels
        self.nchannels = nchannels
        self.processed_features = None
        self.prob_head = []
        for i in range(len(nchannels) - 1):
            self.prob_head.append(nn.Conv2d(nchannels[i], nchannels[i+1], 1))
            #self.prob_head.append(nn.BatchNorm2d(nchannels[i+1]))
            self.prob_head.append(nn.ReLU(inplace=True))
        self.prob_head.append(nn.Conv2d(nchannels[-1], 1, 1))
        self.prob_head = nn.Sequential(*self.prob_head)

        self.writer = writer
        self.global_step = 0
        self.require_gt_keys = ['crack_gt']
        
    @classmethod
    def from_config(cls, cfg):
        NIN = cfg.get('NIN', None) # using last_feature_dim
        NCHANNELS = cfg['NCHANNELS']
        
        BINARY_LOSS_CFG = cfg.get('PROB_CRACK_LOSS', {})
        
        return {
            'nin': NIN,
            'nchannels': NCHANNELS,
            'binary_loss_config': BINARY_LOSS_CFG,
        }
    
    def forward_network(self, features):
        prob_pred = self.prob_head(features)
        return prob_pred

    def forward(self, features, data_dict=None):
        features = features['feature']
        if self.training:
            prob_pred = self.forward_network(features)
            loss = self.get_loss_seg(data_dict, prob_pred, features.device)
            return loss
        with torch.no_grad():
            prob_pred = self.forward_network(features)
            return {'crack_head': { 'prob_pred': prob_pred}}

    def check_gt_keys(self, data_dict):
        for key in self.require_gt_keys:
            if key not in data_dict['listed_input'][0]:
                return False
        return True

    def get_loss_seg(self, data_dict, prob_pred, device):
        """
        Calculates the loss function between true labels lbl and prediction y.

        Args:
            lbl (numpy.ndarray): True labels (cellprob, flowsY, flowsX).
            y (torch.Tensor): Predicted values (flowsY, flowsX, cellprob).
            device (torch.device): Device on which the tensors are located.

        Returns:
            torch.Tensor: Loss value.

        """
        if not self.check_gt_keys(data_dict):
            return {}#{'flow_loss': torch.tensor(0.).to(device), 'prob_loss': torch.tensor(0.).to(device), 'curl_loss': torch.tensor(0.).to(device)}
        prob_lbl = self.get_gt_flow_prob(data_dict['listed_input'], device)
        mask = (prob_lbl > 0.5).to(device).float().squeeze(1)
        prob_loss = self.get_binary_loss(prob_pred, mask)
        
        return {'prob_crack_loss': prob_loss}

    def get_gt_flow_prob(self, data_dict, device):
       
        probs = [x['crack_gt'] for x in data_dict]
        probs = torch.stack(probs).to(device)
        return probs
    
    def get_flow_loss(self, flow_pred, flow_lbl, prob_lbl):
        loss = self.flow_loss(flow_pred, flow_lbl * 5)
        if self.flow_loss_config.get('MASK_ON_EMPTY', False):
            mask = (prob_lbl > 0.5).float().repeat(1, 2, 1, 1)
            loss *= mask
        return loss.mean() * self.flow_loss_config.get('WEIGHT')
    
    def get_binary_loss(self, prob_pred_logits, mask_lbl): # 输入名改为 logits
    # """
    # 计算 BCE Loss + Dice Loss 的组合损失。
    # Args:
    #     prob_pred_logits (torch.Tensor): 模型输出的 Logits, 形状 (N, 1, H, W)
    #     mask_lbl (torch.Tensor): 真实掩码 (0或1, float), 形状 (N, H, W)
    # Returns:
    #     torch.Tensor: 加权后的总损失 (标量)
    # """
    # 【关键修改】移除 prob_pred_logits 的通道维度，使其形状与 mask_lbl 匹配
        prob_pred_logits_squeezed = prob_pred_logits.squeeze(1) # (N, 1, H, W) -> (N, H, W)

        # mask_lbl 已经是 float32 且形状为 (N, H, W)，无需修改

        # 1. 计算 BCE Loss
        #    self.binary_loss 应该是 nn.BCEWithLogitsLoss(reduction='none')
        bce_loss = self.binary_loss(prob_pred_logits_squeezed, mask_lbl)
        bce_loss_val = bce_loss.mean()

        # 2. 计算 Dice Loss
        #    a. 将 logits 转换为概率
        prob_pred_probs = torch.sigmoid(prob_pred_logits_squeezed)
        #    b. 计算 Dice Loss
        dice_loss_val = dice_loss(prob_pred_probs, mask_lbl) # 两者形状都是 (N, H, W)

        # 3. 组合损失 (直接相加)
        combined_loss = bce_loss_val + dice_loss_val

        # 4. 应用配置文件中的总权重
        total_weighted_loss = combined_loss * self.binary_loss_config.get('WEIGHT', 1.0)

        return total_weighted_loss
    
@register_head
def get_flow_prob_head(cfg, *args, **kwargs):
    return CrackHead(cfg, *args, **kwargs)