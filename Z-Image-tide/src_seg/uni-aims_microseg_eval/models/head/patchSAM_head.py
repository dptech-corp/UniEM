from .registry import register_head
from typing import List
from loguru import logger
import torch
from torch import nn
from ..utils import configurable
from ..utils.helmholtz import torch_fft_integral

class PatchSAMHead(nn.Module):
    @configurable
    def __init__(
        self,
        nin: int,
        nchannels: List[int],
        flow_loss_config: dict,
        binary_loss_config: dict,
        curl_loss_config: dict,
        overlap_loss_config: dict,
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

        logger.info(f"Building FlowProbHead flow_loss_weight: {flow_loss_config}, binary_loss_weight: {binary_loss_config}, overlap_loss_weight: {overlap_loss_config}")
        self.flow_loss_config = flow_loss_config
        self.binary_loss_config = binary_loss_config
        self.curl_loss_config = curl_loss_config
        self.overlap_loss_config = overlap_loss_config
        self.flow_loss = getattr(nn, self.flow_loss_config['TYPE'])(reduction="none")
        self.binary_loss = getattr(nn, self.binary_loss_config['TYPE'])(reduction="none")
        self.curl_loss = getattr(nn, self.curl_loss_config['TYPE'])(reduction="none")
        self.overlap_loss = getattr(nn, self.overlap_loss_config['TYPE'])(reduction="none")

        self.nin = nin
        nchannels = [nin] + nchannels
        self.nchannels = nchannels
        self.processed_features = None

        self.flow_head = []
        self.prob_head = []
        self.overlap_head = []
        for i in range(len(nchannels) - 1):
            self.flow_head.append(nn.Conv2d(nchannels[i], nchannels[i+1], 1))
            #self.flow_head.append(nn.BatchNorm2d(nchannels[i+1]))
            self.flow_head.append(nn.ReLU(inplace=True))
            self.prob_head.append(nn.Conv2d(nchannels[i], nchannels[i+1], 1))
            #self.prob_head.append(nn.BatchNorm2d(nchannels[i+1]))
            self.prob_head.append(nn.ReLU(inplace=True))
            self.overlap_head.append(nn.Conv2d(nchannels[i], nchannels[i+1], 1))
            self.overlap_head.append(nn.ReLU(inplace=True))
        self.flow_head.append(nn.Conv2d(nchannels[-1], 2, 1))
        self.prob_head.append(nn.Conv2d(nchannels[-1], 1, 1))
        self.overlap_head.append(nn.Conv2d(nchannels[-1], 2, 1))
        self.flow_head = nn.Sequential(*self.flow_head)
        self.prob_head = nn.Sequential(*self.prob_head)
        self.overlap_head = nn.Sequential(*self.overlap_head)

        self.writer = writer
        #self.writer = SummaryWriter('runs/training_visualization')
        self.global_step = 0

    @classmethod
    def from_config(cls, cfg):
        NIN = cfg.get('NIN', None) # using last_feature_dim
        NCHANNELS = cfg['NCHANNELS']
        FLOW_LOSS_CFG = cfg.get('FLOW_LOSS', {})
        BINARY_LOSS_CFG = cfg.get('PROB_LOSS', {})
        CURL_LOSS_CFG = cfg.get('CURL_LOSS', {})
        OVERLAP_LOSS_CFG = cfg.get('OVERLAP_LOSS', {})
        return {
            'nin': NIN,
            'nchannels': NCHANNELS,
            'flow_loss_config': FLOW_LOSS_CFG,
            'binary_loss_config': BINARY_LOSS_CFG,
            'curl_loss_config': CURL_LOSS_CFG,
            'overlap_loss_config': OVERLAP_LOSS_CFG,
        }
    
    def forward_network(self, features):
        flow_pred = self.flow_head(features)
        prob_pred = self.prob_head(features)
        overlap_pred = self.overlap_head(features)
        return flow_pred, prob_pred, overlap_pred

    def forward(self, features, data_dict=None):
        features = features['feature']
        if self.training:
            flow_pred, prob_pred, overlap_pred = self.forward_network(features)
            loss = self.get_loss_seg(data_dict, flow_pred, prob_pred, overlap_pred, features.device)
            return loss
        with torch.no_grad():
            flow_pred, prob_pred, overlap_pred = self.forward_network(features)
            return {'patchSAM_head': {'flow_pred': flow_pred, 'prob_pred': prob_pred, 'overlap_pred': overlap_pred}}

    def get_loss_seg(self, data_dict, flow_pred, prob_pred, overlap_pred, device):
        """
        Calculates the loss function between true labels lbl and prediction y.

        Args:
            lbl (numpy.ndarray): True labels (cellprob, flowsY, flowsX).
            y (torch.Tensor): Predicted values (flowsY, flowsX, cellprob).
            device (torch.device): Device on which the tensors are located.

        Returns:
            torch.Tensor: Loss value.

        """
        flow_lbl, prob_lbl, multi_mask_gt = self.get_gt_flow_prob(data_dict['listed_input'], device)
        mask = (prob_lbl > 0.5).to(device).float().squeeze(1)

        flow_loss = self.get_flow_loss(flow_pred, flow_lbl, multi_mask_gt)
        prob_loss = self.get_binary_loss(prob_pred, mask)
        curl_loss = self.get_curl_loss(flow_pred)
        overlap_loss = self.get_overlap_loss(overlap_pred, multi_mask_gt)
        return {'flow_loss': flow_loss, 'prob_loss': prob_loss, 'curl_loss': curl_loss, 'overlap_loss': overlap_loss}

    def get_gt_flow_prob(self, data_dict, device):
        flow_gt = [x['overlap_free_flow_gt'] for x in data_dict] # use overlap_free_flow_gt instead of flow_gt
        flow_gt = torch.stack(flow_gt).to(device)
        probs = [x['mask_gt'] for x in data_dict]
        probs = torch.stack(probs).to(device)
        multi_mask_gt = [x['multi_mask_gt'].permute(2, 0, 1) for x in data_dict]
        multi_mask_gt = torch.stack(multi_mask_gt).to(device)
        return flow_gt, probs, multi_mask_gt

    def get_flow_loss(self, flow_pred, flow_lbl, multi_mask_gt):
        loss = self.flow_loss(flow_pred, flow_lbl * 5)
        if self.flow_loss_config.get('MASK_ON_EMPTY', False):
            non_overlap_mask = ((multi_mask_gt > 0).sum(dim=1, keepdim=True) == 1).float()
            mask = non_overlap_mask.repeat(1, 2, 1, 1)
            loss *= mask
        return loss.mean() * self.flow_loss_config.get('WEIGHT')

    def get_binary_loss(self, prob_pred, mask_lbl):
        loss = self.binary_loss(prob_pred.squeeze(), mask_lbl.squeeze())
        return loss.mean() * self.binary_loss_config.get('WEIGHT')

    def get_curl_loss(self, flow_pred):
        if self.curl_loss_config.get('WEIGHT') == 0.:
            return torch.tensor(0.).to(flow_pred.device)
        _, _, curl, _ = torch_fft_integral(flow_pred)
        loss = self.curl_loss(curl, 0)
        return loss.mean() * self.curl_loss_config.get('WEIGHT')

    def get_overlap_loss(self, overlap_pred, multi_mask_gt):
        # shape of overlap_pred: [bs, 2, h, w]
        # shape of multi_mask_gt: [bs, layer, h, w]
        non_overlap_region, overlap_region = torch.chunk(overlap_pred, 2, dim=1)

        non_overlap_gt = ((multi_mask_gt > 0).sum(dim=1) == 1).float()
        loss_non_overlap = self.overlap_loss(non_overlap_region.squeeze(dim=1), non_overlap_gt)

        overlap_gt = ((multi_mask_gt > 0).sum(dim=1) > 1).float()
        loss_overlap = self.overlap_loss(overlap_region.squeeze(dim=1), overlap_gt)

        return (loss_non_overlap.mean() + loss_overlap.mean()) * self.overlap_loss_config.get('WEIGHT')

@register_head
def get_patchSAM_head(cfg, *args, **kwargs):
    return PatchSAMHead(cfg, *args, **kwargs)