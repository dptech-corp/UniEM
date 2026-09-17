import torch
from torch import nn
import copy

from .registry import register_decoder
from ..utils import configurable
from ..neck import build_neck
from ..head import build_multihead

@register_decoder
def get_multihead_decoder(cfg, **kwargs):
    return MultiheadDecoder(cfg, **kwargs)

class MultiheadDecoder(nn.Module):
    @configurable
    def __init__(
        self,
        *,
        neck,
        head_list,
        cut_grad,
    ):
        super().__init__()
        self.neck = neck
        self.head_list = head_list
        for head_name, head in self.head_list.items():
            setattr(self, head_name, head)
        self.cut_grad = cut_grad
        
    @classmethod
    def from_config(cls, cfg, nin, neck_cfg):
        neck_cfg = copy.deepcopy(neck_cfg) if neck_cfg is not None else {}
        neck_cfg.update(cfg['NECK'])
        neck = build_neck(neck_cfg)
        head_list = build_multihead(cfg['MULTIHEAD'], nin=neck.nout)
        return {
            "neck": neck,
            "head_list":head_list,
            "cut_grad":cfg.get('CUT_GRAD', False),
        }

    def forward(self, features, data_dict=None):
        if self.cut_grad:
            for key, value in features.items():
                if hasattr(value, "detach"):
                    features[key] = value.detach()
        features['feature'] = self.neck(features)
        if self.training:
            loss_dict = {}
            for head_name, head in self.head_list.items():
                loss_dict.update(head(features, data_dict=data_dict))
            return loss_dict
        with torch.no_grad():
            results = {}
            for head_name, head in self.head_list.items():
                results.update(head(features))
        return results