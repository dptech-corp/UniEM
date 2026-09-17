import torch
from torch import nn

from .registry import register_model
from ..utils import configurable
from ..backbone import build_backbone
from ..head import build_multihead

@register_model
def get_multihead_model(cfg, **kwargs):
    return MultiheadModel(cfg)

class MultiheadModel(nn.Module):
    """
    Main class for mask classification semantic segmentation architectures.
    """

    @configurable
    def __init__(
        self,
        *,
        backbone,
        head_list,
    ):
        super().__init__()
        self.backbone = backbone
        self.head_list = head_list
        for head_name, head in self.head_list.items():
            setattr(self, head_name, head)

    @classmethod
    def from_config(cls, cfg):
        backbone = build_backbone(cfg['BACKBONE'])
        # head = build_head(cfg)
        if backbone.backbone_type == 'encoder-only':
            raise ValueError("Encoder-only backbone is not supported for multihead model")
        head_list = build_multihead(cfg['MULTIHEAD'], nin=backbone.nout)

        return {
            "backbone": backbone,
            "head_list": head_list,
        }

    def forward(self, inputs, **kwargs):
        x = inputs['image']
        if self.training:
            mid_features = self.backbone(x)
            loss_dict = {}
            for head_name, head in self.head_list.items(): 
                loss_dict.update(head(mid_features, data_dict=inputs))
            return loss_dict
        
        with torch.no_grad():
            results = {}
            mid_features = self.backbone(x)
            for head_name, head in self.head_list.items():
                results.update(head(mid_features))
        return results