import torch
from torch import nn

from .registry import register_model
from ..utils import configurable
from ..backbone import build_backbone
from ..decoder import build_decoder, build_multidecoder
from loguru import logger

@register_model
def get_multidecoder_model(cfg, **kwargs):
    return MultidecoderModel(cfg)

class MultidecoderModel(nn.Module):
    """
    Main class for mask classification semantic segmentation architectures.
    """

    @configurable
    def __init__(
        self,
        *,
        backbone,
        decoder_list: nn.Module,
    ):
        super().__init__()
        self.backbone = backbone
        self.decoder_list = decoder_list
        for decoder_name, decoder in self.decoder_list.items():
            setattr(self, decoder_name, decoder)

    @classmethod
    def from_config(cls, cfg):
        backbone = build_backbone(cfg['BACKBONE'])
        if hasattr(backbone, 'neck_cfg'):
            neck_cfg = backbone.neck_cfg
        else:
            logger.warning("No neck config found for backbone, using default neck")
            neck_cfg = {}
        if backbone.backbone_type == 'encoder-decoder':
            raise ValueError("Encoder-decoder backbone is not supported for multidecoder model")

        decoder_list = build_multidecoder(cfg['MULTIDECODER'], nin=backbone.nout, neck_cfg=neck_cfg)

        return {
            "backbone": backbone,
            "decoder_list":decoder_list,
        }

    def forward(self, inputs, execute_head_name_list=[]):
        x = inputs['image']
        if self.training:
            backbone_features = self.backbone(x)
            loss_dict = {}
            for decoder_name, decoder in self.decoder_list.items(): 
                loss_dict.update(decoder(backbone_features, data_dict=inputs))
            return loss_dict
        
        # not neccesary to execute all decoders
        execute_decoders = self.get_execute_decoders_by_heads(execute_head_name_list)
        with torch.no_grad():
            results = {}
            backbone_features = self.backbone(x)
            for decoder in execute_decoders:
                results.update(decoder(backbone_features))
        return results

    def get_execute_decoders_by_heads(self, execute_head_name_list):
        # find decoders by postprocessor's required heads
        if execute_head_name_list == []:
            return self.decoder_list 
        
        execute_decoder_list = []
        for decoder in self.decoder_list.values():
            for decoder_head_name in decoder.head_list.keys():
                if decoder_head_name in execute_head_name_list:
                    execute_decoder_list.append(decoder)
                    break
        return execute_decoder_list