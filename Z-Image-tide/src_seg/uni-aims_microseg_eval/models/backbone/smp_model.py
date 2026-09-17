"""
Copyright © 2023 Howard Hughes Medical Institute, Authored by Carsen Stringer and Marius Pachitariu.
"""
# 确保使用镜像站点下载模型权重
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_OFFLINE'] = '0'

import torch
import torch.nn as nn
import torch.nn.functional as F

from loguru import logger
from .registry import register_backbone
import segmentation_models_pytorch as smp

@register_backbone
def get_smp_backbone(cfg):
    arch = cfg['SMP_MODEL']['ARCH']
    encoder_name = cfg['SMP_MODEL']['ENCODER_NAME']
    nin = cfg['SMP_MODEL']['NIN']
    nout = cfg['SMP_MODEL']['NOUT']
    if 'KWARGS' in cfg['SMP_MODEL'] :
        kwargs = cfg['SMP_MODEL']['KWARGS']
        if kwargs is None:
            kwargs = {}
    else:
        kwargs = {}
    return SMPModel(arch, encoder_name, nin, nout, **kwargs)

class SMPModel(nn.Module):
    def __init__(self, arch, encoder_name, nin, nout, **kwargs):
        super().__init__()
        self.arch = arch
        self.encoder_name = encoder_name
        self.nin = nin
        self.nout = nout
        self.kwargs = kwargs
        self.model = smp.create_model(
            arch,
            encoder_name=encoder_name,
            in_channels=nin,
            classes=nout,
            **kwargs,
        )
        self.backbone_type = 'encoder-decoder'

    @property
    def device(self):
        return next(self.model.parameters()).device

    def forward(self, images):
        out = self.model(images)
        return {"feature": out}