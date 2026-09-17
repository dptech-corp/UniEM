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
from transformers import AutoModel, AutoImageProcessor
from ..neck import build_neck


@register_backbone
def get_hf_backbone(cfg):
    model_name = cfg["HF_MODEL"]['NAME']
    local_path = cfg["HF_MODEL"].get('LOCAL_PATH', None)
    nin = cfg["HF_MODEL"]['NIN']
    nout = cfg["HF_MODEL"]['NOUT']
    rdrop = cfg["HF_MODEL"].get('RDROP', 0)
    if 'KWARGS' in cfg["HF_MODEL"] :
        kwargs = cfg["HF_MODEL"]['KWARGS']
        if kwargs is None:
            kwargs = {}
    else:
        kwargs = {}
    # image_size = kwargs.get('image_size', 1024)
    # patch_size = kwargs.get('patch_size', 16)
        
    return HFModel(cfg, model_name, nin, nout, local_path, rdrop, **kwargs)


class HFModel(nn.Module):
    def __init__(self, cfg, model_name, nin, nout, local_path=None, rdrop=0, **kwargs):
        super().__init__()
        self.model_name = model_name
        self.nin = nin
        self.nout = nout
        if local_path:
            self.model = AutoModel.from_pretrained(local_path, **kwargs)
        else:
            self.model = AutoModel.from_pretrained(model_name, **kwargs)
        self.image_size = self.model.config.image_size
        self.patch_size = self.model.config.patch_size
        self.hidden_dim = self.model.config.hidden_size
        self.rdrop = rdrop
        self.kwargs = kwargs
        # import pdb
        # pdb.set_trace()
        # 获取encoder的输出维度（假设为hidden_size）
        if 'NECK' in cfg['HF_MODEL'] and cfg['HF_MODEL']['NECK'] is not None:
            self.neck_cfg = cfg['HF_MODEL']['NECK']
            self.neck_cfg['IMG_SIZE'] = self.image_size
            self.neck_cfg['PATCH_SIZE'] = self.patch_size
            self.neck_cfg['HIDDEN_DIM'] = self.hidden_dim 
            self.neck_cfg['IN_CHANNELS'] = self.hidden_dim # for last hidden dim
            self.neck_cfg['NOUT'] = nout
            self.neck = build_neck(self.neck_cfg)
            self.backbone_type = 'encoder-decoder'
        else:
            self.nout = self.hidden_dim
            self.neck_cfg = {}
            self.neck_cfg['IMG_SIZE'] = self.image_size
            self.neck_cfg['PATCH_SIZE'] = self.patch_size
            self.neck_cfg['HIDDEN_DIM'] = self.hidden_dim 
            self.neck_cfg['IN_CHANNELS'] = self.hidden_dim # for last hidden dim
            self.neck_cfg['NOUT'] = nout
            self.neck = None
            self.backbone_type = 'encoder-only'

    @property
    def device(self):
        return next(self.model.parameters()).device

    def forward(self, images):
        #images = images.tensor
        if self.training and self.rdrop > 0:
            nlay = len(self.model.layer)
            rdrop = (torch.rand((len(x), nlay), device=x.device) < 
                     torch.linspace(0, self.rdrop, nlay, device=x.device)).to(x.dtype)
            for i, blk in enumerate(self.model.layer):            
                mask = rdrop[:,i].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                x = x * mask + blk(x) * (1-mask)
        else:
            outputs = self.model(pixel_values=images, output_hidden_states=True)
      
        
        hidden_states = outputs.hidden_states
        tokens = hidden_states[-1]  # (batch, seq_len, hidden_dim)
        # 移除cls token，如果存在（假设seq_len = 1 + num_patches）
        h_p, w_p = self.image_size // self.patch_size, self.image_size // self.patch_size
        token_len = h_p * w_p
        cls_token, registry_token, feature = tokens[:, 0:1, :], tokens[:, 1:-token_len, :], tokens[:, -token_len:, :]  # 移除cls token

        # num_patches = (self.img_size // self.patch_size) ** 2
        batch_size = feature.shape[0]
        orgnized_feature = feature.reshape(batch_size, h_p, w_p, -1)
        # permute到 (B, C, H/P, W/P)
        orgnized_feature = orgnized_feature.permute(0, 3, 1, 2)

        if self.neck:
            feature = self.neck({"orgnized_feature": orgnized_feature, "last_hidden_state": tokens, "hidden_states": hidden_states})
        else:
            feature = None
        return {"feature": feature, "orgnized_feature": orgnized_feature, "last_hidden_state": tokens, "hidden_states": hidden_states}
