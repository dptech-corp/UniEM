import torch
import torch.nn as nn
import torch.nn.functional as F
from .registry import register_neck
from transformers.models.dpt.modeling_dpt import DPTConfig, DPTNeck

@register_neck
def get_dpt_neck(cfg):
    return _DPTNeck(
        cfg,
    )

class _DPTNeck(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        nout = cfg['NOUT']
        image_size = cfg['IMG_SIZE']
        patch_size = cfg['PATCH_SIZE']
        hidden_size = cfg['HIDDEN_DIM']
        self.config = DPTConfig(
            backbone_config=None,
            hidden_size=hidden_size,
            neck_hidden_sizes=[hidden_size, hidden_size, hidden_size, hidden_size],
            image_size=image_size,
            patch_size=patch_size,
            fusion_hidden_size=nout,
        )
        self.neck = DPTNeck(self.config)
        self.out = nn.Sequential(
            nn.Conv2d(nout, nout, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=patch_size // 8, mode="bilinear", align_corners=True),
            nn.Conv2d(nout, nout, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )
        self.nout = nout

    def forward(self, feature):
        patch_height, patch_width = feature["orgnized_feature"].shape[-2], feature["orgnized_feature"].shape[-1]
        token_len = patch_height * patch_width
        hidden_states_list = [torch.cat((layer[:, 0:1, :], layer[:, -token_len:, :]), dim=1) for layer in feature["hidden_states"] if len(layer.shape) == 3]
        hidden_states_list = [hidden_states_list[i] for i in [3, 6, 9, 12]]
        x = self.neck(hidden_states_list, patch_height, patch_width)
        x = self.out(x[-1])
        return x
