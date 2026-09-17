import torch.nn as nn
from .registry import register_neck

@register_neck
def get_upsample_neck(cfg):
    return UpsampleNeck(
        cfg['IN_CHANNELS'],
        cfg['NOUT'], 
        cfg['IMG_SIZE'],
        cfg['PATCH_SIZE'],
        cfg['INTERMEDIATE_MODE'],
    )

class UpsampleNeck(nn.Module):
    def __init__(self, in_channels, nout, img_size, patch_size, intermediate_mode):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.intermediate_mode = intermediate_mode
        self.neck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.LayerNorm([in_channels, img_size // patch_size, img_size // patch_size]),  # 2D LayerNorm
            nn.Conv2d(in_channels, nout, kernel_size=3, padding=1, bias=False),
            nn.LayerNorm([nout, img_size // patch_size, img_size // patch_size]),
        )
        self.upsample = nn.Upsample(scale_factor=patch_size, mode=self.intermediate_mode, align_corners=False)
        self.nout = nout

    def forward(self, feature):
        feature = self.neck(feature["orgnized_feature"])
        feature = self.upsample(feature)
        return feature
