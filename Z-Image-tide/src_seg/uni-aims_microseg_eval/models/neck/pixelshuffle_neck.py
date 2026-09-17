import torch
import torch.nn as nn
import torch.nn.functional as F
from .registry import register_neck

@register_neck
def get_pixelshuffle_neck(cfg):
    return PixelShuffleNeck(
        cfg['IN_CHANNELS'],
        cfg['NOUT'], 
        cfg['PATCH_SIZE'],
    )

class PixelShuffleNeck(nn.Module):
    def __init__(self, in_channels, nout, patch_size):
        super().__init__()
        self.in_channels = in_channels
        self.nout = nout
        self.patch_size = patch_size
        # readout conv
        self.out = nn.Conv2d(in_channels, nout * patch_size**2, kernel_size=1)
        # W2 for reshaping token to pixel space
        self.W2 = nn.Parameter(
            torch.eye(nout * patch_size**2).reshape(nout * patch_size**2, nout, patch_size, patch_size),
            requires_grad=False
        )

    def forward(self, feature):
        # (B, C, H/P, W/P)
        x = self.out(feature["orgnized_feature"])
        x = F.conv_transpose2d(x, self.W2, stride=self.patch_size, padding=0)
        return x
