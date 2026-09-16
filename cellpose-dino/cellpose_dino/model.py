from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone.dinov3_vit import DINOv3Backbone, DINOv3BackboneConfig


@dataclass
class CellposeDINOConfig:
    variant: str = "vitb"
    pretrained_path: Optional[str] = None
    image_size: int = 1024
    patch_size: int = 16
    rdrop: float = 0.4
    freeze_backbone: bool = False
    backbone_kwargs: Dict[str, Any] = field(default_factory=dict)


class CellposeSAMReadout(nn.Module):
    """Cellpose-SAM readout: 1x1 projection followed by fixed pixel reshape."""

    def __init__(self, in_channels: int, patch_size: int, nout: int = 3):
        super().__init__()
        if nout != 3:
            raise ValueError("Cellpose-DINO requires nout=3: dy, dx, cell probability")
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.nout = nout

        self.out = nn.Conv2d(in_channels, nout * patch_size**2, kernel_size=1)
        # Fixed one-hot transposed-convolution weights perform channel-to-space
        # rearrangement. Keeping this as a Parameter preserves CP-SAM checkpoint
        # semantics while excluding it from optimization.
        weight = torch.eye(nout * patch_size**2).reshape(
            nout * patch_size**2, nout, patch_size, patch_size
        )
        self.W2 = nn.Parameter(weight, requires_grad=False)

    def forward(self, patch_features: torch.Tensor) -> torch.Tensor:
        low_resolution = self.out(patch_features)
        return F.conv_transpose2d(
            low_resolution,
            self.W2,
            stride=self.patch_size,
            padding=0,
        )


class CellposeDINO(nn.Module):
    """DINOv3 encoder + Cellpose-SAM readout.

    There is intentionally no DPT/UPerNet neck and no separate flow/prob head.
    DINOv3's final patch tokens are projected jointly to dy, dx and cell
    probability, then rearranged to full image resolution.
    """

    def __init__(self, config: CellposeDINOConfig):
        super().__init__()
        self.config = config
        self.backbone = DINOv3Backbone(
            DINOv3BackboneConfig(
                variant=config.variant,
                pretrained_path=config.pretrained_path,
                image_size=config.image_size,
                patch_size=config.patch_size,
                rdrop=config.rdrop,
                freeze=config.freeze_backbone,
                model_kwargs=config.backbone_kwargs,
            )
        )
        self.readout = CellposeSAMReadout(
            in_channels=self.backbone.hidden_size,
            patch_size=config.patch_size,
            nout=3,
        )

    @property
    def device(self) -> torch.device:
        return self.backbone.device

    def forward(
        self,
        pixel_values: torch.Tensor,
        return_features: bool = False,
    ) -> Dict[str, torch.Tensor]:
        backbone_out = self.backbone(pixel_values)
        patch_features = backbone_out["patch_feature"]
        dense_output = self.readout(patch_features)

        if dense_output.shape[-2:] != pixel_values.shape[-2:]:
            raise RuntimeError(
                "Cellpose-DINO readout produced spatial size "
                f"{tuple(dense_output.shape[-2:])}, expected "
                f"{tuple(pixel_values.shape[-2:])}"
            )

        outputs = {
            "flow_pred": dense_output[:, :2],
            "prob_pred": dense_output[:, 2:3],
        }
        if return_features:
            outputs["features"] = patch_features
        return outputs


def build_model(
    variant: str = "vitb",
    pretrained_path: Optional[str] = None,
    image_size: int = 1024,
    patch_size: int = 16,
    rdrop: float = 0.4,
    freeze_backbone: bool = False,
    backbone_kwargs: Optional[Dict[str, Any]] = None,
    **unexpected: Any,
) -> CellposeDINO:
    if unexpected:
        unknown = ", ".join(sorted(unexpected))
        raise TypeError(f"Unexpected Cellpose-DINO model options: {unknown}")
    return CellposeDINO(
        CellposeDINOConfig(
            variant=variant,
            pretrained_path=pretrained_path,
            image_size=image_size,
            patch_size=patch_size,
            rdrop=rdrop,
            freeze_backbone=freeze_backbone,
            backbone_kwargs=backbone_kwargs or {},
        )
    )
