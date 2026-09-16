"""Offline shape tests for the Cellpose-DINO model and CP-SAM readout."""
from __future__ import annotations

from unittest.mock import patch

import torch
import torch.nn as nn

from cellpose_dino.backbone import DINOV3_VARIANTS, DINOv3BackboneConfig
from cellpose_dino.model import CellposeDINO, CellposeDINOConfig, CellposeSAMReadout


class FakeBackbone(nn.Module):
    def __init__(self, config: DINOv3BackboneConfig):
        super().__init__()
        self.config = config
        self.hidden_size = DINOV3_VARIANTS[config.variant]["hidden_size"]
        self.patch_size = config.patch_size
        self.anchor = nn.Parameter(torch.zeros(()))

    @property
    def device(self) -> torch.device:
        return self.anchor.device

    def forward(self, pixel_values: torch.Tensor):
        batch, _, height, width = pixel_values.shape
        features = torch.randn(
            batch,
            self.hidden_size,
            height // self.patch_size,
            width // self.patch_size,
            device=pixel_values.device,
        )
        return {"patch_feature": features}


def test_readout() -> None:
    for patch_size in (8, 16):
        readout = CellposeSAMReadout(32, patch_size)
        features = torch.randn(2, 32, 4, 5)
        output = readout(features)
        assert output.shape == (2, 3, 4 * patch_size, 5 * patch_size)


def test_variants() -> None:
    with patch("cellpose_dino.model.DINOv3Backbone", FakeBackbone):
        for variant in ("vits", "vitb", "vitl", "vith"):
            for patch_size in (8, 16):
                model = CellposeDINO(
                    CellposeDINOConfig(
                        variant=variant,
                        image_size=64,
                        patch_size=patch_size,
                    )
                )
                outputs = model(torch.randn(1, 3, 64, 64), return_features=True)
                assert outputs["flow_pred"].shape == (1, 2, 64, 64)
                assert outputs["prob_pred"].shape == (1, 1, 64, 64)
                expected_grid = 64 // patch_size
                assert outputs["features"].shape == (
                    1,
                    DINOV3_VARIANTS[variant]["hidden_size"],
                    expected_grid,
                    expected_grid,
                )


def test_config_validation() -> None:
    for variant in ("vits", "vitb", "vitl", "vith"):
        DINOv3BackboneConfig(variant=variant)
    try:
        DINOv3BackboneConfig(variant="vitg")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown DINO variant should fail")


if __name__ == "__main__":
    test_readout()
    test_variants()
    test_config_validation()
    print("Cellpose-DINO architecture smoke test passed")
