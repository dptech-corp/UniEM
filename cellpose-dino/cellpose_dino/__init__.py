"""Cellpose-DINO: DINOv3 encoder with a Cellpose-SAM-style readout."""

from .loss.flow_prob_loss import FlowProbLoss, FlowProbLossConfig

__all__ = [
    "FlowProbLoss",
    "FlowProbLossConfig",
    "CellposeDINO",
    "CellposeDINOConfig",
    "CellposeSAMReadout",
    "build_model",
]


def __getattr__(name: str):
    if name in {
        "CellposeDINO",
        "CellposeDINOConfig",
        "CellposeSAMReadout",
        "build_model",
    }:
        from .model import (
            CellposeDINO,
            CellposeDINOConfig,
            CellposeSAMReadout,
            build_model,
        )

        return {
            "CellposeDINO": CellposeDINO,
            "CellposeDINOConfig": CellposeDINOConfig,
            "CellposeSAMReadout": CellposeSAMReadout,
            "build_model": build_model,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
