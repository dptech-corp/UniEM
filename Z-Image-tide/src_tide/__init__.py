"""Z-Image TIDE: three-branch joint generation (image + depth + mask).

Based on Z-Image-base with TIDE-style multi-branch diffusion architecture.
"""

from .pipeline.tan_modules import TIDE_TANs, TAN, JointTAN
from .pipeline.mini_transformer import MiniZImageTransformer
from .pipeline.tide_transformer import TIDETransformerModel, DEFAULT_TARGET_IDS
from .pipeline.pipeline_tide import generate_tide
from .data.dataset import (
    ControlNetDataset,
    ControlNetDatasetImageOnly,
    collate_fn,
    precompute_tokenizations,
    process_metadata,
)

__all__ = [
    "TIDETransformerModel",
    "MiniZImageTransformer",
    "TIDE_TANs",
    "TAN",
    "JointTAN",
    "generate_tide",
    "DEFAULT_TARGET_IDS",
    "ControlNetDataset",
    "ControlNetDatasetImageOnly",
    "collate_fn",
    "precompute_tokenizations",
    "process_metadata",
]
