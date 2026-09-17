"""Symmetric paired generation for Z-Image.

For fluorescence data, callers can consistently map branch A to truth and
branch B to detection while both branches retain equal model capacity, loss
weight, and bidirectional interaction.
"""

from .data import (
    PairedImageDataset,
    load_pair_metadata,
    paired_collate_fn,
    process_pair_metadata,
)
from .pipeline import (
    DEFAULT_PAIR_TARGET_IDS,
    DualBranchLoRALinear,
    PairTANs,
    PairZImageTransformer,
    SpatialTAN,
    generate_pair,
    inject_pair_lora,
    iter_pair_lora_modules,
)
from .training import (
    DEFAULT_LORA_TARGET_MODULES,
    PairFlowMatchingOutput,
    attach_pair_lora,
    cast_trainable_parameters,
    load_pair_adapters,
    paired_flow_matching_loss,
    register_pair_save_load_hooks,
    save_pair_adapters,
    vae_encode_batch,
)

__all__ = [
    "DEFAULT_LORA_TARGET_MODULES",
    "DEFAULT_PAIR_TARGET_IDS",
    "DualBranchLoRALinear",
    "PairFlowMatchingOutput",
    "PairTANs",
    "PairZImageTransformer",
    "PairedImageDataset",
    "SpatialTAN",
    "attach_pair_lora",
    "cast_trainable_parameters",
    "generate_pair",
    "inject_pair_lora",
    "iter_pair_lora_modules",
    "load_pair_adapters",
    "load_pair_metadata",
    "paired_collate_fn",
    "paired_flow_matching_loss",
    "process_pair_metadata",
    "register_pair_save_load_hooks",
    "save_pair_adapters",
    "vae_encode_batch",
]
