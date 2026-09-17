"""Cached Dataset for Z-Image TIDE training.

Loads pre-computed VAE latents and text embeddings from disk.
Only applies random HFlip / VFlip augmentation during training
(flipping a 2D latent tensor is equivalent to flipping the decoded image
for a convolutional VAE with symmetric padding — a standard approximation).

Removes the need for VAE and text_encoder to be resident on GPU during training.
"""

import os
import random
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

from .dataset import process_metadata
from .precompute_cache import _file_hash, get_cache_dir


class CachedControlNetDataset(Dataset):
    """Dataset A (cached): loads VAE latents + text embeddings from disk.

    Args:
        cache_dir:     Directory containing .pt cache files for this dataset.
        metadata_path: JSONL metadata file (used to determine sample order).
        hflip:         Random horizontal flip in latent space (p=0.5).
        vflip:         Random vertical flip in latent space (p=0.5).
    """

    def __init__(
        self,
        cache_dir: str,
        metadata_path: str,
        hflip: bool = True,
        vflip: bool = True,
    ):
        self.cache_dir = cache_dir
        self.hflip = hflip
        self.vflip = vflip

        _, all_names = process_metadata(metadata_path)

        # Keep only samples that are actually cached (allows partial cache)
        valid = []
        missing = 0
        for fn in all_names:
            if os.path.exists(os.path.join(cache_dir, _file_hash(fn) + ".pt")):
                valid.append(fn)
            else:
                missing += 1

        if missing:
            print(f"[CachedDataset] WARNING: {missing} samples missing from cache — skipped.")
        print(f"[CachedDataset] Using {len(valid)} cached samples from {cache_dir}")

        self.file_names = valid

    def __len__(self) -> int:
        return len(self.file_names)

    def __getitem__(self, index: int) -> dict:
        fn   = self.file_names[index]
        path = os.path.join(self.cache_dir, _file_hash(fn) + ".pt")
        data = torch.load(path, map_location="cpu", weights_only=True)

        image_lat = data["image_latent"].float()
        depth_lat = data["depth_latent"].float()
        mask_lat  = data["mask_latent"].float()
        text_emb  = data["text_embed"]             # (L_valid, D)  kept as-is (float16 ok)

        # Random flip augmentation – applied identically to all three latents
        if self.hflip and random.random() < 0.5:
            image_lat = image_lat.flip(-1)
            depth_lat = depth_lat.flip(-1)
            mask_lat  = mask_lat.flip(-1)

        if self.vflip and random.random() < 0.5:
            image_lat = image_lat.flip(-2)
            depth_lat = depth_lat.flip(-2)
            mask_lat  = mask_lat.flip(-2)

        return {
            "image_latent": image_lat,   # (C, H_lat, W_lat)
            "depth_latent": depth_lat,
            "mask_latent":  mask_lat,
            "text_embed":   text_emb,    # (L_valid, cap_dim)
        }


class CachedControlNetDatasetImageOnly(CachedControlNetDataset):
    """Dataset B (cached): image + text only — depth/mask latents zeroed.

    Used for the p_split image-only training path.
    """

    def __getitem__(self, index: int) -> dict:
        example = super().__getitem__(index)
        example["depth_latent"] = torch.zeros_like(example["depth_latent"])
        example["mask_latent"]  = torch.zeros_like(example["mask_latent"])
        return example


# ============================================================
# Collate
# ============================================================

def cached_collate_fn(examples: List[dict]) -> dict:
    """Collate cached examples.

    image/depth/mask latents are stacked into (B, C, H, W) tensors.
    text_embed is returned as List[(L_i, D)] since lengths vary per sample.
    """
    image_latents = torch.stack([e["image_latent"] for e in examples])
    depth_latents = torch.stack([e["depth_latent"] for e in examples])
    mask_latents  = torch.stack([e["mask_latent"]  for e in examples])
    text_embeds   = [e["text_embed"] for e in examples]   # variable-length list

    return {
        "image_latents": image_latents,    # (B, C, H_lat, W_lat)
        "depth_latents": depth_latents,
        "mask_latents":  mask_latents,
        "text_embeds":   text_embeds,      # List[Tensor(L_i, D)]
    }
