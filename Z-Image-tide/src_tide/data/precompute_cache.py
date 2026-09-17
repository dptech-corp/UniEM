"""Pre-compute and cache VAE latents + text embeddings for Z-Image TIDE training.

Strategy:
  - For each sample, apply spatial augmentation **once** with a fixed per-sample seed
    (so the cache is deterministic and resumable).
  - Encode through VAE → save image/depth/mask latents.
  - Encode through text_encoder → save per-sample text embedding (variable length).
  - During training, only random HFlip/VFlip are applied (correct in latent space).

Cache layout:
    {cache_root}/
    └── {tag}/           # tag = "{metadata_stem}_{resolution}_{multi|single}"
        ├── index.json   # maps file_name -> cache filename, records config
        └── {md5}.pt     # one file per sample

Each .pt file contains:
    {
        "file_name":    str,
        "image_latent": Tensor(C, H_lat, W_lat)  float16,
        "depth_latent": Tensor(C, H_lat, W_lat)  float16,
        "mask_latent":  Tensor(C, H_lat, W_lat)  float16,
        "text_embed":   Tensor(L_valid, cap_dim) float16,
    }
"""

import gc
import hashlib
import json
import os
import random as py_random
from pathlib import Path
from typing import Optional

import albumentations as A
import cv2
import numpy as np
import torch
from torchvision import transforms as T
from tqdm import tqdm

from .dataset import encode_instance_map, process_metadata


# ============================================================
# Cache key helpers
# ============================================================

def _file_hash(file_name: str) -> str:
    """MD5 of file_name → safe filename."""
    return hashlib.md5(file_name.encode()).hexdigest()


def _sample_seed(file_name: str) -> int:
    """Deterministic augmentation seed from file_name."""
    return int(hashlib.md5(file_name.encode()).hexdigest(), 16) % (2 ** 31)


def make_cache_tag(metadata_path: str, resolution: int, multi_condition: bool) -> str:
    """Build a unique sub-directory name for this (metadata, resolution, condition) combo."""
    stem = Path(metadata_path).stem
    cond = "multi" if multi_condition else "single"
    return f"{stem}_{resolution}_{cond}"


def get_cache_dir(cache_root: str, metadata_path: str, resolution: int, multi_condition: bool) -> str:
    tag = make_cache_tag(metadata_path, resolution, multi_condition)
    return os.path.join(cache_root, tag)


# ============================================================
# Build augmentation pipeline (no flip – applied during training)
# ============================================================

def _build_aug(resolution: int, multi_condition: bool) -> A.Compose:
    mask_pad_value = [0, 0, 0, 2, 127, 127] if multi_condition else [0, 0, 0]
    return A.Compose([
        A.RandomScale(scale_limit=0.1, p=0.6),
        A.PadIfNeeded(
            min_height=resolution,
            min_width=resolution,
            border_mode=cv2.BORDER_CONSTANT,
            value=[0, 0, 0],
            mask_value=mask_pad_value,
        ),
        A.CropNonEmptyMaskIfExists(width=resolution, height=resolution, p=1),
    ])


# ============================================================
# Core precomputation function
# ============================================================

@torch.no_grad()
def precompute_cache(
    data_root: str,
    metadata_path: str,
    cache_root: str,
    vae,
    text_encoder,
    tokenizer,
    resolution: int = 512,
    multi_condition: bool = True,
    max_sequence_length: int = 512,
    device: Optional[torch.device] = None,
    save_dtype: torch.dtype = torch.float16,
) -> str:
    """Pre-compute VAE latents + text embeddings for all samples in `metadata_path`.

    Skips samples whose cache files already exist (safe to resume).

    Args:
        data_root:           Image/flowmap/npy root directory.
        metadata_path:       JSONL metadata file.
        cache_root:          Root directory for all caches
                             (e.g. /instrument/micro_img/users/wanghuihan/data/tide_cache).
        vae:                 VAE model (eval mode, on `device`).
        text_encoder:        Text encoder (eval mode, on `device`).
        tokenizer:           Tokenizer with apply_chat_template.
        resolution:          Spatial crop resolution.
        multi_condition:     Whether to use 6-ch (mask+flow) or 3-ch (mask only) control.
        max_sequence_length: Max token length for text encoder.
        device:              Computation device. Inferred from vae if None.
        save_dtype:          Storage dtype (float16 to save disk space).

    Returns:
        Path to the cache directory for this (metadata, resolution, condition) combo.
    """
    if device is None:
        device = next(vae.parameters()).device

    cache_dir = get_cache_dir(cache_root, metadata_path, resolution, multi_condition)
    os.makedirs(cache_dir, exist_ok=True)

    # ---- Load metadata ----
    prompts, file_names = process_metadata(metadata_path)
    total = len(file_names)

    # ---- Determine what still needs computing ----
    to_compute = []
    for fn, prompt in zip(file_names, prompts):
        cache_path = os.path.join(cache_dir, _file_hash(fn) + ".pt")
        if not os.path.exists(cache_path):
            to_compute.append((fn, prompt))

    n_already = total - len(to_compute)
    print(f"\n[Cache] {metadata_path}")
    print(f"  cache_dir  : {cache_dir}")
    print(f"  total      : {total}  |  cached: {n_already}  |  to compute: {len(to_compute)}")

    if not to_compute:
        print("[Cache] All samples cached. Skipping precomputation.\n")
        _write_index(cache_dir, metadata_path, resolution, multi_condition, file_names)
        return cache_dir

    # ---- Models to eval mode ----
    vae.eval()
    text_encoder.eval()
    scaling_factor = getattr(vae.config, "scaling_factor", 0.18215)
    shift_factor   = getattr(vae.config, "shift_factor", None) or 0.0

    to_tensor_norm = T.Compose([T.ToTensor(), T.Normalize([0.5], [0.5])])
    aug_pipeline   = _build_aug(resolution, multi_condition)
    n_errors = 0

    for fn, prompt in tqdm(to_compute, desc="Precomputing cache", unit="sample"):
        cache_path = os.path.join(cache_dir, _file_hash(fn) + ".pt")

        # Fixed seed per sample so augmentation is deterministic and reproducible
        seed = _sample_seed(fn)
        py_random.seed(seed)
        np.random.seed(seed % (2 ** 32))

        try:
            # ---- Load raw images ----
            image = cv2.imread(os.path.join(data_root, fn))
            if image is None:
                raise FileNotFoundError(f"Image not found: {fn}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            flow_path = os.path.join(data_root, fn.replace(".png", "_flowmap.png"))
            flow_gt = cv2.imread(flow_path)
            if flow_gt is None:
                flow_gt = np.zeros_like(image)
            else:
                flow_gt = cv2.cvtColor(flow_gt, cv2.COLOR_BGR2RGB)

            npy_path = os.path.join(data_root, fn.replace(".png", ".npy"))
            instance_gt = (
                np.load(npy_path) if os.path.exists(npy_path)
                else np.zeros(image.shape[:2], dtype=np.int32)
            )
            instance_num = int(instance_gt.max())

            # ---- Optional downscale ----
            h, w = image.shape[:2]
            if min(h, w) > 768 and instance_num < 250:
                scale = 768 / min(h, w)
                nw, nh = round(w * scale), round(h * scale)
                image       = cv2.resize(image,       (nw, nh), interpolation=cv2.INTER_LINEAR)
                flow_gt     = cv2.resize(flow_gt,     (nw, nh), interpolation=cv2.INTER_LINEAR)
                instance_gt = cv2.resize(instance_gt, (nw, nh), interpolation=cv2.INTER_NEAREST)

            # ---- Build 3- or 6-channel control image ----
            instance_img = encode_instance_map(instance_gt)
            c_img = np.concatenate([instance_img, flow_gt], axis=2) if multi_condition else instance_img

            # ---- Augment (deterministic via seed above) ----
            aug = aug_pipeline(image=image, mask=c_img)
            image_aug = aug["image"]
            c_aug     = aug["mask"]

            # ---- To pixel tensors ----
            c_tensor    = T.ToTensor()(c_aug)           # [0, 1]
            img_tensor  = to_tensor_norm(image_aug)     # [-1, 1]
            mask_pixels = c_tensor[:3]
            flow_pixels = c_tensor[3:] if multi_condition else torch.zeros(3, resolution, resolution)

            # ---- VAE encode ----
            def _vae_encode(px: torch.Tensor) -> torch.Tensor:
                x = px.unsqueeze(0).to(device, dtype=save_dtype)
                h = vae.encoder(x)
                if vae.quant_conv is not None:
                    h = vae.quant_conv(h)
                mean, logvar = torch.chunk(h, 2, dim=1)
                logvar = torch.clamp(logvar, -30.0, 20.0)
                std = torch.exp(0.5 * logvar)
                latent = mean + std * torch.randn_like(mean)
                latent = (latent - shift_factor) * scaling_factor
                return latent[0].cpu().to(save_dtype)

            image_latent = _vae_encode(img_tensor)
            depth_latent = _vae_encode(flow_pixels)
            mask_latent  = _vae_encode(mask_pixels)

            # ---- Text encode ----
            msgs = [{"role": "user", "content": prompt}]
            formatted = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            inputs = tokenizer(
                formatted,
                padding="max_length",
                max_length=max_sequence_length,
                truncation=True,
                return_tensors="pt",
            )
            input_ids = inputs.input_ids.to(device)
            attn_mask = inputs.attention_mask.to(device).bool()

            out       = text_encoder(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
            text_emb  = out.hidden_states[-2][0][attn_mask[0]]  # (L_valid, D)
            text_emb  = text_emb.cpu().to(save_dtype)

            # ---- Save ----
            torch.save(
                {
                    "file_name":    fn,
                    "image_latent": image_latent,
                    "depth_latent": depth_latent,
                    "mask_latent":  mask_latent,
                    "text_embed":   text_emb,
                },
                cache_path,
            )

        except Exception as exc:
            n_errors += 1
            print(f"\n[Cache] WARNING: skipped {fn} — {exc}")
            continue

    print(f"[Cache] Done. Errors: {n_errors} / {len(to_compute)}\n")
    _write_index(cache_dir, metadata_path, resolution, multi_condition, file_names)
    return cache_dir


# ============================================================
# Index file (human-readable summary + config record)
# ============================================================

def _write_index(cache_dir, metadata_path, resolution, multi_condition, file_names):
    """Write / overwrite index.json for documentation and quick config checks."""
    cached_count = sum(
        1 for fn in file_names
        if os.path.exists(os.path.join(cache_dir, _file_hash(fn) + ".pt"))
    )
    index = {
        "metadata_path":  str(metadata_path),
        "resolution":     resolution,
        "multi_condition": multi_condition,
        "total_samples":  len(file_names),
        "cached_samples": cached_count,
        "file_map": {fn: _file_hash(fn) + ".pt" for fn in file_names},
    }
    with open(os.path.join(cache_dir, "index.json"), "w") as f:
        json.dump(index, f, indent=2)


def cache_exists(cache_root: str, metadata_path: str, resolution: int, multi_condition: bool) -> bool:
    """Return True only if ALL samples in metadata are cached."""
    cache_dir = get_cache_dir(cache_root, metadata_path, resolution, multi_condition)
    index_path = os.path.join(cache_dir, "index.json")
    if not os.path.exists(index_path):
        return False
    with open(index_path) as f:
        idx = json.load(f)
    return idx.get("cached_samples", 0) >= idx.get("total_samples", 1)
