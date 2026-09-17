"""Standalone data pre-computation script for Z-Image TIDE.

Pre-computes VAE latents and text encoder embeddings for all samples in
one or more JSONL metadata files, and caches them under `--cache_root`.

Supports single-GPU and multi-GPU (via `accelerate launch`):
  - Each GPU processes a disjoint shard of the sample list.
  - Already-cached samples are skipped (safe to resume at any time).

Log files are written to `--log_dir` (default: ./logs) with a timestamp
embedded in the filename: precompute_<YYYYMMDD_HHMMSS>_rank<N>.log

Usage examples:
    # Single GPU / CPU
    python src_tide/precompute_data.py \\
        --model_path /path/to/z-image-base \\
        --train_data_dir /path/to/images \\
        --metadata_paths data_info/a.jsonl data_info/b.jsonl \\
        --resolution 512 \\
        --multi_condition \\
        --cache_root /instrument/micro_img/users/wanghuihan/data/tide_cache

    # Multi-GPU (4 cards)
    accelerate launch --num_processes 4 src_tide/precompute_data.py \\
        --model_path /path/to/z-image-base \\
        --train_data_dir /path/to/images \\
        --metadata_paths data_info/a.jsonl data_info/b.jsonl \\
        --resolution 512 \\
        --multi_condition
"""

import argparse
import gc
import hashlib
import json
import logging
import os
import random as py_random
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import albumentations as A
import cv2
import numpy as np
import torch
from tqdm import tqdm
from torchvision import transforms as T

# ---- Accelerate (handles both single and multi-GPU gracefully) ----
from accelerate import Accelerator
from accelerate.utils import set_seed

# ---- Z-Image loader ----
_ZIMAGE_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _ZIMAGE_SRC not in sys.path:
    sys.path.insert(0, _ZIMAGE_SRC)
from utils.loader import load_from_local_dir

# ---- src_tide helpers ----
_SRC_TIDE = os.path.abspath(os.path.dirname(__file__))
if _SRC_TIDE not in sys.path:
    sys.path.insert(0, _SRC_TIDE)
from data.dataset import encode_instance_map, process_metadata
from data.precompute_cache import (
    _file_hash,
    _sample_seed,
    _build_aug,
    _write_index,
    get_cache_dir,
)

# Default cache root
_DEFAULT_CACHE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "tide_cache")
)


# ============================================================
# Logging setup
# ============================================================

def setup_logger(log_dir: str, rank: int, timestamp: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"precompute_{timestamp}_rank{rank}.log")

    logger = logging.getLogger(f"precompute.rank{rank}")
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler (only rank 0 to avoid clutter)
    if rank == 0:
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(fmt)
        logger.addHandler(ch)

    return logger, log_file


# ============================================================
# Core per-metadata precomputation (shard-aware)
# ============================================================

@torch.no_grad()
def precompute_shard(
    *,
    data_root: str,
    metadata_path: str,
    cache_dir: str,
    vae,
    text_encoder,
    tokenizer,
    resolution: int,
    multi_condition: bool,
    max_sequence_length: int,
    device: torch.device,
    save_dtype: torch.dtype,
    rank: int,
    world_size: int,
    logger: logging.Logger,
):
    """Pre-compute the shard of samples that belongs to this `rank`."""
    os.makedirs(cache_dir, exist_ok=True)

    prompts, file_names = process_metadata(metadata_path)
    total = len(file_names)

    # --- Assign shard ---
    shard_indices = list(range(rank, total, world_size))
    shard_names   = [file_names[i] for i in shard_indices]
    shard_prompts = [prompts[i]    for i in shard_indices]

    # --- Filter already-cached ---
    to_compute = [
        (fn, pr)
        for fn, pr in zip(shard_names, shard_prompts)
        if not os.path.exists(os.path.join(cache_dir, _file_hash(fn) + ".pt"))
    ]
    already_done = len(shard_names) - len(to_compute)

    logger.info(
        f"[{metadata_path}] total={total}  shard={len(shard_names)}  "
        f"cached={already_done}  to_compute={len(to_compute)}"
    )

    if not to_compute:
        logger.info("All shard samples already cached — skipping.")
        return

    scaling_factor = getattr(vae.config, "scaling_factor", 0.18215)
    shift_factor   = getattr(vae.config, "shift_factor", None) or 0.0
    to_tensor_norm = T.Compose([T.ToTensor(), T.Normalize([0.5], [0.5])])
    aug_pipeline   = _build_aug(resolution, multi_condition)

    n_errors = 0
    for fn, prompt in tqdm(
        to_compute,
        desc=f"[rank{rank}] {Path(metadata_path).stem}",
        unit="sample",
        position=rank,
        leave=True,
    ):
        cache_path = os.path.join(cache_dir, _file_hash(fn) + ".pt")

        seed = _sample_seed(fn)
        py_random.seed(seed)
        np.random.seed(seed % (2 ** 32))

        try:
            # ---- Load images ----
            image = cv2.imread(os.path.join(data_root, fn))
            if image is None:
                raise FileNotFoundError(f"Image not found: {fn}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            flow_path = os.path.join(data_root, fn.replace(".png", "_flowmap.png"))
            flow_gt   = cv2.imread(flow_path)
            if flow_gt is None:
                flow_gt = np.zeros_like(image)
            else:
                flow_gt = cv2.cvtColor(flow_gt, cv2.COLOR_BGR2RGB)

            npy_path    = os.path.join(data_root, fn.replace(".png", ".npy"))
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

            # ---- Build control image ----
            instance_img = encode_instance_map(instance_gt)
            c_img = np.concatenate([instance_img, flow_gt], axis=2) if multi_condition else instance_img

            # ---- Augment (deterministic) ----
            aug      = aug_pipeline(image=image, mask=c_img)
            image_aug = aug["image"]
            c_aug     = aug["mask"]

            c_tensor    = T.ToTensor()(c_aug)
            img_tensor  = to_tensor_norm(image_aug)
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
            msgs      = [{"role": "user", "content": prompt}]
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

            out      = text_encoder(input_ids=input_ids, attention_mask=attn_mask,
                                    output_hidden_states=True)
            text_emb = out.hidden_states[-2][0][attn_mask[0]]
            text_emb = text_emb.cpu().to(save_dtype)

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
            logger.warning(f"SKIP {fn}: {exc}")
            continue

    logger.info(
        f"[{Path(metadata_path).stem}] rank{rank} done — "
        f"processed {len(to_compute) - n_errors}, errors {n_errors}"
    )


# ============================================================
# Argument parser
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Pre-compute VAE latents + text embeddings for Z-Image TIDE training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_path",    type=str, required=True,
                        help="Path to Z-Image base model directory.")
    parser.add_argument("--train_data_dir", type=str, required=True,
                        help="Root directory for images / flowmaps / npy instance maps.")
    parser.add_argument("--metadata_paths", type=str, nargs="+", required=True,
                        help="One or more JSONL metadata files to process.")
    parser.add_argument("--cache_root",   type=str, default=_DEFAULT_CACHE_ROOT,
                        help="Root directory for cached .pt files.")
    parser.add_argument("--resolution",   type=int, default=512)
    parser.add_argument("--multi_condition", action="store_true",
                        help="Use 6-channel control image (mask + flow). "
                             "Must match training setting.")
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--save_dtype",   type=str, default="fp16",
                        choices=["fp16", "bf16", "fp32"],
                        help="Storage dtype for cached tensors.")
    parser.add_argument("--log_dir",      type=str, default="./logs",
                        help="Directory for log files.")
    parser.add_argument("--seed",         type=int, default=42)
    parser.add_argument("--force_recompute", action="store_true",
                        help="Delete existing cache for the given metadata and recompute.")
    return parser.parse_args()


# ============================================================
# Main
# ============================================================

def main():
    args  = parse_args()
    accel = Accelerator()

    rank       = accel.process_index
    world_size = accel.num_processes
    device     = accel.device

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger, log_file = setup_logger(args.log_dir, rank, timestamp)

    if args.seed is not None:
        set_seed(args.seed)

    save_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.save_dtype]

    logger.info("=" * 60)
    logger.info("Z-Image TIDE — Data Pre-computation")
    logger.info(f"  rank / world_size : {rank} / {world_size}")
    logger.info(f"  device            : {device}")
    logger.info(f"  cache_root        : {args.cache_root}")
    logger.info(f"  resolution        : {args.resolution}")
    logger.info(f"  multi_condition   : {args.multi_condition}")
    logger.info(f"  save_dtype        : {args.save_dtype}")
    logger.info(f"  log file          : {log_file}")
    logger.info(f"  metadata files    : {args.metadata_paths}")
    logger.info("=" * 60)

    # ---- Load models (all processes load independently) ----
    logger.info(f"Loading Z-Image base from {args.model_path} ...")
    components   = load_from_local_dir(args.model_path, device="cpu")
    vae          = components["vae"].eval()
    text_encoder = components["text_encoder"].eval()
    tokenizer    = components["tokenizer"]

    vae.requires_grad_(False).to(device, dtype=save_dtype)
    text_encoder.requires_grad_(False).to(device, dtype=save_dtype)
    logger.info("Models loaded.")

    # ---- Process each metadata file ----
    for meta_path in args.metadata_paths:
        if not os.path.exists(meta_path):
            logger.error(f"Metadata file not found: {meta_path} — skipping.")
            continue

        cache_dir = get_cache_dir(
            args.cache_root, meta_path, args.resolution, args.multi_condition
        )

        # Force recompute: main process clears existing cache
        if args.force_recompute and rank == 0 and os.path.isdir(cache_dir):
            import shutil
            logger.info(f"--force_recompute: removing {cache_dir}")
            shutil.rmtree(cache_dir)

        # Wait for rank-0 cleanup before all ranks start writing
        accel.wait_for_everyone()

        precompute_shard(
            data_root=args.train_data_dir,
            metadata_path=meta_path,
            cache_dir=cache_dir,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            resolution=args.resolution,
            multi_condition=args.multi_condition,
            max_sequence_length=args.max_sequence_length,
            device=device,
            save_dtype=save_dtype,
            rank=rank,
            world_size=world_size,
            logger=logger,
        )

        # Rank-0 writes the index.json after all ranks finish
        accel.wait_for_everyone()
        if rank == 0:
            _, file_names = process_metadata(meta_path)
            _write_index(cache_dir, meta_path, args.resolution, args.multi_condition, file_names)
            logger.info(f"index.json written → {cache_dir}")

    # ---- Done ----
    accel.wait_for_everyone()
    logger.info("All metadata files processed. Precomputation complete.")

    # Free GPU memory
    del vae, text_encoder
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
