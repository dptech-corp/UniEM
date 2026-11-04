#!/usr/bin/env python3
"""Segment flowmap images with Cellpose-DINO and export LabelMe JSON.

Replaces the old uniaims/detectron2-based infer_distributed.py. For every
image found (recursively) under --datadir, runs Cellpose-DINO instance
segmentation and writes a LabelMe JSON next to the image (<stem>.json),
which is what test_controlnet_with_genmask_260113.py consumes as the
instance condition. Optionally also mirrors JSONs into --output_json_dir
and overlay visualizations into --output_vis_dir.

Multi-GPU: launch one process per GPU with the same --num-shards and a
different --shard-id (interleave sharding by crc32 of the relative path).

Requires the cellpose-dino repo (sibling folder ../cellpose-dino, or set
CELLPOSE_DINO_ROOT) and a trained checkpoint, e.g.:

    python infer_cellpose_dino.py \
        --datadir /path/to/flowmap_out/xxx \
        --config /path/to/cellpose-dino-vitl1024-sem/config.yaml \
        --checkpoint /path/to/checkpoint-30000 \
        --output_vis_dir /path/to/vis
"""

import argparse
import json
import os
import sys
import zlib
from pathlib import Path

import cv2

_CELLPOSE_DINO_ROOT = os.environ.get(
    "CELLPOSE_DINO_ROOT",
    str(Path(__file__).resolve().parents[2] / "cellpose-dino"),
)
if _CELLPOSE_DINO_ROOT not in sys.path:
    sys.path.insert(0, _CELLPOSE_DINO_ROOT)

from cellpose_dino.config import build_predictor_from_config, load_yaml_config
from cellpose_dino.inference.export import mask_to_labelme, mask_to_vis, read_image_bgr_uint8

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cellpose-DINO segmentation of flowmap images → LabelMe JSON.")
    p.add_argument("--datadir", type=str, required=True, help="Root dir of flowmap images (searched recursively).")
    p.add_argument("--config", type=str, required=True, help="cellpose-dino yaml config.")
    p.add_argument("--checkpoint", type=str, required=True, help="cellpose-dino checkpoint dir or legacy .pth.")
    p.add_argument("--output_json_dir", type=str, default="",
                   help="Optional mirror dir for JSONs (mirrors relative paths). JSONs are always "
                        "written next to the source image as well.")
    p.add_argument("--output_vis_dir", type=str, default="", help="Optional dir for overlay visualizations.")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--label", type=str, default="Object", help="LabelMe polygon label.")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    return p.parse_args()


def in_shard(rel: str, shard_id: int, num_shards: int) -> bool:
    return num_shards <= 1 or zlib.crc32(rel.encode("utf-8")) % num_shards == shard_id


def main() -> None:
    args = parse_args()
    datadir = Path(args.datadir)
    if not datadir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {datadir}")
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("Invalid shard ID/count.")
    images = sorted(p for p in datadir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise FileNotFoundError(f"No images found under {datadir}")
    images = [p for p in images if in_shard(p.relative_to(datadir).as_posix(), args.shard_id, args.num_shards)]
    if not images:
        print(f"[infer_cellpose_dino] no images to process under {datadir} "
              f"(shard {args.shard_id}/{args.num_shards})")
        return

    config = load_yaml_config(args.config)
    predictor = build_predictor_from_config(config, checkpoint=args.checkpoint, device=args.device)

    json_mirror = Path(args.output_json_dir) if args.output_json_dir else None
    vis_dir = Path(args.output_vis_dir) if args.output_vis_dir else None

    total = len(images)
    for i, image_path in enumerate(images, 1):
        rel = image_path.relative_to(datadir)
        json_path = image_path.with_suffix(".json")
        if json_path.is_file() and json_path.stat().st_size > 0:
            continue

        result = predictor.predict(image_path)
        mask = result["instance_mask"]

        labelme = mask_to_labelme(mask, image_path.name, label=args.label)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(labelme, f, indent=2, ensure_ascii=False)

        if json_mirror is not None:
            mirror_path = json_mirror / rel.with_suffix(".json")
            mirror_path.parent.mkdir(parents=True, exist_ok=True)
            with open(mirror_path, "w", encoding="utf-8") as f:
                json.dump(labelme, f, indent=2, ensure_ascii=False)

        if vis_dir is not None:
            vis_path = vis_dir / rel.with_suffix(".png")
            vis_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(vis_path), mask_to_vis(read_image_bgr_uint8(image_path), mask))

        if i == 1 or i % 20 == 0 or i == total:
            print(f"[infer_cellpose_dino] shard {args.shard_id}/{args.num_shards} "
                  f"{i}/{total} instances={int(mask.max())} {rel}")

    print(f"[infer_cellpose_dino] done: {total} images (shard {args.shard_id}/{args.num_shards})")


if __name__ == "__main__":
    main()
