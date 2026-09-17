#!/usr/bin/env python3
"""Segment all images under ROOT with Cellpose-DINO, writing one LabelMe JSON
per image into OUT (mirroring relative paths: root/<rel>.png → out/<rel>.json).

Drop-in replacement for the uni-aims train_net.py segmentation step in
scripts/eval/eval_tide_whh.sh. The sharding scheme (crc32 of the relative
path) matches the seg_done check in that script, so multi-GPU and multi-job
shards compose:

    python cellpose_seg_folder.py \
        --root eval_work/scenario_gen --out eval/seg_image \
        --config ../../cellpose-dino/configs/train_dinov3_cellpose_1024.yaml \
        --checkpoint /path/to/checkpoint-30000 \
        --shard-id 0 --num-shards 4

Requires the cellpose-dino repo (default: sibling folder of Z-Image-tide,
override with CELLPOSE_DINO_ROOT).
"""

import argparse
import json
import os
import sys
import zlib
from pathlib import Path

_CELLPOSE_DINO_ROOT = os.environ.get(
    "CELLPOSE_DINO_ROOT",
    str(Path(__file__).resolve().parents[3] / "cellpose-dino"),
)
if _CELLPOSE_DINO_ROOT not in sys.path:
    sys.path.insert(0, _CELLPOSE_DINO_ROOT)

from cellpose_dino.config import build_predictor_from_config, load_yaml_config
from cellpose_dino.inference.export import mask_to_labelme

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cellpose-DINO folder segmentation → per-image LabelMe JSON.")
    p.add_argument("--root", type=str, required=True, help="Root dir of images (searched recursively).")
    p.add_argument("--out", type=str, required=True, help="Output dir for LabelMe JSONs (mirrors rel paths).")
    p.add_argument("--config", type=str, required=True, help="cellpose-dino yaml config.")
    p.add_argument("--checkpoint", type=str, required=True, help="cellpose-dino checkpoint dir or legacy .pth.")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--label", type=str, default="Object", help="LabelMe polygon label.")
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    return p.parse_args()


def in_shard(rel: str, shard_id: int, num_shards: int) -> bool:
    return num_shards <= 1 or zlib.crc32(rel.encode("utf-8")) % num_shards == shard_id


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    out = Path(args.out)

    images = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    images = [p for p in images if in_shard(p.relative_to(root).as_posix(), args.shard_id, args.num_shards)]
    if not images:
        print(f"[progress][cellpose_seg] no images to process under {root} "
              f"(shard {args.shard_id}/{args.num_shards})")
        return

    config = load_yaml_config(args.config)
    predictor = build_predictor_from_config(config, checkpoint=args.checkpoint, device=args.device)

    total = len(images)
    done = 0
    for i, image_path in enumerate(images, 1):
        rel = image_path.relative_to(root)
        json_path = out / rel.with_suffix(".json")
        if json_path.is_file() and json_path.stat().st_size > 0:
            done += 1
            continue

        result = predictor.predict(image_path)
        mask = result["instance_mask"]

        labelme = mask_to_labelme(mask, image_path.name, label=args.label)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(labelme, f, indent=2, ensure_ascii=False)
        done += 1

        if i == 1 or i % 20 == 0 or i == total:
            print(f"[progress][cellpose_seg] shard {args.shard_id}/{args.num_shards} "
                  f"{i}/{total} instances={int(mask.max())} {rel}", flush=True)

    print(f"[progress][cellpose_seg] done: {done}/{total} jsons (shard {args.shard_id}/{args.num_shards})")


if __name__ == "__main__":
    main()
