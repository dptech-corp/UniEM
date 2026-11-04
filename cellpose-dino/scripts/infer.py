#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Allow this documented entry point to run without an inherited PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellpose_dino.config import build_predictor_from_config, load_yaml_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CellposeDINO inference on image(s).")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--input", type=str, required=True, help="Image file or directory")
    parser.add_argument("--output", type=str, required=True, help="Output directory for masks")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mask.max() <= 255:
        Image.fromarray(mask.astype(np.uint8)).save(path)
    else:
        Image.fromarray(mask.astype(np.uint16)).save(path)


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
    return sorted([p for p in input_path.rglob("*") if p.suffix.lower() in exts])


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output)
    images = collect_images(input_path)
    if len(images) == 0:
        raise FileNotFoundError(f"No images found under {input_path}")

    config = load_yaml_config(args.config)
    predictor = build_predictor_from_config(config, checkpoint=args.checkpoint, device=args.device)

    for image_path in images:
        result = predictor.predict(image_path)
        mask = result["instance_mask"]
        rel = Path(image_path.name) if input_path.is_file() else image_path.relative_to(input_path)
        out_path = output_dir / rel.with_name(f"{rel.stem}_mask.png")
        save_mask(mask, out_path)
        print(
            f"{image_path} -> {out_path} "
            f"strategy={result['strategy']} size={result['orig_size']} instances={int(mask.max())}"
        )


if __name__ == "__main__":
    main()
