#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from cellpose_dino.config import build_predictor_from_config, load_yaml_config
from cellpose_dino.dataset.lmdb_store import LMDBReader
from cellpose_dino.inference.export import save_vis, save_vis_and_json

logger = logging.getLogger(__name__)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run CellposeDINO on a folder of images; save overlay vis and optional LabelMe JSON."
    )
    parser.add_argument("--config", type=str, required=True, help="Training/inference yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint directory or legacy .pth")
    parser.add_argument("--input-dir", type=str, default="", help="Folder containing images")
    parser.add_argument(
        "--from-lmdb",
        type=str,
        default="",
        help="Read image paths from an LMDB (uses file_name in each sample)",
    )
    parser.add_argument("--output-dir", type=str, required=True, help="Output root directory")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--label", type=str, default="Object", help="LabelMe polygon label")
    parser.add_argument(
        "--vis-only",
        action="store_true",
        help="Only save visualization images under output-dir/vis",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search images recursively under input-dir",
    )
    parser.add_argument("--max-samples", type=int, default=0, help="0 means all images")
    parser.add_argument("--log-period", type=int, default=20)
    return parser.parse_args()


def collect_images(input_dir: Path, recursive: bool) -> list[Path]:
    if recursive:
        files = [p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    else:
        files = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(files)


def collect_images_from_lmdb(lmdb_path: str | Path) -> list[Path]:
    reader = LMDBReader(lmdb_path)
    image_files: list[Path] = []
    missing = 0
    for idx in range(reader.length):
        sample = reader.get_raw(idx)
        image_path = Path(str(sample["file_name"]))
        if image_path.is_file():
            image_files.append(image_path)
        else:
            missing += 1
            logger.warning("Image not found on disk, skip: %s", image_path)
    if missing > 0:
        logger.warning("Skipped %d LMDB samples with missing image files", missing)
    return image_files


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    output_dir = Path(args.output_dir)

    if args.from_lmdb:
        image_files = collect_images_from_lmdb(args.from_lmdb)
    else:
        if not args.input_dir:
            raise ValueError("Either --input-dir or --from-lmdb is required")
        input_dir = Path(args.input_dir)
        if not input_dir.is_dir():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        image_files = collect_images(input_dir, recursive=args.recursive)

    if len(image_files) == 0:
        raise FileNotFoundError("No images found for inference")

    if args.max_samples > 0:
        image_files = image_files[: args.max_samples]

    config = load_yaml_config(args.config)
    predictor = build_predictor_from_config(
        config,
        checkpoint=args.checkpoint,
        device=args.device,
    )

    logger.info("Found %d images", len(image_files))
    if args.vis_only:
        logger.info("Output vis: %s", (output_dir / "vis").resolve())
    else:
        logger.info("Output: %s/vis and %s/json", output_dir.resolve(), output_dir.resolve())

    for step, image_path in enumerate(image_files, start=1):
        result = predictor.predict(image_path)
        mask = result["instance_mask"]
        if args.vis_only:
            vis_path = save_vis(mask=mask, image_path=image_path, output_dir=output_dir)
            if step % args.log_period == 0 or step == len(image_files):
                logger.info(
                    "%s -> vis=%s | strategy=%s size=%s instances=%d",
                    image_path.name,
                    vis_path.name,
                    result["strategy"],
                    result["orig_size"],
                    int(mask.max()),
                )
        else:
            vis_path, json_path = save_vis_and_json(
                mask=mask,
                image_path=image_path,
                output_dir=output_dir,
                label=args.label,
            )
            if step % args.log_period == 0 or step == len(image_files):
                logger.info(
                    "%s -> vis=%s json=%s | strategy=%s size=%s instances=%d",
                    image_path.name,
                    vis_path.name,
                    json_path.name,
                    result["strategy"],
                    result["orig_size"],
                    int(mask.max()),
                )


if __name__ == "__main__":
    main()
