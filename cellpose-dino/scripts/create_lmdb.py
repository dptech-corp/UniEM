#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cellpose_dino.dataset.lmdb_store import LMDBWriter, ensure_removed
from cellpose_dino.dataset.scan import collect_samples


def parse_scene_list(raw: str) -> list[str]:
    if not raw:
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


def create_one_lmdb(
    root: Path,
    lmdb_path: Path,
    stage: str,
    mode: str,
    white_list: list[str],
    black_list: list[str],
    do_norm: bool,
    overwrite: bool,
    use_gpu: bool,
    device: str | None,
) -> None:
    if lmdb_path.exists() and overwrite:
        print(f"[INFO] Overwrite enabled, removing existing LMDB: {lmdb_path}")
        ensure_removed(lmdb_path)

    if lmdb_path.exists() and not overwrite:
        print(f"[INFO] LMDB already exists, skip create: {lmdb_path}")
        return

    source_list = collect_samples(root, stage, mode, white_list, black_list)
    print(f"[INFO] Collected {len(source_list)} samples for stage={stage}")
    if len(source_list) == 0:
        raise RuntimeError(f"No samples found for stage={stage} under root={root}")

    writer = LMDBWriter(
        lmdb_path=lmdb_path,
        stage=stage,
        do_norm=do_norm,
        use_gpu=use_gpu,
        device=device,
    )
    writer.create(source_list)
    print(f"[INFO] Created LMDB: {lmdb_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create LMDB dataset for cellpose-vit.")
    parser.add_argument("--root", type=str, required=True, help="Dataset root path")
    parser.add_argument(
        "--lmdb-root",
        type=str,
        default="./lmdb",
        help="Root directory to store LMDB",
    )
    parser.add_argument("--tag", type=str, required=True, help="LMDB tag/version")
    parser.add_argument(
        "--stage",
        type=str,
        default="both",
        choices=["train", "benchmark", "both"],
        help="Which split to pack",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="ALL",
        choices=["ALL", "WHITE_LIST", "BLACK_LIST"],
        help="Scene filtering mode",
    )
    parser.add_argument(
        "--white-list",
        type=str,
        default="",
        help="Comma-separated scene names, used when mode=WHITE_LIST",
    )
    parser.add_argument(
        "--black-list",
        type=str,
        default="",
        help="Comma-separated scene names, used when mode=BLACK_LIST",
    )
    parser.add_argument(
        "--no-norm",
        action="store_true",
        help="Disable Normalize99 image normalization before saving",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove existing LMDB and rebuild",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for flow generation: auto | cpu | cuda | cuda:0",
    )
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    lmdb_dir = Path(args.lmdb_root) / args.tag
    lmdb_dir.mkdir(parents=True, exist_ok=True)

    white_list = parse_scene_list(args.white_list)
    black_list = parse_scene_list(args.black_list)
    if args.mode == "WHITE_LIST" and len(white_list) == 0:
        raise ValueError("mode=WHITE_LIST requires --white-list")
    if args.mode == "BLACK_LIST" and len(black_list) == 0:
        raise ValueError("mode=BLACK_LIST requires --black-list")

    if args.device == "auto":
        use_gpu = torch.cuda.is_available()
        device = None
    elif args.device == "cpu":
        use_gpu = False
        device = "cpu"
    else:
        use_gpu = True
        device = args.device

    do_norm = not args.no_norm
    stages = ["train", "benchmark"] if args.stage == "both" else [args.stage]
    for stage in stages:
        lmdb_path = lmdb_dir / f"{stage}.lmdb"
        create_one_lmdb(
            root=root,
            lmdb_path=lmdb_path,
            stage=stage,
            mode=args.mode,
            white_list=white_list,
            black_list=black_list,
            do_norm=do_norm,
            overwrite=args.overwrite,
            use_gpu=use_gpu,
            device=device,
        )

    print(f"[DONE] LMDB packed under: {lmdb_dir}")


if __name__ == "__main__":
    main()
