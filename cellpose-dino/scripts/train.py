#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import random
import traceback
from pathlib import Path

import numpy as np
import torch

from cellpose_dino.config import load_yaml_config
from cellpose_dino.train.dist import cleanup_distributed, setup_distributed
from cellpose_dino.train.engine import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CellposeDINO with optional DDP.")
    parser.add_argument("--config", type=str, required=True, help="Path to training yaml")
    parser.add_argument("--resume", type=str, default="", help="Checkpoint path to resume")
    parser.add_argument(
        "opts",
        nargs=argparse.REMAINDER,
        help="Optional KEY VALUE overrides, e.g. solver.base_lr 1e-4 output_dir ./runs/exp1",
    )
    return parser.parse_args()


def apply_overrides(config: dict, opts: list[str]) -> dict:
    if not opts:
        return config
    if opts and opts[0] == "--":
        opts = opts[1:]
    if len(opts) % 2 != 0:
        raise ValueError(f"Override options must come in KEY VALUE pairs, got: {opts}")

    for key, raw_value in zip(opts[0::2], opts[1::2]):
        parts = key.split(".")
        node = config
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml_cast(raw_value)
    return config


def yaml_cast(value: str):
    stripped = value.strip()
    if stripped.startswith(("[", "{")):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON override value: {value}") from exc

    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none"}:
        return None
    try:
        if "." in value or "e" in lowered:
            return float(value)
        return int(value)
    except ValueError:
        return value


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_error_log(output_dir: Path, rank: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    tb = traceback.format_exc()
    error_path = output_dir / ("error.log" if rank == 0 else f"error_rank{rank}.log")
    with open(error_path, "w", encoding="utf-8") as f:
        f.write(f"rank={rank}\n")
        f.write(tb)
    if rank == 0:
        logger = logging.getLogger("cellpose_dino.train")
        if logger.handlers:
            logger.error("Training failed. Traceback saved to %s", error_path)
        else:
            print(f"[ERROR] Training failed. Traceback saved to {error_path}", flush=True)
        print(tb, flush=True)


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    config = apply_overrides(config, args.opts)
    output_dir = Path(config.get("output_dir", "./output"))

    train_cfg = config.setdefault("train", {})
    set_seed(int(train_cfg.get("seed", 42)))

    is_ddp, local_rank, world_size, rank = setup_distributed()
    try:
        trainer = Trainer(config, is_ddp=is_ddp, local_rank=local_rank, rank=rank, world_size=world_size)
        trainer.train(resume_path=args.resume or None)
    except Exception:
        write_error_log(output_dir, rank)
        raise
    finally:
        cleanup_distributed(is_ddp)


if __name__ == "__main__":
    main()
