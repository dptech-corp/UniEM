#!/usr/bin/env python3
"""Export GT and fresh prediction JSON for the best test images per cluster."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from safetensors.torch import load_file

from cellpose_dino.config import (
    build_model_from_config,
    build_postprocessor_from_config,
    load_yaml_config,
)
from cellpose_dino.dataset.labelme import labelme2multichannel_mask
from cellpose_dino.evaluation.lmdb_eval import build_predictor_from_model
from cellpose_dino.evaluation.metrics import EVAL_METRIC_KEYS, compute_instance_metrics
from cellpose_dino.inference.export import mask_to_labelme
from cellpose_dino.train.checkpoint import load_model_state_dict


RANK_METRICS = ("ap50", "pq50", "ap70", "pq70", "ap90", "pq90")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-csv", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--exclude-cluster", type=int, action="append", default=[])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log-period", type=int, default=1)
    return parser.parse_args()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=path.name, suffix=".tmp", delete=False
    ) as handle:
        temporary_path = Path(handle.name)
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary_path, path)


def atomic_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", newline="", encoding="utf-8", dir=path.parent, prefix=path.name, suffix=".tmp", delete=False
    ) as handle:
        temporary_path = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_path, path)


def ensure_symlink(target: Path, link: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() == target.resolve():
            return
        raise FileExistsError(f"Symlink points elsewhere: {link} -> {os.readlink(link)}")
    if link.exists():
        raise FileExistsError(f"Refusing to replace existing path: {link}")
    link.symlink_to(target)


def build_predictor(config_path: Path, checkpoint: Path, device: str):
    config = load_yaml_config(config_path)
    model = build_model_from_config(config)
    if checkpoint.is_file() and checkpoint.suffix == ".safetensors":
        state_dict = load_file(str(checkpoint), device="cpu")
    else:
        state_dict = load_model_state_dict(checkpoint)
    model.load_state_dict(state_dict, strict=True)
    postprocessor = build_postprocessor_from_config(config, for_eval=True)
    return build_predictor_from_model(model, postprocessor, config, torch.device(device), for_eval=True)


def load_selection(
    eval_csv: Path,
    dataset_root: Path,
    top_k: int,
    excluded: set[int],
) -> dict[int, list[dict[str, Any]]]:
    with eval_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cluster = int(row["cluster"])
        if cluster in excluded:
            continue
        score = sum(float(row[key]) for key in RANK_METRICS) / len(RANK_METRICS)
        image_path = dataset_root / row["scene"] / "benchmark" / "img" / row["image_name"]
        gt_path = dataset_root / row["scene"] / "benchmark" / "json" / f"{Path(row['image_name']).stem}.json"
        groups[cluster].append(
            {
                **row,
                "cluster": cluster,
                "rank_score": score,
                "image_path": image_path,
                "gt_path": gt_path,
            }
        )

    selection: dict[int, list[dict[str, Any]]] = {}
    for cluster, items in groups.items():
        if len(items) < top_k:
            raise ValueError(f"Cluster {cluster} has only {len(items)} images, fewer than top_k={top_k}")
        items.sort(
            key=lambda row: (
                -row["rank_score"],
                -float(row["ap50"]),
                -float(row["pq50"]),
                row["image_name"],
            )
        )
        selected = items[:top_k]
        for rank, row in enumerate(selected, 1):
            row["selection_rank"] = rank
            if not row["image_path"].is_file() or not row["gt_path"].is_file():
                raise FileNotFoundError(
                    f"Missing benchmark image or GT: {row['image_path']} | {row['gt_path']}"
                )
        selection[cluster] = selected
    return selection


def selection_csv_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "selection_rank": row["selection_rank"],
        "image_name": row["image_name"],
        "scene": row["scene"],
        "rank_score": f"{row['rank_score']:.6f}",
        **{key: row[key] for key in RANK_METRICS},
        "image_path": str(row["image_path"]),
        "gt_path": str(row["gt_path"]),
    }


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("export_cluster_topk")

    selection = load_selection(
        args.eval_csv,
        args.dataset_root,
        args.top_k,
        set(args.exclude_cluster),
    )
    selection_fields = [
        "selection_rank",
        "image_name",
        "scene",
        "rank_score",
        *RANK_METRICS,
        "image_path",
        "gt_path",
    ]
    for cluster, rows in sorted(selection.items()):
        cluster_dir = args.output_root / str(cluster)
        (cluster_dir / "pred").mkdir(parents=True, exist_ok=True)
        (cluster_dir / "gt").mkdir(parents=True, exist_ok=True)
        atomic_csv(cluster_dir / "selection.csv", selection_fields, map(selection_csv_row, rows))
        for row in rows:
            ensure_symlink(row["gt_path"], cluster_dir / "gt" / f"{Path(row['image_name']).stem}.json")

    total = sum(len(rows) for rows in selection.values())
    logger.info(
        "selected clusters=%s top_k=%d total=%d excluded=%s",
        sorted(selection),
        args.top_k,
        total,
        sorted(set(args.exclude_cluster)),
    )
    predictor = build_predictor(args.config, args.checkpoint, args.device)

    completed = 0
    for cluster, rows in sorted(selection.items()):
        rerun_records: list[dict[str, Any]] = []
        cluster_dir = args.output_root / str(cluster)
        for row in rows:
            result = predictor.predict(row["image_path"])
            pred_mask = result["instance_mask"]
            gt_mask = labelme2multichannel_mask(row["gt_path"])
            if pred_mask.shape[:2] != gt_mask.shape[:2]:
                raise ValueError(
                    f"Prediction/GT size mismatch for {row['image_name']}: "
                    f"{pred_mask.shape[:2]} vs {gt_mask.shape[:2]}"
                )
            pred_json_path = cluster_dir / "pred" / f"{Path(row['image_name']).stem}.json"
            atomic_json(pred_json_path, mask_to_labelme(pred_mask, row["image_name"], label="Object"))
            metrics = compute_instance_metrics(pred_mask, gt_mask)
            rerun_records.append(
                {
                    "selection_rank": row["selection_rank"],
                    "image_name": row["image_name"],
                    "scene": row["scene"],
                    "strategy": result["strategy"],
                    "pred_instances": int(pred_mask.max()),
                    "gt_instances": int(np.unique(gt_mask[gt_mask > 0]).size),
                    **{f"selected_{key}": row[key] for key in RANK_METRICS},
                    **metrics,
                }
            )
            completed += 1
            if completed % max(1, args.log_period) == 0 or completed == total:
                logger.info(
                    "progress=%d/%d cluster=%d rank=%d image=%s ap50=%.4f pq50=%.4f",
                    completed,
                    total,
                    cluster,
                    row["selection_rank"],
                    row["image_name"],
                    metrics["ap50"],
                    metrics["pq50"],
                )

        rerun_fields = [
            "selection_rank",
            "image_name",
            "scene",
            "strategy",
            "pred_instances",
            "gt_instances",
            *[f"selected_{key}" for key in RANK_METRICS],
            *EVAL_METRIC_KEYS,
        ]
        atomic_csv(
            cluster_dir / "rerun_eval.csv",
            rerun_fields,
            (
                {
                    **record,
                    **{key: f"{float(record[key]):.6f}" for key in EVAL_METRIC_KEYS},
                }
                for record in rerun_records
            ),
        )

    logger.info("completed=%d output_root=%s", completed, args.output_root)


if __name__ == "__main__":
    main()
