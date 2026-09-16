#!/usr/bin/env python3
"""Randomly sample one JSONL cluster, run inference, save JSON, and evaluate."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import tempfile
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cluster-jsonl", type=Path, required=True)
    parser.add_argument("--cluster", type=int, required=True)
    parser.add_argument("--sample-count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log-period", type=int, default=1)
    return parser.parse_args()


def sibling_gt_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    try:
        image_dir_index = len(parts) - 1 - parts[::-1].index("img")
    except ValueError as exc:
        raise ValueError(f"Image path has no img directory: {image_path}") from exc
    parts[image_dir_index] = "json"
    return Path(*parts).with_suffix(".json")


def scene_from_image_path(image_path: Path) -> str:
    if image_path.parent.name != "img":
        raise ValueError(f"Unexpected image path layout: {image_path}")
    return image_path.parent.parent.parent.name


def load_candidates(cluster_jsonl: Path, cluster: int) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    names: set[str] = set()
    with cluster_jsonl.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if int(record["cluster"]) != cluster:
                continue
            image_path = Path(record["file_name"])
            gt_path = sibling_gt_path(image_path)
            if image_path.name in names:
                raise ValueError(f"Duplicate basename in cluster {cluster}: {image_path.name}")
            names.add(image_path.name)
            candidates.append(
                {
                    "source_jsonl_line": line_number,
                    "image_name": image_path.name,
                    "scene": scene_from_image_path(image_path),
                    "image_path": image_path,
                    "gt_path": gt_path,
                }
            )

    missing_images = [str(row["image_path"]) for row in candidates if not row["image_path"].is_file()]
    missing_gt = [str(row["gt_path"]) for row in candidates if not row["gt_path"].is_file()]
    if missing_images or missing_gt:
        raise FileNotFoundError(
            f"Missing cluster source files: images={missing_images[:10]}, gt={missing_gt[:10]}"
        )
    return candidates


def atomic_json(path: Path, value: Any, *, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=path.name, suffix=".tmp", delete=False
    ) as handle:
        temporary_path = Path(handle.name)
        json.dump(value, handle, ensure_ascii=False, indent=indent)
        handle.write("\n")
    os.replace(temporary_path, path)


def atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=path.name, suffix=".tmp", delete=False
    ) as handle:
        temporary_path = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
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


def make_manifest_rows(sample: Sequence[dict[str, Any]], cluster: int, seed: int) -> list[dict[str, Any]]:
    rows = []
    for index, record in enumerate(sample):
        rows.append(
            {
                "sample_index": index,
                "cluster": cluster,
                "seed": seed,
                "source_jsonl_line": record["source_jsonl_line"],
                "image_name": record["image_name"],
                "scene": record["scene"],
                "image_path": str(record["image_path"]),
                "gt_path": str(record["gt_path"]),
            }
        )
    return rows


def summarize(records: Sequence[dict[str, Any]], cluster: int, seed: int) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "cluster": cluster,
        "sample_count": len(records),
        "seed": seed,
    }
    for key in EVAL_METRIC_KEYS:
        values = [float(record[key]) for record in records]
        summary[key] = float(np.mean(values))
    return summary


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("eval_jsonl_cluster_sample")

    candidates = load_candidates(args.cluster_jsonl, args.cluster)
    if len(candidates) < args.sample_count:
        raise ValueError(
            f"Cluster {args.cluster} has only {len(candidates)} valid candidates, "
            f"cannot sample {args.sample_count}"
        )
    candidates.sort(key=lambda row: row["image_name"])
    sample = random.Random(args.seed).sample(candidates, args.sample_count)
    manifest = make_manifest_rows(sample, args.cluster, args.seed)

    output_dir = args.output_dir
    pred_dir = output_dir / "pred"
    gt_dir = output_dir / "gt"
    image_dir = output_dir / "images"
    for directory in (pred_dir, gt_dir, image_dir):
        directory.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "sample_manifest.jsonl"
    atomic_jsonl(manifest_path, manifest)
    for record in sample:
        ensure_symlink(record["image_path"], image_dir / record["image_name"])
        ensure_symlink(record["gt_path"], gt_dir / f"{Path(record['image_name']).stem}.json")

    logger.info(
        "cluster=%d candidates=%d sampled=%d seed=%d output=%s",
        args.cluster,
        len(candidates),
        len(sample),
        args.seed,
        output_dir,
    )
    predictor = build_predictor(args.config, args.checkpoint, args.device)

    metric_records: list[dict[str, Any]] = []
    prediction_records: list[dict[str, Any]] = []
    for step, record in enumerate(sample, 1):
        image_path: Path = record["image_path"]
        gt_path: Path = record["gt_path"]
        result = predictor.predict(image_path)
        pred_mask = result["instance_mask"]
        gt_mask = labelme2multichannel_mask(gt_path)
        if pred_mask.shape[:2] != gt_mask.shape[:2]:
            raise ValueError(
                f"Prediction/GT size mismatch for {image_path.name}: "
                f"{pred_mask.shape[:2]} vs {gt_mask.shape[:2]}"
            )

        pred_json_path = pred_dir / f"{image_path.stem}.json"
        pred_json = mask_to_labelme(pred_mask, image_path.name, label="Object")
        atomic_json(pred_json_path, pred_json)
        metrics = compute_instance_metrics(pred_mask, gt_mask)
        metric_record = {
            "sample_index": step - 1,
            "image_name": image_path.name,
            "scene": record["scene"],
            "strategy": result["strategy"],
            "pred_instances": int(pred_mask.max()),
            "gt_instances": int(np.unique(gt_mask[gt_mask > 0]).size),
            **metrics,
        }
        metric_records.append(metric_record)
        prediction_records.append(
            {
                "sample_index": step - 1,
                "image_name": image_path.name,
                "image_path": str(image_path),
                "gt_path": str(gt_path),
                "pred_json": str(pred_json_path),
                "strategy": result["strategy"],
                "pred_instances": int(pred_mask.max()),
            }
        )
        if step % max(1, args.log_period) == 0 or step == len(sample):
            logger.info(
                "progress=%d/%d image=%s strategy=%s instances=%d ap50=%.4f pq50=%.4f",
                step,
                len(sample),
                image_path.name,
                result["strategy"],
                int(pred_mask.max()),
                metrics["ap50"],
                metrics["pq50"],
            )

    per_image_path = output_dir / "eval_per_image.csv"
    prediction_manifest_path = output_dir / "prediction_manifest.jsonl"
    summary_json_path = output_dir / "eval_summary.json"
    summary_csv_path = output_dir / "eval_summary.csv"
    metric_fields = [
        "sample_index",
        "image_name",
        "scene",
        "strategy",
        "pred_instances",
        "gt_instances",
        *EVAL_METRIC_KEYS,
    ]
    atomic_csv(
        per_image_path,
        metric_fields,
        (
            {
                **record,
                **{key: f"{float(record[key]):.6f}" for key in EVAL_METRIC_KEYS},
            }
            for record in metric_records
        ),
    )
    atomic_jsonl(prediction_manifest_path, prediction_records)
    summary = summarize(metric_records, args.cluster, args.seed)
    atomic_json(summary_json_path, summary)
    atomic_csv(
        summary_csv_path,
        ["cluster", "sample_count", "seed", *EVAL_METRIC_KEYS],
        [
            {
                **summary,
                **{key: f"{float(summary[key]):.6f}" for key in EVAL_METRIC_KEYS},
            }
        ],
    )
    logger.info("summary=%s", json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
