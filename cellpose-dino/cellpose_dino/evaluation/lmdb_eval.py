from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..dataset.lmdb_store import LMDBReader
from ..dataset.normalize99 import percentile_normalize
from ..config import build_postprocessor_from_config, _build_inference_config
from ..inference.predictor import CellposeDINOPredictor
from ..model import CellposeDINO
from ..postprocess.flow2mask import Flow2MaskPostprocessor
from .metrics import (
    IncrementalEvalCsvWriter,
    prepare_eval_gt_mask,
    compute_instance_metrics,
    write_eval_csvs,
)

logger = logging.getLogger(__name__)


class LMDBRawEvalDataset:
    """Read full-resolution LMDB samples for inference-style evaluation."""

    def __init__(
        self,
        lmdb_path: str | Path,
        use_percentile_norm: bool = True,
    ):
        self.reader = LMDBReader(lmdb_path)
        self.use_percentile_norm = use_percentile_norm
        self.lmdb_path = str(lmdb_path)

    def __len__(self) -> int:
        return self.reader.length

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.reader.get_raw(idx)
        image = sample["image"].astype(np.float32)
        if self.use_percentile_norm:
            image = percentile_normalize(image)

        if sample.get("multi_mask_gt") is not None:
            gt_mask = prepare_eval_gt_mask(sample["multi_mask_gt"])
        else:
            gt_mask = prepare_eval_gt_mask(sample["mask_gt"])

        file_name = str(sample["file_name"])
        scene = Path(file_name).parent.parent.parent.name
        return {
            "image": image,
            "gt_mask": gt_mask,
            "file_name": file_name,
            "image_name": Path(file_name).name,
            "scene": scene,
            "lmdb_idx": idx,
        }


def build_predictor_from_model(
    model: CellposeDINO,
    postprocessor: Flow2MaskPostprocessor,
    config: dict[str, Any],
    device: torch.device,
    *,
    for_eval: bool = False,
) -> CellposeDINOPredictor:
    if for_eval:
        from ..config import build_postprocessor_from_config

        postprocessor = build_postprocessor_from_config(config, for_eval=True)
    return CellposeDINOPredictor(
        model=model,
        postprocessor=postprocessor,
        config=_build_inference_config(config, for_eval=for_eval),
        device=device,
    )


@torch.no_grad()
def evaluate_lmdb_inference(
    predictor: CellposeDINOPredictor,
    dataset: LMDBRawEvalDataset,
    output_dir: str | Path,
    indices: list[int] | None = None,
    batch_size: int = 1,
    log_period: int = 10,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    indices = indices if indices is not None else list(range(len(dataset)))
    writer = IncrementalEvalCsvWriter(output_dir)
    batch_records: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []

    for step, idx in enumerate(indices, start=1):
        sample = dataset[idx]
        image = sample["image"]
        gt_mask = sample["gt_mask"]
        result = predictor.predict_normalized(image)
        pred_mask = result["instance_mask"]

        if pred_mask.shape[:2] != gt_mask.shape[:2]:
            raise ValueError(
                f"Prediction size {pred_mask.shape[:2]} != GT size {gt_mask.shape[:2]} "
                f"for {sample['file_name']}"
            )

        metrics = compute_instance_metrics(pred_mask, gt_mask)
        batch_records.append(
            {
                "image_name": sample["image_name"],
                "lmdb_idx": sample["lmdb_idx"],
                "scene": sample["scene"],
                "file_name": sample["file_name"],
                "strategy": result["strategy"],
                **metrics,
            }
        )
        records.append(batch_records[-1])

        if len(batch_records) >= batch_size:
            writer.append_batch(batch_records)
            batch_records.clear()

        if step % log_period == 0 or step == len(indices):
            logger.info(
                "eval progress %d/%d latest=%s strategy=%s ap50=%.4f",
                step,
                len(indices),
                sample["image_name"],
                result["strategy"],
                metrics["ap50"],
            )

    if batch_records:
        writer.append_batch(batch_records)

    csv_paths = writer.finalize()
    summary = writer.overall_summary()
    return {
        "count": writer.count,
        "summary": summary,
        "csv_paths": csv_paths,
        "records": records,
    }


# Keep backward-compatible helper for callers that already collected all records.
__all__ = [
    "LMDBRawEvalDataset",
    "build_predictor_from_model",
    "evaluate_lmdb_inference",
    "write_eval_csvs",
]
