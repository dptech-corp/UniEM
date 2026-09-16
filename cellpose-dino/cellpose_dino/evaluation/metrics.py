from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import fastremap
import numpy as np
from scipy.optimize import linear_sum_assignment

IOU_THRESHOLDS = (0.5, 0.7, 0.9)
EVAL_METRIC_KEYS = ("ap50", "pq50", "ap70", "pq70", "ap90", "pq90")
EVAL_PER_IMAGE_FIELDS = ("image_name", *EVAL_METRIC_KEYS)


def multichannel_to_instance_mask(mask: np.ndarray) -> np.ndarray:
    """Convert (H, W) instance labels or (H, W, C) binary channels to (H, W) instance ids."""
    mask = np.asarray(mask)
    if mask.ndim == 2:
        return mask.astype(np.uint32, copy=False)
    if mask.ndim != 3:
        raise ValueError(f"Expected 2D or 3D mask, got shape {mask.shape}")

    instance_mask = np.zeros(mask.shape[:2], dtype=np.uint32)
    for channel_idx in range(mask.shape[2]):
        instance_mask[mask[..., channel_idx] > 0] = channel_idx + 1
    return instance_mask


def as_instance_mask(mask: np.ndarray) -> np.ndarray:
    return multichannel_to_instance_mask(mask)


def prepare_eval_gt_mask(mask: np.ndarray) -> np.ndarray:
    """Keep benchmark multi_mask_gt as HxWxC; 2D instance labels pass through unchanged."""
    mask = np.asarray(mask)
    if mask.ndim in (2, 3):
        return mask.astype(np.uint32, copy=False)
    raise ValueError(f"Expected 2D or 3D GT mask, got shape {mask.shape}")


def prepare_eval_pred_mask(mask: np.ndarray) -> np.ndarray:
    """Predictions from flow2mask are always 2D instance label maps."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D prediction mask, got shape {mask.shape}")
    return mask.astype(np.uint32, copy=False)

def _label_overlap_2d(mask_true: np.ndarray, mask_pred: np.ndarray) -> np.ndarray:
    true = np.asarray(mask_true).ravel().astype(np.int64)
    pred = np.asarray(mask_pred).ravel().astype(np.int64)
    xmax = int(true.max())
    ymax = int(pred.max())
    overlap = np.zeros((xmax + 1, ymax + 1), dtype=np.float64)
    np.add.at(overlap, (true, pred), 1)
    return overlap


def _label_overlap_multichannel(x, y):
    x = [t.ravel() for t in x]
    y = [t.ravel() for t in y]
    xmax = 0
    ymax = 0
    for arr in x:
        xmax = max(xmax, int(np.max(arr)))
    for arr in y:
        ymax = max(ymax, int(np.max(arr)))
    overlap = np.zeros((xmax + 1, ymax + 1), dtype=np.uint64)
    for i in range(len(x[0])):
        x_nz = [x[u][i] for u in range(len(x)) if x[u][i] != 0]
        y_nz = [y[v][i] for v in range(len(y)) if y[v][i] != 0]
        if len(x_nz) == 0 and len(y_nz) == 0:
            overlap[0, 0] += 1
        elif len(x_nz) == 0:
            for yn in y_nz:
                overlap[0, yn] += 1
        elif len(y_nz) == 0:
            for xn in x_nz:
                overlap[xn, 0] += 1
        else:
            for xn in x_nz:
                for yn in y_nz:
                    overlap[xn, yn] += 1
    return overlap


def _label_overlap_multichannel_pred2d(
    masks_true_chw: np.ndarray,
    masks_pred_hw: np.ndarray,
) -> np.ndarray:
    """Fast overlap for multichannel GT (C,H,W) and 2D pred (H,W).

    Semantically identical to ``_label_overlap_multichannel(gt_chw, pred_chw[None])``.
    """
    gt = np.asarray(masks_true_chw, dtype=np.int64)
    pred = np.asarray(masks_pred_hw, dtype=np.int64).ravel()
    gt_flat = gt.reshape(gt.shape[0], -1)

    xmax = int(gt.max()) if gt.size else 0
    ymax = int(masks_pred_hw.max()) if masks_pred_hw.size else 0
    overlap = np.zeros((xmax + 1, ymax + 1), dtype=np.float64)

    pred_pos = pred > 0
    pred_zero = ~pred_pos
    gt_any = (gt_flat > 0).any(axis=0)

    for ch in gt_flat:
        gt_nz = ch > 0
        both = pred_pos & gt_nz
        if both.any():
            np.add.at(overlap, (ch[both], pred[both]), 1)
        gt_only = pred_zero & gt_nz
        if gt_only.any():
            np.add.at(overlap, (ch[gt_only], np.zeros(gt_only.sum(), dtype=np.int64)), 1)

    overlap[0, 0] += int((pred_zero & ~gt_any).sum())

    pred_only = pred_pos & ~gt_any
    if pred_only.any():
        np.add.at(overlap, (np.zeros(pred_only.sum(), dtype=np.int64), pred[pred_only]), 1)

    return overlap


def _label_overlap_multichannel_dispatch(
    masks_true_chw: np.ndarray,
    masks_pred_chw: np.ndarray,
) -> np.ndarray:
    if masks_pred_chw.shape[0] == 1:
        return _label_overlap_multichannel_pred2d(masks_true_chw, masks_pred_chw[0])
    return _label_overlap_multichannel(masks_true_chw, masks_pred_chw)


def _intersection_over_union_multichannel(masks_true: np.ndarray, masks_pred: np.ndarray):
    if masks_true.ndim == 2 and masks_pred.ndim == 2:
        overlap = _label_overlap_2d(masks_true, masks_pred)
        _, n_pixels_true = fastremap.unique(masks_true, return_counts=True)
        _, n_pixels_pred = fastremap.unique(masks_pred, return_counts=True)
        n_pixels_true = n_pixels_true[:, None]
        n_pixels_pred = n_pixels_pred[None, :]
        iou = overlap / (n_pixels_pred + n_pixels_true - overlap)
        iou[np.isnan(iou)] = 0.0
        return iou, overlap, n_pixels_true.squeeze(), n_pixels_pred.squeeze()

    if masks_true.ndim == 2:
        masks_true = masks_true[..., None]
    if masks_pred.ndim == 2:
        masks_pred = masks_pred[..., None]
    masks_true = masks_true.transpose(2, 0, 1)
    masks_pred = masks_pred.transpose(2, 0, 1)
    overlap = _label_overlap_multichannel_dispatch(masks_true, masks_pred)
    _, n_pixels_pred = fastremap.unique(masks_pred, return_counts=True)
    _, n_pixels_true = fastremap.unique(masks_true, return_counts=True)
    n_pixels_pred = n_pixels_pred[None, :]
    n_pixels_true = n_pixels_true[:, None]
    iou = overlap / (n_pixels_pred + n_pixels_true - overlap)
    iou[np.isnan(iou)] = 0.0
    return iou, overlap, n_pixels_true.squeeze(), n_pixels_pred.squeeze()


def _true_positive(iou, th, pred_area, gt_area):
    n_min = min(iou.shape[0], iou.shape[1])
    costs = -(iou >= th).astype(float) - iou / (2 * n_min)
    true_ind, pred_ind = linear_sum_assignment(costs)
    match_ok = iou[true_ind, pred_ind] >= th
    return match_ok.sum(), true_ind, pred_ind


def average_precision(masks_true, masks_pred, threshold=IOU_THRESHOLDS):
    if not isinstance(masks_true, list):
        masks_true = [masks_true]
        masks_pred = [masks_pred]
    if not isinstance(threshold, (list, tuple, np.ndarray)):
        threshold = [threshold]

    ap = np.zeros((len(masks_true), len(threshold)), np.float32)
    tp = np.zeros((len(masks_true), len(threshold)), np.float32)
    fp = np.zeros((len(masks_true), len(threshold)), np.float32)
    fn = np.zeros((len(masks_true), len(threshold)), np.float32)
    match_iou = [np.zeros((max(1, len(np.unique(pred)) - 1), len(threshold)), np.float32) for pred in masks_pred]

    def counter(x):
        return len(np.unique(x[x > 0]))

    n_true = np.array([counter(m) for m in masks_true])
    n_pred = np.array([counter(m) for m in masks_pred])

    for n in range(len(masks_true)):
        if n_pred[n] > 0:
            iou, _, pred_area, gt_area = _intersection_over_union_multichannel(masks_true[n], masks_pred[n])
            iou = iou[1:, 1:]
            pred_area, gt_area = pred_area[1:], gt_area[1:]
            for k, th in enumerate(threshold):
                tp[n, k], true_ind, pred_ind = _true_positive(iou, th, pred_area, gt_area)
                m = np.zeros_like(iou)
                m[true_ind, pred_ind] = 1.0
                match_iou[n][..., k] = (m * iou).sum(axis=0)
        fp[n] = n_pred[n] - tp[n]
        fn[n] = n_true[n] - tp[n]
        ap[n] = tp[n] / (tp[n] + fp[n] + fn[n] + 1e-7)
    return ap, tp, fp, fn, match_iou


def panoptic_quality(tp, fp, fn, match_iou, iou_th=0.5):
    tp = tp[:, 0]
    fp = fp[:, 0]
    fn = fn[:, 0]
    alpha = 0.5
    filter_iou = []
    for i in range(len(match_iou)):
        tmp_iou = match_iou[i].squeeze()
        tmp_iou = tmp_iou[tmp_iou >= iou_th]
        filter_iou.append(tmp_iou)
    sum_list_iou = np.array([arr.sum() for arr in filter_iou])
    pq = sum_list_iou / (tp + alpha * fp + alpha * fn + 1e-7)
    sq = sum_list_iou / (tp + 1e-7)
    rq = tp / (tp + alpha * fp + alpha * fn + 1e-7)
    return pq, sq, rq


def compute_instance_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    pred_mask = prepare_eval_pred_mask(pred_mask)
    gt_mask = prepare_eval_gt_mask(gt_mask)

    ap, tp, fp, fn, match_iou = average_precision(
        [gt_mask],
        [pred_mask],
        threshold=IOU_THRESHOLDS,
    )
    metrics: dict[str, float] = {}
    for k, iou_th in enumerate(IOU_THRESHOLDS):
        pq, _, _ = panoptic_quality(
            tp[:, k : k + 1],
            fp[:, k : k + 1],
            fn[:, k : k + 1],
            [match_iou[0][..., k]],
            iou_th=iou_th,
        )
        suffix = int(iou_th * 100)
        metrics[f"ap{suffix}"] = float(ap[0, k])
        metrics[f"pq{suffix}"] = float(pq[0])
    return metrics


def write_eval_csvs(records: list[dict[str, Any]], output_dir: str | Path) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_image_path = output_dir / "eval_per_image.csv"
    fieldnames = ["image_name", "ap50", "pq50", "ap70", "pq70", "ap90", "pq90"]
    with open(per_image_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "image_name": record["image_name"],
                    "ap50": f"{record['ap50']:.6f}",
                    "pq50": f"{record['pq50']:.6f}",
                    "ap70": f"{record['ap70']:.6f}",
                    "pq70": f"{record['pq70']:.6f}",
                    "ap90": f"{record['ap90']:.6f}",
                    "pq90": f"{record['pq90']:.6f}",
                }
            )

    per_scene_path = output_dir / "eval_per_scene.csv"
    scene_map: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        scene_map.setdefault(record["scene"], []).append(record)
    with open(per_scene_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["scene", *fieldnames[1:]])
        writer.writeheader()
        for scene, items in sorted(scene_map.items()):
            row = {"scene": scene}
            for key in fieldnames[1:]:
                row[key] = f"{np.mean([item[key] for item in items]):.6f}"
            writer.writerow(row)

    overall_path = output_dir / "eval_overall.csv"
    with open(overall_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        row = {"image_name": "overall"}
        for key in fieldnames[1:]:
            row[key] = f"{np.mean([record[key] for record in records]):.6f}"
        writer.writerow(row)

    return [per_image_path, per_scene_path, overall_path]


class IncrementalEvalCsvWriter:
    """Append per-image metrics incrementally and aggregate scene/overall at the end."""

    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.per_image_path = self.output_dir / "eval_per_image.csv"
        self._file = open(self.per_image_path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=list(EVAL_PER_IMAGE_FIELDS))
        self._writer.writeheader()
        self._file.flush()

        self.count = 0
        self._scene_sums: dict[str, dict[str, float]] = {}
        self._scene_counts: dict[str, int] = {}
        self._overall_sums = {key: 0.0 for key in EVAL_METRIC_KEYS}

    def _format_row(self, record: dict[str, Any]) -> dict[str, str]:
        return {
            "image_name": record["image_name"],
            **{key: f"{float(record[key]):.6f}" for key in EVAL_METRIC_KEYS},
        }

    def append(self, record: dict[str, Any]) -> None:
        self._writer.writerow(self._format_row(record))
        self._file.flush()

        scene = str(record["scene"])
        if scene not in self._scene_sums:
            self._scene_sums[scene] = {key: 0.0 for key in EVAL_METRIC_KEYS}
            self._scene_counts[scene] = 0
        self._scene_counts[scene] += 1
        for key in EVAL_METRIC_KEYS:
            value = float(record[key])
            self._scene_sums[scene][key] += value
            self._overall_sums[key] += value
        self.count += 1

    def append_batch(self, records: list[dict[str, Any]]) -> None:
        for record in records:
            self.append(record)

    def overall_summary(self) -> dict[str, float]:
        if self.count == 0:
            return {key: 0.0 for key in EVAL_METRIC_KEYS}
        return {key: self._overall_sums[key] / self.count for key in EVAL_METRIC_KEYS}

    def finalize(self) -> list[Path]:
        self._file.close()

        per_scene_path = self.output_dir / "eval_per_scene.csv"
        with open(per_scene_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["scene", *EVAL_METRIC_KEYS])
            writer.writeheader()
            for scene in sorted(self._scene_sums):
                count = self._scene_counts[scene]
                row = {"scene": scene}
                for key in EVAL_METRIC_KEYS:
                    row[key] = f"{self._scene_sums[scene][key] / count:.6f}"
                writer.writerow(row)

        overall_path = self.output_dir / "eval_overall.csv"
        summary = self.overall_summary()
        with open(overall_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(EVAL_PER_IMAGE_FIELDS))
            writer.writeheader()
            row = {"image_name": "overall"}
            for key in EVAL_METRIC_KEYS:
                row[key] = f"{summary[key]:.6f}"
            writer.writerow(row)

        return [self.per_image_path, per_scene_path, overall_path]
