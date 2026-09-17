#!/usr/bin/env python3
"""Generate seg_ignore_mask PNGs from a filtered metrics manifest."""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np


def fmt_seconds(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}h{m:02d}m{s:02d}s"
    return f"{m:02d}m{s:02d}s"


def progress(done, total, start_time, counts):
    elapsed = time.time() - start_time
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 and done < total else 0
    pct = (done / total * 100.0) if total else 100.0
    print(
        f"[progress][ignore-mask] done={done}/{total} pct={pct:.2f}% "
        f"rate={rate:.2f}/s elapsed={fmt_seconds(elapsed)} eta={fmt_seconds(eta)} "
        f"created={counts['done']} skipped={counts['skip']} "
        f"missing={counts['missing']} failed={counts['write_failed']}",
        flush=True,
    )


def json_to_instance_mask(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    h = int(data["imageHeight"])
    w = int(data["imageWidth"])
    mask = np.zeros((h, w), dtype=np.int32)
    inst_id = 1
    for shape in data.get("shapes", []):
        pts = shape.get("points") or []
        if shape.get("shape_type") == "polygon" and len(pts) > 2:
            cv2.fillPoly(mask, [np.asarray(pts, dtype=np.int32)], color=inst_id)
            inst_id += 1
    return mask


def make_ignore(gt, pred):
    gt_ids = np.unique(gt)
    gt_ids = gt_ids[gt_ids > 0]
    if gt_ids.size == 0:
        return np.zeros(gt.shape, dtype=np.uint8)

    pred_ids = np.unique(pred)
    pred_ids = pred_ids[pred_ids > 0]
    if pred_ids.size == 0:
        return (gt > 0).astype(np.uint8)

    gt_compact = np.zeros_like(gt, dtype=np.int32)
    pred_compact = np.zeros_like(pred, dtype=np.int32)
    gt_fg = gt > 0
    pred_fg = pred > 0
    gt_compact[gt_fg] = np.searchsorted(gt_ids, gt[gt_fg]) + 1
    pred_compact[pred_fg] = np.searchsorted(pred_ids, pred[pred_fg]) + 1

    g = int(gt_ids.size)
    p = int(pred_ids.size)
    pair_index = gt_compact.astype(np.int64) * (p + 1) + pred_compact.astype(np.int64)
    pair_hist = np.bincount(
        pair_index.reshape(-1), minlength=(g + 1) * (p + 1)
    ).reshape(g + 1, p + 1)

    inter = pair_hist[1:, 1:].astype(np.float64)
    gt_area = np.bincount(gt_compact.reshape(-1), minlength=g + 1)[1:].astype(np.float64)
    pred_area = np.bincount(pred_compact.reshape(-1), minlength=p + 1)[1:].astype(np.float64)
    union = gt_area[:, None] + pred_area[None, :] - inter
    iou = (inter + 1e-7) / (union + 1e-7)
    unmatched = iou.max(axis=1) < 0.5

    unmatched_map = np.zeros(g + 1, dtype=np.uint8)
    unmatched_map[1:] = unmatched.astype(np.uint8)
    return unmatched_map[gt_compact]


def process_one(args_tuple):
    rel_s, mask_seg, gen_seg, source_out_root, link_out_root = args_tuple
    rel = Path(rel_s)
    gt_json = mask_seg / rel
    pred_json = gen_seg / rel
    out_path = source_out_root / rel.with_suffix(".png")
    link_path = link_out_root / rel.with_suffix(".png")

    if out_path.is_file() and out_path.stat().st_size > 0:
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        os.symlink(out_path, link_path)
        return "skip", rel_s

    if not gt_json.is_file() or not pred_json.is_file():
        return "missing", rel_s

    gt = json_to_instance_mask(gt_json)
    pred = json_to_instance_mask(pred_json)
    if gt.shape != pred.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)

    ignore = make_ignore(gt, pred)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), ignore * 255)
    if ok:
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        os.symlink(out_path, link_path)
    return ("done" if ok else "write_failed"), rel_s


def read_manifest(metrics_file):
    rels = []
    seen = set()
    with metrics_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel = json.loads(line)["file_name"]
            if rel not in seen:
                seen.add(rel)
                rels.append(rel)
    return rels


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_file", required=True)
    parser.add_argument("--mask_seg", required=True)
    parser.add_argument("--gen_seg", required=True)
    parser.add_argument("--source_out_root", required=True)
    parser.add_argument("--link_out_root", required=True)
    parser.add_argument("--workers", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    metrics_file = Path(args.metrics_file).resolve()
    mask_seg = Path(args.mask_seg).resolve()
    gen_seg = Path(args.gen_seg).resolve()
    source_out_root = Path(args.source_out_root).resolve()
    link_out_root = Path(args.link_out_root).resolve()
    workers = max(1, args.workers or int(os.environ.get("CPU_WORKERS", min(32, os.cpu_count() or 8))))

    if not metrics_file.is_file():
        raise SystemExit(f"filtered metrics file not found: {metrics_file}")

    rels = read_manifest(metrics_file)
    print(f"[progress][ignore-mask] manifest={metrics_file} total={len(rels)} workers={workers}", flush=True)

    counts = {"done": 0, "skip": 0, "missing": 0, "write_failed": 0}
    examples = {"missing": [], "write_failed": []}
    work_items = [(rel, mask_seg, gen_seg, source_out_root, link_out_root) for rel in rels]
    ignore_start = time.time()

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(process_one, item) for item in work_items]
        for i, fut in enumerate(as_completed(futures), 1):
            status, rel = fut.result()
            counts[status] = counts.get(status, 0) + 1
            if status in examples and len(examples[status]) < 10:
                examples[status].append(rel)
            if i == 1 or i % 1000 == 0 or i == len(futures):
                progress(i, len(futures), ignore_start, counts)

    print(json.dumps({"total": len(rels), "counts": counts, "examples": examples}, ensure_ascii=False, indent=2), flush=True)
    if counts["missing"] or counts["write_failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
