#!/usr/bin/env python3
"""Validate filtered TIDE outputs after IoU and empty-instance filtering."""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2


def fmt_seconds(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}h{m:02d}m{s:02d}s"
    return f"{m:02d}m{s:02d}s"


def progress(stage, done, total, start_time, extra=""):
    elapsed = time.time() - start_time
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 and done < total else 0
    pct = (done / total * 100.0) if total else 100.0
    suffix = f" {extra}" if extra else ""
    print(
        f"[progress][validate:{stage}] done={done}/{total} pct={pct:.2f}% "
        f"rate={rate:.2f}/s elapsed={fmt_seconds(elapsed)} eta={fmt_seconds(eta)}{suffix}",
        flush=True,
    )


def read_manifest(path, iou_threshold):
    entries = []
    seen = set()
    duplicate_count = 0
    iou_bad = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rel = obj["file_name"]
            if rel in seen:
                duplicate_count += 1
                continue
            seen.add(rel)
            entries.append(obj)
            if float(obj.get("iou", -1.0)) <= iou_threshold:
                iou_bad.append((rel, obj.get("iou")))
    return entries, duplicate_count, iou_bad


def seg_mask_has_polygon(args):
    rel_s, seg_mask_root_s = args
    path = Path(seg_mask_root_s) / rel_s
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return rel_s, "missing_or_empty"
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for shape in data.get("shapes", []):
            pts = shape.get("points") or []
            if shape.get("shape_type") == "polygon" and len(pts) > 2:
                return None
        return rel_s, "no_polygon"
    except Exception as exc:
        return rel_s, f"{type(exc).__name__}: {exc}"


def ignore_mask_ok(args):
    rel_s, ignore_root_s = args
    path = Path(ignore_root_s) / Path(rel_s).with_suffix(".png")
    try:
        if not path.exists() and not path.is_symlink():
            return rel_s, "missing_link"
        if path.is_symlink():
            try:
                target = path.resolve(strict=True)
            except OSError as exc:
                return rel_s, f"broken_symlink: {exc}"
            if not target.is_file() or target.stat().st_size == 0:
                return rel_s, "bad_symlink_target"
        if not path.is_file() or path.stat().st_size == 0:
            return rel_s, "missing_or_empty"
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            return rel_s, "unreadable_png"
        return None
    except Exception as exc:
        return rel_s, f"{type(exc).__name__}: {exc}"


def run_parallel(label, fn, items, workers, use_processes):
    start = time.time()
    bad = []
    executor_cls = ProcessPoolExecutor if use_processes else ThreadPoolExecutor
    total = len(items)
    with executor_cls(max_workers=workers) as ex:
        for i, result in enumerate(ex.map(fn, items, chunksize=64 if use_processes else 1), 1):
            if result is not None:
                bad.append(result)
            if i == 1 or i % 5000 == 0 or i == total:
                progress(label, i, total, start, extra=f"bad={len(bad)}")
    return bad


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--filtered_root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--iou_threshold", type=float, default=0.9)
    parser.add_argument("--workers", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    filtered_root = Path(args.filtered_root).resolve()
    manifest = Path(args.manifest).resolve()
    workers = max(1, args.workers or int(os.environ.get("CPU_WORKERS", min(64, os.cpu_count() or 8))))
    seg_mask_root = filtered_root / "seg_mask"
    ignore_root = filtered_root / "seg_ignore_mask"

    entries, duplicate_count, iou_bad = read_manifest(manifest, args.iou_threshold)
    rels = [entry["file_name"] for entry in entries]
    print(
        f"[validate] manifest={manifest} entries={len(entries)} "
        f"duplicates={duplicate_count} workers={workers}",
        flush=True,
    )

    seg_bad = run_parallel(
        "seg-mask",
        seg_mask_has_polygon,
        [(rel, str(seg_mask_root)) for rel in rels],
        workers,
        use_processes=False,
    )
    ignore_bad = run_parallel(
        "ignore-mask",
        ignore_mask_ok,
        [(rel, str(ignore_root)) for rel in rels],
        workers,
        use_processes=True,
    )

    summary = {
        "filtered_root": str(filtered_root),
        "manifest": str(manifest),
        "unique_entries": len(entries),
        "duplicate_entries_skipped": duplicate_count,
        "iou_le_threshold": len(iou_bad),
        "seg_mask_bad": len(seg_bad),
        "seg_ignore_mask_bad": len(ignore_bad),
        "iou_le_threshold_examples": iou_bad[:10],
        "seg_mask_bad_examples": seg_bad[:10],
        "seg_ignore_mask_bad_examples": ignore_bad[:10],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if not iou_bad and not seg_bad and not ignore_bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
