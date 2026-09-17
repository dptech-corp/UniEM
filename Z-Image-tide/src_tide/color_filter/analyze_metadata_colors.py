#!/usr/bin/env python3
"""Audit metadata color labels against image RGB statistics.

The report is meant to guide color_style assignment before color-focused
post-training. It combines prompt hints with simple image color metrics and
flags likely mismatches such as "prompt says grayscale but image is colorful".
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


DEFAULT_DATA_ROOT = (
    "/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/"
    "1st_remove_watermark/data_v1_all_remove_bar"
)
DEFAULT_METADATA = [
    (
        "old_golden",
        "/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/"
        "Data_Flywheel/20260428/0428golden_subset_v4.jsonl",
    ),
    (
        "full_uniset",
        "/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/"
        "Data_Flywheel/20260428/0428uniset_v4.jsonl",
    ),
    (
        "new_0508gaomidu",
        "/instrument/micro_img/users/chenjiatian/code/TIDE_cjt/data_info/"
        "0508gaomidu_goldenset.jsonl",
    ),
]

PROMPT_FIELDS = (
    "structural_prompt_gpt",
    "tag_prompt_gpt",
    "tag_prompt",
    "detailed_caption_gpt",
    "detailed_caption",
    "text",
)

GRAY_RE = re.compile(r"\b(gray|grey|grayscale|monochrome)\b", re.IGNORECASE)
FALSE_COLOR_RE = re.compile(
    r"\b(false[- ]?color(?:ed)?|pseudo[- ]?color|pseudocolor|color[- ]?coded|"
    r"orientation map|orientation contrast|EBSD|IPF|inverse pole figure|"
    r"multicolor(?:ed)?|colourful|colorful)\b",
    re.IGNORECASE,
)
COLOR_TERM_RE = re.compile(
    r"\b(red|blue|green|yellow|cyan|brown|sepia|purple|pink|orange|magenta|"
    r"violet|multicolor(?:ed)?|rgb|tint(?:ed)?|colored|colour|colorful)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MetadataSpec:
    label: str
    path: Path


def parse_metadata_arg(value: str) -> MetadataSpec:
    if "=" in value:
        label, path = value.split("=", 1)
        label = label.strip()
        if not label:
            raise argparse.ArgumentTypeError(f"empty metadata label in {value!r}")
        return MetadataSpec(label=label, path=Path(path))
    path = Path(value)
    return MetadataSpec(label=path.stem, path=path)


def image_path_from_item(item: dict[str, Any]) -> str:
    value = item.get("images") or item.get("image") or item.get("file_name") or ""
    if isinstance(value, list):
        value = value[0] if value else ""
    return str(value)


def resolve_image_path(raw_path: str, data_root: Path, metadata_path: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path

    under_data_root = data_root / path
    if under_data_root.exists():
        return under_data_root

    under_metadata_dir = metadata_path.parent / path
    if under_metadata_dir.exists():
        return under_metadata_dir

    return under_data_root


def prompt_text(item: dict[str, Any]) -> str:
    parts = []
    for field in PROMPT_FIELDS:
        value = item.get(field)
        if value:
            parts.append(str(value))
    return "\n".join(parts)


def unique_terms(pattern: re.Pattern[str], text: str, limit: int = 24) -> list[str]:
    out = []
    seen = set()
    for match in pattern.finditer(text):
        term = match.group(0).lower()
        if term not in seen:
            seen.add(term)
            out.append(term)
        if len(out) >= limit:
            break
    return out


def load_rgb(path: Path, max_image_size: int) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("RGB")
        if max(img.size) > max_image_size:
            img.thumbnail((max_image_size, max_image_size), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.float32)


def colorfulness(rgb: np.ndarray) -> float:
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    std_root = math.sqrt(float(np.std(rg)) ** 2 + float(np.std(yb)) ** 2)
    mean_root = math.sqrt(float(np.mean(rg)) ** 2 + float(np.mean(yb)) ** 2)
    return std_root + 0.3 * mean_root


def image_color_metrics(path: Path, max_image_size: int) -> dict[str, Any]:
    rgb = load_rgb(path, max_image_size)
    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    maxc = rgb.max(axis=2)
    minc = rgb.min(axis=2)
    saturation = np.zeros_like(maxc)
    np.divide(maxc - minc, maxc, out=saturation, where=maxc > 1e-6)
    saturation *= 255.0
    channel_delta = (np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3.0

    sat_mean = float(np.mean(saturation))
    sat_p95 = float(np.percentile(saturation, 95))
    sat_ratio_20 = float(np.mean(saturation > 20.0))
    sat_ratio_40 = float(np.mean(saturation > 40.0))
    delta_mean = float(np.mean(channel_delta))
    delta_p95 = float(np.percentile(channel_delta, 95))
    color_score = float(colorfulness(rgb))

    is_color = (
        sat_mean >= 18.0
        or sat_ratio_20 >= 0.08
        or delta_mean >= 8.0
        or color_score >= 12.0
    )
    is_gray = (
        sat_mean < 8.0
        and sat_ratio_20 < 0.02
        and delta_mean < 4.0
        and color_score < 8.0
    )
    color_class = "color" if is_color else "grayscale" if is_gray else "ambiguous"

    return {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "mean_rgb": [round(float(x), 3) for x in np.mean(rgb, axis=(0, 1))],
        "saturation_mean": round(sat_mean, 4),
        "saturation_p95": round(sat_p95, 4),
        "saturation_ratio_gt20": round(sat_ratio_20, 6),
        "saturation_ratio_gt40": round(sat_ratio_40, 6),
        "channel_delta_mean": round(delta_mean, 4),
        "channel_delta_p95": round(delta_p95, 4),
        "colorfulness": round(color_score, 4),
        "image_color_class": color_class,
    }


def recommended_color_style(
    image_class: str,
    prompt_says_false_color: bool,
    prompt_color_terms: list[str],
) -> str:
    if image_class == "color":
        if prompt_says_false_color:
            return "false-color orientation map"
        if any(term in prompt_color_terms for term in ("multicolor", "multicolored", "rgb")):
            return "multicolor"
        return "original color"
    if image_class == "ambiguous":
        if prompt_says_false_color:
            return "false-color orientation map"
        if prompt_color_terms:
            return "low-saturation original color"
        return "neutral grayscale"
    return "neutral grayscale"


def audit_flags(
    image_class: str,
    prompt_says_gray: bool,
    prompt_says_false_color: bool,
    prompt_color_terms: list[str],
    image_exists: bool,
) -> list[str]:
    flags = []
    if not image_exists:
        return ["missing_image"]
    if image_class == "color" and prompt_says_gray and not (prompt_says_false_color or prompt_color_terms):
        flags.append("prompt_grayscale_but_image_color")
    if image_class == "grayscale" and prompt_says_false_color:
        flags.append("prompt_false_color_but_image_grayscale")
    if image_class == "color" and not (prompt_says_false_color or prompt_color_terms):
        flags.append("image_color_but_prompt_has_no_color_terms")
    if image_class == "ambiguous":
        flags.append("ambiguous_image_color")
    return flags


def analyze_one(task: dict[str, Any]) -> dict[str, Any]:
    label = task["label"]
    metadata_path = Path(task["metadata_path"])
    data_root = Path(task["data_root"])
    line_no = task["line_no"]
    item = json.loads(task["line"])

    raw_image_path = image_path_from_item(item)
    resolved_path = resolve_image_path(raw_image_path, data_root, metadata_path)
    text = prompt_text(item)
    prompt_color_terms = unique_terms(COLOR_TERM_RE, text)
    prompt_says_gray = bool(GRAY_RE.search(text))
    prompt_says_false_color = bool(FALSE_COLOR_RE.search(text))
    image_exists = resolved_path.is_file()

    if image_exists:
        try:
            metrics = image_color_metrics(resolved_path, task["max_image_size"])
            error = None
        except Exception as exc:  # keep the long audit running even on bad files
            metrics = {"image_color_class": "error"}
            error = f"{type(exc).__name__}: {exc}"
    else:
        metrics = {"image_color_class": "missing"}
        error = "image file not found"

    image_class = str(metrics["image_color_class"])
    color_style = recommended_color_style(
        image_class=image_class,
        prompt_says_false_color=prompt_says_false_color,
        prompt_color_terms=prompt_color_terms,
    )
    flags = audit_flags(
        image_class=image_class,
        prompt_says_gray=prompt_says_gray,
        prompt_says_false_color=prompt_says_false_color,
        prompt_color_terms=prompt_color_terms,
        image_exists=image_exists,
    )
    if error and image_exists:
        flags.append("image_read_error")

    structural_prompt = str(item.get("structural_prompt_gpt", ""))
    return {
        "dataset": label,
        "line_no": line_no,
        "raw_image_path": raw_image_path,
        "resolved_image_path": str(resolved_path),
        "image_exists": image_exists,
        "prompt_says_grayscale": prompt_says_gray,
        "prompt_says_false_color": prompt_says_false_color,
        "prompt_color_terms": prompt_color_terms,
        "recommended_color_style": color_style,
        "audit_flags": flags,
        "metrics": metrics,
        "error": error,
        "structural_prompt_gpt": structural_prompt[:600],
    }


def iter_tasks(
    metadata_specs: list[MetadataSpec],
    data_root: Path,
    max_image_size: int,
    limit_per_metadata: int,
) -> list[dict[str, Any]]:
    tasks = []
    for spec in metadata_specs:
        with spec.path.open("r", encoding="utf-8") as f:
            count = 0
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                tasks.append(
                    {
                        "label": spec.label,
                        "metadata_path": str(spec.path),
                        "data_root": str(data_root),
                        "line_no": line_no,
                        "line": line,
                        "max_image_size": max_image_size,
                    }
                )
                count += 1
                if limit_per_metadata > 0 and count >= limit_per_metadata:
                    break
    return tasks


def build_summary(records: list[dict[str, Any]], audit_example_limit: int) -> dict[str, Any]:
    by_dataset: dict[str, Any] = {}
    flag_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    global_flags = Counter()
    global_styles = Counter()
    global_image_classes = Counter()
    global_prompt_terms = Counter()

    for record in records:
        label = record["dataset"]
        ds = by_dataset.setdefault(
            label,
            {
                "total": 0,
                "image_color_class_counts": Counter(),
                "recommended_color_style_counts": Counter(),
                "audit_flag_counts": Counter(),
                "prompt_color_term_counts": Counter(),
            },
        )
        ds["total"] += 1
        image_class = record["metrics"]["image_color_class"]
        style = record["recommended_color_style"]
        ds["image_color_class_counts"][image_class] += 1
        ds["recommended_color_style_counts"][style] += 1
        global_image_classes[image_class] += 1
        global_styles[style] += 1

        for term in record["prompt_color_terms"]:
            ds["prompt_color_term_counts"][term] += 1
            global_prompt_terms[term] += 1
        for flag in record["audit_flags"]:
            ds["audit_flag_counts"][flag] += 1
            global_flags[flag] += 1
            if len(flag_examples[flag]) < audit_example_limit:
                flag_examples[flag].append(
                    {
                        "dataset": record["dataset"],
                        "line_no": record["line_no"],
                        "raw_image_path": record["raw_image_path"],
                        "resolved_image_path": record["resolved_image_path"],
                        "recommended_color_style": record["recommended_color_style"],
                        "metrics": record["metrics"],
                        "prompt_color_terms": record["prompt_color_terms"],
                        "structural_prompt_gpt": record["structural_prompt_gpt"],
                    }
                )

    serializable_by_dataset = {}
    for label, ds in by_dataset.items():
        serializable_by_dataset[label] = {
            "total": ds["total"],
            "image_color_class_counts": dict(ds["image_color_class_counts"]),
            "recommended_color_style_counts": dict(ds["recommended_color_style_counts"]),
            "audit_flag_counts": dict(ds["audit_flag_counts"]),
            "prompt_color_term_counts": dict(ds["prompt_color_term_counts"].most_common()),
        }

    return {
        "global": {
            "total": len(records),
            "image_color_class_counts": dict(global_image_classes),
            "recommended_color_style_counts": dict(global_styles),
            "audit_flag_counts": dict(global_flags),
            "prompt_color_term_counts": dict(global_prompt_terms.most_common()),
        },
        "by_dataset": serializable_by_dataset,
        "audit_examples": dict(flag_examples),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--metadata",
        action="append",
        type=parse_metadata_arg,
        default=None,
        help="Metadata jsonl as label=/path/file.jsonl. Can be repeated.",
    )
    parser.add_argument("--output", default="data/color_filter/color_filter_report.json")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--max_image_size", type=int, default=512)
    parser.add_argument("--limit_per_metadata", type=int, default=0)
    parser.add_argument("--audit_example_limit", type=int, default=50)
    parser.add_argument("--progress_interval", type=int, default=1000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_root = Path(args.data_root).resolve()
    metadata_specs = args.metadata or [
        MetadataSpec(label=label, path=Path(path)) for label, path in DEFAULT_METADATA
    ]
    metadata_specs = [
        MetadataSpec(label=spec.label, path=spec.path.resolve()) for spec in metadata_specs
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    for spec in metadata_specs:
        if not spec.path.is_file():
            raise FileNotFoundError(f"metadata not found: {spec.label}={spec.path}")

    workers = max(1, args.workers or int(os.environ.get("CPU_WORKERS", min(64, os.cpu_count() or 8))))
    tasks = iter_tasks(
        metadata_specs=metadata_specs,
        data_root=data_root,
        max_image_size=args.max_image_size,
        limit_per_metadata=args.limit_per_metadata,
    )

    print(
        f"[color-filter] tasks={len(tasks)} workers={workers} "
        f"data_root={data_root} output={output}",
        flush=True,
    )
    start = time.time()
    records = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(analyze_one, task) for task in tasks]
        for done, fut in enumerate(as_completed(futures), 1):
            records.append(fut.result())
            if done == 1 or done % args.progress_interval == 0 or done == len(futures):
                elapsed = time.time() - start
                rate = done / elapsed if elapsed > 0 else 0.0
                print(
                    f"[color-filter] done={done}/{len(futures)} "
                    f"rate={rate:.2f}/s elapsed={elapsed:.1f}s",
                    flush=True,
                )

    records.sort(key=lambda r: (r["dataset"], r["line_no"]))
    report = {
        "config": {
            "data_root": str(data_root),
            "metadata": [
                {"label": spec.label, "path": str(spec.path)} for spec in metadata_specs
            ],
            "workers": workers,
            "max_image_size": args.max_image_size,
            "limit_per_metadata": args.limit_per_metadata,
        },
        "thresholds": {
            "color_if_any": {
                "saturation_mean_gte": 18.0,
                "saturation_ratio_gt20_gte": 0.08,
                "channel_delta_mean_gte": 8.0,
                "colorfulness_gte": 12.0,
            },
            "grayscale_if_all": {
                "saturation_mean_lt": 8.0,
                "saturation_ratio_gt20_lt": 0.02,
                "channel_delta_mean_lt": 4.0,
                "colorfulness_lt": 8.0,
            },
        },
        "summary": build_summary(records, args.audit_example_limit),
        "records": records,
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[color-filter] wrote {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
