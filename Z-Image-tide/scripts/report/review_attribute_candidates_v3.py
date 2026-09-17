#!/usr/bin/env python3
"""Create small visual review sheets for structural attribute candidates.

This helper reads existing plans/outputs only.  It is intentionally separate
from the final booklet builder so candidate selection can be reviewed before
any pages are assembled.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
BASE_PLAN = ROOT / "data_samples_zimage/_plans/20260518_071155/post_full.json"
COMBO_GLOB = str(ROOT / "data_samples_zimage_prompt_combo/_plans/sampling_plan_shard*of4.json")
METRICS = ROOT / "data_samples_zimage_prompt_combo/eval/metrics/metrics.jsonl"
BASE_ROOT = ROOT / "data_samples_zimage/gen_tide_image"
NEW_ROOT = ROOT / "data_samples_zimage_prompt_combo/gen_tide_image"
OUT = Path("/tmp/struct_review_v3")


def source_category(path: str) -> str:
    bits = path.split("/data_v1_all_remove_bar/")
    return bits[1].split("/")[0] if len(bits) > 1 else "unknown"


def luminance_stats(path: Path) -> tuple[float, float]:
    image = Image.open(path).convert("L").resize((64, 64))
    pixels = list(image.getdata())
    edge = sum(abs(pixels[i] - pixels[i - 1]) for i in range(1, len(pixels))) / (255 * len(pixels))
    return sum(pixels) / len(pixels), edge


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("category", choices=["morphology", "size", "layout", "texture_boundary"])
    parser.add_argument("--limit", type=int, default=24)
    args = parser.parse_args()

    base_samples = json.load(BASE_PLAN.open(encoding="utf-8"))["samples"]
    base = {s["file_name"]: s for s in base_samples if s.get("variable_value") == "structural"}
    samples = []
    for plan_path in sorted(__import__("glob").glob(COMBO_GLOB)):
        samples.extend(json.load(open(plan_path, encoding="utf-8"))["samples"])
    metrics = {}
    for line in METRICS.open(encoding="utf-8"):
        row = json.loads(line)
        metrics[os.path.splitext(row["file_name"])[0]] = row

    field_map = {
        "morphology": "morphology",
        "size": "size_distribution",
        "layout": "spatial_layout",
        "texture_boundary": None,
    }
    field = field_map[args.category]
    candidates = []
    for sample in samples:
        replacements = sample.get("replacement_values", {})
        if field is not None and field not in replacements:
            continue
        if field is None and set(replacements) != {"surface_texture", "boundary_cues"}:
            continue
        base_item = base.get(sample["file_name"])
        metric = metrics.get(os.path.splitext(sample["output_relpath"])[0])
        if not base_item or not metric or metric.get("iou", 0) < 0.90:
            continue
        source = Path(sample["file_name"])
        base_path = BASE_ROOT / base_item["output_relpath"]
        new_path = NEW_ROOT / sample["output_relpath"]
        if not (source.exists() and base_path.exists() and new_path.exists()):
            continue
        target = replacements.get(field, " + ".join(sorted(replacements))) if field else ", ".join(sorted(replacements))
        digest = int(hashlib.md5(sample["output_relpath"].encode()).hexdigest()[:8], 16)
        candidates.append((digest, sample, base_item, metric, source, base_path, new_path, target))

    grouped = collections.defaultdict(list)
    for item in candidates:
        grouped[(item[7], source_category(item[1]["file_name"]))].append(item)
    pool = []
    for items in grouped.values():
        items.sort(key=lambda x: x[0])
        pool.extend(items[:3])

    scored = []
    for item in pool:
        _, sample, _, metric, source, base_path, new_path, target = item
        try:
            before_mean, before_edge = luminance_stats(base_path)
            after_mean, after_edge = luminance_stats(new_path)
        except Exception:
            continue
        difference = abs(before_mean - after_mean) / 255 + abs(before_edge - after_edge)
        scored.append((difference, metric["iou"], source_category(sample["file_name"]), target, item))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

    selected = []
    used_categories = set()
    target_counts = collections.Counter()
    for row in scored:
        if row[2] in used_categories:
            continue
        selected.append(row)
        used_categories.add(row[2])
        target_counts[row[3]] += 1
        if len(selected) >= args.limit:
            break
    for row in scored:
        if row in selected or target_counts[row[3]] >= 6:
            continue
        selected.append(row)
        target_counts[row[3]] += 1
        if len(selected) >= args.limit:
            break
    for row in scored:
        if row not in selected:
            selected.append(row)
            if len(selected) >= args.limit:
                break

    OUT.mkdir(parents=True, exist_ok=True)
    label_font = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 16)
    title_font = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 28)
    records = []
    for page in range((len(selected) + 7) // 8):
        subset = selected[page * 8 : (page + 1) * 8]
        sheet = Image.new("RGB", (1800, 1120), "#F3F6FA")
        draw = ImageDraw.Draw(sheet)
        draw.text((20, 18), f"{args.category} | 原图 / 原 Prompt 生成 / 新 Prompt 生成", font=title_font, fill="#132238")
        for j, row in enumerate(subset):
            review_id = page * 8 + j
            difference, iou, category, target, item = row
            _, sample, base_item, _, source, base_path, new_path, _ = item
            r, c = divmod(j, 2)
            x, y = 20 + c * 890, 70 + r * 260
            draw.text((x, y), f"#{review_id:02d} IoU={iou:.3f} {category} | {target}", font=label_font, fill="#132238")
            for k, path in enumerate((source, base_path, new_path)):
                image = Image.open(path).convert("RGB")
                image.thumbnail((275, 195))
                tile = Image.new("RGB", (275, 195), "white")
                tile.paste(image, ((275 - image.width) // 2, (195 - image.height) // 2))
                xx = x + k * 285
                sheet.paste(tile, (xx, y + 28))
                draw.rectangle((xx, y + 28, xx + 275, y + 223), outline=("#21856C", "#B76513", "#2457D6")[k], width=2)
            records.append({
                "review_id": review_id,
                "iou": iou,
                "category": category,
                "target": target,
                "source_file": str(source),
                "base_relpath": base_item["output_relpath"],
                "new_relpath": sample["output_relpath"],
                "replacement_values": sample.get("replacement_values", {}),
                "new_prompt": sample["text"],
            })
        sheet.save(OUT / f"{args.category}_p{page + 1}.jpg", quality=90)
    (OUT / f"{args.category}_manifest.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.category}: candidates={len(candidates)} selected={len(records)}")


if __name__ == "__main__":
    main()
