#!/usr/bin/env bash
set -euo pipefail

# Merged Uni sampling entrypoint for:
#   - sample_uni_post_zimage.sh
#   - sample_uni_prompt_combo_zimage.sh
#   - sample_uni_color_prompt_combo_zimage.sh
#
# Default output directories stay identical to the original scripts. This script
# filters already completed samples before generation and runs one independent
# single-GPU worker per GPU to avoid DDP/accelerate barrier timeouts.

PROJECT_DIR="/instrument/micro_img/users/wanghuihan/code/Z-Image"
cd "${PROJECT_DIR}"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/zimage

JSONL_PATH="${JSONL_PATH:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260428/0428uniset_v4.jsonl}"
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar}"
MAX_PROMPTS="${MAX_PROMPTS:-0}"  # 0 means use all rows/prompts.

# Comma or space separated. Valid values: post, prompt_combo, color_prompt_combo.
MODES="${MODES:-post,prompt_combo,color_prompt_combo}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"
PREPARE_ONLY="${PREPARE_ONLY:-false}"
PROMPT_COMBO_SEED="${PROMPT_COMBO_SEED:-}"

POST_OUTPUT_DIR="${POST_OUTPUT_DIR:-./data_samples_zimage}"
PROMPT_COMBO_OUTPUT_DIR="${PROMPT_COMBO_OUTPUT_DIR:-./data_samples_zimage_prompt_combo}"
COLOR_PROMPT_COMBO_OUTPUT_DIR="${COLOR_PROMPT_COMBO_OUTPUT_DIR:-./data_samples_zimage_color_prompt_combo}"

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-./logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/sample_merged_${RUN_ID}.log}"

MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/z-image-base}"
TIDE_CHECKPOINT="${TIDE_CHECKPOINT:-outputs/tide_zimage_image_lora_mini_base_golden_fullcond_0508gaomidu_post_v1/checkpoint-30000}"
PRETRAINED_LORA_PATH="${PRETRAINED_LORA_PATH:-outputs/lora_zimage_base_v2_stratified}"
MINI_TRANSFORMER_PATH="${MINI_TRANSFORMER_PATH:-checkpoint-286500}"

RESOLUTION="${RESOLUTION:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-4.0}"
SWANLAB_PROJECT="${SWANLAB_PROJECT:-}"
SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

_auto_detect_low_vram() {
  python - <<'PY'
import torch
if torch.cuda.is_available():
    mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print("true" if mem_gb < 30 else "false")
else:
    print("false")
PY
}
LOW_VRAM="${LOW_VRAM:-$(_auto_detect_low_vram)}"

detect_gpu_ids() {
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    python - <<'PY'
import os
visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
print(" ".join(visible))
PY
    return
  fi

  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' '
    echo
    return
  fi

  echo
}

read -r -a GPU_IDS <<<"$(detect_gpu_ids)"
if [ "${#GPU_IDS[@]}" -lt 1 ]; then
  echo "ERROR: no GPU detected. Set CUDA_VISIBLE_DEVICES explicitly." >&2
  exit 1
fi

if [ -n "${MAX_WORKERS:-}" ] && [ "${MAX_WORKERS}" -gt 0 ] && [ "${MAX_WORKERS}" -lt "${#GPU_IDS[@]}" ]; then
  GPU_IDS=("${GPU_IDS[@]:0:${MAX_WORKERS}}")
fi
NUM_WORKERS="${#GPU_IDS[@]}"

mkdir -p "$(dirname "${LOG_FILE}")"
exec > >(tee -a "${LOG_FILE}") 2>&1

export JSONL_PATH DATA_ROOT MAX_PROMPTS PROMPT_COMBO_SEED SKIP_EXISTING RUN_ID
export POST_OUTPUT_DIR PROMPT_COMBO_OUTPUT_DIR COLOR_PROMPT_COMBO_OUTPUT_DIR

echo "============================================================"
echo "Merged Uni post/prompt-combo/color-combo TIDE/Z-Image sampling"
echo "start time          : $(date '+%F %T')"
echo "pid                 : $$"
echo "project dir         : ${PROJECT_DIR}"
echo "jsonl               : ${JSONL_PATH}"
echo "data root           : ${DATA_ROOT}"
echo "modes               : ${MODES}"
echo "max prompts         : ${MAX_PROMPTS}"
echo "skip existing       : ${SKIP_EXISTING}"
echo "prepare only        : ${PREPARE_ONLY}"
echo "post output dir     : ${POST_OUTPUT_DIR}"
echo "prompt output dir   : ${PROMPT_COMBO_OUTPUT_DIR}"
echo "color output dir    : ${COLOR_PROMPT_COMBO_OUTPUT_DIR}"
echo "log file            : ${LOG_FILE}"
echo "checkpoint          : ${TIDE_CHECKPOINT}"
echo "seed                : ${SEED:-<none>}"
echo "prompt combo seed   : ${PROMPT_COMBO_SEED:-<random>}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<all visible>}"
echo "worker GPUs         : ${GPU_IDS[*]}"
echo "num workers         : ${NUM_WORKERS}"
echo "low_vram            : ${LOW_VRAM}"
echo "============================================================"

normalize_modes() {
  python - "$MODES" <<'PY'
import sys
modes = [m.strip() for part in sys.argv[1].replace(",", " ").split() for m in [part] if m.strip()]
aliases = {
    "post": "post",
    "prompt": "prompt_combo",
    "prompt_combo": "prompt_combo",
    "color": "color_prompt_combo",
    "color_combo": "color_prompt_combo",
    "color_prompt_combo": "color_prompt_combo",
    "all": "post prompt_combo color_prompt_combo",
}
out = []
for mode in modes:
    if mode not in aliases:
        raise SystemExit(f"Unknown mode: {mode}")
    for normalized in aliases[mode].split():
        if normalized not in out:
            out.append(normalized)
print(" ".join(out))
PY
}

read -r -a MODE_LIST <<<"$(normalize_modes)"

make_mode_plans() {
  local mode="$1"
  local workers="$2"
  export MERGED_SAMPLE_MODE="${mode}"
  export MERGED_NUM_WORKERS="${workers}"
  python - <<'PY'
from __future__ import annotations

import json
import os
import random
import re
import secrets
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

mode = os.environ["MERGED_SAMPLE_MODE"]
num_workers = int(os.environ["MERGED_NUM_WORKERS"])
jsonl_path = Path(os.environ["JSONL_PATH"])
data_root = Path(os.environ["DATA_ROOT"]).resolve()
max_prompts = int(os.environ["MAX_PROMPTS"])
skip_existing = os.environ.get("SKIP_EXISTING", "true").lower() in {"1", "true", "yes", "y"}
run_id = os.environ["RUN_ID"]
seed_text = os.environ.get("PROMPT_COMBO_SEED")
base_combo_seed = int(seed_text) if seed_text else secrets.randbits(63)
default_filter_workers = min(64, max(4, (os.cpu_count() or 1) * 4))
filter_workers = int(os.environ.get("FILTER_WORKERS") or default_filter_workers)

OUTPUT_DIRS = {
    "post": Path(os.environ["POST_OUTPUT_DIR"]),
    "prompt_combo": Path(os.environ["PROMPT_COMBO_OUTPUT_DIR"]),
    "color_prompt_combo": Path(os.environ["COLOR_PROMPT_COMBO_OUTPUT_DIR"]),
}

MODE_META = {
    "post": {
        "group": "uni_jsonl_post_sample",
        "plan_extra": {"prompt_variants": ["structural", "detail_gpt", "detail", "tag_gpt"]},
    },
    "prompt_combo": {
        "group": "uni_prompt_combo_sample",
        "prompt_combo_mode": "random_structural_attribute_replacement",
    },
    "color_prompt_combo": {
        "group": "uni_color_prompt_combo_sample",
        "prompt_combo_mode": "random_color_only_combinations",
    },
}

STRUCTURAL_KEYS = [
    "imaging_style",
    "visual_style",
    "subject",
    "morphology",
    "size_distribution",
    "spatial_layout",
    "surface_texture",
    "boundary_cues",
    "image_quality",
]

PROMPT_VARIANTS = [
    ("structural_prompt_gpt", "structural"),
    ("detailed_caption_gpt", "detail_gpt"),
    ("detailed_caption", "detail"),
    ("tag_prompt_gpt", "tag_gpt"),
]

REPLACEMENT_POOLS = {
    "visual_style": [
        "grayscale high-contrast electron microscopy micrograph",
        "grayscale low-contrast electron microscopy micrograph",
        "bright-field style, bright background with darker gray particles",
        "dark-field style, dark background with bright particles",
        "subtle blue-tinted grayscale micrograph",
        "warm sepia brown-tinted grayscale micrograph",
    ],
    "morphology": [
        "rounded near-spherical particles",
        "faceted polygonal particles",
        "elongated rod-like particles",
        "thin fibrous network-like structures",
        "irregular aggregated granular particles",
        "plate-like flakes with angular outlines",
    ],
    "size_distribution": [
        "narrow with minor variation",
        "broad polydisperse",
        "small with slight variation",
        "bimodal mixture of small and large particles",
        "large objects with moderate variation",
    ],
    "spatial_layout": [
        "sparse random distribution with large voids",
        "moderately dense random distribution",
        "closely packed clusters with irregular voids",
        "very dense clustered packing with narrow gaps",
        "semi-aligned bundles with local crossings",
        "heterogeneous clustered patches with intervening sparse gaps",
    ],
    "surface_texture": [
        "smooth to slightly rough",
        "smooth to faintly mottled",
        "grainy and noisy surface texture",
        "rough granular texture",
        "diffuse low-detail interiors",
    ],
    "boundary_cues": [
        "mostly clear separable edges, occasional contact",
        "sharp separable edges, little overlap",
        "soft edges, mostly separable, limited overlap",
        "many touching edges, still mostly separable",
        "unclear diffuse boundaries with partial overlap",
    ],
    "image_quality": [
        "sharp focus, high contrast, clean background",
        "soft focus, low contrast, muted gray tones",
        "noticeable grainy noise, moderate contrast",
        "moderate contrast, slight grain",
        "clean bright background, moderate contrast",
    ],
}

FIELD_GROUPS = [
    ["visual_style", "image_quality"],
    ["morphology", "size_distribution"],
    ["spatial_layout", "boundary_cues"],
    ["surface_texture", "boundary_cues"],
    ["morphology", "spatial_layout"],
    ["visual_style", "spatial_layout", "image_quality"],
    ["morphology", "size_distribution", "boundary_cues"],
    ["visual_style", "surface_texture", "image_quality"],
]

COLOR_KEYWORDS = re.compile(
    r"\b("
    r"grayscale|gray|grey|contrast|high-contrast|low-contrast|dark|bright|background|"
    r"white|black|blue|cyan|green|yellow|red|brown|sepia|warm|cool|tint|tinted|"
    r"pseudocolor|pseudo-color|false-color|color|colored|multicolor|rgb|"
    r"binary|threshold|negative|inverted|dark-field|bright-field|noisy|noise|grain"
    r")\b",
    re.IGNORECASE,
)

COLOR_POOLS = {
    "visual_style": [
        "grayscale high-contrast electron microscopy micrograph",
        "grayscale low-contrast electron microscopy micrograph",
        "bright-field style, bright background with darker gray particles",
        "dark-field style, dark background with bright particles",
        "inverted negative-contrast micrograph",
        "subtle blue-tinted grayscale micrograph",
        "warm sepia brown-tinted grayscale micrograph",
        "cyan-blue false-color pseudocolor micrograph",
        "viridis-like pseudocolor heatmap, purple-blue background and yellow-green particles",
        "multicolor red green blue false-color particles on dark background",
        "posterized black-and-white binary threshold micrograph",
    ],
    "image_quality": [
        "sharp focus, high contrast, clean background",
        "soft focus, low contrast, muted gray tones",
        "noticeable grainy noise, moderate contrast",
        "noticeable red-blue chromatic fringing near edges",
        "clean bright background, moderate contrast",
    ],
    "color_palette": [
        "neutral grayscale palette",
        "cool blue-cyan palette",
        "warm sepia brown palette",
        "viridis scientific pseudocolor palette",
        "saturated RGB false-color palette",
        "black-and-white binary palette",
    ],
    "background_polarity": [
        "bright background with darker gray objects",
        "dark background with bright objects",
        "inverted negative contrast",
        "uniform mid-gray background",
    ],
    "contrast_keywords": [
        "high contrast, sharp intensity separation",
        "low contrast, soft gray tones",
        "moderate contrast with slight grain",
        "binary threshold-like contrast",
    ],
    "color_artifact": [
        "no color artifact",
        "subtle chromatic tint",
        "red-blue color fringing near edges",
        "noisy RGB chromatic aberration",
    ],
}

COLOR_FIELD_GROUPS = [
    ["visual_style"],
    ["image_quality"],
    ["visual_style", "image_quality"],
    ["visual_style", "color_palette"],
    ["background_polarity", "contrast_keywords"],
    ["visual_style", "background_polarity", "image_quality"],
    ["color_palette", "contrast_keywords", "color_artifact"],
    ["visual_style", "color_palette", "color_artifact"],
]


def parse_structural_prompt(text: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for part in text.split(";"):
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        key = key.strip()
        value = value.strip()
        if key and value:
            fields[key] = value
    return fields


def format_structural_prompt(fields: dict[str, str]) -> str:
    ordered = []
    for key in STRUCTURAL_KEYS:
        value = fields.get(key)
        if value:
            ordered.append(f"{key}: {value}")
    for key, value in fields.items():
        if key not in STRUCTURAL_KEYS and value:
            ordered.append(f"{key}: {value}")
    return "; ".join(ordered)


def structural_fields_for(item: dict) -> dict[str, str]:
    text = item.get("structural_prompt_gpt")
    if isinstance(text, str) and text.strip():
        fields = parse_structural_prompt(text)
        if fields:
            return fields
    fallback = item.get("detailed_caption_gpt") or item.get("detailed_caption") or item.get("tag_prompt_gpt") or item.get("text") or ""
    return {
        "imaging_style": "electron microscopy",
        "visual_style": "grayscale",
        "subject": str(fallback).strip() or "particles",
        "image_quality": "moderate contrast",
    }


def image_path_for(item: dict) -> str:
    value = item.get("images") or item.get("image") or item.get("file_name") or "synthetic_prompt/no_reference.png"
    if isinstance(value, list):
        value = value[0] if value else "synthetic_prompt/no_reference.png"
    return str(value)


def relpath_base(image_path: str, line_idx: int) -> Path:
    if image_path and image_path != "synthetic_prompt/no_reference.png":
        path = Path(image_path)
        try:
            return path.resolve().relative_to(data_root) if path.is_absolute() else path
        except ValueError:
            return Path(*path.parts[-3:]) if len(path.parts) >= 3 else Path(path.name)
    return Path("synthetic_prompt") / f"line_{line_idx + 1:06d}.png"


def output_relpath_with_suffix(image_path: str, suffix_tag: str, line_idx: int) -> str:
    rel = relpath_base(image_path, line_idx)
    suffix = rel.suffix or ".png"
    return str(rel.with_name(f"{rel.stem}_{suffix_tag}{suffix}"))


def choose_replacement(rng: random.Random, field: str, current_value: str) -> str:
    pool = REPLACEMENT_POOLS[field]
    candidates = [value for value in pool if value.strip().lower() != current_value.strip().lower()]
    return rng.choice(candidates or pool)


def build_attribute_combo_prompts(item: dict, rng: random.Random) -> list[tuple[dict, str]]:
    base_fields = structural_fields_for(item)
    combos = []
    for combo_idx in range(4):
        fields_to_replace = rng.choice(FIELD_GROUPS)
        replacements = {
            field: choose_replacement(rng, field, base_fields.get(field, ""))
            for field in fields_to_replace
        }
        fields = dict(base_fields)
        fields.update(replacements)
        combo = {
            "name": f"random_structural_attr_combo_{combo_idx}",
            "replacements": replacements,
            "description": f"randomly replace {', '.join(fields_to_replace)}",
        }
        combos.append((combo, format_structural_prompt(fields)))
    return combos


def color_keywords_from(item: dict) -> str:
    source = " ".join(
        str(item.get(field, ""))
        for field in [
            "tag_prompt_gpt",
            "tag_prompt",
            "detailed_caption_gpt",
            "detailed_caption",
            "structural_prompt_gpt",
        ]
    )
    matches = []
    for match in COLOR_KEYWORDS.finditer(source):
        word = match.group(0).lower()
        if word not in matches:
            matches.append(word)
    return ", ".join(matches[:16])


def choose_color_value(rng: random.Random, field: str, current_value: str = "") -> str:
    pool = COLOR_POOLS[field]
    candidates = [value for value in pool if value.strip().lower() != current_value.strip().lower()]
    return rng.choice(candidates or pool)


def build_color_prompts(item: dict, rng: random.Random) -> list[tuple[dict, str]]:
    structural = parse_structural_prompt(str(item.get("structural_prompt_gpt", "")))
    imaging_style = structural.get("imaging_style", "electron microscopy")
    source_keywords = color_keywords_from(item)
    combos = []
    for combo_idx in range(4):
        fields = rng.choice(COLOR_FIELD_GROUPS)
        values = {}
        for field in fields:
            values[field] = choose_color_value(rng, field, structural.get(field, ""))
        if source_keywords and rng.random() < 0.35:
            values["source_color_keywords"] = source_keywords
        prompt = "imaging_style: " + imaging_style
        for field, value in values.items():
            prompt += f"; {field}: {value}"
        combo = {
            "name": f"random_color_combo_{combo_idx}",
            "fields": fields + (["source_color_keywords"] if "source_color_keywords" in values else []),
            "values": values,
        }
        combos.append((combo, prompt))
    return combos


def completed(output_dir: Path, output_relpath: str) -> bool:
    paths = [
        output_dir / "gen_tide_image" / output_relpath,
        output_dir / "gen_tide_depth" / output_relpath,
        output_dir / "gen_tide_mask" / output_relpath,
        output_dir / "vis_tide_concat" / output_relpath,
    ]
    return all(path.exists() for path in paths)


def filter_remaining_samples(output_dir: Path, samples: list[dict]) -> list[dict]:
    if not skip_existing:
        print(f"[plan:{mode}] SKIP_EXISTING=false, no output scan.", file=sys.stderr, flush=True)
        return list(samples)

    total = len(samples)
    if total == 0:
        return []

    print(
        f"[plan:{mode}] scanning existing outputs with {filter_workers} threads: {total} samples",
        file=sys.stderr,
        flush=True,
    )
    completed_flags = [False] * total
    progress_step = int(os.environ.get("FILTER_PROGRESS_STEP") or 5000)
    with ThreadPoolExecutor(max_workers=max(1, filter_workers)) as executor:
        futures = {
            executor.submit(completed, output_dir, sample["output_relpath"]): idx
            for idx, sample in enumerate(samples)
        }
        for done_count, future in enumerate(as_completed(futures), start=1):
            idx = futures[future]
            completed_flags[idx] = future.result()
            if done_count == total or done_count % progress_step == 0:
                skipped = sum(completed_flags)
                print(
                    f"[plan:{mode}] scan progress {done_count}/{total}, completed={skipped}",
                    file=sys.stderr,
                    flush=True,
                )

    return [sample for idx, sample in enumerate(samples) if not completed_flags[idx]]


def load_records() -> list[dict]:
    records = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            records.append({"line_idx": line_idx, "item": item, "file_name": image_path_for(item)})
            if max_prompts > 0 and len(records) >= max_prompts:
                break
    return records


def build_post_samples(records: list[dict]) -> list[dict]:
    samples = []
    for prompt_idx, record in enumerate(records):
        prompts = {}
        for field, tag in PROMPT_VARIANTS:
            value = record["item"].get(field)
            if isinstance(value, str) and value.strip():
                prompts[tag] = (field, value.strip())
        for variant_tag, (field_name, prompt_text) in prompts.items():
            out_idx = len(samples)
            samples.append(
                {
                    "index": out_idx,
                    "file_name": record["file_name"],
                    "output_relpath": output_relpath_with_suffix(record["file_name"], variant_tag, record["line_idx"]),
                    "text": prompt_text,
                    "subcategory": "uni_prompt_variant",
                    "group": "uni_jsonl_post_sample",
                    "sample_id": f"uni_{prompt_idx:06d}_{variant_tag}_0",
                    "source_dataset": "uni_0428uniset_v4",
                    "compare_axis": "prompt_variant",
                    "variable_field": field_name,
                    "variable_value": variant_tag,
                    "expected_check": "Uni JSONL prompt variant sampling: structural_prompt_gpt, detailed_caption_gpt, detailed_caption, tag_prompt_gpt.",
                    "source_line": record["line_idx"] + 1,
                    "repeat_idx": 0,
                }
            )
    return samples


def build_prompt_combo_samples(records: list[dict], rng: random.Random) -> list[dict]:
    samples = []
    for prompt_idx, record in enumerate(records):
        for combo_idx, (combo, prompt) in enumerate(build_attribute_combo_prompts(record["item"], rng)):
            out_idx = len(samples)
            samples.append(
                {
                    "index": out_idx,
                    "file_name": record["file_name"],
                    "output_relpath": output_relpath_with_suffix(record["file_name"], str(combo_idx), record["line_idx"]),
                    "text": prompt,
                    "subcategory": combo["name"],
                    "group": "uni_prompt_combo_sample",
                    "sample_id": f"uni_{prompt_idx:06d}_prompt_combo_{combo_idx}",
                    "source_dataset": "uni_0428uniset_v4",
                    "compare_axis": "structural_attribute_replacement",
                    "variable_field": ",".join(combo["replacements"].keys()) or "none",
                    "variable_value": combo["name"],
                    "replacement_values": combo["replacements"],
                    "expected_check": f"Structural prompt attribute replacement: {combo['description']}.",
                    "source_line": record["line_idx"] + 1,
                    "combo_idx": combo_idx,
                    "combo_name": combo["name"],
                }
            )
    return samples


def build_color_combo_samples(records: list[dict], rng: random.Random) -> list[dict]:
    samples = []
    for prompt_idx, record in enumerate(records):
        for combo_idx, (combo, prompt) in enumerate(build_color_prompts(record["item"], rng)):
            out_idx = len(samples)
            samples.append(
                {
                    "index": out_idx,
                    "file_name": record["file_name"],
                    "output_relpath": output_relpath_with_suffix(record["file_name"], str(combo_idx), record["line_idx"]),
                    "text": prompt,
                    "subcategory": combo["name"],
                    "group": "uni_color_prompt_combo_sample",
                    "sample_id": f"uni_{prompt_idx:06d}_color_combo_{combo_idx}",
                    "source_dataset": "uni_0428uniset_v4",
                    "compare_axis": "random_color_prompt_combo",
                    "variable_field": ",".join(combo["fields"]),
                    "variable_value": combo["name"],
                    "color_combo_values": combo["values"],
                    "expected_check": "Random color-only prompt combo; prompts keep color/style/contrast attributes only.",
                    "source_line": record["line_idx"] + 1,
                    "combo_idx": combo_idx,
                    "combo_name": combo["name"],
                }
            )
    return samples


def reindex(samples: list[dict]) -> list[dict]:
    out = []
    for idx, sample in enumerate(samples):
        item = dict(sample)
        item["original_index"] = sample.get("index", idx)
        item["index"] = idx
        out.append(item)
    return out


def write_plan(path: Path, samples: list[dict], records_count: int, extra: dict | None = None) -> None:
    group = MODE_META[mode]["group"]
    plan = {
        "total": len(samples),
        "groups": {group: len(samples)},
        "prompt_count": records_count,
        "source_jsonl": str(jsonl_path),
        "data_root": str(data_root),
        "source_mode": mode,
        "skip_existing": skip_existing,
        "samples": samples,
    }
    if mode in {"prompt_combo", "color_prompt_combo"}:
        plan["samples_per_prompt"] = 4
        plan["prompt_combo_seed"] = base_combo_seed
        plan["prompt_combo_mode"] = MODE_META[mode]["prompt_combo_mode"]
    if mode == "prompt_combo":
        plan["replacement_pools"] = REPLACEMENT_POOLS
        plan["field_groups"] = FIELD_GROUPS
    if mode == "color_prompt_combo":
        plan["color_pools"] = COLOR_POOLS
        plan["color_field_groups"] = COLOR_FIELD_GROUPS
    if extra:
        plan.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


records = load_records()
mode_seed_offset = {"post": 0, "prompt_combo": 11, "color_prompt_combo": 23}[mode]
rng = random.Random(base_combo_seed + mode_seed_offset)

if mode == "post":
    full_samples = build_post_samples(records)
elif mode == "prompt_combo":
    full_samples = build_prompt_combo_samples(records, rng)
elif mode == "color_prompt_combo":
    full_samples = build_color_combo_samples(records, rng)
else:
    raise SystemExit(f"Unknown mode: {mode}")

output_dir = OUTPUT_DIRS[mode]
plan_dir = output_dir / "_plans" / run_id
full_plan_path = plan_dir / f"{mode}_full.json"
remaining_plan_path = plan_dir / f"{mode}_remaining.json"
manifest_path = plan_dir / f"{mode}_manifest.json"

remaining_samples = filter_remaining_samples(output_dir, full_samples)
remaining_samples = reindex(remaining_samples)

write_plan(full_plan_path, reindex(full_samples), len(records))
write_plan(remaining_plan_path, remaining_samples, len(records))

worker_paths = []
for worker_idx in range(num_workers):
    worker_samples = [
        dict(sample, worker_index=worker_idx)
        for idx, sample in enumerate(remaining_samples)
        if idx % num_workers == worker_idx
    ]
    worker_samples = reindex(worker_samples)
    worker_path = plan_dir / f"{mode}_worker{worker_idx:02d}_of_{num_workers:02d}.json"
    write_plan(worker_path, worker_samples, len(records), {"worker_index": worker_idx, "num_workers": num_workers})
    if worker_samples:
        worker_paths.append(str(worker_path))

manifest = {
    "mode": mode,
    "output_dir": str(output_dir),
    "plan_dir": str(plan_dir),
    "full_plan": str(full_plan_path),
    "remaining_plan": str(remaining_plan_path),
    "manifest": str(manifest_path),
    "total_samples": len(full_samples),
    "remaining_samples": len(remaining_samples),
    "skipped_existing": len(full_samples) - len(remaining_samples),
    "worker_plans": worker_paths,
}
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(
    f"[plan:{mode}] total={len(full_samples)} skipped={len(full_samples) - len(remaining_samples)} "
    f"remaining={len(remaining_samples)} workers={len(worker_paths)}/{num_workers}",
    flush=True,
    file=sys.stderr,
)
print(str(manifest_path))
PY
}

manifest_value() {
  local manifest="$1"
  local key="$2"
  python - "$manifest" "$key" <<'PY'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    data = json.load(f)
value = data[sys.argv[2]]
if isinstance(value, list):
    print("\n".join(str(item) for item in value))
else:
    print(value)
PY
}

run_worker() {
  local mode="$1"
  local worker_idx="$2"
  local gpu_id="$3"
  local plan_path="$4"
  local output_dir="$5"
  local text_cache_dir="${output_dir}/_text_cache_${RUN_ID}/${mode}_worker${worker_idx}"

  local seed_args=()
  if [ -n "${SEED:-}" ]; then
    seed_args=(--seed "${SEED}")
  fi

  local low_vram_args=()
  local text_cache_args=()
  if [ "${LOW_VRAM}" = "true" ] || [ "${LOW_VRAM}" = "1" ]; then
    low_vram_args=(--low_vram)
    if [ ! -f "${text_cache_dir}/manifest.json" ]; then
      echo "[worker:${mode}:${worker_idx}] precompute text cache on GPU ${gpu_id}"
      CUDA_VISIBLE_DEVICES="${gpu_id}" python eval_tide.py \
        --model_path "${MODEL_PATH}" \
        --tide_checkpoint "${TIDE_CHECKPOINT}" \
        --sampling_plan "${plan_path}" \
        --output_dir "${output_dir}" \
        --text_cache_dir "${text_cache_dir}" \
        --phase precompute_text
    else
      echo "[worker:${mode}:${worker_idx}] text cache exists: ${text_cache_dir}"
    fi
    text_cache_args=(--text_cache_dir "${text_cache_dir}")
  fi

  local swanlab_args=()
  if [ -n "${SWANLAB_PROJECT}" ]; then
    swanlab_args=(
      --swanlab_project "${SWANLAB_PROJECT}"
      --swanlab_experiment "${mode}_worker${worker_idx}_${RUN_ID}"
      --swanlab_mode "${SWANLAB_MODE}"
    )
  fi

  echo "[worker:${mode}:${worker_idx}] generate on GPU ${gpu_id}, plan=${plan_path}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" python eval_tide.py \
    --model_path "${MODEL_PATH}" \
    --tide_checkpoint "${TIDE_CHECKPOINT}" \
    --pretrained_lora_path "${PRETRAINED_LORA_PATH}" \
    --mini_transformer_path "${MINI_TRANSFORMER_PATH}" \
    --sampling_plan "${plan_path}" \
    --jsonl_path "${JSONL_PATH}" \
    --data_root "${DATA_ROOT}" \
    --output_dir "${output_dir}" \
    --resolution "${RESOLUTION}" \
    --num_inference_steps "${NUM_INFERENCE_STEPS}" \
    --guidance_scale "${GUIDANCE_SCALE}" \
    "${seed_args[@]}" \
    "${low_vram_args[@]}" \
    "${text_cache_args[@]}" \
    "${swanlab_args[@]}" \
    --phase generate
}

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

for mode in "${MODE_LIST[@]}"; do
  echo ""
  echo "==================== mode: ${mode} ===================="
  manifest_path="$(make_mode_plans "${mode}" "${NUM_WORKERS}")"
  output_dir="$(manifest_value "${manifest_path}" output_dir)"
  remaining_samples="$(manifest_value "${manifest_path}" remaining_samples)"
  skipped_existing="$(manifest_value "${manifest_path}" skipped_existing)"
  echo "[mode:${mode}] output=${output_dir}"
  echo "[mode:${mode}] skipped existing=${skipped_existing}, remaining=${remaining_samples}"

  if [ "${PREPARE_ONLY}" = "true" ]; then
    echo "[mode:${mode}] PREPARE_ONLY=true, skip generation."
    continue
  fi

  if [ "${remaining_samples}" -eq 0 ]; then
    echo "[mode:${mode}] no remaining samples."
    continue
  fi

  mapfile -t worker_plans < <(manifest_value "${manifest_path}" worker_plans)
  pids=()
  worker_indices=()
  for plan_path in "${worker_plans[@]}"; do
    worker_idx="$(python - "$plan_path" <<'PY'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    print(json.load(f).get("worker_index", 0))
PY
)"
    gpu_id="${GPU_IDS[$worker_idx]}"
    run_worker "${mode}" "${worker_idx}" "${gpu_id}" "${plan_path}" "${output_dir}" &
    pids+=("$!")
    worker_indices+=("${worker_idx}")
  done

  failed=0
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "[mode:${mode}] worker ${worker_indices[$i]} failed" >&2
      failed=1
    fi
  done
  if [ "${failed}" -ne 0 ]; then
    exit 1
  fi
  echo "[mode:${mode}] done."
done

echo ""
echo "Done. Outputs stay in the original directories:"
echo "  post        : ${POST_OUTPUT_DIR}"
echo "  prompt combo: ${PROMPT_COMBO_OUTPUT_DIR}"
echo "  color combo : ${COLOR_PROMPT_COMBO_OUTPUT_DIR}"
