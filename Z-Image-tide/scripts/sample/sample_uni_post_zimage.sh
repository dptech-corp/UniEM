#!/usr/bin/env bash
set -euo pipefail

# Sample the post-trained TIDE/Z-Image checkpoint on Uni JSONL prompts.
#
# Uses the active environment unless CONDA_ENV is explicitly supplied.
# Relative user paths are interpreted from the caller's working directory.
# NUM_GPUS defaults to one; use NUM_GPUS=auto to use all visible GPUs.
# PROMPT_FIELD defaults to text; alternate fields can be selected explicitly.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PROJECT_DIR="$(cd "$PROJECT_DIR" && pwd)"
if [[ -n "${CONDA_ENV:-}" ]]; then
  if [[ -z "${CONDA_SH:-}" ]]; then
    if ! command -v conda >/dev/null 2>&1; then
      echo "ERROR: Set CONDA_SH for CONDA_ENV, or activate your environment before running." >&2
      exit 1
    fi
    CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
  fi
  source "$CONDA_SH"
  conda activate "$CONDA_ENV"
fi
PYTHON_BIN="${PYTHON_BIN:-python}"

JSONL_PATH="${JSONL_PATH:?Set JSONL_PATH to your prompt JSONL file.}"
DATA_ROOT="${DATA_ROOT:-.}"
PROMPT_FIELD="${PROMPT_FIELD:-text}"
SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-1}"
MAX_PROMPTS="${MAX_PROMPTS:-0}"  # 0 means use all prompts.
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/data_samples_zimage}"
PLAN_DIR="${PLAN_DIR:-${OUTPUT_DIR}/_plans}"
PLAN_PATH="${PLAN_PATH:-${PLAN_DIR}/sampling_plan.json}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${OUTPUT_DIR}/logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/sample_${RUN_ID}.log}"

MODEL_PATH="${MODEL_PATH:-${PROJECT_DIR}/weights/Z-Image}"
TIDE_CHECKPOINT="${TIDE_CHECKPOINT:-${PROJECT_DIR}/weights/zimage-tide-sem/tide_checkpoint}"
PRETRAINED_LORA_PATH="${PRETRAINED_LORA_PATH:-${PROJECT_DIR}/weights/zimage-tide-sem/lora_t2i}"
MINI_TRANSFORMER_PATH="${MINI_TRANSFORMER_PATH:-${PROJECT_DIR}/weights/zimage-tide-sem/mini_transformer}"

if [[ ! -f "$JSONL_PATH" ]]; then
  echo "ERROR: JSONL_PATH file not found: $JSONL_PATH" >&2
  exit 1
fi
for variable in MODEL_PATH TIDE_CHECKPOINT PRETRAINED_LORA_PATH MINI_TRANSFORMER_PATH; do
  if [[ ! -e "${!variable}" ]]; then
    echo "ERROR: $variable not found: ${!variable}" >&2
    exit 1
  fi
done

RESOLUTION="${RESOLUTION:-512}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-50}"
GUIDANCE_SCALE="${GUIDANCE_SCALE:-4.0}"
_auto_detect_low_vram() {
  "$PYTHON_BIN" - <<'PY'
import torch
if torch.cuda.is_available():
    mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print("true" if mem_gb < 30 else "false")
else:
    print("false")
PY
}
LOW_VRAM="${LOW_VRAM:-$(_auto_detect_low_vram)}"
SHARD="${SHARD:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
SWANLAB_PROJECT="${SWANLAB_PROJECT:-}"
SWANLAB_MODE="${SWANLAB_MODE:-offline}"

if [ "${NUM_SHARDS}" -gt 1 ]; then
  PLAN_PATH="${PLAN_DIR}/sampling_plan_shard${SHARD}of${NUM_SHARDS}.json"
  LOG_FILE="${LOG_DIR}/sample_${RUN_ID}_shard${SHARD}of${NUM_SHARDS}.log"
fi

AVAILABLE_GPUS="$("$PYTHON_BIN" -c 'import torch; print(torch.cuda.device_count())')"
NUM_GPUS="${NUM_GPUS:-1}"
if [[ "$NUM_GPUS" == "auto" ]]; then NUM_GPUS="$AVAILABLE_GPUS"; fi
if [[ ! "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]] || (( NUM_GPUS > AVAILABLE_GPUS )); then
  echo "ERROR: NUM_GPUS must be positive and no greater than the visible GPU count ($AVAILABLE_GPUS)." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}" "$(dirname "${LOG_FILE}")"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "============================================================"
echo "Uni post TIDE/Z-Image sampling"
echo "start time         : $(date '+%F %T')"
echo "pid                : $$"
echo "project dir        : ${PROJECT_DIR}"
echo "jsonl              : ${JSONL_PATH}"
echo "data root          : ${DATA_ROOT}"
echo "prompt field       : ${PROMPT_FIELD}"
echo "samples per prompt : ${SAMPLES_PER_PROMPT}"
echo "max prompts        : ${MAX_PROMPTS}"
echo "output dir         : ${OUTPUT_DIR}"
echo "sampling plan      : ${PLAN_PATH}"
echo "log file           : ${LOG_FILE}"
echo "checkpoint         : ${TIDE_CHECKPOINT}"
echo "seed               : ${SEED:-<none>}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<all visible>}"
echo "num_processes      : ${NUM_GPUS}"
echo "low_vram           : ${LOW_VRAM}"
echo "shard              : ${SHARD}/${NUM_SHARDS}"
echo "============================================================"

export JSONL_PATH DATA_ROOT PLAN_PATH SAMPLES_PER_PROMPT MAX_PROMPTS SHARD NUM_SHARDS PROMPT_FIELD

"$PYTHON_BIN" - <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path

jsonl_path = Path(os.environ["JSONL_PATH"])
data_root = Path(os.environ["DATA_ROOT"]).resolve()
plan_path = Path(os.environ["PLAN_PATH"])
samples_per_prompt = int(os.environ["SAMPLES_PER_PROMPT"])
max_prompts = int(os.environ["MAX_PROMPTS"])
shard_idx = int(os.environ.get("SHARD", "0"))
num_shards = int(os.environ.get("NUM_SHARDS", "1"))
if samples_per_prompt < 1 or max_prompts < 0 or num_shards < 1 or not 0 <= shard_idx < num_shards:
    raise ValueError("Invalid SAMPLES_PER_PROMPT, MAX_PROMPTS, SHARD, or NUM_SHARDS.")

PROMPT_VARIANTS = [
    ("structural_prompt_gpt", "structural"),
    ("detailed_caption_gpt", "detail_gpt"),
    ("detailed_caption", "detail"),
    ("tag_prompt_gpt", "tag_gpt"),
]
prompt_field = os.environ["PROMPT_FIELD"]
if prompt_field != "all":
    field_tags = dict(PROMPT_VARIANTS)
    PROMPT_VARIANTS = [(prompt_field, field_tags.get(prompt_field, prompt_field))]


def output_relpath_for(image_path: str, variant_tag: str, line_idx: int) -> str:
    if image_path and image_path != "synthetic_prompt/no_reference.png":
        path = Path(image_path)
        try:
            rel = path.resolve().relative_to(data_root) if path.is_absolute() else path
        except ValueError as exc:
            raise ValueError(f"Image path is outside DATA_ROOT: {image_path}") from exc
        if ".." in rel.parts:
            raise ValueError(f"Image path must stay within DATA_ROOT: {image_path}")
    else:
        rel = Path("synthetic_prompt") / f"line_{line_idx + 1:06d}.png"

    suffix = rel.suffix or ".png"
    return str(rel.with_name(f"{rel.stem}_{variant_tag}{suffix}"))


records = []
with jsonl_path.open("r", encoding="utf-8") as f:
    for line_idx, line in enumerate(f):
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)

        prompts = {}
        for field, tag in PROMPT_VARIANTS:
            value = item.get(field)
            if isinstance(value, str) and value.strip():
                prompts[tag] = (field, value.strip())

        if not prompts:
            continue

        image_path = item.get("images") or item.get("image") or item.get("file_name") or "synthetic_prompt/no_reference.png"
        records.append(
            {
                "line_idx": line_idx,
                "prompts": prompts,
                "file_name": image_path,
            }
        )
        if max_prompts > 0 and len(records) >= max_prompts:
            break

if num_shards > 1:
    total = len(records)
    records = records[shard_idx::num_shards]
    print(f"Shard {shard_idx}/{num_shards}: {len(records)}/{total} prompts")

if not records:
    raise ValueError(f"No prompts found for PROMPT_FIELD={prompt_field} in this shard.")
samples = []
for prompt_idx, record in enumerate(records):
    for variant_tag, (field_name, prompt_text) in record["prompts"].items():
        for repeat_idx in range(samples_per_prompt):
            out_idx = len(samples)
            suffix = f"{variant_tag}_{repeat_idx}" if samples_per_prompt > 1 else variant_tag
            samples.append(
                {
                    "index": out_idx,
                    "file_name": record["file_name"],
                    "output_relpath": output_relpath_for(record["file_name"], suffix, record["line_idx"]),
                    "text": prompt_text,
                    "subcategory": "uni_prompt_variant",
                    "group": "uni_jsonl_post_sample",
                    "sample_id": f"uni_{prompt_idx:06d}_{variant_tag}_{repeat_idx}",
                    "source_dataset": jsonl_path.stem,
                    "compare_axis": "prompt_variant",
                    "variable_field": field_name,
                    "variable_value": variant_tag,
                    "expected_check": f"JSONL prompt field: {field_name}",
                    "source_line": record["line_idx"] + 1,
                    "repeat_idx": repeat_idx,
                }
            )

plan = {
    "total": len(samples),
    "groups": {"uni_jsonl_post_sample": len(samples)},
    "samples_per_prompt": samples_per_prompt,
    "prompt_count": len(records),
    "source_jsonl": str(jsonl_path),
    "data_root": str(data_root),
    "prompt_variants": [tag for _, tag in PROMPT_VARIANTS],
    "samples": samples,
}

plan_path.parent.mkdir(parents=True, exist_ok=True)
plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print(f"Wrote sampling plan: {plan_path}")
print(f"Prompts: {len(records)}")
print(f"Samples: {len(samples)}")
PY

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

SEED_ARGS=()
if [ -n "${SEED:-}" ]; then
  SEED_ARGS=(--seed "${SEED}")
fi

LOW_VRAM_ARGS=()
if [ "${LOW_VRAM}" = "true" ] || [ "${LOW_VRAM}" = "1" ]; then
  LOW_VRAM_ARGS=(--low_vram)
fi

SWANLAB_ARGS=()
if [ -n "${SWANLAB_PROJECT}" ]; then
  SWANLAB_EXP="post"
  [ "${NUM_SHARDS}" -gt 1 ] && SWANLAB_EXP="post_shard${SHARD}of${NUM_SHARDS}"
  SWANLAB_ARGS=(--swanlab_project "${SWANLAB_PROJECT}" --swanlab_experiment "${SWANLAB_EXP}" --swanlab_mode "${SWANLAB_MODE}")
fi

if [ "${NUM_SHARDS}" -gt 1 ]; then
  TEXT_CACHE_DIR="${TEXT_CACHE_DIR:-${OUTPUT_DIR}/_text_cache_shard${SHARD}of${NUM_SHARDS}}"
else
  TEXT_CACHE_DIR="${TEXT_CACHE_DIR:-${OUTPUT_DIR}/_text_cache}"
fi
TEXT_CACHE_ARGS=()

if [ "${LOW_VRAM}" = "true" ] || [ "${LOW_VRAM}" = "1" ]; then
  # Phase 1: Pre-compute text embeddings (text encoder only, then freed)
  if [ ! -f "${TEXT_CACHE_DIR}/manifest.json" ]; then
    echo ""
    echo "=== Phase 1/2: Pre-computing text embeddings ==="
    "$PYTHON_BIN" "$PROJECT_DIR/eval_tide.py" \
      --model_path "${MODEL_PATH}" \
      --tide_checkpoint "${TIDE_CHECKPOINT}" \
      --sampling_plan "${PLAN_PATH}" \
      --output_dir "${OUTPUT_DIR}" \
      --text_cache_dir "${TEXT_CACHE_DIR}" \
      --phase precompute_text
  else
    echo "Text cache already exists at ${TEXT_CACHE_DIR}, skipping precompute."
  fi
  TEXT_CACHE_ARGS=(--text_cache_dir "${TEXT_CACHE_DIR}")
  echo ""
  echo "=== Phase 2/2: Generating images (all branches on GPU, no text encoder) ==="
fi

DISTRIBUTED_ARGS=()
if (( NUM_GPUS > 1 )); then DISTRIBUTED_ARGS=(--multi_gpu); fi
"$PYTHON_BIN" -m accelerate.commands.launch "${DISTRIBUTED_ARGS[@]}" \
  --num_processes "${NUM_GPUS}" \
  --num_machines 1 \
  --mixed_precision bf16 \
  --dynamo_backend no \
  "$PROJECT_DIR/eval_tide.py" \
    --model_path "${MODEL_PATH}" \
    --tide_checkpoint "${TIDE_CHECKPOINT}" \
    --pretrained_lora_path "${PRETRAINED_LORA_PATH}" \
    --mini_transformer_path "${MINI_TRANSFORMER_PATH}" \
    --sampling_plan "${PLAN_PATH}" \
    --jsonl_path "${JSONL_PATH}" \
    --data_root "${DATA_ROOT}" \
    --output_dir "${OUTPUT_DIR}" \
    --resolution "${RESOLUTION}" \
    --num_inference_steps "${NUM_INFERENCE_STEPS}" \
    --guidance_scale "${GUIDANCE_SCALE}" \
    "${SEED_ARGS[@]}" \
    "${LOW_VRAM_ARGS[@]}" \
    "${TEXT_CACHE_ARGS[@]}" \
    "${SWANLAB_ARGS[@]}" \
    --phase generate

echo "Done. Outputs:"
echo "  image : ${OUTPUT_DIR}/gen_tide_image"
echo "  depth : ${OUTPUT_DIR}/gen_tide_depth"
echo "  mask  : ${OUTPUT_DIR}/gen_tide_mask"
echo "  concat: ${OUTPUT_DIR}/vis_tide_concat"
