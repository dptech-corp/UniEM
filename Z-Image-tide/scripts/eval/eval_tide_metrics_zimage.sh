#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Usage:
#   bash scripts/eval/eval_tide_metrics_zimage.sh
#   bash scripts/eval/eval_tide_metrics_zimage.sh /path/to/data 1 "0" "0,1,2,3"
#
# Args:
#   1. DATA_DIR   default: ${PROJECT_ROOT}/data_samples_zimage
#   2. NUM_GPUS   default: detected inside zimage env
#   3. GPU_LIST   default: CUDA_VISIBLE_DEVICES or 0..NUM_GPUS-1
#   4. SHARDS     default: 0,1,2,3

CONDA_SH="${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
ZIMAGE_ENV="${ZIMAGE_ENV:-/instrument/micro_img/users/wanghuihan/envs/zimage}"

source "${CONDA_SH}"
conda activate "${ZIMAGE_ENV}"

DATA_DIR="${1:-${PROJECT_ROOT}/data_samples_zimage}"
DATA_DIR="$(readlink -f "${DATA_DIR}")"

if [ -z "${2:-}" ]; then
    NUM_GPUS="$(python - <<'PY'
import torch
print(torch.cuda.device_count() or 1)
PY
)"
else
    NUM_GPUS="${2}"
fi

if [ -z "${3:-}" ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        GPU_LIST="${CUDA_VISIBLE_DEVICES}"
    else
        GPU_LIST="$(seq -s ',' 0 $((NUM_GPUS - 1)))"
    fi
else
    GPU_LIST="${3}"
fi

SHARDS="${4:-${SHARDS:-0,1,2,3}}"
NUM_SHARDS="${NUM_SHARDS:-4}"
FILTER_IOU_GT="${FILTER_IOU_GT:-0.9}"

EVAL_DIR="${DATA_DIR}/eval"
MASK_SEG="${EVAL_DIR}/seg_mask"
GEN_SEG="${EVAL_DIR}/seg_image"
SOURCE_DIR="${DATA_DIR}/gen_tide_image"
METRICS_DIR="${EVAL_DIR}/metrics"
LOG_DIR="${PROJECT_ROOT}/logs"
EVAL_SCRIPT="${PROJECT_ROOT}/src_seg/eval_scripts/eval_tide_ap.py"

mkdir -p "${METRICS_DIR}" "${LOG_DIR}"

if [[ ! -d "${MASK_SEG}" ]]; then echo "mask seg 目录不存在: ${MASK_SEG}" >&2; exit 1; fi
if [[ ! -d "${GEN_SEG}" ]]; then echo "gen seg 目录不存在: ${GEN_SEG}" >&2; exit 1; fi
if [[ ! -d "${SOURCE_DIR}" ]]; then echo "source 目录不存在: ${SOURCE_DIR}" >&2; exit 1; fi

export CUDA_VISIBLE_DEVICES="${GPU_LIST}"
export PYTHONUNBUFFERED=1

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
MAIN_LOG="${LOG_DIR}/eval_metrics_zimage_${TIMESTAMP}.log"
exec > >(tee -a "${MAIN_LOG}") 2>&1

cat <<BANNER

TIDE metrics with zimage
  data       : ${DATA_DIR}
  env        : ${ZIMAGE_ENV}
  GPUs       : ${NUM_GPUS} (${GPU_LIST})
  shards     : ${SHARDS} / ${NUM_SHARDS}
  output     : ${METRICS_DIR}
  main log   : ${MAIN_LOG}

BANNER

check_shard() {
    local shard_id="$1"
    python - "$SOURCE_DIR" "$MASK_SEG" "$GEN_SEG" "$METRICS_DIR" "$shard_id" "$NUM_SHARDS" "$FILTER_IOU_GT" <<'PY'
import json
import sys
import zlib
from pathlib import Path

source = Path(sys.argv[1])
mask_dir = Path(sys.argv[2])
gen_dir = Path(sys.argv[3])
metrics_dir = Path(sys.argv[4])
shard_id = int(sys.argv[5])
num_shards = int(sys.argv[6])
filter_iou = float(sys.argv[7])

image_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
rel_jsons = []
for img in sorted(source.rglob("*")):
    if not img.is_file() or img.suffix.lower() not in image_exts:
        continue
    rel = img.relative_to(source)
    if zlib.crc32(rel.as_posix().encode("utf-8")) % num_shards == shard_id:
        rel_jsons.append(rel.with_suffix(".json"))

missing_mask = []
missing_gen = []
for rel in rel_jsons:
    if not (mask_dir / rel).is_file() or (mask_dir / rel).stat().st_size == 0:
        missing_mask.append(str(rel))
    if not (gen_dir / rel).is_file() or (gen_dir / rel).stat().st_size == 0:
        missing_gen.append(str(rel))

suffix = f"shard{shard_id}of{num_shards}"
metrics_file = metrics_dir / f"metrics_{suffix}.jsonl"
filtered_file = metrics_dir / f"metrics_iou_gt_{filter_iou:g}_{suffix}.jsonl"

metric_lines = None
if metrics_file.is_file():
    with metrics_file.open("rb") as f:
        metric_lines = sum(1 for _ in f)

status = {
    "expected": len(rel_jsons),
    "missing_mask": len(missing_mask),
    "missing_gen": len(missing_gen),
    "metrics_file": str(metrics_file),
    "filtered_file": str(filtered_file),
    "metric_lines": metric_lines,
    "complete": (
        not missing_mask
        and not missing_gen
        and metric_lines == len(rel_jsons)
        and filtered_file.is_file()
    ),
}
print(json.dumps(status, ensure_ascii=False))
if missing_mask or missing_gen:
    print("missing mask examples:", missing_mask[:5], file=sys.stderr)
    print("missing gen examples:", missing_gen[:5], file=sys.stderr)
    sys.exit(2)
sys.exit(0 if status["complete"] else 1)
PY
}

run_shard() {
    local shard_id="$1"
    local suffix="shard${shard_id}of${NUM_SHARDS}"
    local shard_log="${LOG_DIR}/eval_metrics_zimage_${TIMESTAMP}_${suffix}.log"

    echo
    echo "========== shard ${shard_id}/${NUM_SHARDS} =========="
    set +e
    check_shard "${shard_id}"
    local check_rc=$?
    set -e

    if [ "${check_rc}" -eq 0 ]; then
        echo "shard ${shard_id}: metrics 已完整，跳过"
        return 0
    fi
    if [ "${check_rc}" -ne 1 ]; then
        echo "shard ${shard_id}: 分割结果不完整，不能计算指标" >&2
        return "${check_rc}"
    fi

    echo "shard ${shard_id}: 开始计算指标，日志 ${shard_log}"
    if [ "${NUM_GPUS}" -gt 1 ]; then
        accelerate launch --num_processes "${NUM_GPUS}" \
            "${EVAL_SCRIPT}" \
            --mask_dir "${MASK_SEG}" \
            --gen_dir "${GEN_SEG}" \
            --output_dir "${METRICS_DIR}" \
            --source_dir "${SOURCE_DIR}" \
            --shard_id "${shard_id}" \
            --num_shards "${NUM_SHARDS}" \
            --filter_iou_gt "${FILTER_IOU_GT}" \
            2>&1 | tee "${shard_log}"
    else
        python "${EVAL_SCRIPT}" \
            --mask_dir "${MASK_SEG}" \
            --gen_dir "${GEN_SEG}" \
            --output_dir "${METRICS_DIR}" \
            --source_dir "${SOURCE_DIR}" \
            --shard_id "${shard_id}" \
            --num_shards "${NUM_SHARDS}" \
            --filter_iou_gt "${FILTER_IOU_GT}" \
            2>&1 | tee "${shard_log}"
    fi

    check_shard "${shard_id}"
    echo "shard ${shard_id}: 完成"
}

IFS=',' read -r -a SHARD_ARRAY <<< "${SHARDS}"
for shard_id in "${SHARD_ARRAY[@]}"; do
    run_shard "${shard_id}"
done

echo
echo "全部指标计算完成。"
echo "metrics dir: ${METRICS_DIR}"
echo "main log   : ${MAIN_LOG}"
