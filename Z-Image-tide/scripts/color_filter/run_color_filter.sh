#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"

CONDA_SH="${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-/instrument/micro_img/users/wanghuihan/envs/zimage}"

DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar}"
GOLDEN_META="${GOLDEN_META:-data/data_info/0506golden_subset.jsonl}"
FULL_META="${FULL_META:-/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260428/0428uniset_v4.jsonl}"

OUTPUT="${OUTPUT:-data/color_filter/color_filter_report.json}"
LOG_DIR="${LOG_DIR:-data/color_filter/logs}"
WORKERS="${WORKERS:-${CPU_WORKERS:-$(python - <<'PY'
import os
print(min(64, os.cpu_count() or 8))
PY
)}}"
MAX_IMAGE_SIZE="${MAX_IMAGE_SIZE:-512}"
LIMIT_PER_METADATA="${LIMIT_PER_METADATA:-0}"
PROGRESS_INTERVAL="${PROGRESS_INTERVAL:-1000}"

mkdir -p "${LOG_DIR}" "$(dirname "${OUTPUT}")"

if [ -f "${CONDA_SH}" ]; then
    source "${CONDA_SH}"
    conda activate "${CONDA_ENV}"
fi

echo "============================================================"
echo "TIDE color filter"
echo "start time        : $(date '+%F %T')"
echo "project dir       : ${PROJECT_DIR}"
echo "data root         : ${DATA_ROOT}"
echo "golden meta       : ${GOLDEN_META}"
echo "full meta         : ${FULL_META}"
echo "output            : ${OUTPUT}"
echo "workers           : ${WORKERS}"
echo "max image size    : ${MAX_IMAGE_SIZE}"
echo "limit/metadata    : ${LIMIT_PER_METADATA}"
echo "python            : $(which python)"
echo "============================================================"

python src_tide/color_filter/analyze_metadata_colors.py \
    --data_root "${DATA_ROOT}" \
    --metadata "golden_0506=${GOLDEN_META}" \
    --metadata "full_uniset=${FULL_META}" \
    --output "${OUTPUT}" \
    --workers "${WORKERS}" \
    --max_image_size "${MAX_IMAGE_SIZE}" \
    --limit_per_metadata "${LIMIT_PER_METADATA}" \
    --progress_interval "${PROGRESS_INTERVAL}"

echo "done time         : $(date '+%F %T')"
echo "report            : ${OUTPUT}"
