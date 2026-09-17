#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Usage:
#   bash scripts/eval/tsne_gen_tide_zimage.sh
#   bash scripts/eval/tsne_gen_tide_zimage.sh /path/to/data_samples_zimage
#
# Optional environment overrides:
#   CUDA_VISIBLE_DEVICES=0
#   BATCH_SIZE=128
#   NUM_WORKERS=16
#   SCAN_WORKERS=16
#   TSNE_JOBS=-1
#   PERPLEXITY=50
#   N_ITER=1000
#   FORCE_FEATURES=1
#   FORCE_TSNE=1

CONDA_SH="${CONDA_SH:-/root/miniconda3/etc/profile.d/conda.sh}"
ZIMAGE_ENV="${ZIMAGE_ENV:-/instrument/micro_img/users/wanghuihan/envs/zimage}"

source "${CONDA_SH}"
conda activate "${ZIMAGE_ENV}"

DATA_ROOT="${1:-${PROJECT_ROOT}/data_samples_zimage}"
DATA_ROOT="$(readlink -f "${DATA_ROOT}")"
INPUT_DIR="${INPUT_DIR:-${DATA_ROOT}/gen_tide_image}"
OUTPUT_DIR="${OUTPUT_DIR:-${DATA_ROOT}/tsne_gen_tide}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs}"

BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-16}"
SCAN_WORKERS="${SCAN_WORKERS:-16}"
TSNE_JOBS="${TSNE_JOBS:--1}"
PERPLEXITY="${PERPLEXITY:-50}"
N_ITER="${N_ITER:-1000}"
DEVICE="${DEVICE:-cuda}"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

if [[ ! -d "${INPUT_DIR}" ]]; then
    echo "输入目录不存在: ${INPUT_DIR}" >&2
    exit 1
fi

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
MAIN_LOG="${LOG_DIR}/tsne_gen_tide_zimage_${TIMESTAMP}.log"
exec > >(tee -a "${MAIN_LOG}") 2>&1

EXTRA_ARGS=()
if [[ "${FORCE_FEATURES:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--force_features)
fi
if [[ "${FORCE_TSNE:-0}" == "1" ]]; then
    EXTRA_ARGS+=(--force_tsne)
fi

cat <<BANNER

TIDE generated-image t-SNE
  project      : ${PROJECT_ROOT}
  env          : ${ZIMAGE_ENV}
  input        : ${INPUT_DIR}
  output       : ${OUTPUT_DIR}
  device       : ${DEVICE}
  batch size   : ${BATCH_SIZE}
  num workers  : ${NUM_WORKERS}
  scan workers : ${SCAN_WORKERS}
  t-SNE jobs   : ${TSNE_JOBS}
  perplexity   : ${PERPLEXITY}
  n_iter       : ${N_ITER}
  max/scene    : 0 (use all images)
  log          : ${MAIN_LOG}

BANNER

export PYTHONUNBUFFERED=1

python - <<'PY'
import importlib.util
import sys

missing = [
    name
    for name in ("sklearn", "torch", "torchvision", "transformers", "tqdm")
    if importlib.util.find_spec(name) is None
]
if missing:
    print("缺少依赖: " + ", ".join(missing), file=sys.stderr)
    print("请先在 zimage 环境安装缺失依赖后再运行。", file=sys.stderr)
    sys.exit(1)
PY

python "${PROJECT_ROOT}/TSNE_visual.py" \
    --data_dir "${INPUT_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --device "${DEVICE}" \
    --batch_size "${BATCH_SIZE}" \
    --num_workers "${NUM_WORKERS}" \
    --scan_workers "${SCAN_WORKERS}" \
    --tsne_jobs "${TSNE_JOBS}" \
    --perplexity "${PERPLEXITY}" \
    --n_iter "${N_ITER}" \
    --max_per_scene 0 \
    "${EXTRA_ARGS[@]}"
