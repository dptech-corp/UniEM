#!/usr/bin/env bash
# TIDE eval wrapper for data_samples_zimage_color_prompt_combo.
#
# Usage:
#   bash scripts/eval/eval_tide_whh_color_prompt_combo.sh
#   SHARD_ID=2 CUDA_VISIBLE_DEVICES=0,1 bash scripts/eval/eval_tide_whh_color_prompt_combo.sh
#   bash scripts/eval/eval_tide_whh_color_prompt_combo.sh 2 "0,1" 2 4 1
#
# Arguments are forwarded to eval_tide_whh.sh after the fixed DATA_DIR:
#   NUM_GPUS GPU_LIST SHARD_ID NUM_SHARDS RUN_METRICS
# With no arguments this wrapper runs one shard of 4 on the current 2-GPU task.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATA_DIR="${PROJECT_ROOT}/data_samples_zimage_color_prompt_combo"

if [ "$#" -gt 0 ]; then
    exec bash "${SCRIPT_DIR}/eval_tide_whh.sh" "${DATA_DIR}" "$@"
fi

NUM_GPUS="${NUM_GPUS:-2}"
SHARD_ID="${SHARD_ID:-0}"
NUM_SHARDS="${NUM_SHARDS:-4}"
RUN_METRICS="${RUN_METRICS:-auto}"

if [ -n "${GPU_LIST:-}" ]; then
    GPUS="${GPU_LIST}"
elif [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    GPUS="${CUDA_VISIBLE_DEVICES}"
else
    GPUS="$(seq -s ',' 0 $((NUM_GPUS - 1)))"
fi

echo "[wrapper] run color_prompt_combo shard ${SHARD_ID}/${NUM_SHARDS} on ${NUM_GPUS} GPU(s): ${GPUS} RUN_METRICS=${RUN_METRICS}"
exec bash "${SCRIPT_DIR}/eval_tide_whh.sh" "${DATA_DIR}" "${NUM_GPUS}" "${GPUS}" "${SHARD_ID}" "${NUM_SHARDS}" "${RUN_METRICS}"
