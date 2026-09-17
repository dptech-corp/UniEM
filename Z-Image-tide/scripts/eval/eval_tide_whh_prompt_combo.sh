#!/usr/bin/env bash
# TIDE eval wrapper for data_samples_zimage_prompt_combo.
#
# Usage:
#   bash scripts/eval/eval_tide_whh_prompt_combo.sh
#   bash scripts/eval/eval_tide_whh_prompt_combo.sh 1 "0" 0 1 1
#
# Arguments are forwarded to eval_tide_whh.sh after the fixed DATA_DIR:
#   NUM_GPUS GPU_LIST SHARD_ID NUM_SHARDS RUN_METRICS

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATA_DIR="${PROJECT_ROOT}/data_samples_zimage_prompt_combo"

exec bash "${SCRIPT_DIR}/eval_tide_whh.sh" "${DATA_DIR}" "$@"
