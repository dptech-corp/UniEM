#!/usr/bin/env bash
# TIDE eval wrapper for data_samples_zimage_color_style_combo_all_random.
#
# Usage:
#   bash scripts/eval/eval_tide_whh_color_style_combo_all_random.sh
#   bash scripts/eval/eval_tide_whh_color_style_combo_all_random.sh 1 "0" 0 1 1
#
# Arguments are forwarded to eval_tide_whh.sh after the fixed DATA_DIR:
#   NUM_GPUS GPU_LIST SHARD_ID NUM_SHARDS RUN_METRICS

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATA_DIR="${PROJECT_ROOT}/data_samples_zimage_color_style_combo_all_random"

exec bash "${SCRIPT_DIR}/eval_tide_whh.sh" "${DATA_DIR}" "$@"
