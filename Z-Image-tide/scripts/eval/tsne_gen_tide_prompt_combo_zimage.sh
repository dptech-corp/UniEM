#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# Usage:
#   bash scripts/eval/tsne_gen_tide_prompt_combo_zimage.sh
#   bash scripts/eval/tsne_gen_tide_prompt_combo_zimage.sh /path/to/data_samples_zimage_prompt_combo
#
# All environment overrides from tsne_gen_tide_zimage.sh are supported, for example:
#   CUDA_VISIBLE_DEVICES=0 BATCH_SIZE=128 NUM_WORKERS=16 bash scripts/eval/tsne_gen_tide_prompt_combo_zimage.sh

DATA_ROOT="${1:-${PROJECT_ROOT}/data_samples_zimage_prompt_combo}"

exec "${SCRIPT_DIR}/tsne_gen_tide_zimage.sh" "${DATA_ROOT}"
