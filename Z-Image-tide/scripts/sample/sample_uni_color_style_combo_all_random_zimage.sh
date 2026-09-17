#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec /usr/bin/env bash "$0" "$@"
fi
set -euo pipefail

# Full color_style combo sampling on Uni data.
#
# This reuses the preview script's plan generator/runtime, but changes defaults:
#   - randomly choose 3 prompts from every leaf data folder
#   - sample every color_style for every selected prompt
#   - do not pass a fixed generation seed

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MAX_PROMPT_FOLDERS="${MAX_PROMPT_FOLDERS:-0}"
export PROMPTS_PER_LEAF="${PROMPTS_PER_LEAF:-3}"
export PROMPT_PICK_SEED="${PROMPT_PICK_SEED:-random}"
export FIXED_SAMPLE_SEED="${FIXED_SAMPLE_SEED-}"
export SEED="${SEED-}"
export OUTPUT_DIR="${OUTPUT_DIR:-./data_samples_zimage_color_style_combo_all_random}"
export SWANLAB_EXPERIMENT_PREFIX="${SWANLAB_EXPERIMENT_PREFIX:-color_style_combo_all_random}"

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-./logs}"
export RUN_ID LOG_DIR
export LOG_FILE="${LOG_FILE:-${LOG_DIR}/sample_color_style_all_random_${RUN_ID}.log}"

exec bash "${SCRIPT_DIR}/sample_uni_color_style_combo_preview_seed42_zimage.sh"
