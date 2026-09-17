#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec /usr/bin/env bash "$0" "$@"
fi
set -euo pipefail

# Full color_style combo sampling on Uni data, using prompts disjoint from
# sample_uni_color_style_combo_all_random_zimage.sh.
#
# Run sample_uni_color_style_combo_all_random_zimage.sh first so this script can
# read its sampling plan and exclude those source prompts.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

resolve_project_path() {
  case "$1" in
    /*) echo "$1" ;;
    *) echo "${PROJECT_DIR}/$1" ;;
  esac
}

ALL_RANDOM_OUTPUT_DIR="$(resolve_project_path "${ALL_RANDOM_OUTPUT_DIR:-data_samples_zimage_color_style_combo_all_random}")"
OUTPUT_DIR="$(resolve_project_path "${OUTPUT_DIR:-data_samples_zimage_color_style_combo_all_random_disjoint}")"
REUSE_EXISTING_PLAN="${REUSE_EXISTING_PLAN:-true}"
OWN_PLAN_REUSED=false
if [ "${REUSE_EXISTING_PLAN}" = "true" ] || [ "${REUSE_EXISTING_PLAN}" = "1" ]; then
  if [ -f "${OUTPUT_DIR}/sampling_plan.json" ] || [ -f "${OUTPUT_DIR}/_plans/sampling_plan.json" ]; then
    OWN_PLAN_REUSED=true
  fi
fi

if [ -z "${EXCLUDE_PLAN_PATH:-}" ]; then
  if [ -f "${ALL_RANDOM_OUTPUT_DIR}/sampling_plan.json" ]; then
    EXCLUDE_PLAN_PATH="${ALL_RANDOM_OUTPUT_DIR}/sampling_plan.json"
  else
    EXCLUDE_PLAN_PATH="${ALL_RANDOM_OUTPUT_DIR}/_plans/sampling_plan.json"
  fi
else
  EXCLUDE_PLAN_PATH="$(resolve_project_path "${EXCLUDE_PLAN_PATH}")"
fi

if [ "${OWN_PLAN_REUSED}" != "true" ] && [ ! -f "${EXCLUDE_PLAN_PATH}" ]; then
  echo "ERROR: exclude sampling plan not found: ${EXCLUDE_PLAN_PATH}" >&2
  echo "       Run scripts/sample/sample_uni_color_style_combo_all_random_zimage.sh first," >&2
  echo "       or set EXCLUDE_PLAN_PATH=/path/to/sampling_plan.json." >&2
  exit 1
fi

if [ -f "${EXCLUDE_PLAN_PATH}" ]; then
  export EXCLUDE_PLAN_PATH
else
  export EXCLUDE_PLAN_PATH=""
fi
export REUSE_EXISTING_PLAN
export MAX_PROMPT_FOLDERS="${MAX_PROMPT_FOLDERS:-0}"
export PROMPTS_PER_LEAF="${PROMPTS_PER_LEAF:-3}"
export PROMPT_PICK_SEED="${PROMPT_PICK_SEED:-random}"
export FIXED_SAMPLE_SEED="${FIXED_SAMPLE_SEED-}"
export SEED="${SEED-}"
export OUTPUT_DIR
export SWANLAB_EXPERIMENT_PREFIX="${SWANLAB_EXPERIMENT_PREFIX:-color_style_combo_all_random_disjoint}"

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-./logs}"
export RUN_ID LOG_DIR
export LOG_FILE="${LOG_FILE:-${LOG_DIR}/sample_color_style_all_random_disjoint_${RUN_ID}.log}"

exec bash "${SCRIPT_DIR}/sample_uni_color_style_combo_preview_seed42_zimage.sh"
