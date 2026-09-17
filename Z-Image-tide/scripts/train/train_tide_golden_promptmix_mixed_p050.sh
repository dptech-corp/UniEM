#!/usr/bin/env bash
# ============================================================
# Z-Image TIDE Training
# Dataset: golden subset by default
# Prompt : structural GPT prompt mix
# Split  : p_split=0.5 mixed full-condition / image-only training
# ============================================================
# Usage:
#   bash scripts/train/train_tide_golden_promptmix_mixed_p050.sh
#   bash scripts/train/train_tide_golden_promptmix_mixed_p050.sh 1
#   bash scripts/train/train_tide_golden_promptmix_mixed_p050.sh 4
#   bash scripts/train/train_tide_golden_promptmix_mixed_p050.sh 2 "4,5"
#
# To use the full dataset instead of the golden subset:
#   SOURCE_META=/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260428/0428uniset_v4.jsonl \
#   bash scripts/train/train_tide_golden_promptmix_mixed_p050.sh 1
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export P_SPLIT="${P_SPLIT:-0.5}"
export EXP_NAME="${EXP_NAME:-tide_zimage_golden_promptmix_mixed_p050_v1}"

exec bash "${SCRIPT_DIR}/train_tide_mini_base_golden_fullcond.sh" "$@"
