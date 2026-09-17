#!/bin/bash
export SHARD=0
export NUM_SHARDS=4
export PROMPT_PICK_SEED="${PROMPT_PICK_SEED:-42}"
export SWANLAB_PROJECT="${SWANLAB_PROJECT:-tide-sampling}"
exec bash "$(dirname "$0")/../sample_uni_high_density_gray_color_10k_zimage.sh" "$@"
