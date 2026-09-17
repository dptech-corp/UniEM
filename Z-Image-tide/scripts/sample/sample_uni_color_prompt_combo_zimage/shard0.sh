#!/bin/bash
export SHARD=0
export NUM_SHARDS=4
export SWANLAB_PROJECT="${SWANLAB_PROJECT:-tide-sampling}"
exec bash "$(dirname "$0")/../sample_uni_color_prompt_combo_zimage.sh" "$@"
