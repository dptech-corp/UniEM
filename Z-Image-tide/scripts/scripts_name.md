# Script Naming Guide

This folder contains shell entrypoints for older experiments and newer TIDE runs.
Shell scripts are grouped by purpose; prefer adding new scripts under the matching folder with explicit names.
Python utilities live in `src/tools` and should be run with `python -m tools.<module>`.

## Folder Layout

- `train/`: training and post-training entrypoints.
- `eval/`: evaluation, metric, and checkpoint loop entrypoints.
- `sample/`: generation/sample-label helpers and shard wrappers.
- `precompute/`: latent/text cache precomputation helpers.

## Recommended Pattern

```text
<action>_<model>_<dataset>_<prompt>_<condition>_<split>.sh
```

Fields:

- `action`: `train`, `eval`, `precompute`, `build`, `run`
- `model`: `tide`, `mini_transformer`, `lora`, `sdxl`
- `dataset`: `golden`, `uniset`, or another clear dataset tag
- `prompt`: `promptmix`, `gemini`, `gpt`, etc.
- `condition`: `fullcond` for full image/flow/mask condition, `mixed` when using both full-condition and image-only paths
- `split`: use `p000`, `p050`, etc. for `p_split`

Examples:

```text
scripts/train/train_tide_golden_promptmix_fullcond_p000.sh
scripts/train/train_tide_golden_promptmix_mixed_p050.sh
scripts/train/train_mini_transformer_from_lora.sh
scripts/eval/eval_mini_transformer_loop.sh
```

## Current Recommended TIDE Scripts

- `scripts/train/train_tide_mini_base_golden_fullcond.sh`
  - Main full-condition TIDE script.
  - Defaults to the golden subset.
  - Uses prompt mix with `structural_prompt_gpt` as the main prompt.
  - Defaults to `P_SPLIT=0.0`.
  - Loads mini-transformer weights from `checkpoint-286500`.

- `scripts/train/train_tide_golden_promptmix_mixed_p050.sh`
  - Wrapper around `scripts/train/train_tide_mini_base_golden_fullcond.sh`.
  - Defaults to `P_SPLIT=0.5`.
  - Use this for mixed full-condition / image-only training.

## Legacy / Utility Scripts

- `scripts/train/train_tide_mini_base.sh`, `scripts/train/train_tide_mini_lora.sh`,
  `scripts/train/train_tide.sh`
  - Earlier TIDE experiments. Keep for reproducibility, but prefer the newer promptmix scripts for current work.

- `scripts/train/train_lora.sh`, `scripts/train/train_lora_quick_test.sh`,
  `scripts/eval/eval_lora.sh`, `scripts/eval/eval_lora_loop.sh`
  - Text-to-image LoRA training and evaluation utilities.

- `scripts/train/train_mini_transformer_from_lora.sh`, `scripts/eval/eval_mini_transformer_loop.sh`
  - Mini-transformer pretraining/evaluation utilities.

- `scripts/precompute/precompute_multigpu.sh`
  - Latent/text cache precomputation utility.

- `scripts/eval/eval_tide_loop.sh`
  - Loop evaluation utility for TIDE checkpoints.
  - Reuses a fixed LoRA `sampling_plan.json`.
  - Computes metrics only on generated TIDE images and saves depth/mask concat visualizations.

- `scripts/sample/run_sample_label.sh`
  - Sample labeling helper.

- `python -m tools.build_eval_comparison_table`, `python -m tools.build_sample_compare`
  - Analysis and sample comparison helpers.

- `python -m tools.generate_ignore_mask_from_manifest`, `python -m tools.validate_filtered_outputs`,
  `python -m tools.check_filtered_outputs_consistency`
  - Filtered TIDE output maintenance and validation helpers.
