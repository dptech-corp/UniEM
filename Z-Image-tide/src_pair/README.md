# Z-Image Pair

`src_pair` implements symmetric paired RGB generation for Z-Image. It is
intended for aligned targets such as fluorescence `truth` / `detection`, where
both outputs have equal status.

## Architecture

- One frozen 30-layer `ZImageTransformer2DModel` base shared by both branches.
- Two activation streams. Every shared layer executes once for A and once for
  B, selecting an independent low-rank delta (`LoRA_A` / `LoRA_B`).
- Shared text features and normalized flow-matching timestep.
- Independent training noise and equal-weight A/B flow losses.
- Ten bidirectional spatial TAN interactions by default, after layers
  `0, 3, 6, ..., 27`.
- At those same layers, pre-softmax visual-query -> text-key attention logits
  are shared simultaneously in both directions (`B -> A` and `A -> B`). Each
  direction has its own zero-initialized learnable gate, so initialization is
  exactly the original two independent transformer paths.
- TAN touches visual tokens only. Caption tokens stay in their own branch.

The branch names are generic. A fluorescence training script may assign A to
truth and B to detection, but the model itself does not define a privileged
source or target branch.

## Assembly

Merge the existing single-image fluorescence LoRA into the base model first.
Then inject two explicit LoRA deltas into that one base and build the pair
model:

```python
from src_pair import (
    PairTANs,
    PairZImageTransformer,
    attach_pair_lora,
)

# `base` is a ZImageTransformer2DModel. Merge the shared fluorescence LoRA
# before this point if desired.
base = attach_pair_lora(
    base,
    rank=64,
    alpha=64,
)

pair_tans = PairTANs(
    num_tan_layers=10,
    dim=base.dim,
    adaln_dim=base.t_embedder.mlp[-1].out_features,
)
model = PairZImageTransformer(base, pair_tans)
model.enable_gradient_checkpointing()
```

This stores the large base parameters once, but it does not halve all training
cost: the main transformer still runs twice per step, two activation streams
must participate in autograd, and there are two small adapter/optimizer states
plus Pair-TAN. Gradient checkpointing is implemented per branch execution and
re-enters the correct adapter scope during backward recomputation.

## Paired data and loss

`PairedImageDataset` expects one JSON object per aligned pair:

```json
{
  "image_a": "path/to/truth.png",
  "image_b": "path/to/detection.png",
  "class_tag": "cell type: ...; magnification: ...; staining method: ..."
}
```

Spatial crop and flips are synchronized. Shape mismatches fail by default
instead of silently destroying registration.

After VAE encoding, one training step is:

```python
from src_pair import paired_flow_matching_loss

result = paired_flow_matching_loss(
    model,
    latents_a,
    latents_b,
    cap_feats,
)
result.loss.backward()
```

Both branches use the same sampled sigma and shared caption features, with
independent noise. The default objective is:

```text
loss = mse(pred_a, target_a) + mse(pred_b, target_b)
```

`save_pair_adapters` and `register_pair_save_load_hooks` save only `LoRA_A`,
`LoRA_B`, their injection config, TAN weights, and the two-direction I->T
guidance gates. To resume, construct the
same base, call `attach_pair_lora` with the same settings, build the pair model,
then call `load_pair_adapters`.

## Fluorescence pair training

The repository includes an Accelerate trainer and a launcher configured for
`0730fluorescence_pairs.jsonl`:

```bash
# Validate all paths and read/crop one real truth/detection pair. No model load.
DATA_DRY_RUN=true \
  bash scripts/train/train_pair_fluorescence_classtag.sh 1

# Start training on GPU 0.
bash scripts/train/train_pair_fluorescence_classtag.sh 1 "0"

# Resume the latest compact checkpoint.
RESUME=latest \
  bash scripts/train/train_pair_fluorescence_classtag.sh 1 "0"
```

The launcher merges
`outputs/lora_zimage_fluorescence_classtag_v1/lora_adapter` into the shared
base by default. Set `PRETRAINED_IMAGE_LORA=""` to train from the raw Z-Image
base. The launcher defaults were verified on a 24GB RTX 4090 with the complete
bidirectional I->T path enabled: Pair-LoRA rank 64, TAN hidden width 256,
8-bit AdamW, bf16, per-GPU batch size 1, gradient accumulation 1, gradient
checkpointing, and max grad norm 1. It automatically uses every visible GPU
and runs a fixed 100,000 optimizer steps with a `1e-4` learning rate, 500-step
warmup, then a constant rate. A raw constant `1e-4` run without warmup became
non-finite, while the TIDE-style linear schedule with the same 500-step warmup
completed a 650-step test without OOM or non-finite loss. Its last 150 steps
were already at approximately `1e-4`, so the launcher keeps the verified
warmup trajectory but uses `constant_with_warmup` by default. Set
`LR_SCHEDULER=linear` to reproduce the original TIDE decay over the complete
training horizon. A conservative constant `1e-5` run was also finite across a
complete 307-pair epoch. The trainer aborts immediately if a non-finite loss or
gradient norm is detected instead of corrupting later checkpoints.

On a higher-memory GPU, standard AdamW remains available as an override:

```bash
USE_8BIT_ADAM=false \
  bash scripts/train/train_pair_fluorescence_classtag.sh 1 "0"
```

Prompt embeddings are cached once per unique `class_tag`; the text encoder is
then freed before the shared transformer is moved to GPU. Generation
validation is intentionally omitted from the training process because moving
extra inference components on a 24GB card is unsafe. Checkpoints contain only
the two Pair-LoRA states, Pair-TAN, optimizer/scheduler, sampler, and RNG state.

## Local 4090 loop evaluation

The qualitative evaluator watches the shared training directory and evaluates
each new compact checkpoint on one idle local GPU. Every one of the eight
`class_tag` prompts produces two truth/detection pairs by default. Seeds are
independently sampled from system entropy for every new checkpoint and written
to that round's `sampling_plan.json`; they are not fixed across checkpoints.
The contact sheet shows a real truth/detection reference followed by the
generated truth/detection columns.

```bash
nohup bash scripts/sample/sample_pair_fluorescence_loop.sh "0" \
  > /dev/null 2>&1 &

tail -f outputs/pair_fluorescence_eval_loop/eval_loop.log
```

Set `SAMPLES_PER_PROMPT` to increase diversity. The default is two generated
pairs per prompt (16 pairs / 32 images per checkpoint). The loop snapshots only
the A/B Pair-LoRA and Pair-TAN artifacts, not the much larger optimizer state.

## Joint sampling

`generate_pair` maintains two scheduler trajectories and performs the
bidirectional interaction at every denoising step. Initial noise is independent
by default; `share_initial_noise=True` is available as an ablation.
