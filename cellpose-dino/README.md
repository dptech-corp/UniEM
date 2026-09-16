# Cellpose-DINO

DINOv3 encoder with the Cellpose-SAM prediction architecture. Dataset loading,
LMDB preparation, flow/probability losses, training, tiled inference and
Cellpose flow-to-mask post-processing are copied from cellpose-vit-public.

## Architecture

~~~
image
  -> DINOv3 ViT (vits / vitb / vitl / vith)
  -> final patch tokens
  -> shared 1x1 projection to 3 * P^2 channels
  -> fixed channel-to-space ConvTranspose, stride P
  -> dy, dx, cell probability
  -> Cellpose dynamics
  -> instance masks
~~~

There is no DPT/UPerNet neck, SAM prompt encoder, SAM mask decoder, or separate
flow/probability head in the active model. During training, rdrop skips whole
transformer blocks per sample with probability increasing linearly from 0 to
model.rdrop (default 0.4); it is disabled automatically for evaluation.

The readout follows Cellpose-SAM: flow and probability are predicted jointly at
the patch-token grid, and a fixed one-hot transposed convolution rearranges
channels into full-resolution pixels.

## DINOv3 variants

| variant | hidden size | blocks | heads | default Hugging Face model |
|---|---:|---:|---:|---|
| vits | 384 | 12 | 6 | facebook/dinov3-vits16-pretrain-lvd1689m |
| vitb | 768 | 12 | 12 | facebook/dinov3-vitb16-pretrain-lvd1689m |
| vitl | 1024 | 24 | 16 | facebook/dinov3-vitl16-pretrain-lvd1689m |
| vith | 1280 | 32 | 20 | facebook/dinov3-vith16plus-pretrain-lvd1689m |

DINOv3 checkpoints on Hugging Face are gated. Accept Meta's license and log in,
or set model.pretrained_path to a local Hugging Face model directory containing
config.json and model weights.

## Patch modes

The pretrained DINOv3 16x16 convolution kernel is always retained.

- patch_size: 16 uses stride 16 and no padding. This is the default for 1024
  training tiles and keeps attention memory manageable.
- patch_size: 8 uses stride 8 and padding 4, creating overlapping patches. This
  follows the official CPDINO adaptation more closely. Use a smaller tile such
  as 384 because global attention at 1024 with stride 8 is generally too large.

The model updates DINOv3's RoPE patch-grid configuration when stride 8 is used.

## Installation

~~~
conda create -n cellpose-dino python=3.10 -y
conda activate cellpose-dino
pip install -r requirements.txt
export PYTHONPATH=.
~~~

The repository pins transformers 4.57.1. Use a compatible release containing
DINOv3 ViT support.

## Data preparation

Input annotations use the same LabelMe-to-LMDB workflow as the source project:

~~~
python scripts/create_lmdb.py   --root /path/to/labelme_dataset   --tag your_tag   --stage train
~~~

Set dataset.train_lmdb_paths in the YAML to the generated train.lmdb.

## Configuration

Available configurations:

- configs/train_dinov3_cellpose_1024.yaml: copied 1024 pipeline, stride 16.
- configs/train_dinov3_cellpose_384_ps8.yaml: CPDINO-style overlapping stride 8.

Select another backbone by changing only model.variant and pretrained_path:

~~~
model:
  variant: vitl
  pretrained_path: /path/to/facebook_dinov3_vitl16
  image_size: 1024
  patch_size: 16
  rdrop: 0.4
  freeze_backbone: false
  backbone_kwargs:
    local_files_only: true
~~~

For overlapping CPDINO-style patches, image/tile sizes must agree:

~~~
preprocess:
  image_size: 384
model:
  image_size: 384
  patch_size: 8
inference:
  tile_size: 384
~~~

## Training

### Trisol

Use scripts/submit_trisol.sh to configure GPU count, global batch size, input
size, patch stride and DINOv3 variant without editing the YAML:

~~~
JOB_NAME=cellpose-dino-vitb-512 \
TEAM=<team> CLUSTER=<cluster> GPU_MODEL=A100 \
IMAGE_REF=<catalog-image-full-path> \
BASE_MODEL=<dinov3-vitb-model>:<version-code> \
DATASETS=<lmdb-a>:<version-code>,<lmdb-b>:<version-code> \
GPU_COUNT=8 TOTAL_BATCH_SIZE=128 IMAGE_SIZE=512 PATCH_SIZE=8 BACKBONE=vitb \
bash scripts/submit_trisol.sh
~~~

Each dataset is mounted in declaration order as ds-0, ds-1, and so on.
The submitter passes the resulting mount paths as a JSON list to
dataset.train_lmdb_paths. The legacy singular DATASET variable remains
available for one LMDB.

Run with DRY_RUN=1 to print the complete Trisol command without submitting.
The uploaded BASE_MODEL must match BACKBONE: use the corresponding DINOv3
S/B/L/H Hugging Face directory. Run scripts/submit_trisol.sh --help for all
resource, resume and training options.

Single GPU:

~~~
CUDA_VISIBLE_DEVICES=0 python scripts/train.py   --config configs/train_dinov3_cellpose_1024.yaml
~~~

DDP:

~~~
NUM_GPUS=4 bash scripts/train_ddp.sh   configs/train_dinov3_cellpose_1024.yaml
~~~

Resume:

~~~
python scripts/train.py   --config configs/train_dinov3_cellpose_1024.yaml   --resume experiments/dinov3_vitb_cellpose_1024/checkpoint-30000
~~~

Checkpoints use the Trisol-discoverable Hugging Face directory layout:

~~~
checkpoint-30000/
  model.safetensors
  trainer_state.json
  optimizer.pt
  scheduler.pt
  config.yaml
~~~

Pass either a specific checkpoint directory or its output parent to
--resume; when a parent is given, the highest numbered complete checkpoint is
selected. Inference accepts the same directory format. Legacy .pth
checkpoints remain readable.

## Inference

~~~
python scripts/infer.py   --config configs/train_dinov3_cellpose_1024.yaml   --checkpoint /path/to/checkpoint-30000   --input /path/to/image_or_folder   --output /path/to/masks   --device cuda
~~~

Large images use the copied overlapping-tile inference and are converted to
instance masks only after stitched flow/probability maps are produced.

## LMDB evaluation

The evaluation pipeline is ported from cellpose-vit and runs full-resolution
inference on `dataset.eval_lmdb_path`. It reports per-image, per-scene and
overall AP/PQ at IoU thresholds 0.5, 0.7 and 0.9. Evaluation enables
Cellpose-style flip TTA by default; set `inference.tta: false` to disable it.

~~~
python scripts/eval_lmdb.py \
  --config configs/train_dinov3_cellpose_1024.yaml \
  --checkpoint /path/to/checkpoint-30000 \
  --output /path/to/eval_output \
  --device cuda
~~~

The output directory contains `eval_per_image.csv`, `eval_per_scene.csv`, and
`eval_overall.csv`. Hugging Face checkpoint directories and legacy `.pth`
checkpoints are both supported. Use `--max-samples N` for a smoke run.

Multi-GPU evaluation uses one process per visible GPU, shards LMDB indices across
ranks, and writes the final aggregate CSVs only on rank 0:

~~~
torchrun --standalone --nproc_per_node=4 scripts/eval_lmdb.py \
  --config /path/to/eval.yaml \
  --checkpoint /path/to/checkpoint \
  --output /path/to/eval_output \
  --device cuda
~~~

`--nproc_per_node` must not exceed the number of GPUs in `CUDA_VISIBLE_DEVICES`.

Training also runs the same evaluation automatically when `train.eval_period` is
greater than zero. Set `dataset.eval_lmdb_path`; DDP shards evaluation across
ranks by default, or set `train.eval_on_main_only: true` to use rank 0 only.

## Architecture smoke test

The smoke test does not download DINOv3 weights. It replaces only the backbone
with a shape-compatible fake and validates all S/B/L/H readout shapes:

~~~
PYTHONPATH=. python scripts/smoke_model.py
~~~
