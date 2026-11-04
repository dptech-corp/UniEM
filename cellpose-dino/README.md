# Cellpose-DINO

DINOv3 encoder with the Cellpose-SAM prediction architecture. Dataset loading,
flow/probability prediction, tiled inference and Cellpose flow-to-mask
post-processing are adapted from cellpose-vit-public.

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
flow/probability head in the active model.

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
  tiles and keeps attention memory manageable.
- patch_size: 8 uses stride 8 and padding 4, creating overlapping patches. This
  follows the official CPDINO adaptation more closely. Use a smaller tile such
  as 384 because global attention at 1024 with stride 8 is generally too large.

The model updates DINOv3's RoPE patch-grid configuration when stride 8 is used.

## Installation

Typical installation time is approximately **30 minutes**, excluding model
weight downloads (author-provided estimate).

The tested container uses the base image
`nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04` from the [Dockerfile](Dockerfile):
Ubuntu 22.04, CUDA toolkit 11.8.0, and cuDNN 8. The authors confirmed this Docker
environment has already been tested.

| Requirement | Research configuration |
| --- | --- |
| Languages | Python; Bash for orchestration scripts (Conda setup below uses Python 3.10) |
| Training hardware | 4 NVIDIA A100 GPUs |
| Inference hardware | 1 NVIDIA A100 GPU |
| Container GPU access | NVIDIA driver and NVIDIA Container Toolkit on the host |

The container includes a packed Conda environment at `/opt/conda/envs/test`.
Its Python packages are supplied by `build/test_env.tar.gz`; the Docker base
image identifies the OS and CUDA toolkit, while the packed environment supplies
the PyTorch build and its runtime dependencies. The
[build script](scripts/build_trisol_image.sh) creates that archive from an
existing environment selected with `CONDA_ENV_PREFIX` before building the image.

For a Conda installation, use the supplied [requirements.txt](requirements.txt):

~~~
conda create -n cellpose-dino python=3.10 -y
conda activate cellpose-dino
pip install -r requirements.txt
export PYTHONPATH=.
~~~

The repository pins transformers 4.57.1. Use a compatible release containing
DINOv3 ViT support.

## Configuration

Available configurations:

- configs/train_dinov3_cellpose_1024.yaml: 1024 pipeline, stride 16.
- configs/train_dinov3_cellpose_384_ps8.yaml: CPDINO-style overlapping stride 8.

Select another backbone by changing only model.variant and pretrained_path:

~~~
model:
  variant: vitl
  pretrained_path: /path/to/facebook_dinov3_vitl16
  image_size: 1024
  patch_size: 16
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

## Checkpoints

Checkpoints use the Hugging Face directory layout:

~~~
checkpoint-30000/
  model.safetensors
  trainer_state.json
  optimizer.pt
  scheduler.pt
  config.yaml
~~~

Inference accepts either a specific checkpoint directory or its output parent;
when a parent is given, the highest numbered complete checkpoint is selected.
Legacy .pth checkpoints remain readable.

## Pretrained SEM checkpoint (Hugging Face)

A vitl / 1024 / patch-8 checkpoint fine-tuned on SEM data is hosted at
[homura12138/cellpose-dino-vitl1024-sem](https://huggingface.co/homura12138/cellpose-dino-vitl1024-sem):

~~~
hf download homura12138/cellpose-dino-vitl1024-sem --local-dir ./weights/cellpose-dino-vitl1024-sem
python scripts/infer.py \
  --config ./weights/cellpose-dino-vitl1024-sem/config.yaml \
  --checkpoint ./weights/cellpose-dino-vitl1024-sem \
  --input /path/to/image_or_folder --output /path/to/masks --device cuda
~~~

The bundled config.yaml points model.pretrained_path at
facebook/dinov3-vitl16-pretrain-lvd1689m (gated — accept Meta's license first)
with local_files_only: false, so the backbone is fetched automatically on
first use. To run fully offline, download that DINOv3 repo and set
pretrained_path to the local directory.

## Inference

~~~
python scripts/infer.py   --config configs/train_dinov3_cellpose_1024.yaml   --checkpoint /path/to/checkpoint-30000   --input /path/to/image_or_folder   --output /path/to/masks   --device cuda
~~~

Large images use overlapping-tile inference and are converted to
instance masks only after stitched flow/probability maps are produced.
For a directory input, output masks preserve its subdirectory structure, so
images with the same filename in different folders do not overwrite each other.
The `scripts/infer.py` entry point locates the sibling `cellpose_dino` package
automatically; relative paths are resolved from your current working directory.

## Included image demo

Ten example images are included in [examples/segmentation/images](../examples/segmentation/images).
With the environment activated and weights downloaded, run from this component directory:

```bash
python scripts/infer.py \
  --config ../examples/segmentation/inference.yaml \
  --checkpoint ./weights/cellpose-dino-vitl1024-sem \
  --input ../examples/segmentation/images \
  --output ./outputs/demo_segmentation \
  --device cuda
```

Expected outputs are ten `demo_XX_mask.png` instance-label maps in
`outputs/demo_segmentation/`, matching the input dimensions. Background is 0;
positive values are instance IDs. See the [demo documentation](../examples/segmentation/README.md)
for the complete command and runtime. The bundled configuration uses TTA,
bfloat16 mixed precision, and tile batch size 1.

The ten-image demo was tested on one RTX 4090 D (24 GB), Ubuntu 20.04.6 LTS,
Python 3.10.20, PyTorch 2.2.0 (CUDA 11.8), and transformers 4.57.1.
Measured time was **1.35 minutes**, including startup and model loading,
excluding installation and downloads. See the
[demo runtime](../examples/segmentation/README.md#runtime).

## LMDB evaluation

The evaluation pipeline runs full-resolution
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

## Architecture smoke test

The smoke test does not download DINOv3 weights. It replaces only the backbone
with a shape-compatible fake and validates all S/B/L/H readout shapes:

~~~
PYTHONPATH=. python scripts/smoke_model.py
~~~
