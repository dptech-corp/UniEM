# Cellpose-DINO image demo

Ten example input PNGs are included in [images/](images/).

## Run

Install the environment, download the checkpoint, and accept the DINOv3 backbone
license as described in the [component README](../../cellpose-dino/README.md).
Start from the repository root:

```bash
cd cellpose-dino
conda activate cellpose-dino
python scripts/infer.py \
  --config ../examples/segmentation/inference.yaml \
  --checkpoint ./weights/cellpose-dino-vitl1024-sem \
  --input ../examples/segmentation/images \
  --output ./outputs/demo_segmentation \
  --device cuda
```

The supplied [inference.yaml](inference.yaml) uses 1024-pixel tiles, patch-8,
flip TTA, bfloat16 mixed precision and tile batch size 1. For offline use,
replace `model.pretrained_path` with your downloaded DINOv3 directory and set
`local_files_only: true`.

Expected outputs are `demo_01_mask.png` through `demo_10_mask.png` in
`cellpose-dino/outputs/demo_segmentation/`. Each mask has the same dimensions
as its input. Background is 0; positive integer values are instance IDs.
To use your own images, replace `--input` with an image or image directory.

## Runtime

The ten-image demo takes approximately **81 seconds (1.35 minutes)** on one
NVIDIA GeForce RTX 4090 D (24 GB), including startup, model loading, inference,
and mask writing. Installation and weight downloads are excluded.
