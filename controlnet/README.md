# ControlNet (SDXL) — Controllable SEM Image Generation

An SDXL-based ControlNet (plus an image LoRA) codebase for controllable
microscopy / electron-microscopy (SEM) image generation. Conditioned on a
**flowmap (structural / depth map) or an instance-segmentation JSON**, it
generates SEM images aligned with the conditioning structure — used to
synthesize paired "image + annotation" training data.

The main training / inference scripts are adapted from the official diffusers
ControlNet example, with support for: multi-scenario data organization, LoRA
injection, and generated masks as control conditions (genmask).

## Repository layout

```
train_controlnet_sdxl_scenarios_lora_1230.py   ★ main training script (SDXL ControlNet + LoRA)
train_controlnet_sdxl_tangshi_260304.py        training variant (tangshi data / overlap)
train_controlnet_flux.py / train_control_lora_flux.py   FLUX-line training (experimental)
test_controlnet_with_genmask_260113.py         ★ main inference script (flowmap/genmask-conditioned generation)
test_controlnet_sdxl_scenarios_lora_1230.py    quick post-training sampling check
scripts/                                       training / test .sh (incl. historical variants)
utils/                                         attention control, prompt parsing, etc. (incl. RD weights)
select_subset/                                 training-data subset selection notebook
pipeline/                                      ★ inference pipeline (orchestration .sh + the .py each step runs)
```

## Environment setup

```bash
conda create -n controlnet python=3.10 -y
conda activate controlnet
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install diffusers accelerate transformers peft datasets compel \
            safetensors xformers bitsandbytes pypinyin matplotlib \
            lmdb opencv-python albumentations
```

Versions are not pinned; follow the actual runtime environment (training uses
`--use_8bit_adam` + xformers + fp16).

The segmentation backend of pipeline step 2 (flowmap → JSON) is the sibling repo
[cellpose-dino](../cellpose-dino); prepare its environment per its README
(transformers 4.57.x). detectron2 is not required.

## Weights

Available directly from HuggingFace (for networks in China:
`export HF_ENDPOINT=https://hf-mirror.com`):

| Purpose | HuggingFace link |
| --- | --- |
| SDXL base | [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) |
| SDXL VAE (fp16-fix) | [madebyollin/sdxl-vae-fp16-fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) |

Our self-trained weights are hosted at
[homura12138/sdxl-controlnet-sem](https://huggingface.co/homura12138/sdxl-controlnet-sem):

| Weight | Path in repo | Description |
| --- | --- | --- |
| ControlNet checkpoint | `controlnet/` | `xl-260314_detailed_v3_round2` (detailed-caption prompt version) |
| SDXL image LoRA | `lora_image/` | style / domain-adaptation LoRA for image generation (step 3) |
| flowmap LoRA | `lora_flowmap/` | used by step 1 to generate flowmaps |

```bash
hf download homura12138/sdxl-controlnet-sem --local-dir ./weights/sdxl-controlnet-sem
```

The segmentation checkpoint lives in a separate repo:
[homura12138/cellpose-dino-vitl1024-sem](https://huggingface.co/homura12138/cellpose-dino-vitl1024-sem)
(step 2, flowmap → JSON; see [cellpose-dino](../cellpose-dino)).

## Training

Entry script (internally calls `train_controlnet_sdxl_scenarios_lora_1230.py`):

```bash
export MODEL_NAME=/path/to/stable-diffusion-xl-base-1.0
export VAE_PATH=/path/to/sdxl-vae-fp16-fix
export DATA_DIR=/path/to/images
export LORA_DIR=/path/to/sdxl_image_lora
export META_DIR=/path/to/metadata.jsonl
bash scripts/train_260314_detailed_v3_round2.sh
```

Default hyperparameters: resolution 512, lr 1e-5, 20000 steps, fp16 + 8bit Adam
+ gradient checkpointing.

## Inference pipeline (three steps, `pipeline/`)

```
text / data subset ──► [1] generate flowmap ──► [2] flowmap to instance JSON ──► [3] ControlNet image generation
```

```bash
bash pipeline/2_generate_flowmap.sh              # 1. generate structural maps with the flowmap LoRA
bash pipeline/3_flowmap_to_json_distributed.sh   # 2. flowmap → instance segmentation JSON
bash pipeline/4_json_to_img_contolnet_0.sh       # 3. ControlNet conditioned generation of final images
```

The three orchestration scripts plus the Python each step actually runs are all
in `pipeline/`:

1. **Generate flowmaps** (`2_generate_flowmap.sh` → `pipeline/test_flow_map_yiming.py`):
   loads SDXL + the flowmap LoRA and batch-generates flowmap structural maps from
   a training/target jsonl (`accelerate launch --num_processes=N` for multi-GPU).
   Self-contained code; depends only on third-party libraries.
2. **Flowmap to JSON** (`3_flowmap_to_json_distributed.sh` → `pipeline/infer_cellpose_dino.py`):
   runs [cellpose-dino](../cellpose-dino) instance segmentation on the flowmaps,
   writing a same-named LabelMe JSON next to each image (the conditioning input
   for step 3), plus mirrored `all_json/` and `vis/` under `OUTPUT_DIR`.
   Set `CELLPOSE_CONFIG` / `CELLPOSE_CHECKPOINT` for the segmentation model and
   `NUM_GPUS` for multi-GPU sharding.
3. **ControlNet inference** (`4_json_to_img_contolnet_0.sh` → repo-root
   `test_controlnet_with_genmask_260113.py`): loads SDXL base + VAE + ControlNet
   checkpoint + image LoRA and batch-generates final images conditioned on the
   JSON / flowmaps.

## Notes

- The HuggingFace-downloaded weights plug into the pipeline via environment
  variables: step 1 `LORA_DIR` → `sdxl-controlnet-sem/lora_flowmap`; step 2
  `CELLPOSE_CONFIG` / `CELLPOSE_CHECKPOINT` → the config.yaml and directory of
  `cellpose-dino-vitl1024-sem`; step 3 `LORA_DIR` → `lora_image`, and the
  ControlNet path is the parent of the `controlnet/` directory
  (`--controlnet_name` is the directory name).
- All paths in the `.sh` files (models, data, outputs) are hard-coded absolute
  paths — **review and replace each one** when migrating environments.
- The `pipeline/` scripts output to `yiming/pipeline/{flowmap_out,json_out,controlnet_out}`
  by default; change them to your own output directories.
- `utils/weights/rd*-uni.pth` are small weights required by utils and are shipped
  with the repo.
