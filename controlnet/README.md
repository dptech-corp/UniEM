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

Typical installation time is approximately **30 minutes**, excluding model
weight downloads (author-provided estimate).

The research environment is `styleshot`, located at
`/internfs/yiming/envs/styleshot`. Its installed package versions were read
directly on 2026-11-04. Historical pipeline scripts also reference this environment.

| Requirement | Research configuration |
| --- | --- |
| Platform | Linux x86-64; the environment was inspected on Ubuntu 20.04.6 LTS |
| Languages | Python 3.8.20; Bash for orchestration scripts |
| PyTorch / torchvision CUDA builds | CUDA 12.1 |
| Training hardware | 4 NVIDIA A100 GPUs |
| Inference hardware | 1 NVIDIA A100 GPU |

The GPU counts describe the configuration used for the research. GPU execution
requires an NVIDIA driver compatible with CUDA 12.1. Training uses fp16,
xformers, and `--use_8bit_adam`. The published inference launchers default to one GPU; set `NUM_GPUS` to a
larger count for distributed inference.

From this component directory:

```bash
conda create -n controlnet python=3.8.20 -y
conda activate controlnet
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install diffusers==0.32.1 accelerate==1.0.1 transformers==4.46.3 peft==0.13.2 \
            datasets==3.1.0 compel==2.3.1 safetensors==0.4.5 \
            huggingface-hub==0.26.2 xformers==0.0.28.post1 bitsandbytes==0.45.0 \
            pypinyin==0.54.0 matplotlib==3.7.5 lmdb==1.5.1 \
            opencv-python-headless==4.12.0.88 albumentations==1.4.18 numpy==1.24.4
```

Key installed versions:

| Package | Installed version |
| --- | --- |
| torch | 2.4.1+cu121 |
| torchvision | 0.19.1+cu121 |
| diffusers | 0.32.1 |
| transformers | 4.46.3 |
| peft | 0.13.2 |
| accelerate | 1.0.1 |
| huggingface-hub | 0.26.2 |
| datasets | 3.1.0 |
| compel | 2.3.1 |
| safetensors | 0.4.5 |
| xformers | 0.0.28.post1 |
| bitsandbytes | 0.45.0 |
| numpy | 1.24.4 |
| scipy | 1.10.1 |
| pillow | 10.4.0 |
| opencv-python-headless | 4.12.0.88 |
| albumentations | 1.4.18 |
| lmdb | 1.5.1 |
| pypinyin | 0.54.0 |
| matplotlib | 3.7.5 |
| scikit-image | 0.21.0 |
| scikit-learn | 1.3.2 |
| einops | 0.7.0 |
| timm | 1.0.15 |
| wandb | 0.19.1 |

The complete installed Python package inventory is in
[environment-packages.txt](environment-packages.txt). It records the existing
research environment, including auxiliary packages; the setup commands above
install the core stack and do not reproduce every package in that inventory.
Duplicate metadata versions for several auxiliary packages are preserved as
comments in the inventory; an active version is not inferred for those entries.
This documentation update did not perform a new clean installation.

The segmentation backend of pipeline step 2 (flowmap → JSON) is the sibling repo
[cellpose-dino](../cellpose-dino). Run step 2 in its separate Python 3.10 /
transformers 4.57.1 environment, then return to the ControlNet environment for
step 3. detectron2 is not required. See [Weights](#weights) for required model
downloads and the segmentation backbone's access conditions.

The installed huggingface-hub 0.26.2 provides `huggingface-cli download`; use
that command in this environment for the downloads below.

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
huggingface-cli download homura12138/sdxl-controlnet-sem --local-dir ./weights/sdxl-controlnet-sem
```

The segmentation checkpoint lives in a separate repo:
[homura12138/cellpose-dino-vitl1024-sem](https://huggingface.co/homura12138/cellpose-dino-vitl1024-sem)
(step 2, flowmap → JSON; see [cellpose-dino](../cellpose-dino)).

## Training

Run from this component directory in the ControlNet environment:

```bash
export DATA_DIR=/path/to/images
export META_DIR=/path/to/metadata.jsonl
NUM_GPUS=4 bash scripts/train_260314_detailed_v3_round2.sh
```

`MODEL_NAME`, `VAE_PATH`, and `LORA_DIR` default to the downloaded SDXL base,
VAE, and image LoRA under `weights/`; environment variables override those
paths. `OUTPUT_DIR` defaults to `outputs/xl-260314_detailed_v3_round2` in this
component. The launcher forwards these values to training and uses the final
checkpoint in `OUTPUT_DIR` for post-training sampling. Set
`RUN_POST_TRAIN_SAMPLE=0` to skip that sampling stage. Additional arguments
passed after the script name are forwarded to the training program.

Default hyperparameters: resolution 512, lr 1e-5, 20000 steps, fp16 + 8bit Adam
+ gradient checkpointing.

## Inference pipeline (three steps, `pipeline/`)

```
text / data subset → [1] generate flowmap → [2] flowmap to instance JSON → [3] ControlNet image generation
```

```bash
conda activate controlnet
export META_DIR=../examples/demo.jsonl
TRAIN_META_DIR="$META_DIR" OUTPUT_DIR=./outputs/demo/flowmap \
NUMS=4 NUM_GPUS=1 bash pipeline/2_generate_flowmap.sh

conda activate cellpose-dino
INPUT_DIR=./outputs/demo/flowmap OUTPUT_DIR=./outputs/demo/json \
NUM_GPUS=1 bash pipeline/3_flowmap_to_json_distributed.sh

conda activate controlnet
INPUT_DIR=./outputs/demo/flowmap OUTPUT_DIR=./outputs/demo/controlnet \
NUMS=4 NUM_GPUS=1 bash pipeline/4_json_to_img_contolnet_0.sh
```

The default paths match the download commands in the root README. Each launcher
uses the active environment; `PYTHON_BIN` can select another Python executable.
Step 2 requires the Cellpose-DINO environment, while steps 1 and 3 use ControlNet.
Accept the DINOv3 license and authenticate before step 2, as described in the
[Cellpose-DINO README](../cellpose-dino/README.md).

### Input metadata

ControlNet and TIDE share the [four-record demo](../examples/demo.jsonl) and
[complete 2,909-record prompt set](../examples/prompts.jsonl), covering 58 categories.
The complete file is an unchanged copy of `sd_prompt_gemini_v3.jsonl`.
The command above uses the demo and writes to `outputs/demo/`; the default paths
below apply when output overrides are omitted.
See [example instructions](../examples/README.md) for provenance and outputs.

`META_DIR` is a JSONL file with one prompt per line:

```jsonl
{"file_name": "particles/sample.png", "text": "SEM image of spherical particles."}
```

Both generators use `text` by default. `file_name` is a relative naming/category
identifier, and the first directory component (`particles` above) is used to
match prompts and generated conditions. It does not need to name an existing
source image for this generation workflow. For identifiers without a category
directory, both stages use a single unnamed category. Absolute paths require
`DATA_DIR` and must be inside it; the bundled JSONL uses relative identifiers.

Step 1 defaults to using `META_DIR` as its prompt pool too. `TRAIN_META_DIR` can
select a separate pool if needed. `PROMPT_FORMAT` selects its prompt field and
defaults to `text`. For the complete input set, use `../examples/prompts.jsonl`
and separate output directories.

### Paths and outputs

Defaults below are relative to the `controlnet/` component directory. Paths
explicitly supplied through environment variables are interpreted from the
caller's working directory; the launchers do not change it.

| Variable | Default / purpose |
| --- | --- |
| `WEIGHTS_DIR` | `weights/`; parent of the downloaded model folders |
| `MODEL_NAME` / `VAE_PATH` | `weights/sdxl-base` / `weights/sdxl-vae` |
| `LORA_DIR` | Step 1: `weights/sdxl-controlnet-sem/lora_flowmap`; step 3: `weights/sdxl-controlnet-sem/lora_image` |
| `CONTROLNET_PATH` / `CONTROLNET_NAME` | `weights/sdxl-controlnet-sem` / `controlnet`; together identify the checkpoint directory |
| `CELLPOSE_CHECKPOINT` | `weights/cellpose-dino-vitl1024-sem` |
| `CELLPOSE_CONFIG` | `config.yaml` inside `CELLPOSE_CHECKPOINT` |
| `INPUT_DIR` | Steps 2 and 3: `outputs/flowmap` |
| `OUTPUT_DIR` | Step 1: `outputs/flowmap`; step 2: `outputs/json`; step 3: `outputs/controlnet` |
| `NUM_GPUS` / `NUMS` | Inference defaults: 1 GPU / target of 4 generated images; batching may round the image count up |

If you change step 1's output directory, pass that directory as `INPUT_DIR` to
both steps 2 and 3. Prefer per-command overrides for `LORA_DIR` and `OUTPUT_DIR`,
because the stages use different values. For example:

```bash
CELLPOSE_CHECKPOINT=./weights/cellpose-dino-vitl1024-sem \
CELLPOSE_CONFIG=./weights/cellpose-dino-vitl1024-sem/config.yaml \
INPUT_DIR=./outputs/flowmap \
bash pipeline/3_flowmap_to_json_distributed.sh
```

1. **Flowmaps:** `pipeline/test_flow_map_yiming.py` loads SDXL, VAE, and flowmap
   LoRA; it preserves metadata subdirectories and writes names such as
   `outputs/flowmap/particles/sample_0.png`.
2. **Instance JSON:** `pipeline/infer_cellpose_dino.py` writes a same-named
   LabelMe JSON next to each flowmap, with copies under `outputs/json/all_json`
   and visualizations under `outputs/json/vis`. GPU sharding respects
   `CUDA_VISIBLE_DEVICES`; any failed worker makes the launcher fail.
3. **Conditioned generation:** `test_controlnet_with_genmask_260113.py` loads
   the selected base, VAE, ControlNet, and image LoRA. Its PNGs contain the
   conditioning map and generated image side by side, under
   `outputs/controlnet/controlnet-latest/`, with a metadata JSONL alongside.

The main inference launchers and the training launcher documented above accept
portable paths. Historical experiment scripts under `scripts/` may still contain
original internal paths. `utils/weights/rd*-uni.pth` are included with the repository.
