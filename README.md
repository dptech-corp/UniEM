# uni-em

Code repository: [dptech-corp/UniEM](https://github.com/dptech-corp/UniEM).

Synthetic data generation and segmentation for microscopy / electron-microscopy
(SEM) images. The repository contains two complementary generative pipelines
that synthesize paired "image + annotation" training data, and one instance
segmentation model that both produces conditioning annotations for the
pipelines and closes the quality-evaluation loop.

<p align="center">
  <img src="assets/gen_grid.jpg" width="48%" alt="Nine synthetic SEM images"/>
  <img src="assets/gen_grid_labels.png" width="48%" alt="The same nine images with color-coded instance annotations"/><br/>
  <i><b>Generation</b> — synthetic SEM images from Z-Image-tide / controlnet (left) and their instance annotations (right).</i>
</p>

<p align="center">
  <img src="assets/1.png" width="90%" alt="SEM instance segmentation results"/><br/>
  <i><b>Segmentation</b> — instance segmentation results from cellpose-dino</i>
</p>

## Paper code and version

This repository contains the research code used in the paper. Its scope covers
all three models reported in the paper: the **Cellpose-DINO instance segmentation
model**, the **Z-Image-tide (TIDE) generative model**, and the **SDXL ControlNet
generative model**.

The research source revision used in the paper is identified by the full Git
commit ID:

```text
dae9af351220849dc63cf4ca2265c48da8527f6e
```

This identifier records the research implementation before publication
preparation updates, including documentation and portable launch paths.
The publication release containing those updates is
[**v1.0**](https://github.com/dptech-corp/UniEM/tree/v1.0).

## Documentation

This README is the entry point for the documentation supplied with the code.

| Topic | Documentation or files |
| --- | --- |
| Models and workflow | [Components](#components) |
| Code revision and scope | [Paper code and version](#paper-code-and-version) |
| Model downloads | [Weights](#weights-huggingface), with base-model links and checkpoint layouts in each component README |
| Dataset location | [Dataset](#dataset) |
| Inference command examples | [Quick start](#quick-start) |
| Included inference data | [Inference examples](examples/README.md): shared generation JSONLs and [ten segmentation images](examples/segmentation/README.md) |
| TIDE installation, weights, input format, and inference outputs | [Z-Image-tide README](Z-Image-tide/README.md) |
| ControlNet installation, weights, training, and three-step inference | [ControlNet README](controlnet/README.md) |
| Cellpose-DINO installation, architecture, configuration, inference, evaluation, and smoke test | [Cellpose-DINO README](cellpose-dino/README.md) |
| Dependency declarations | [TIDE base inference dependencies](Z-Image-tide/pyproject.toml), [TIDE additional environment requirements](Z-Image-tide/README.md#environment-setup), [ControlNet environment requirements](controlnet/README.md#environment-setup), [Cellpose-DINO requirements](cellpose-dino/requirements.txt) |
| Installed research environment inventories | [TIDE / zimage packages](Z-Image-tide/environment-packages.txt), [ControlNet / styleshot packages](controlnet/environment-packages.txt); system and hardware details are in the component installation sections |
| Licenses | [Repository license](LICENSE), [Z-Image component license](Z-Image-tide/LICENSE) |
| Launcher regression checks | [Tests](tests/test_demo_launchers.py): run `python tests/test_demo_launchers.py -v` from the repository root; no model weights or GPUs are needed |
| Additional TIDE development notes | [Project guide](Z-Image-tide/PROJECT_GUIDE.md), which also describes the original internal workspace and historical experiments |

The TIDE project guide contains references to internal paths, removed scripts,
and an earlier segmentation backend. Use the component READMEs and the source
entry points below for the published repository's current layout.

### Source entry points

Paths in this table are relative to the repository root. Run each component
from its own directory using its documented environment.

| Model | Training and configuration | Inference and evaluation |
| --- | --- | --- |
| Z-Image-tide | [Training scripts](Z-Image-tide/scripts/train), [TIDE training implementation](Z-Image-tide/src_tide/train_tide.py) | [Sampling script](Z-Image-tide/scripts/sample/sample_uni_post_zimage.sh), [Generation and image-quality evaluation](Z-Image-tide/eval_tide.py), [Segmentation evaluation script](Z-Image-tide/scripts/eval/eval_tide_whh.sh) |
| SDXL ControlNet | [Main training implementation](controlnet/train_controlnet_sdxl_scenarios_lora_1230.py), [Training configuration script](controlnet/scripts/train_260314_detailed_v3_round2.sh) | [Three-step inference instructions](controlnet/README.md#inference-pipeline-three-steps-pipeline), [Pipeline scripts](controlnet/pipeline), [Conditioned image generation](controlnet/test_controlnet_with_genmask_260113.py) |
| Cellpose-DINO | [Training entry point](cellpose-dino/scripts/train.py), [Configuration files](cellpose-dino/configs) | [Segmentation inference](cellpose-dino/scripts/infer.py), [LMDB evaluation](cellpose-dino/scripts/eval_lmdb.py), [Architecture smoke test](cellpose-dino/scripts/smoke_model.py) |

## Components

| Component | What it does | Documentation |
| --- | --- | --- |
| [Z-Image-tide](Z-Image-tide) | **TIDE** three-branch joint generation on Z-Image-base: one forward pass from a text prompt yields **image + depth/flowmap + instance mask** together | [Z-Image-tide/README.md](Z-Image-tide/README.md) |
| [controlnet](controlnet) | SDXL ControlNet pipeline: text → flowmap → instance-segmentation JSON → structurally aligned SEM image | [controlnet/README.md](controlnet/README.md) |
| [cellpose-dino](cellpose-dino) | DINOv3 + Cellpose-SAM instance segmentation; produces the conditioning JSONs and serves as the segmentation backend for quality evaluation (AP / IoU / Dice) | [cellpose-dino/README.md](cellpose-dino/README.md) |

How they fit together:

```
                 ┌─────────────────────────────── feedback: which synthetic data helps ──────────────────────────────┐
                 ▼                                                                                                  │
real SEM data ──► train generative model ──► sample (image + annotation) ──► cellpose-dino segmentation ──► evaluate ┘
                 (Z-Image-tide / controlnet)                                      (AP / IoU / Dice / gFID / CLIPScore)
```

## Weights (HuggingFace)

| Repository | Contents |
| --- | --- |
| [homura12138/zimage-tide-sem](https://huggingface.co/homura12138/zimage-tide-sem) | TIDE checkpoint (4-part layout) + stage-1 T2I LoRA + stage-2 mini-transformer |
| [homura12138/sdxl-controlnet-sem](https://huggingface.co/homura12138/sdxl-controlnet-sem) | ControlNet checkpoint + SDXL image LoRA + flowmap LoRA |
| [homura12138/cellpose-dino-vitl1024-sem](https://huggingface.co/homura12138/cellpose-dino-vitl1024-sem) | cellpose-dino vitl/1024 SEM checkpoint + config |

Public base models (Z-Image-base, SDXL, VAE, DINOv3, CLIP) are downloaded
directly from HuggingFace; see each component's README for links.

## Dataset

[homura12138/uni-em-aigc-sem](https://huggingface.co/datasets/homura12138/uni-em-aigc-sem) —
the merged synthetic SEM image/annotation dataset produced by these pipelines.

## Included inference inputs

TIDE and ControlNet share one input format and the same files:

- [examples/prompts.jsonl](examples/prompts.jsonl): 2,909 prompts across 58 categories.
- [examples/demo.jsonl](examples/demo.jsonl): 4 records selected from that file.

Each record contains `file_name` (a relative naming/category identifier) and
`text` (the prompt). Both generation entry points use `text` by default.
See [example instructions](examples/README.md) for commands, expected outputs,
and the full-input option.

## Quick start

Each component has its own environment — see its README for setup details.
Start each example below from the repository root. Below is the minimal inference demo for
each, including the weight downloads (for networks in China, prefix with
`export HF_ENDPOINT=https://hf-mirror.com`).

### 1. Z-Image-tide — prompt → image + depth + mask

```bash
cd Z-Image-tide
conda activate zimage
hf download homura12138/zimage-tide-sem --local-dir ./weights/zimage-tide-sem
hf download Tongyi-MAI/Z-Image --local-dir ./weights/Z-Image

# Four prompts are included in the shared demo JSONL.
MODEL_PATH=./weights/Z-Image \
TIDE_CHECKPOINT=./weights/zimage-tide-sem/tide_checkpoint \
PRETRAINED_LORA_PATH=./weights/zimage-tide-sem/lora_t2i \
MINI_TRANSFORMER_PATH=./weights/zimage-tide-sem/mini_transformer \
JSONL_PATH=../examples/demo.jsonl \
OUTPUT_DIR=./outputs/demo_tide \
MAX_PROMPTS=4 SAMPLES_PER_PROMPT=1 NUM_GPUS=1 SEED=42 \
bash scripts/sample/sample_uni_post_zimage.sh
```

### 2. controlnet — flowmap → JSON → image (three steps)

```bash
cd controlnet
conda activate controlnet
huggingface-cli download homura12138/sdxl-controlnet-sem --local-dir ./weights/sdxl-controlnet-sem
huggingface-cli download homura12138/cellpose-dino-vitl1024-sem --local-dir ./weights/cellpose-dino-vitl1024-sem
huggingface-cli download stabilityai/stable-diffusion-xl-base-1.0 --local-dir ./weights/sdxl-base
huggingface-cli download madebyollin/sdxl-vae-fp16-fix --local-dir ./weights/sdxl-vae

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

### 3. cellpose-dino — instance segmentation

```bash
cd cellpose-dino
conda activate cellpose-dino
hf download homura12138/cellpose-dino-vitl1024-sem --local-dir ./weights/cellpose-dino-vitl1024-sem
# the DINOv3 backbone is gated — accept the license at
# https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m and `hf auth login` first

export PYTHONPATH=.
python scripts/infer.py \
  --config ../examples/segmentation/inference.yaml \
  --checkpoint ./weights/cellpose-dino-vitl1024-sem \
  --input ../examples/segmentation/images \
  --output ./outputs/demo_segmentation \
  --device cuda
```

The [segmentation demo](examples/segmentation/README.md) includes ten example
input images and running instructions. Expected outputs are ten
`demo_XX_mask.png` instance-label maps under `cellpose-dino/outputs/demo_segmentation/`.

## The Uni-AIMS product

<p align="center">
  <img src="assets/teaser.png" height="140" alt="Uni-AIMS logo"/>
</p>

Built on the research behind this repository, we also offer a mature product —
[Uni-AIMS](https://www.bohrium.com/apps/uni-aims). Beyond instance recognition
on electron micrographs, it provides automated statistics and comparative
insights over multi-dimensional metrics and features — for example crystal
growth-direction calculation, pore/defect analysis, crystal orientation, fiber
diameter and orientation, and more.

<p align="center">
  <img src="assets/2.jpg" width="80%" alt="Uni-AIMS supported EM analysis tasks: particle, pore, crack, whisker, agglomerate, crystal orientation, fiber diameter"/>
</p>

Try it out: **https://www.bohrium.com/apps/uni-aims** — feedback is welcome!

## License

Licensed under the [Apache License 2.0](LICENSE). Components built on third-party code (Z-Image,
diffusers ControlNet example, cellpose) also follow their respective licenses.
