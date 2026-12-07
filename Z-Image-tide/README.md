# Z-Image-tide

A microscopy / electron-microscopy (SEM) image synthesis research codebase built on
[Z-Image](https://github.com/Tongyi-MAI/Z-Image) (Tongyi's 6B single-stream DiT
text-to-image model).

The core method, **TIDE**, performs **three-branch joint generation** on top of
Z-Image-base — a single forward pass simultaneously produces:

- **image**: the synthesized SEM image
- **depth / flowmap**: a structural / depth map (`*_flowmap.png`)
- **mask**: an instance segmentation mask (`*.npy`, int32 instance-ID map)

Purpose: cheaply synthesize paired "image + segmentation annotation" data, then
validate the synthetic data with a segmentation model, closing the data loop
(gFID / CLIPScore / AP / IoU / Dice / t-SNE distribution visualization).

> For the full onboarding guide (data formats, training pipeline, evaluation loop,
> pitfalls) see **[PROJECT_GUIDE.md](PROJECT_GUIDE.md)**. This README only covers
> environment setup and the inference demo.

## Environment setup

Typical installation time is approximately **30 minutes**, excluding model
weight downloads (author-provided estimate).

The research environment is `zimage`, located at
`/instrument/micro_img/users/wanghuihan/envs/zimage`. Its installed package
versions were read directly on 2026-11-04.

| Requirement | Research configuration |
| --- | --- |
| Platform | Linux x86-64; the environment was inspected on Ubuntu 20.04.6 LTS |
| Languages | Python 3.10.20; Bash for orchestration scripts |
| PyTorch CUDA build | CUDA 12.1 |
| Training hardware | 4 NVIDIA A100 GPUs |
| Inference hardware | 1 NVIDIA A100 GPU |

The GPU counts describe the configuration used for the research. GPU execution
requires an NVIDIA driver compatible with the installed CUDA runtime. See
[Weights](#weights) for the model downloads required before inference.

From this component directory:

```bash
conda create -n zimage python=3.10.20 -y
conda activate zimage

pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install diffusers==0.37.1 transformers==5.5.0 peft==0.18.1 accelerate==1.13.0 swanlab==0.7.15
pip install -e .

# The sampling script uses the active Python environment.
```

Key installed versions, including image-processing and evaluation dependencies:

| Package | Installed version |
| --- | --- |
| torch | 2.5.1+cu121 |
| torchvision | 0.20.1+cu121 |
| diffusers | 0.37.1 |
| transformers | 5.5.0 |
| peft | 0.18.1 |
| accelerate | 1.13.0 |
| swanlab | 0.7.15 |
| huggingface_hub | 1.9.2 |
| safetensors | 0.7.0 |
| numpy | 2.2.6 |
| scipy | 1.15.3 |
| pillow | 12.2.0 |
| opencv-python | 4.13.0.92 |
| opencv-python-headless | 4.13.0.92 |
| albumentations | 2.0.8 |
| einops | 0.8.2 |
| loguru | 0.7.3 |
| matplotlib | 3.10.8 |
| scikit-learn | 1.7.2 |
| torchmetrics | 1.9.0 |
| torch_fidelity | 0.4.0 |
| bitsandbytes | 0.49.2 |
| sentencepiece | 0.2.1 |
| PyYAML | 6.0.3 |
| tqdm | 4.67.3 |

The complete installed Python package inventory is in
[environment-packages.txt](environment-packages.txt). It records the existing
research environment, including auxiliary packages; the setup commands above
install the core stack and do not reproduce every package in that inventory.
This documentation update did not perform a new clean installation.

The local torchvision build is `0.20.1+cu121`, while torch is `2.5.1+cu121`.
These are the observed CUDA build identifiers. Distribution metadata reports
only `torchvision==0.20.1`; its build suffix was read from `torchvision/version.py`.

Notes:

- `pyproject.toml` declares the minimal dependencies for native Z-Image
  inference. Training, image processing, and evaluation use additional packages
  listed above and in the environment inventory.
- The segmentation backend of the evaluation loop (`scripts/eval/eval_tide_whh.sh`)
  is the sibling repo [cellpose-dino](../cellpose-dino) (requires transformers
  4.57.x; see that repo's README). Run that stage in its own environment and set
  `CELLPOSE_CHECKPOINT` and `CELLPOSE_CONFIG` to its checkpoint and yaml.
- To disable SwanLab cloud logging: `export SWANLAB_MODE=offline`; to use it,
  `export SWANLAB_API_KEY=<your key>`.

## Weights

Weights available directly from HuggingFace (for networks in China, prefer the
mirror: `export HF_ENDPOINT=https://hf-mirror.com`, then `hf download <repo_id>`):

| Purpose | HuggingFace link |
| --- | --- |
| Z-Image-base (three-branch backbone) | [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) |
| CLIP ViT-L/14 (evaluation scoring) | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) |
| DINO ViT-S/16 (t-SNE visualization) | [facebook/dino-vits16](https://huggingface.co/facebook/dino-vits16) |

Our self-trained weights are hosted at
[homura12138/zimage-tide-sem](https://huggingface.co/homura12138/zimage-tide-sem).
Inference requires the following three items plus Z-Image-base:

| Weight | Path in repo | Description |
| --- | --- | --- |
| TIDE high-density post-training checkpoint | `tide_checkpoint/` | **Main inference checkpoint**, four-directory layout below |
| Stage 1: T2I LoRA | `lora_t2i/` | Merged into Z-Image-base at load time to rebuild the image branch |
| Stage 2: mini-transformer | `mini_transformer/` | Rebuilds the depth / mask branch backbones |

```bash
hf download homura12138/zimage-tide-sem --local-dir ./weights/zimage-tide-sem
```

The TIDE checkpoint uses a four-directory layout; all four must be present when
loading:

```
<tide_checkpoint>/
├── image_transformer_lora/lora_weights.pth
├── depth_transformer_lora/lora_weights.pth
├── mask_transformer_lora/lora_weights.pth
└── tan_modules/tan_modules.pth
```

## Inference demo

TIDE and ControlNet use the same [four-record demo](../examples/demo.jsonl) and
[complete 2,909-record prompt set](../examples/prompts.jsonl), covering 58 categories.
Each JSONL record contains `file_name` and `text`; the sampler reads `text` by
default. `file_name` identifies the output and category; no source image file
is needed for generation. See [example instructions](../examples/README.md).

Load the full TIDE model (Z-Image-base + T2I LoRA + mini-transformer + TIDE
checkpoint) and generate image + depth + mask for every prompt in the jsonl:

```bash
# Download Tongyi-MAI/Z-Image to ./weights/Z-Image first.
MODEL_PATH=./weights/Z-Image \
TIDE_CHECKPOINT=./weights/zimage-tide-sem/tide_checkpoint \
PRETRAINED_LORA_PATH=./weights/zimage-tide-sem/lora_t2i \
MINI_TRANSFORMER_PATH=./weights/zimage-tide-sem/mini_transformer \
JSONL_PATH=../examples/demo.jsonl \
OUTPUT_DIR=./outputs/demo_tide \
MAX_PROMPTS=4 SAMPLES_PER_PROMPT=1 NUM_GPUS=1 SEED=42 \
bash scripts/sample/sample_uni_post_zimage.sh
```

> At load time the model is rebuilt as "base + merged T2I LoRA → image branch;
> mini-transformer → depth/mask branches; then the TIDE checkpoint's three-branch
> LoRAs + TAN on top", so the first four paths are all required.

Outputs for the demo above (`./outputs/demo_tide/`):

```
gen_tide_image/    generated images
gen_tide_depth/    depth / flowmap
gen_tide_mask/     instance masks (.npy)
vis_tide_concat/   generated-output visualization
_plans/            sampling_plan.json for this run
```

Run the command in the activated `zimage` environment. The sampling script uses
that environment by default; optional `CONDA_ENV` and `CONDA_SH` select a
different Conda environment explicitly. It does not activate an author's
internal environment. Relative input, weight, and output paths are interpreted
from the directory where you invoke the script. Default weights are under this
component's `weights/` directory, matching the downloads above.

Common environment variables: `PROMPT_FIELD` selects the prompt field (default `text`),
`RESOLUTION` (512), `NUM_INFERENCE_STEPS` (50), `GUIDANCE_SCALE` (4.0), `SEED`,
and `CUDA_VISIBLE_DEVICES`. `NUM_GPUS` defaults to `1`; set a positive count or
`auto` for all visible GPUs. GPUs with < 30GB VRAM automatically enable `LOW_VRAM`.
`OUTPUT_DIR` defaults to `data_samples_zimage/` in this component directory.
The input JSONL and local weight paths are checked before generation starts.

See PROJECT_GUIDE.md §6 for the three input jsonl formats and field descriptions.

## LoRA MOE

Following [ICEdit](https://github.com/River-Zhang/ICEdit), use the key scripts (./moe) to train and inference with LoRA-MOE modules.

## Repository map

```
src/             Z-Image core (modified official code)
src_tide/        ★ TIDE main body (pipeline / three-branch model / TAN interaction modules)
src_seg/         segmentation evaluation scripts (backend: ../cellpose-dino)
eval_tide.py     ★ TIDE sampling / evaluation core (--phase generate is the sampling entry)
eval_common.py   shared evaluation utilities (gFID / CLIPScore / sampling-plan generation)
TSNE_visual.py   DINO-feature t-SNE distribution visualization
scripts/         .sh orchestration entry points (sample / eval)
PROJECT_GUIDE.md full project guide
```

`eval_tide.py` needs a sampling plan (`--sampling_plan`); the sample scripts
generate one automatically. To build one manually:

```bash
python eval_common.py --jsonl_path /path/to/data.jsonl --output ./outputs/sampling_plan.json
```

## License

Built on [Z-Image](https://github.com/Tongyi-MAI/Z-Image); see [LICENSE](LICENSE).
