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

```bash
conda create -n zimage python=3.10 -y
conda activate zimage

pip install -e .                                                    # minimal deps for official Z-Image inference
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install diffusers==0.37.1 transformers==5.5.0 peft==0.18.1 accelerate==1.13.0 swanlab==0.7.15
```

Verified versions (`zimage` env):

| Package | Version |
| --- | --- |
| torch | 2.5.1+cu121 |
| diffusers | 0.37.1 |
| transformers | 5.5.0 |
| peft | 0.18.1 |
| accelerate | 1.13.0 |
| swanlab | 0.7.15 |

Notes:

- `pyproject.toml` declares only the minimal deps for official native inference.
  Do **not** rebuild the TIDE environment from it; use the table above.
- The segmentation backend of the evaluation loop (`scripts/eval/eval_tide_whh.sh`)
  is the sibling repo [cellpose-dino](../cellpose-dino) (requires transformers
  4.57.x; see that repo's README). Point `CELLPOSE_CHECKPOINT` at the checkpoint
  and `CELLPOSE_CONFIG` at its yaml.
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

Input is a jsonl file with one sample per line (`file_name` is the image path
relative to `DATA_ROOT`; the default prompt field is `structural_prompt_gpt`):

```jsonl
{"file_name": "正极_三元/xxx.png", "structural_prompt_gpt": "SEM image of ..."}
{"file_name": "分子筛/yyy.png", "structural_prompt_gpt": "SEM image of ..."}
```

Load the full TIDE model (Z-Image-base + T2I LoRA + mini-transformer + TIDE
checkpoint) and generate image + depth + mask for every prompt in the jsonl:

```bash
MODEL_PATH=/path/to/Z-Image \                              # hf download Tongyi-MAI/Z-Image
TIDE_CHECKPOINT=./weights/zimage-tide-sem/tide_checkpoint \
PRETRAINED_LORA_PATH=./weights/zimage-tide-sem/lora_t2i \
MINI_TRANSFORMER_PATH=./weights/zimage-tide-sem/mini_transformer \
JSONL_PATH=/path/to/prompts.jsonl \
DATA_ROOT=/path/to/images \
MAX_PROMPTS=4 SAMPLES_PER_PROMPT=1 \
bash scripts/sample/sample_uni_post_zimage.sh
```

> At load time the model is rebuilt as "base + merged T2I LoRA → image branch;
> mini-transformer → depth/mask branches; then the TIDE checkpoint's three-branch
> LoRAs + TAN on top", so the first four paths are all required.

Outputs (default `./data_samples_zimage/`):

```
gen_tide_image/    generated images
gen_tide_depth/    depth / flowmap
gen_tide_mask/     instance masks (.npy)
vis_tide_concat/   4-panel visualization (source | image | depth | mask)
_plans/            sampling_plan.json for this run
```

Common environment variables: `PROMPT_FIELD` (prompt field, default
`structural_prompt_gpt`), `RESOLUTION` (default 512), `NUM_INFERENCE_STEPS`
(default 50), `GUIDANCE_SCALE` (default 4.0), `SEED`, `CUDA_VISIBLE_DEVICES`.
GPUs with < 30GB VRAM automatically enable `LOW_VRAM`.

See PROJECT_GUIDE.md §6 for the three input jsonl formats and field descriptions.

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
