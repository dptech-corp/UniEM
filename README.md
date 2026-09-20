# uni-em

Synthetic data generation and segmentation for microscopy / electron-microscopy
(SEM) images. The repository contains two complementary generative pipelines
that synthesize paired "image + annotation" training data, and one instance
segmentation model that both produces conditioning annotations for the
pipelines and closes the quality-evaluation loop.

<p align="center">
  <img src="assets/gen_grid.jpg" width="90%" alt="Synthetic SEM images from our generative pipelines"/><br/>
  <i><b>Generation</b> — synthetic SEM images produced by our generative pipelines (Z-Image-tide / controlnet)</i>
</p>

<p align="center">
  <img src="assets/1.png" width="90%" alt="SEM instance segmentation results"/><br/>
  <i><b>Segmentation</b> — instance segmentation results from cellpose-dino</i>
</p>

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

## Quick start

Each component is self-contained with its own environment — see its README for
setup details and full documentation. Below is the minimal inference demo for
each, including the weight downloads (for networks in China, prefix with
`export HF_ENDPOINT=https://hf-mirror.com`).

### 1. Z-Image-tide — prompt → image + depth + mask

```bash
cd Z-Image-tide
hf download homura12138/zimage-tide-sem --local-dir ./weights/zimage-tide-sem
hf download Tongyi-MAI/Z-Image --local-dir ./weights/Z-Image

# prompts.jsonl: one {"file_name": ..., "structural_prompt_gpt": ...} per line
MODEL_PATH=./weights/Z-Image \
TIDE_CHECKPOINT=./weights/zimage-tide-sem/tide_checkpoint \
PRETRAINED_LORA_PATH=./weights/zimage-tide-sem/lora_t2i \
MINI_TRANSFORMER_PATH=./weights/zimage-tide-sem/mini_transformer \
JSONL_PATH=/path/to/prompts.jsonl \
DATA_ROOT=/path/to/images \
MAX_PROMPTS=4 SAMPLES_PER_PROMPT=1 \
bash scripts/sample/sample_uni_post_zimage.sh
```

### 2. controlnet — flowmap → JSON → image (three steps)

```bash
cd controlnet
hf download homura12138/sdxl-controlnet-sem --local-dir ./weights/sdxl-controlnet-sem
hf download homura12138/cellpose-dino-vitl1024-sem --local-dir ./weights/cellpose-dino-vitl1024-sem
hf download stabilityai/stable-diffusion-xl-base-1.0 --local-dir ./weights/sdxl-base
hf download madebyollin/sdxl-vae-fp16-fix --local-dir ./weights/sdxl-vae

# Edit the hard-coded paths at the top of each script first
# (MODEL_NAME/VAE_PATH/LORA_DIR/CONTROLNET_NAME/INPUT_DIR/OUTPUT_DIR/META_DIR), then:
bash pipeline/2_generate_flowmap.sh              # step 1: SDXL + lora_flowmap → structural maps
CELLPOSE_CONFIG=./weights/cellpose-dino-vitl1024-sem/config.yaml \
CELLPOSE_CHECKPOINT=./weights/cellpose-dino-vitl1024-sem \
bash pipeline/3_flowmap_to_json_distributed.sh   # step 2: cellpose-dino → instance JSON
bash pipeline/4_json_to_img_contolnet_0.sh       # step 3: ControlNet + lora_image → final images
```

### 3. cellpose-dino — instance segmentation

```bash
cd cellpose-dino
hf download homura12138/cellpose-dino-vitl1024-sem --local-dir ./weights/cellpose-dino-vitl1024-sem
# the DINOv3 backbone is gated — accept the license at
# https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m and `hf auth login` first

export PYTHONPATH=.
python scripts/infer.py \
  --config ./weights/cellpose-dino-vitl1024-sem/config.yaml \
  --checkpoint ./weights/cellpose-dino-vitl1024-sem \
  --input /path/to/image_or_folder \
  --output /path/to/masks \
  --device cuda
```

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

See [LICENSE](LICENSE). Components built on third-party code (Z-Image,
diffusers ControlNet example, cellpose) also follow their respective licenses.
