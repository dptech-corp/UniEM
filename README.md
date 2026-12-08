<p align="center">
  <a href="https://www.researchsquare.com/article/rs-11974863/v1"><img src="https://raw.githubusercontent.com/dptech-corp/UniEM/9a86d04929795e88a549dfefdd5c10a34c768b30/assets/readme/hero.svg" width="100%" alt="UniEM — a unified framework for scalable quantitative analysis of electron microscopy images"/></a>
</p>

<h1 align="center">UniEM: A unified framework for scalable quantitative analysis of electron microscopy images</h1>
<p align="center"><b>From electron micrographs to quantitative insight.</b><br/>
Controllable synthetic supervision. Generalizable instance segmentation. Scalable microstructural analysis.</p>

<p align="center">
  <a href="https://www.researchsquare.com/article/rs-11974863/v1"><img src="https://raw.githubusercontent.com/dptech-corp/UniEM/9a86d04929795e88a549dfefdd5c10a34c768b30/assets/readme/paper.svg" width="23%" alt="Read the paper on Research Square"/></a>
  <a href="https://www.bohrium.com/apps/uni-aims"><img src="https://raw.githubusercontent.com/dptech-corp/UniEM/9a86d04929795e88a549dfefdd5c10a34c768b30/assets/readme/demo.svg" width="23%" alt="Try the Uni-AIMS online demo"/></a>
  <a href="https://huggingface.co/datasets/homura12138/uni-em-aigc-sem"><img src="https://raw.githubusercontent.com/dptech-corp/UniEM/9a86d04929795e88a549dfefdd5c10a34c768b30/assets/readme/dataset.svg" width="23%" alt="Explore the dataset and benchmark on Hugging Face"/></a>
  <a href="#weights-huggingface"><img src="https://raw.githubusercontent.com/dptech-corp/UniEM/9a86d04929795e88a549dfefdd5c10a34c768b30/assets/readme/weights.svg" width="23%" alt="Download the three model checkpoints"/></a>
</p>

<p align="center"><b>Manuscript under review</b><br/>
Preprint available on Research Square · December 4, 2026 · <a href="https://doi.org/10.21203/rs.3.rs-11974863/v1">DOI: 10.21203/rs.3.rs-11974863/v1</a></p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp; / &nbsp;
  <a href="#visual-results">Results</a> &nbsp; / &nbsp;
  <a href="#components">Models</a> &nbsp; / &nbsp;
  <a href="#dataset--benchmark">Dataset &amp; Benchmark</a> &nbsp; / &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; / &nbsp;
  <a href="#documentation">Documentation</a> &nbsp; / &nbsp;
  <a href="#citation">Citation</a>
</p>

## Overview

**UniEM** connects EM data curation, controllable image generation (**EMGen**) and
instance segmentation (**EMSeg**) through a shared instance representation.
It turns synthetic image–annotation pairs into supervision for dense,
heterogeneous microstructures, then connects segmentation to quantitative
materials characterization.

<p align="center">
  <a href="https://www.researchsquare.com/article/rs-11974863/v1"><img src="https://raw.githubusercontent.com/dptech-corp/UniEM/9a86d04929795e88a549dfefdd5c10a34c768b30/assets/readme/research-scale.svg" width="100%" alt="Preprint research scale: approximately 10,000 instance-annotated images; over 200,000 synthetic pairs; 1,300 benchmark micrographs; quantitative measurements from 20 published studies"/></a>
</p>

| Synthesize | Segment | Quantify |
| --- | --- | --- |
| Generate structurally aligned electron micrographs, flow maps and instance masks. | Train and evaluate instance segmentation across diverse EM microstructures. | Connect instance predictions to microstructural measurements and analysis with Uni-AIMS. |

## Visual results

### Controllable micrograph generation

<p align="center">
  <img src="assets/gen_grid.jpg" width="48%" alt="Nine synthetic SEM images from TIDE and ControlNet"/>
  <img src="assets/gen_grid_labels.png" width="48%" alt="The same nine synthetic SEM images with color-coded instance annotations"/><br/>
  <span>Synthetic SEM images from TIDE / ControlNet (left) and their corresponding instance annotations (right).</span>
</p>

### Instance-level understanding

<p align="center">
  <img src="assets/1.png" width="88%" alt="Electron micrograph instance segmentation results from Cellpose-DINO"/><br/>
  <span>Cellpose-DINO segmentation results across electron micrographs.</span>
</p>

## Components

Two complementary generative pipelines and one segmentation model form the
research implementation released here.

| Model | Role | Explore |
| --- | --- | --- |
| **TIDE** · Z-Image | Jointly generates an **image + depth/flowmap + instance mask** in one forward pass. | [Code & setup](Z-Image-tide/README.md) · [Weights](https://huggingface.co/homura12138/zimage-tide-sem) |
| **SDXL ControlNet** | Generates structurally aligned SEM images through **text → flowmap → instance JSON → image**. | [Code & setup](controlnet/README.md) · [Weights](https://huggingface.co/homura12138/sdxl-controlnet-sem) |
| **Cellpose-DINO** | Combines a DINOv3 encoder with the Cellpose-SAM prediction architecture for instance segmentation, conditioning annotations and quality evaluation. | [Code & setup](cellpose-dino/README.md) · [Weights](https://huggingface.co/homura12138/cellpose-dino-vitl1024-sem) |

<p align="center">
  <img src="https://raw.githubusercontent.com/dptech-corp/UniEM/9a86d04929795e88a549dfefdd5c10a34c768b30/assets/readme/workflow.svg" width="100%" alt="Real EM data → EMGen synthesis → paired images and annotations → EMSeg segmentation → evaluation and quantification, with synthetic-data feedback to EMGen"/>
</p>

## Weights (HuggingFace)

| Download | Released artifacts | Setup |
| --- | --- | --- |
| [**TIDE checkpoint** ↗](https://huggingface.co/homura12138/zimage-tide-sem) | Four-part TIDE checkpoint layout, stage-1 T2I LoRA and stage-2 mini-transformer | [Checkpoint layout](Z-Image-tide/README.md#weights) |
| [**SDXL ControlNet checkpoint** ↗](https://huggingface.co/homura12138/sdxl-controlnet-sem) | ControlNet checkpoint, SDXL image LoRA and flowmap LoRA | [Component guide](controlnet/README.md) |
| [**Cellpose-DINO checkpoint** ↗](https://huggingface.co/homura12138/cellpose-dino-vitl1024-sem) | ViT-L / 1024 SEM checkpoint and configuration | [Component guide](cellpose-dino/README.md) |

**Access:** Hugging Face sign-in and repository access may be required for the
linked checkpoints. If a download is unavailable, check access with the repository owner.

Base models (Z-Image-base, SDXL, VAE, DINOv3 and CLIP) are downloaded separately
from Hugging Face. Follow the component guides for their links and directory
layouts.

## Dataset & Benchmark

### [uni-em-aigc-sem · Download on Hugging Face ↗](https://huggingface.co/datasets/homura12138/uni-em-aigc-sem)

The same Hugging Face repository hosts both the **training dataset** and a
**released benchmark subset** for segmentation evaluation.

| Resource | Released contents | Files |
| --- | --- | --- |
| **Training dataset** (`train`) | 243,238 microscopy image–annotation pairs across 98 scenes, including synthetic data produced by the generation pipelines. | [Training data](https://huggingface.co/datasets/homura12138/uni-em-aigc-sem/tree/main/data) |
| **Benchmark subset** (`benchmark`) | 614 image–annotation pairs from nine source collections. This split provides the publicly released portion of the 1,300-micrograph benchmark described in the paper. | [Benchmark data](https://huggingface.co/datasets/homura12138/uni-em-aigc-sem/tree/main/benchmark) |

Both splits provide the source PNG image and its corresponding **LabelMe JSON
annotation**, together with `scene` and `sample_id`. Load either split with
Hugging Face Datasets:

```python
from datasets import load_dataset

repo = "homura12138/uni-em-aigc-sem"
train = load_dataset(repo, split="train", streaming=True)
benchmark = load_dataset(repo, split="benchmark", streaming=True)
```

See the [dataset card](https://huggingface.co/datasets/homura12138/uni-em-aigc-sem)
for the schema and usage details, and the
[shard manifest](https://huggingface.co/datasets/homura12138/uni-em-aigc-sem/blob/main/manifest.csv)
for file paths, sample counts and checksums. Check the dataset card for applicable
usage terms; Hugging Face sign-in and repository access may be required.

## Included inference inputs

TIDE and ControlNet share one input format and the same files:

- [examples/prompts.jsonl](examples/prompts.jsonl): 2,909 prompts across 58 categories.
- [examples/demo.jsonl](examples/demo.jsonl): 4 records selected from that file.

Each record contains `file_name` (a relative naming/category identifier) and
`text` (the prompt). Both generation entry points use `text` by default.
See [example instructions](examples/README.md) for commands, expected outputs,
and the full-input option.

## Quick start

```bash
git clone https://github.com/dptech-corp/UniEM.git
cd UniEM
```

Install the environment for your chosen component first:
[TIDE](Z-Image-tide/README.md#environment-setup) ·
[ControlNet](controlnet/README.md#environment-setup) ·
[Cellpose-DINO](cellpose-dino/README.md#installation).

Each component has its own environment — see its README for setup details.
Start each example below from the repository root. Below is the minimal inference demo for
each, including the weight downloads (for networks in China, prefix with
`export HF_ENDPOINT=https://hf-mirror.com`).

<details>
<summary><b>01 · TIDE — prompt → image + flowmap + instance mask</b></summary>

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

</details>

<details>
<summary><b>02 · SDXL ControlNet — flowmap → JSON → image</b></summary>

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

</details>

<details>
<summary><b>03 · Cellpose-DINO — image → instance segmentation</b></summary>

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

</details>

## Online demo · Uni-AIMS

**[Launch Uni-AIMS on Bohrium ↗](https://www.bohrium.com/apps/uni-aims)**

Built on the research behind UniEM, Uni-AIMS brings instance recognition and
quantitative analysis into an online application. It supports automated
statistics and comparisons across microstructural features, including
particles, pores and defects, crystal growth direction and orientation,
and fiber diameter and orientation.

<p align="center">
  <a href="https://www.bohrium.com/apps/uni-aims"><img src="assets/2.jpg" width="82%" alt="Uni-AIMS analysis tasks including particles, pores, cracks, whiskers, agglomerates, crystal orientation and fiber diameter"/></a><br/>
  <span>Explore the supported analysis tasks in the online application.</span>
</p>

## Documentation

This README is the entry point for the documentation supplied with the code.

| Topic | Documentation or files |
| --- | --- |
| Models and workflow | [Components](#components) |
| Model downloads | [Weights](#weights-huggingface), with base-model links and checkpoint layouts in each component README |
| Dataset and benchmark downloads | [Dataset & Benchmark](#dataset--benchmark) |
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

## Paper

**[UniEM: A unified framework for scalable quantitative analysis of electron microscopy images](https://www.researchsquare.com/article/rs-11974863/v1)**

Nan Wang, Yiming Li, Siyuan Zhang, Jiatian Chen, Huihan Wang, Chuanxun Fu,
Zhiyi Xia, Guolin Ke and Yanhui Hong.

Research Square, version 1, December 4, 2026.<br/>
**Status:** Manuscript under review.<br/>
[Read the preprint](https://www.researchsquare.com/article/rs-11974863/v1) ·
[DOI](https://doi.org/10.21203/rs.3.rs-11974863/v1)

## Citation

If you use UniEM, its code or released resources in your research, please cite
the preprint:

```bibtex
@article{wang2026uniem,
  title   = {UniEM: A unified framework for scalable quantitative analysis of electron microscopy images},
  author  = {Wang, Nan and Li, Yiming and Zhang, Siyuan and Chen, Jiatian and
             Wang, Huihan and Fu, Chuanxun and Xia, Zhiyi and Ke, Guolin and Hong, Yanhui},
  journal = {Research Square},
  year    = {2026},
  doi     = {10.21203/rs.3.rs-11974863/v1},
  url     = {https://www.researchsquare.com/article/rs-11974863/v1}
}
```

## License

Licensed under the [Apache License 2.0](LICENSE). Components built on third-party
code (Z-Image, diffusers ControlNet example and Cellpose) also follow their
respective licenses. Check each dataset and model card for the terms applying
to downloaded resources.

---

<p align="center"><b>UniEM · See structure. Scale understanding.</b><br/>
<a href="https://www.researchsquare.com/article/rs-11974863/v1">Paper</a> ·
<a href="https://www.bohrium.com/apps/uni-aims">Online demo</a> ·
<a href="https://huggingface.co/datasets/homura12138/uni-em-aigc-sem">Dataset &amp; Benchmark</a> ·
<a href="#weights-huggingface">Model weights</a> ·
<a href="https://github.com/dptech-corp/UniEM/issues">Feedback</a></p>
