# Z-Image-tide

基于 [Z-Image](https://github.com/Tongyi-MAI/Z-Image)（通义 6B 单流 DiT 文生图模型）扩展的显微 / 电镜（SEM）图像合成研究代码库。

核心方法 **TIDE**：在 Z-Image-base 之上做**三分支联合生成**，一次前向同时产出：

- **image**：合成的 SEM 显微图像
- **depth / flowmap**：结构 / 深度图（`*_flowmap.png`）
- **mask**：实例分割掩码（`*.npy`，int32 实例 ID 图）

用途：低成本合成「图像 + 分割标注」配对数据，再用分割模型验证合成数据质量，形成数据闭环（gFID / CLIPScore / AP / IoU / Dice / t-SNE 分布可视化）。

> 完整的上手指南（数据格式、训练流程、评估闭环、避坑清单）见 **[PROJECT_GUIDE.md](PROJECT_GUIDE.md)**。本 README 只覆盖环境配置与推理 demo。

## 环境配置

```bash
conda create -n zimage python=3.10 -y
conda activate zimage

pip install -e .                                                    # 官方 Z-Image 推理最小依赖
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install diffusers==0.37.1 transformers==5.5.0 peft==0.18.1 accelerate==1.13.0 swanlab==0.7.15
```

已核验版本（`zimage` 环境）：

| 包 | 版本 |
| --- | --- |
| torch | 2.5.1+cu121 |
| diffusers | 0.37.1 |
| transformers | 5.5.0 |
| peft | 0.18.1 |
| accelerate | 1.13.0 |
| swanlab | 0.7.15 |

注意：

- `pyproject.toml` 只声明官方原生推理的最小依赖，**不要**按它重建 TIDE 环境，以上表为准。
- 分割评估（`scripts/eval/eval_tide_whh.sh`）的分割后端是兄弟仓库 [cellpose-dino](../cellpose-dino)（环境需 transformers 4.57.x，见该仓库 README）；推理 checkpoint 通过 `CELLPOSE_CHECKPOINT` 环境变量指定（`CELLPOSE_CONFIG` 指定 yaml）。
- 不想用 SwanLab 云端日志：`export SWANLAB_MODE=offline`；使用云端请 `export SWANLAB_API_KEY=<自己的 key>`。

## 权重准备

可直接从 HuggingFace 获取的权重（国内网络建议走镜像：`export HF_ENDPOINT=https://hf-mirror.com`，再 `hf download <repo_id>`）：

| 用途 | HuggingFace 链接 |
| --- | --- |
| Z-Image-base（三分支骨干） | [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) |
| CLIP ViT-L/14（评估打分） | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) |
| DINO ViT-S/16（t-SNE 可视化） | [facebook/dino-vits16](https://huggingface.co/facebook/dino-vits16) |

本项目自训权重托管在 [homura12138/zimage-tide-sem](https://huggingface.co/homura12138/zimage-tide-sem)。推理需要以下三项 + Z-Image-base：

| 权重 | repo 内路径 | 说明 |
| --- | --- | --- |
| TIDE 高密度后训练 checkpoint | `tide_checkpoint/` | **推理主 checkpoint**，四目录结构见下 |
| 阶段 1：T2I LoRA | `lora_t2i/` | 推理时需先 merge 进 Z-Image-base 重建 image 分支 |
| 阶段 2：mini-transformer | `mini_transformer/` | 推理时用它重建 depth / mask 分支底座 |

```bash
hf download homura12138/zimage-tide-sem --local-dir ./weights/zimage-tide-sem
```

TIDE checkpoint 为四目录结构，加载时四者必须齐全：

```
<tide_checkpoint>/
├── image_transformer_lora/lora_weights.pth
├── depth_transformer_lora/lora_weights.pth
├── mask_transformer_lora/lora_weights.pth
└── tan_modules/tan_modules.pth
```

## 推理 demo

输入是一个 jsonl 文件，每行一条样本（`file_name` 为相对 `DATA_ROOT` 的图像路径，prompt 字段默认 `structural_prompt_gpt`）：

```jsonl
{"file_name": "正极_三元/xxx.png", "structural_prompt_gpt": "SEM image of ..."}
{"file_name": "分子筛/yyy.png", "structural_prompt_gpt": "SEM image of ..."}
```

加载完整 TIDE 模型（Z-Image-base + T2I LoRA + mini-transformer + TIDE checkpoint），对 jsonl 中的每条 prompt 同时生成 image + depth + mask 三个分支的产物：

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

> 推理时模型是按「base + merge T2I LoRA → image 分支；mini-transformer → depth/mask 分支；再加载 TIDE checkpoint 的三分支 LoRA + TAN」重建的，所以前四个路径缺一不可。

产物（默认 `./data_samples_zimage/`）：

```
gen_tide_image/    生成图
gen_tide_depth/    depth / flowmap
gen_tide_mask/     实例 mask（.npy）
vis_tide_concat/   四宫格可视化（原图 | image | depth | mask）
_plans/            本次采样计划 sampling_plan.json
```

常用环境变量：`PROMPT_FIELD`（prompt 字段，默认 `structural_prompt_gpt`）、`RESOLUTION`（默认 512）、`NUM_INFERENCE_STEPS`（默认 50）、`GUIDANCE_SCALE`（默认 4.0）、`SEED`、`CUDA_VISIBLE_DEVICES`。显存 < 30GB 的卡会自动开启 `LOW_VRAM`。

输入 jsonl 的三种格式与字段说明见 PROJECT_GUIDE.md §6。

## 仓库速览

```
src/             Z-Image 核心（改过的官方代码）
src_tide/        ★ TIDE 主体（pipeline / 三分支模型 / TAN 交互模块）
src_seg/         分割评估脚本（分割后端为 ../cellpose-dino）
eval_tide.py     ★ TIDE 采样 / 评估核心（--phase generate 即采样入口）
eval_common.py   评估公共工具（gFID / CLIPScore / 采样计划生成）
TSNE_visual.py   DINO 特征 t-SNE 分布可视化
scripts/         .sh 编排入口（sample / eval）
PROJECT_GUIDE.md 完整项目指南
```

`eval_tide.py` 需要一个 sampling plan（`--sampling_plan`）；采样脚本会自动生成，手动生成用：

```bash
python eval_common.py --jsonl_path /path/to/data.jsonl --output ./outputs/sampling_plan.json
```

## License

基于 [Z-Image](https://github.com/Tongyi-MAI/Z-Image) 开发，遵循 [LICENSE](LICENSE)。
