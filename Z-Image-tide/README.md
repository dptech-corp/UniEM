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
- 分割评估子系统（`src_seg/`）需要**独立环境**（detectron2 + Mask2Former CUDA 算子），与训练/采样环境不可混用，见 PROJECT_GUIDE.md §9.2。
- 不想用 SwanLab 云端日志：`export SWANLAB_MODE=offline`；使用云端请 `export SWANLAB_API_KEY=<自己的 key>`。

## 权重准备

可直接从 HuggingFace 获取的权重（国内网络建议走镜像：`export HF_ENDPOINT=https://hf-mirror.com`，再 `hf download <repo_id>`）：

| 用途 | HuggingFace 链接 |
| --- | --- |
| Z-Image-base（三分支骨干） | [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) |
| CLIP ViT-L/14（评估打分） | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) |
| DINO ViT-S/16（t-SNE 可视化） | [facebook/dino-vits16](https://huggingface.co/facebook/dino-vits16) |

本项目自训权重（**将上传至 HuggingFace，链接稍后更新**）：

| 权重 | 说明 |
| --- | --- |
| 阶段 1：T2I LoRA | image 分支起点（`outputs/lora_zimage_base_v2_stratified`） |
| 阶段 2：mini-transformer | depth / mask 分支初始化（`checkpoint-286500/mini_transformer.pth`） |
| 阶段 3：TIDE 高密度后训练 checkpoint | **推理默认 checkpoint** |
| 颜色风格后训练 checkpoint | 可选，`color_style` 控制 |

> TODO: 自训权重 HF 链接 —— 待上传后补充。

TIDE checkpoint 为四目录结构，加载时四者必须齐全：

```
<tide_checkpoint>/
├── image_transformer_lora/lora_weights.pth
├── depth_transformer_lora/lora_weights.pth
├── mask_transformer_lora/lora_weights.pth
└── tan_modules/tan_modules.pth
```

## 推理 demo

```bash
# 0) 冒烟测试：不读任何权重，随机初始化跑单步前向，验证环境/显存
python test_tide_single_step.py

# 1) 官方单图文生图（仅 image 分支，不涉及 TIDE）
python inference.py

# 2) TIDE 三分支采样（image + depth + mask）
MODEL_PATH=/path/to/z-image-base \
TIDE_CHECKPOINT=/path/to/tide_checkpoint \
JSONL_PATH=/path/to/prompts.jsonl \
DATA_ROOT=/path/to/images \
MAX_PROMPTS=4 SAMPLES_PER_PROMPT=1 \
bash scripts/sample/sample_uni_post_zimage.sh
```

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
src_tide/        ★ TIDE 主体（训练 / pipeline / dataset / 缓存）
src_lora/        阶段 1：基础 LoRA 训练
src_seg/         分割评估子系统（uni-aims microseg）
eval_tide.py     ★ TIDE 评估 / 采样核心（--phase generate 即采样入口）
eval_common.py   评估公共工具（gFID / CLIPScore / 采样计划生成）
TSNE_visual.py   DINO 特征 t-SNE 分布可视化
scripts/         所有 .sh 编排入口（train / precompute / sample / eval）
PROJECT_GUIDE.md 完整项目指南
```

`eval_tide.py` 需要一个 sampling plan（`--sampling_plan`）；采样脚本会自动生成，手动生成用：

```bash
python eval_common.py --jsonl_path /path/to/data.jsonl --output ./outputs/sampling_plan.json
```

## License

基于 [Z-Image](https://github.com/Tongyi-MAI/Z-Image) 开发，遵循 [LICENSE](LICENSE)。
