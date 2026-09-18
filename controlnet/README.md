# ControlNet (SDXL) — SEM 图像可控生成

基于 SDXL 的 ControlNet（叠加图像 LoRA）显微 / 电镜（SEM）图像可控生成代码库。
以 **flowmap（结构 / 深度图）或实例分割 JSON 为条件**，生成与结构对齐的 SEM 图像，
用于合成「图像 + 标注」配对训练数据。

主体训练 / 推理脚本改造自 diffusers 官方 ControlNet 示例，支持：
多场景（scenarios）数据组织、LoRA 注入、生成 mask 作为控制条件（genmask）。

## 仓库结构

```
train_controlnet_sdxl_scenarios_lora_1230.py   ★ 主训练脚本（SDXL ControlNet + LoRA）
train_controlnet_sdxl_tangshi_260304.py        训练变体（tangshi 数据 / overlap）
train_controlnet_flux.py / train_control_lora_flux.py   FLUX 线训练（实验）
test_controlnet_with_genmask_260113.py         ★ 推理主脚本（flowmap/genmask 条件生成）
test_controlnet_sdxl_scenarios_lora_1230.py    训练后快速验证采样
scripts/                                       训练 / 测试 .sh（含历史变体）
utils/                                         attention 控制、prompt 解析等工具（含 RD 权重）
select_subset/                                 训练数据子集筛选 notebook
pipeline/                                      ★ 推理流水线（编排 .sh + 各步骤实际执行的 .py）
```

## 环境配置

```bash
conda create -n controlnet python=3.10 -y
conda activate controlnet
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install diffusers accelerate transformers peft datasets compel \
            safetensors xformers bitsandbytes pypinyin matplotlib \
            lmdb opencv-python albumentations
```

未锁定版本，以实际运行环境为准（训练用 `--use_8bit_adam` + xformers + fp16）。

推理第 2 步（flowmap → JSON）的分割后端是兄弟仓库 [cellpose-dino](../cellpose-dino)，
需按其 README 准备环境（transformers 4.57.x），无需 detectron2。

## 权重准备

可直接从 HuggingFace 获取（国内网络建议 `export HF_ENDPOINT=https://hf-mirror.com`）：

| 用途 | HuggingFace 链接 |
| --- | --- |
| SDXL base 底座 | [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) |
| SDXL VAE (fp16-fix) | [madebyollin/sdxl-vae-fp16-fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) |

本项目自训权重托管在 [homura12138/sdxl-controlnet-sem](https://huggingface.co/homura12138/sdxl-controlnet-sem)：

| 权重 | repo 内路径 | 说明 |
| --- | --- | --- |
| ControlNet checkpoint | `controlnet/` | `xl-260314_detailed_v3_round2`（详细描述 prompt 版） |
| SDXL 图像 LoRA | `lora_image/` | 生成图像风格 / 域适配 LoRA（推理第 3 步） |
| flowmap LoRA | `lora_flowmap/` | 推理第 1 步生成 flowmap 用 |

```bash
hf download homura12138/sdxl-controlnet-sem --local-dir ./weights/sdxl-controlnet-sem
```

分割 checkpoint 在另一个 repo：[homura12138/cellpose-dino-vitl1024-sem](https://huggingface.co/homura12138/cellpose-dino-vitl1024-sem)（推理第 2 步 flowmap → JSON 用，见 [cellpose-dino](../cellpose-dino)）。

## 训练

入口脚本（内部调用 `train_controlnet_sdxl_scenarios_lora_1230.py`）：

```bash
export MODEL_NAME=/path/to/stable-diffusion-xl-base-1.0
export VAE_PATH=/path/to/sdxl-vae-fp16-fix
export DATA_DIR=/path/to/images
export LORA_DIR=/path/to/sdxl_image_lora
export META_DIR=/path/to/metadata.jsonl
bash scripts/train_260314_detailed_v3_round2.sh
```

默认超参：resolution 512、lr 1e-5、20000 步、fp16 + 8bit Adam + gradient checkpointing。

## 推理流水线（三步，`pipeline/`）

```
文本/数据子集 ──► [1] 生成 flowmap ──► [2] flowmap 转实例 JSON ──► [3] ControlNet 生成图像
```

```bash
bash pipeline/2_generate_flowmap.sh              # 1. 用 flowmap LoRA 生成结构图
bash pipeline/3_flowmap_to_json_distributed.sh   # 2. flowmap → 实例分割 JSON
bash pipeline/4_json_to_img_contolnet_0.sh       # 3. ControlNet 条件生成最终图像
```

三个编排脚本 + 实际执行的 Python 代码都在 `pipeline/` 内：

1. **生成 flowmap**（`2_generate_flowmap.sh` → `pipeline/test_flow_map_yiming.py`）：
   加载 SDXL + flowmap LoRA，按训练/目标 jsonl 批量生成 flowmap 结构图
   （`accelerate launch --num_processes=N` 多卡）。代码自包含，仅依赖第三方库。
2. **flowmap 转 JSON**（`3_flowmap_to_json_distributed.sh` → `pipeline/infer_cellpose_dino.py`）：
   用 [cellpose-dino](../cellpose-dino) 对 flowmap 做实例分割，每张图旁生成同名
   LabelMe JSON（即第 3 步的条件来源），并在 `OUTPUT_DIR` 下镜像 `all_json/` 与 `vis/`。
   通过 `CELLPOSE_CONFIG` / `CELLPOSE_CHECKPOINT` 指定分割模型，`NUM_GPUS` 控制多卡分片。
3. **ControlNet 推理**（`4_json_to_img_contolnet_0.sh` → 仓库根目录
   `test_controlnet_with_genmask_260113.py`）：加载 SDXL base + VAE + ControlNet
   checkpoint + 图像 LoRA，以 JSON/flowmap 为条件批量生成最终图像。

## 注意事项

- 从 HuggingFace 下载的自训权重通过环境变量接入流水线：第 1 步 `LORA_DIR` 指向 `sdxl-controlnet-sem/lora_flowmap`；第 2 步 `CELLPOSE_CONFIG` / `CELLPOSE_CHECKPOINT` 指向 `cellpose-dino-vitl1024-sem` 的 config.yaml 与目录；第 3 步 `LORA_DIR` 指向 `lora_image`，ControlNet 路径指向 `controlnet/` 目录的上一级（`--controlnet_name` 为目录名）。
- 所有 `.sh` 里的路径（模型、数据、输出）都是硬编码绝对路径，迁移环境时**逐个核对替换**。
- `pipeline/` 脚本默认输出到 `yiming/pipeline/{flowmap_out,json_out,controlnet_out}`，请改成自己的输出目录。
- `utils/weights/rd*-uni.pth` 是 utils 依赖的小权重，已随仓库提供。
