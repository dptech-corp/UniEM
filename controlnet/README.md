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
pipeline/                                      ★ 推理流水线编排脚本（见下）
```

## 环境配置

```bash
conda create -n controlnet python=3.10 -y
conda activate controlnet
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install diffusers accelerate transformers peft datasets compel \
            safetensors xformers bitsandbytes pypinyin matplotlib
```

未锁定版本，以实际运行环境为准（训练用 `--use_8bit_adam` + xformers + fp16）。

## 权重准备

可直接从 HuggingFace 获取（国内网络建议 `export HF_ENDPOINT=https://hf-mirror.com`）：

| 用途 | HuggingFace 链接 |
| --- | --- |
| SDXL base 底座 | [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) |
| SDXL VAE (fp16-fix) | [madebyollin/sdxl-vae-fp16-fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) |

本项目自训权重（**将上传至 HuggingFace，链接稍后更新**）：

| 权重 | 说明 |
| --- | --- |
| ControlNet checkpoint | `xl-260314_detailed_v3_round2`（详细描述 prompt 版）/ `xl-260314_tag_v3_round2`（tag 版） |
| SDXL 图像 LoRA | 生成图像风格 / 域适配 LoRA |
| flowmap LoRA | 推理第 1 步生成 flowmap 用 |

> TODO: 自训权重 HF 链接 —— 待上传后补充。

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

注意各步骤的代码依赖分布在不同仓库：

1. **生成 flowmap**（`2_generate_flowmap.sh`）：实际执行的是 flow_map 仓库的
   `test_flow_map_yiming.py`（`diffusers-exp/flow_map/flow_lora/...`），**不在本仓库**；
   输入为训练/目标 jsonl，输出 flowmap 图。
2. **flowmap 转 JSON**（`3_flowmap_to_json_distributed.sh`）：调用
   [particle-recognition](../) 仓库的 `tools/infer_distributed.py`（detectron2 环境），
   对 flowmap 做实例分割，输出 LabelMe 格式 JSON。
3. **ControlNet 推理**（`4_json_to_img_contolnet_0.sh`）：本仓库
   `test_controlnet_with_genmask_260113.py`，加载 SDXL base + VAE + ControlNet checkpoint
   + 图像 LoRA，以 JSON/flowmap 为条件批量生成（`accelerate launch --num_processes=N` 多卡）。

## 注意事项

- 所有 `.sh` 里的路径（模型、数据、输出）都是硬编码绝对路径，迁移环境时**逐个核对替换**。
- `pipeline/` 脚本默认输出到 `yiming/pipeline/{flowmap_out,json_out,controlnet_out}`，请改成自己的输出目录。
- `utils/weights/rd*-uni.pth` 是 utils 依赖的小权重，已随仓库提供。
