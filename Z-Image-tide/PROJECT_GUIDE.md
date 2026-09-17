# Z-Image TIDE 项目指南（PROJECT_GUIDE.md）

> **注意**：本指南记录的是原始完整工作区（含 Qwen 变体线、fluorescence/pair 实验线、多模型基线对比等）。本仓库（Z-Image-tide）只保留了 Z-Image 主线的训练与推理代码，指南中涉及的 `src_qwen*`、`src_pair`、`third_party/`、`eval_lora.py`、`eval_sdxl.py`、`sample_from_jsonl_*.py` 等已不在本仓库内；`eval_lora.py` 中的公共评估函数已迁移至 `eval_common.py`。其余内容与主线代码一致。

> 面向**新接手的同事及其 AI agent**的上手文档。读完这一篇，你（或你的 agent）应当能在 `DP_HH_4090` 上独立完成：环境准备 → 数据/缓存 → 训练 → 采样生成 → 评估 的完整闭环。
>
> - **代码库位置**：`DP_HH_4090:/instrument/micro_img/users/wanghuihan/code/Z-Image`
> - **本文档维护**：与代码同步更新；命令、路径均来自对运行环境的实际核验。
> - **官方上游文档**见 `README.md`（仅讲官方 Z-Image 模型本身），本指南讲的是**本工作区在其之上扩展出的 TIDE 研究流程**。

---

## 目录

1. [项目概览](#1-项目概览)
2. [快速开始（5 分钟跑通一次采样）](#2-快速开始5-分钟跑通一次采样)
3. [环境与依赖](#3-环境与依赖)
4. [仓库地图](#4-仓库地图)
5. [核心架构与概念](#5-核心架构与概念)
6. [数据与格式](#6-数据与格式)
7. [端到端工作流](#7-端到端工作流)
8. [训练参数详解](#8-训练参数详解)
9. [评估与分割闭环](#9-评估与分割闭环)
10. [避坑清单](#10-避坑清单)
11. [给协作者 / agent 的操作指引](#11-给协作者--agent-的操作指引)
12. [已知遗留与待确认](#12-已知遗留与待确认)

---

## 1. 项目概览

### 这是什么

本仓库 **不是** 官方 Z-Image 仓库，而是一个**用 Z-Image 为显微 / 电镜（SEM）图像合成训练数据**的研究工作区。除 `src/zimage/`（改过的官方核心）与 `inference.py` 外，几乎所有顶层脚本和 `src_*/` 模块都是本项目的原创工作。

核心方法叫 **TIDE**：在 Z-Image-base（通义 6B 单流 DiT 文生图模型）之上，做**三分支联合生成**——一次前向同时产出：

- **image**：合成的 SEM 显微图像
- **depth / flowmap**：结构 / 深度图（保存为 `*_flowmap.png`）
- **mask**：实例分割掩码（保存为 `*.npy`，int32 实例 ID 图）

> `src_tide/__init__.py` 原文：*"Z-Image TIDE: three-branch joint generation (image + depth + mask). Based on Z-Image-base with TIDE-style multi-branch diffusion architecture."*

### 为什么（研究闭环）

显微图像的人工分割标注昂贵。本项目用生成模型一次性合成「图 + mask」配对数据，再用分割模型去验证这些合成数据的质量，形成闭环：

```
            ┌─────────────────────────── 反馈：哪些合成数据有用 ───────────────────────────┐
            ▼                                                                              │
真实 SEM 数据(jsonl) ──► 训练 TIDE ──► 采样生成 (image + depth + mask) ──► 评估 ──────────────┘
                                                                  ├─ 图像质量：gFID / CLIPScore（eval_tide.py）
                                                                  ├─ 分割质量：AP / IoU / Dice（src_seg 分割闭环）
                                                                  └─ 分布可视化：DINO 特征 t-SNE（TSNE_visual.py）
```

### 与官方 Z-Image 的区别

| | 官方 Z-Image（README.md） | 本工作区（TIDE） |
| --- | --- | --- |
| 任务 | 文生图（单输出 image） | 三分支联合生成（image + depth + mask） |
| 领域 | 通用照片/艺术 | 显微 / 电镜（SEM）图像 |
| 训练 | — | LoRA → mini-transformer → TIDE 联合训练 → 后训练 |
| 评估 | — | gFID/CLIP + 实例分割 AP/IoU/Dice + t-SNE |
| 文本编码 | Qwen 系（内置） | 同上；另有完整 Qwen-Image 变体线（`src_qwen_tide/`） |

---

## 2. 快速开始（5 分钟跑通一次采样）

```bash
# 1) 连接（SSH 别名已配置）
ssh DP_HH_4090

# 2) 进入仓库
cd /instrument/micro_img/users/wanghuihan/code/Z-Image

# 3) 激活主环境（训练/采样/生成评估都用它）
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/zimage

# 4) 用「当前最佳 TIDE checkpoint」对少量 prompt 采样生成 image+depth+mask
#    脚本已内置所有默认路径，MAX_PROMPTS 限制数量便于快速验证
MAX_PROMPTS=4 SAMPLES_PER_PROMPT=1 bash scripts/sample/sample_uni_post_zimage.sh

# 产物：./data_samples_zimage/
#   gen_tide_image/   生成图
#   gen_tide_depth/   depth/flowmap
#   gen_tide_mask/    实例 mask
#   vis_tide_concat/  四宫格可视化（原图|image|depth|mask）
#   _plans/sampling_plan.json   本次采样计划
```

> 想验证「模型/显存能不能跑」而不读任何权重：`python test_tide_single_step.py`（随机初始化跑单步前向，打印峰值显存与耗时）。

官方单图推理（仅 image，不涉及 TIDE）：`python inference.py`。

---

## 3. 环境与依赖

### 3.1 Conda 环境（绝对路径）

conda 主程序：`/root/miniconda3/bin/conda`

| 环境名 | 绝对路径 | 用途 |
| --- | --- | --- |
| **zimage** | `/instrument/micro_img/users/wanghuihan/envs/zimage` | **主环境**：TIDE/LoRA/mini 的训练、采样、生成、`eval_tide.py` 指标 |
| **torch22** | `/instrument/micro_img/users/wanghuihan/envs/torch22` | **分割评估专用**（`src_seg`，detectron2 / Mask2Former 系） |
| controlnet | `/instrument/micro_img/users/wanghuihan/envs/controlnet` | 历史实验环境 |
| styleshot | `/instrument/micro_img/users/wanghuihan/envs/styleshot` | 历史实验环境 |

激活方式（所有 `.sh` 脚本内部都这么做，手动操作时照抄）：

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/zimage   # 或 .../envs/torch22
```

> ⚠️ **训练/采样用 `zimage`，分割评估用 `torch22`**。两者不可混用——`eval_tide_whh.sh` 内部会自己切到 `torch22`。

### 3.2 版本表（`zimage` 环境，已核验）

| 包 | 版本 |
| --- | --- |
| torch | 2.5.1+cu121 |
| diffusers | 0.37.1 |
| transformers | 5.5.0 |
| peft | 0.18.1 |
| accelerate | 1.13.0 |
| swanlab | 0.7.15 |

> `pyproject.toml` 只声明了最小依赖（`pip install -e .` 装的是官方 Z-Image 原生推理所需）。**TIDE 实际依赖（diffusers/peft/swanlab/accelerate 等）以 `zimage` 环境已安装的版本为准**，不要按 `pyproject.toml` 重建环境。

### 3.3 外部权重路径清单

| 用途 | 绝对路径 |
| --- | --- |
| Z-Image-base 权重 | `/instrument/micro_img/users/wanghuihan/weights/z-image-base` |
| Qwen-Image 权重 | `/instrument/micro_img/users/wanghuihan/weights/Qwen-Image` |
| SDXL 权重（对比基线） | `/instrument/micro_img/users/wn/checkpoint/sdxl` |
| CLIP（评估打分用） | `/instrument/micro_img/users/chenjiatian/code/PathDiff-main/clip-vit-large-patch14` |

### 3.4 外部数据路径清单

| 用途 | 绝对路径 |
| --- | --- |
| 图像数据根 `DATA_ROOT` | `/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar` |
| golden 子集 jsonl | `/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260428/0428golden_subset_v4.jsonl` |
| 全量 uniset jsonl | `/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260428/0428uniset_v4.jsonl` |
| 训练缓存 `CACHE_ROOT` | `/instrument/micro_img/users/wanghuihan/data/tide_cache` |

> 这些数据来自同事 `wn` 的目录。换机器 / 换账号时**这些绝对路径都要重新对齐**（见 [§10 避坑清单](#10-避坑清单)）。

### 3.5 网络代理

模型下载、HuggingFace 访问走本机代理（见 `settings.json` 与 `.codex/settings.json`）：

```bash
export HTTP_PROXY=http://127.0.0.1:7890
export HTTPS_PROXY=http://127.0.0.1:7890
export NO_PROXY=localhost,127.0.0.1
```

### 3.6 SwanLab（实验日志）

训练/采样脚本默认 `--report_to swanlab`，tracker project 名为 `z_image_tide`。

> ⚠️ **安全隐患**：SwanLab API key `<your-swanlab-api-key>` 目前在几乎所有 `.sh` 脚本里**明文硬编码**（`export SWANLAB_API_KEY=...`）。
> - 这是私有 key，**勿外泄、勿提交到公开仓库**。
> - 建议改为从环境变量注入：脚本里写法已是 `${SWANLAB_API_KEY:-<默认明文>}`，所以你只要 `export SWANLAB_API_KEY=<自己的key>` 即可覆盖。
> - 不想用云端日志：设 `SWANLAB_MODE=offline`（或 `disabled`）。

---

## 4. 仓库地图

```
Z-Image/
├── README.md                  官方 Z-Image 说明（仅官方模型）
├── PROJECT_GUIDE.md           ← 本文档
├── pyproject.toml             官方原生推理的最小依赖（非 TIDE 完整依赖）
├── settings.json / .codex/    代理等本地设置
│
├── src/                       Z-Image 核心（改过的官方代码）
│   ├── zimage/                autoencoder / transformer / pipeline / scheduler
│   ├── config/  utils/        模型与推理配置、加载器、attention 工具
│   └── tools/                 维护工具，用 `python -m tools.<module>` 运行
│
├── src_lora/                  阶段1：Z-Image 基础 LoRA 训练（train_lora.py）
├── src_qwen_lora/             Qwen-Image LoRA 训练 + 文本嵌入缓存
├── src_tide/        ★         TIDE 主体（训练 / pipeline / dataset / 缓存 / color_filter）
├── src_qwen_tide/   ★         TIDE 的 Qwen-Image 变体线
├── src_qwen/                  Qwen-Image 官方参考 demo（基本不改）
├── src_seg/         ★         分割评估子系统（uni-aims microseg + particle-recognition + eval_scripts）
│
├── inference.py               官方单图推理（仅 image）
├── batch_inference.py         官方批量推理
├── eval_tide.py     ★         TIDE 评估 / 采样核心（gFID+CLIP，--phase generate 也是采样入口）
├── eval_lora.py               基线：Z-Image base vs LoRA（产出共享 sampling_plan.json）
├── eval_sdxl.py               基线：SDXL base vs LoRA（复用 sampling_plan）
├── eval_mini_transformer.py   消融：mini-transformer 初始 vs 微调
├── sample_from_jsonl_*.py     多模型横向采样对比（zimage/zimage_base/flux/pixart/sdxl）
├── TSNE_visual.py             DINO 特征 t-SNE 可视化（当前在用）
├── offline_tsne_22k.py        早期一次性 t-SNE 脚本（路径硬编码，已废弃，见 §12）
├── make_eval_table.py         汇总 eval_lora + eval_sdxl 结果成对比表图
├── make_comparison*.py        跨方法样例拼图
├── test_tide_single_step.py   单步前向冒烟/显存压测（不读权重）
│
├── scripts/                   所有 .sh 编排入口（详见 §7、scripts/scripts_name.md）
│   ├── train/  precompute/  sample/  eval/  color_filter/
│   └── scripts_name.md        脚本命名约定与推荐脚本清单
│
├── configs/                   deepspeed_zero2_bf16.json（Qwen 全量微调用）
├── data/                      仓库内 jsonl 数据集 + color_filter/density 报告（见 §6）
├── checkpoint-286500/         mini-transformer 预训练权重（mini_transformer.pth，~5GB）
├── outputs/                   所有训练 / 评估输出（见下）
├── data_samples_zimage*/      各采样实验的产物
├── samples/  samples_label/   横向对比采样产物
├── logs/                      运行日志
├── swanlog/                   SwanLab 本地日志（114+ runs）
└── fonts/  assets/            可视化字体 / 官方素材
```

### `outputs/` 关键产物（已存在，可直接复用）

| 目录 | 内容 |
| --- | --- |
| `outputs/lora_zimage_base_v2_stratified/` | 阶段1 LoRA 权重（TIDE 训练/采样的 `pretrained_lora_path` 默认值） |
| `checkpoint-286500/` | 阶段2 mini-transformer 权重（`mini_transformer.pth`） |
| `outputs/tide_zimage_image_lora_mini_base_golden_fullcond_v1/` | 阶段3 TIDE 主训练 |
| `outputs/tide_zimage_image_lora_mini_base_golden_fullcond_0508gaomidu_post_v1/checkpoint-30000/` | 高密度后训练（**采样默认 checkpoint**） |
| `outputs/tide_zimage_color_style_from_0508gaomidu_post_v1/` | 颜色风格后训练 |
| `outputs/qwen_*/` | Qwen-Image 实验线 |
| `outputs/eval_lora/` `eval_sdxl/` `eval_tide_loop/` `eval_summary/` | 各评估输出 |

---

## 5. 核心架构与概念

### 5.1 TIDE 三分支结构

TIDE 把一次生成拆成三个共享文本条件、彼此交互的分支：

| 分支 | 网络 | 层数 | 初始化 | LoRA rank |
| --- | --- | --- | --- | --- |
| **image** | `ZImageTransformer2DModel`（完整 Z-Image） | 30 | Z-Image-base 权重 + 已训 T2I LoRA | 32 |
| **depth** | `MiniZImageTransformer` | 10 | 从完整模型克隆第 `[0,3,6,9,12,15,18,21,24,27]` 层 | 64 |
| **mask** | `MiniZImageTransformer` | 10 | 同上（depth 分支深拷贝） | 64 |

要点：
- **mini-transformer 不是随机小网络**，而是从预训练全量模型「抽层克隆」（`MiniZImageTransformer.from_full_model(...)`），继承了 Z-Image 的语义先验，只是更轻。
- image 分支保留全部 30 层，是质量主干；depth/mask 分支轻量，靠 LoRA + TAN 学习结构/掩码。
- 相关代码：`src_tide/pipeline/tide_transformer.py`（`TIDETransformerModel`、`DEFAULT_TARGET_IDS`）、`src_tide/pipeline/mini_transformer.py`。

### 5.2 TAN（Task Adaptive Network，跨分支交互）

TAN 是 TIDE 的关键创新。在 10 个交叉层位置（与 `DEFAULT_TARGET_IDS` 对齐），让三分支互相调制特征：

- **D2M**：depth → mask
- **M2D**：mask → depth
- **DM2I**：depth + mask → image

实现：每个方向用 `gamma_mlp` + `beta_mlp`（`Conv2d(kernel_size=1)`）做 FiLM 调制 `target = target * (1 + gamma) + beta`，可选时间步门控（`time_adaptive`）。

> **零初始化**（`tan_modules.py`）：TAN 的 Conv 权重、以及 DM2I 块都做零初始化，保证训练**初始时刻 image 分支完全等价于原始 T2I 行为**，depth/mask 从零学起。这是有意设计——若误改初始化会导致训练初期 image 质量塌陷。

代码：`src_tide/pipeline/tan_modules.py`（`TIDE_TANs`、`TAN`、`JointTAN`）。

### 5.3 训练目标：流匹配（Flow Matching）

TIDE 用流匹配（**不是少步蒸馏**）。注意两条线的 velocity target 符号约定相反：

- **Z-Image TIDE**：`target = x_clean - noise`（`src_tide/train_tide.py`）
- **Qwen TIDE**：`target = noise - x_clean`（`src_qwen_tide/train_qwen_tide.py`，符合 Qwen 约定）

两者都正确，改代码时别照搬另一条线的符号。

### 5.4 采样流程（`generate_tide`）

`src_tide/pipeline/pipeline_tide.py::generate_tide()`：

1. 文本编码：`tokenizer.apply_chat_template(enable_thinking=True)` → `text_encoder.hidden_states[-2]` → 去 padding 得变长 `cap_feats`。
2. 三组噪声 latent（image/depth/mask，各 16 通道）。
3. 三个**独立** `FlowMatchEulerDiscreteScheduler`，默认 50 步去噪。
4. 每步调 `TIDETransformerModel.forward(...)`，支持 CFG（`guidance_scale`）及 CFG 截断。
5. VAE 解码 → 返回 `{"image": [...], "depth": [...], "mask": [...]}`（PIL）。

### 5.5 Qwen-Image 变体（`src_qwen_tide/`）

与 `src_tide/` 平行的另一条实验线，主要差异：

| 方面 | `src_tide`（Z-Image） | `src_qwen_tide`（Qwen-Image） |
| --- | --- | --- |
| 主干 | ZImageTransformer 30 层 | QwenImageTransformer 60 层，交叉层 `[0,6,12,...,54]` |
| 文本编码 | 手动 `apply_chat_template` 取 hidden_states[-2] | `QwenImagePipeline.encode_prompt()` 封装 |
| 数据集 | A/B 双轨 + VAE 缓存 | 单轨、无 VAE 缓存（每步在线编码，显存压力更大） |
| checkpoint | 多目录（各分支 `lora_weights.pth` + `tan_modules/`） | 单文件 `qwen_tide_weights.pt` |
| 颜色增强 | 支持 `--color_style_augment` | 不支持 |

> 两条线 checkpoint **格式不兼容**，不可互换加载。

### 5.6 术语表

| 术语 | 含义 |
| --- | --- |
| **TIDE** | 三分支联合生成（image+depth+mask）；参考外部 TIDE 方法，缩写在代码中未展开 |
| **TAN** | Task Adaptive Network，跨分支 FiLM 调制模块 |
| **mini-transformer** | depth/mask 分支用的 10 层轻量网络，从全量模型抽层克隆 |
| **golden_subset** | 质量审核过的精选子集（0428/0506 版本不同；0506 版含高密度新数据） |
| **0508gaomidu（高密度）** | 2026-05-08 的高密度颗粒 SEM 数据（颗粒密集堆积）；后训练时重复上采样 32 份 |
| **promptmix** | 训练时按确定性哈希、按概率从多个 prompt 字段中选一个：`structural_prompt_gpt:0.65, detailed_caption_gpt:0.15, detailed_caption:0.15, tag_prompt_gpt:0.05` |
| **structural_prompt_gpt** | 结构化半键值 prompt（`imaging_style: ...; morphology: ...; spatial_layout: ...`），当前默认 prompt 字段 |
| **P_SPLIT (`--p_split`)** | 每步选「仅 image 条件」路径的概率。`0.0`=全部走全条件（image+depth+mask）；`0.5`=一半样本仅 image |
| **fullcond / mixed** | 训练条件模式：fullcond=全条件；mixed=全条件与仅图像混用（配合 P_SPLIT） |
| **color_style** | 颜色风格控制条件，1 种灰度 + 17 种色调（如 `light red tint`），注入 prompt 的 `color_style: xxx` |
| **color_filter** | 离线工具，审计 jsonl 颜色标注与图像实际颜色是否一致，产出 `color_filter_report.json` |
| **shard** | 采样/评估按 `records[shard::num_shards]` interleave 切片并行；各 shard 独立进程，内部仍可多卡 |
| **iou_gt_0.9** | 评估时按分割 IoU 阈值筛高质量子集 |
| **sampling_plan.json** | 采样计划（index / file_name / 输出相对路径 / text / 数据集来源），驱动 `eval_tide.py` 实际采样；基线脚本间共享以保证可比 |

---

## 6. 数据与格式

### 6.1 三种 jsonl 格式（务必分清）

**(A) 外部原始**（同事 wn 提供，如 `0428golden_subset_v4.jsonl`、`0428uniset_v4.jsonl`）

```json
{
  "images": "/instrument/.../<category>/benchmark/img/<file>.png",   // 绝对路径
  "detailed_caption": "...", "tag_prompt": "...",
  "detailed_caption_gpt": "...", "tag_prompt_gpt": "...",
  "structural_prompt_gpt": "imaging_style: ...; morphology: ...; spatial_layout: ..."
}
```

**(B) converted**（仓库内 `data/g3_*_converted.jsonl`，precompute 用）

```json
{ "file_name": "<category>/<split>/img/<file>.png",   // 相对 DATA_ROOT
  "text": "..." }
```

**(C) generated**（训练脚本自动产出于 `data/generated/`，训练实际读取）

```json
{ "file_name": "<category>/<split>/img/<file>.png",
  "text": "...",                     // 由 promptmix 选定的单条 prompt
  "prompt_field": "structural_prompt_gpt",
  "use_depth_mask": true,
  "sample_key": "...",               // 颜色风格/Qwen 线额外带
  "color_style": "light red tint",   // 颜色风格后训练额外带
  "source": "new_0508gaomidu" }
```

> **训练脚本会把 (A) 自动转换成 (C)**（脚本内嵌 Python，`SOURCE_META → data/generated/..._promptmix_structural_gpt.jsonl`），**不需要手动转**，但要保证 `SOURCE_META` 与 `DATA_ROOT` 路径正确。

### 6.2 隐式关联文件（与图像同目录，按文件名自动推断）

| 类型 | 推断规则 | 内容 |
| --- | --- | --- |
| depth/flowmap | `img.png` → `img_flowmap.png` | RGB 结构/深度图 |
| mask | `img.png` → `img.npy` | int32 实例 ID 图（0=背景） |

mask 在送入 VAE 前会经 `encode_instance_map()` 编码为 **3 通道图**：`R=距离变换, G=二值掩码, B=边界图`（不是二值 mask）。

### 6.3 训练缓存 `.pt`

- 位置：`{CACHE_ROOT}/{tag}/{md5(file_name)}.pt`，`tag = {metadata_stem}_{resolution}_{multi|single}`。
- 内容：`{file_name, image_latent, depth_latent, mask_latent, text_embed}`，latent 均 16 通道、fp16；512 分辨率下 latent 空间 64×64。
- **切换分辨率必须重建缓存**（tag 不同）。开启缓存（`USE_VAE_CACHE=true`）极快但丢失在线随机增强；A100-80G 上脚本默认关闭缓存以保留增强。

### 6.4 仓库内数据集速查（`data/`）

| 文件 | 用途 |
| --- | --- |
| `data/g3_golden_subset_v4_converted.jsonl` | golden 子集（converted），precompute/早期训练 |
| `data/g3_0303uniset_v3_minus_golden_subset_v4_converted.jsonl` | uniset 去 golden 余集 |
| `data/g3_combined_v4.jsonl` | 合并集，`eval_tide_loop` 评估用 |
| `data/generated/*.jsonl` | 训练脚本自动产出的 promptmix / color_style 数据 |
| `data/color_filter/color_filter_report.json` | 颜色一致性审计报告 |
| `data/density/density_crop_report.json` | 每图 crop 内/全图实例数（高密度挖掘） |

---

## 7. 端到端工作流

完整流水线（脚本均在 `scripts/`；命令在 `zimage` 环境下、仓库根目录执行）。多数脚本支持 `bash xxx.sh [NUM_GPUS] ["GPU列表"]`，无参数时自动检测全部 GPU。

### Step 0 — 颜色过滤（可选，为 color_style 后训练准备）

```bash
bash scripts/color_filter/run_color_filter.sh
# → data/color_filter/color_filter_report.json
```

### Step 1 — 预计算缓存（可选，加速训练）

```bash
bash scripts/precompute/precompute_multigpu.sh 4          # 4 卡
# 调 src_tide/precompute_data.py，缓存 VAE latent + 文本嵌入
# → /instrument/micro_img/users/wanghuihan/data/tide_cache
```

### Step 2 — 阶段1：基础 LoRA 训练

```bash
bash scripts/train/train_lora.sh
# → outputs/lora_zimage_base_v2_stratified/   （按子类分层采样）
```

### Step 3 — 阶段2：mini-transformer 预训练

```bash
bash scripts/train/train_mini_transformer_from_lora.sh
# → mini_transformer.pth（仓库内已有现成的 checkpoint-286500/，可直接复用）
```

### Step 4 — 阶段3：TIDE 主训练（**当前推荐**）

```bash
# 全条件、golden 子集、promptmix（structural_prompt_gpt 为主）、P_SPLIT=0.0
bash scripts/train/train_tide_mini_base_golden_fullcond.sh 4

# 变体：P_SPLIT=0.5 混合训练（全条件 + 仅图像路径）
bash scripts/train/train_tide_golden_promptmix_mixed_p050.sh 4
# → outputs/tide_zimage_image_lora_mini_base_golden_fullcond_v1/
```

该脚本默认值（已核验）：`MODEL_PATH=.../weights/z-image-base`、`PRETRAINED_LORA_REL=outputs/lora_zimage_base_v2_stratified`、`MINI_TRANSFORMER_REL=checkpoint-286500`、`BATCH_SIZE=1`、`TOTAL_SAMPLES=1920000`、`LR=1e-4`、`LoRA rank 32/64/64`、`NUM_TAN_LAYERS=10`、`bf16`。

### Step 5 — 后训练（在主训练基础上继续）

```bash
# 5a 高密度数据增强（LR 降到 2e-5，新数据重复 32 份）
bash scripts/train/posttrain_tide_mini_base_golden_fullcond_0508gaomidu.sh
# → outputs/...0508gaomidu_post_v1/checkpoint-30000

# 5b 颜色风格学习（在 5a 基础上继续，教模型 color_style 控制）
bash scripts/train/posttrain_tide_color_style_from_0508gaomidu.sh
# → outputs/tide_zimage_color_style_from_0508gaomidu_post_v1/
```

### Step 6 — 采样生成

```bash
# 基准：对 uniset 全量按 4 种 prompt 变体采样
bash scripts/sample/sample_uni_post_zimage.sh
# → data_samples_zimage/{gen_tide_image,gen_tide_depth,gen_tide_mask,vis_tide_concat}/

# 多维实验（按需选）：
bash scripts/sample/sample_uni_prompt_combo_zimage.sh                 # prompt 属性组合
bash scripts/sample/sample_uni_color_style_combo_all_random_zimage.sh # 全 color_style 组合
bash scripts/sample/sample_uni_color_density_grid_zimage.sh           # 18 color × 5 density 网格
bash scripts/sample/sample_uni_high_density_gray_color_10k_zimage.sh  # 高密度 灰/彩 对比

# shard 并行（4 片，各自一个进程；可分配到不同 GPU）
bash scripts/sample/sample_uni_prompt_combo_zimage/shard0.sh   # ... shard1/2/3
```

> 采样入口实际是 `eval_tide.py --phase generate`；脚本会在 <30GB 显存的卡上自动开 `LOW_VRAM`。

### Step 7 — 评估（详见 §9）

```bash
# 7a 图像质量指标（gFID + CLIPScore，zimage 环境）
#    单 checkpoint 走 eval_tide.py；持续监控训练目录用 loop：
bash scripts/eval/eval_tide_loop.sh

# 7b 分割质量（AP/IoU/Dice，自动切 torch22 环境）
bash scripts/eval/eval_tide_whh.sh /path/to/data_samples_zimage
# → <DATA_DIR>/eval/metrics/metrics.jsonl

# 7c 分布可视化（DINO 特征 t-SNE）
bash scripts/eval/tsne_gen_tide_zimage.sh
```

---

## 8. 训练参数详解

> 主路径是**跑封装好的 `.sh`**（默认值都已核验正确）。下面是 `src_tide/train_tide.py` 的主要参数；**完整、权威列表以 `python src_tide/train_tide.py --help` 为准**。

| 参数 | 说明 |
| --- | --- |
| `--model_path` | Z-Image-base 权重目录 |
| `--pretrained_lora_path` | 阶段1 T2I LoRA（image 分支起点） |
| `--mini_transformer_path` | 阶段2 mini-transformer 权重（如 `checkpoint-286500`） |
| `--metadata_root_a` / `--metadata_root_b` | 数据集 A（全条件）/ B（仅 image）jsonl |
| `--p_split` | 选 B 路径的概率（见术语表） |
| `--multi_condition` | 启用 mask+flow 条件（6 通道） |
| `--use_vae_cache` | 用预计算 `.pt` 缓存（否则在线 VAE 编码） |
| `--cache_root` | 缓存根目录 |
| `--resolution` | 训练分辨率（默认 512；改了要重建缓存） |
| `--train_batch_size` / `--learning_rate` | batch / 学习率 |
| `--lora_rank_image/depth/mask` | 三分支 LoRA rank（32/64/64） |
| `--num_tan_layers` | TAN 层数（须等于交叉层数，10） |
| `--color_style_augment` | 启用颜色风格增强（读 jsonl 的 `color_style`） |
| `--mixed_precision` | bf16 / fp16 |
| `--checkpointing_steps` | 存档间隔 |
| `--report_to` | swanlab |

### 关键开关语义（最易误解）

- **`--p_split 0.0` = 全条件**（不是"不分割"）；`0.5` 才是一半样本走仅 image 路径。
- **多卡 A/B 选择已同步**：用固定 seed 的 `torch.Generator` 保证各 rank 每步选同一路径，避免 DDP 卡死。
- **分布式后端是 `accelerate launch`，不用 DeepSpeed / torchrun**（`configs/deepspeed_zero2_bf16.json` 仅 Qwen 全量微调线用到）。

### Z-Image TIDE checkpoint 结构（评估/采样加载时必须齐全）

```
<tide_checkpoint>/
├── image_transformer_lora/lora_weights.pth
├── depth_transformer_lora/lora_weights.pth
├── mask_transformer_lora/lora_weights.pth
└── tan_modules/tan_modules.pth
```

缺任一项，`eval_tide.py` 加载会报 `FileNotFoundError`。Qwen 线则是单文件 `qwen_tide_weights.pt`（含 `image_lora/depth_lora/mask_lora/tan`）。

### 脚本命名约定（`scripts/scripts_name.md`）

```
<action>_<model>_<dataset>_<prompt>_<condition>_<split>.sh
action: train|eval|precompute|build|run
model:  tide|mini_transformer|lora|sdxl
condition: fullcond | mixed       split: p000|p050
```
新增脚本请遵循此约定，放到对应子目录。`src/tools/` 下的 Python 工具用 `python -m tools.<module>` 运行。

---

## 9. 评估与分割闭环

评估分三条独立的线：

### 9.1 图像质量：gFID + CLIPScore（`zimage` 环境）

| 脚本 | 评估对象 | 输出 |
| --- | --- | --- |
| `eval_lora.py` | Z-Image base vs LoRA；**产出共享 `sampling_plan.json`** | `outputs/eval_lora/{results.json, sampling_plan.json, gen_*}` |
| `eval_sdxl.py` | SDXL base vs LoRA（默认复用上面的 plan） | `outputs/eval_sdxl/results.json` |
| `eval_mini_transformer.py` | mini-transformer 初始 vs 微调（消融） | `outputs/eval_mini_transformer/results.json` |
| `eval_tide.py` | 完整 TIDE（三分支）；`--phase generate` 也是采样入口 | `outputs/eval_tide*/{gen_tide_*, vis_tide_concat, results.json}` |

要点：
- **依赖链**：`eval_sdxl.py` / `eval_tide_loop.sh` 默认复用 `eval_lora` 系列产出的 `sampling_plan.json`，保证不同模型采同一批 prompt 可比。先跑 `eval_lora.py --phase generate`。
- **gFID/CLIP 只对 image 分支算**；depth/mask 仅做 `vis_tide_concat/` 定性四宫格。
- 汇总：`python make_eval_table.py`（读 eval_lora+eval_sdxl 的 results.json → `outputs/eval_summary/eval_comparison.png`）。

### 9.2 分割质量：AP / IoU / Dice（**`torch22` 环境**，`src_seg`）

一键脚本会自动切环境并跑完整链路：

```bash
bash scripts/eval/eval_tide_whh.sh /path/to/data_samples_zimage [NUM_GPUS] [GPU列表] [SHARD_ID] [NUM_SHARDS] [RUN_METRICS]
# → <DATA_DIR>/eval/metrics/metrics.jsonl   每行 {file_name, ap, iou, dice, bg}
```

底层五步「胶水」流程（理解用，平时跑上面的封装即可）：

```
1. split_tide_output.py  拆 2048×512 拼接图 → flowmap(列512-1024) / gen(列1536-2048) 各 512×512
2. reorganize.py         重组成 uni-aims 目录结构 + 建空 LabelMe JSON 占位
3. match_and_copy.py     把 GT 分割 JSON 按文件名复制到对应位置
4. uni-aims 推理         对 gen 图跑实例分割（src_seg/uni-aims_microseg_eval）
5. eval_tide_ap.py       对比 GT/pred，算 AP@0.5 / IoU / Dice / BG，输出 metrics.jsonl
```

> `src_seg/uni-aims_microseg_eval/` 是自研显微分割框架（detectron2 + SAM + DINO backbone）；`src_seg/particle-recognition/` 是它依赖的 `uniaims` 包（须 `pip install -e .`）。注意：uni-aims 需编译 Mask2Former CUDA 算子（`models/utils/ops/m2f_cuda`），且部分推理脚本（`inferecne_ez*.py`）权重路径硬编码在 `.../users/siyuan/...`，换环境要改。

### 9.3 分布可视化：DINO 特征 t-SNE（`zimage` 环境）

```bash
bash scripts/eval/tsne_gen_tide_zimage.sh    # 调 TSNE_visual.py
```
- 对生成图提 **DINO ViT（`dino-vits16`）CLS 特征**（**不是** VAE latent，也不是 CLIP 特征），降维成 2D，按 scene/子类着色。
- 带特征缓存（`dino_features_*.pth`）和结果缓存（`tsne_result_*.pth`）；`--replot_only` 仅重画。
- 用途：看各显微子类在特征空间是否混叠/分布均匀；多数据集模式可对比真实 vs 生成分布。

### 9.4 多模型横向对比采样

`sample_from_jsonl_{zimage,zimage_base,flux,pixart,sdxl}.py` 对同一批 prompt 用不同底模采样，配合 `make_comparison.py` / `make_comparison_label.py` 拼成跨方法对比图（产物在 `samples/`）。

---

## 10. 避坑清单

1. **硬编码绝对路径无处不在** —— `DATA_ROOT`、各权重路径、`checkpoint-286500`、`outputs/...` 实验名、`src_seg` 里 `siyuan`/`yiming` 的路径。换机器/账号时挨个核对；脚本里多数已写成 `${VAR:-默认}`，可用环境变量覆盖。
2. **SwanLab API key 明文写死**（`<your-swanlab-api-key>`）—— 私有勿外泄；用 `export SWANLAB_API_KEY=...` 覆盖，或 `SWANLAB_MODE=offline` 关云端。
3. **双环境别搞混** —— 训练/采样/图像指标用 `zimage`；分割评估用 `torch22`（`eval_tide_whh.sh` 会自己切）。
4. **训练阶段顺序不能跳** —— LoRA → mini-transformer → TIDE。不传 `mini_transformer_path`，depth/mask 分支随机初始化，效果大幅变差。仓库已备 `checkpoint-286500` 可直接复用。
5. **checkpoint 格式不兼容** —— Z-Image TIDE 是四目录结构，Qwen TIDE 是单文件，互不通用；评估前确认四个子目录齐全。
6. **`P_SPLIT=0.0` 是全条件**，不是"关分割"。
7. **改分辨率必须重建缓存**（`.pt` 的 tag 含 resolution）。
8. **jsonl 三种格式别混用** —— 原始(A)/converted(B)/generated(C)；训练脚本自动 A→C，手动准备数据时注意 `file_name` 是相对 `DATA_ROOT` 的路径。
9. **shard 是 interleave 切片**（`records[shard::num_shards]`），不是顺序切；保证各片类别分布均匀。
10. **`src_seg` 环境最重** —— 需 detectron2 + 编译 m2f CUDA 算子 + `pip install -e particle-recognition`，缺一个 import 就崩。
11. **`offline_tsne_22k.py` 已废弃** —— 路径全硬编码到他人目录，直接跑会权限失败；用 `TSNE_visual.py`。
12. **`flowmap` 列偏移** —— TIDE 拼接图 split 时取的是 flowmap=列512-1024、gen=列1536-2048，改可视化布局会导致 split 错位。

---

## 11. 给协作者 / agent 的操作指引

### 连接与定位

```bash
ssh DP_HH_4090
cd /instrument/micro_img/users/wanghuihan/code/Z-Image
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/zimage
```

> AI agent 若只能逐条执行远程命令，用：`ssh DP_HH_4090 "cd /instrument/micro_img/users/wanghuihan/code/Z-Image && <命令>"`（每条命令是独立会话，需自带 `cd` 和环境激活）。

### 常用命令速查

| 目的 | 命令 |
| --- | --- |
| 冒烟测试（不读权重） | `python test_tide_single_step.py` |
| 快速采样几张 | `MAX_PROMPTS=4 bash scripts/sample/sample_uni_post_zimage.sh` |
| 看训练参数全集 | `python src_tide/train_tide.py --help` |
| TIDE 主训练 | `bash scripts/train/train_tide_mini_base_golden_fullcond.sh 4` |
| 图像指标（loop） | `bash scripts/eval/eval_tide_loop.sh` |
| 分割指标 | `bash scripts/eval/eval_tide_whh.sh <数据目录>` |
| 看脚本约定 | `cat scripts/scripts_name.md` |
| 训练日志 | `ls logs/` ；SwanLab 本地 `ls swanlog/` |

### 改代码时注意

- 新增脚本遵循 `scripts/scripts_name.md` 命名约定，放对应子目录。
- 改 TIDE 模型/loss 前先读 §5：TAN 零初始化、流匹配符号约定（两条线相反）是易错点。
- Z-Image 线与 Qwen 线是平行实现，改一条不会自动同步到另一条。
- 长任务建议 `nohup ... &` 或 tmux，并把日志写到 `logs/`。

---

## 12. 已知遗留与待确认

- **TIDE 全称**：代码仅说明是「三分支联合生成」，参考自外部 TIDE 方法（`tide_transformer.py` 注释 `Reference: TIDE/tide/...`），**缩写未在代码中展开**——如需准确全称，问原作者或查对应论文。
- **`flowmap` 的确切语义**：depth 分支产物命名为 `_flowmap.png`，代码中 depth/flow 混用，到底是深度图还是结构/流场图，建议对照实际样本确认。
- **`offline_tsne_22k.py`**：硬编码 `/internfs/yiming/...` 路径，已不可直接复现，仅留作历史参考。
- **`src_seg` 推理权重路径**：`inferecne_ez*.py` 写死在 `.../users/siyuan/uni-aims_microseg/`，迁移须改；批量推理的标准入口（`train_net.py --eval_only` vs 单次脚本）建议与分割同事对齐。
- **Qwen-Image 线状态**：`src_qwen_tide/`、`src_qwen_lora/` 与 Z-Image 主线性能对比结论未在代码中记录。
- **多模型对比脚本的 PixArt/FLUX 来源**：`make_comparison.py` 列了 PixArt/FLUX，但仓库无对应 eval 脚本，其生成图来源待确认（可能来自 `sample_from_jsonl_*.py` 的历史产物）。

---

*本指南基于对仓库与运行环境的实际核验整理。若发现路径/命令与实际不符，以实际为准并欢迎回补本文件。*
