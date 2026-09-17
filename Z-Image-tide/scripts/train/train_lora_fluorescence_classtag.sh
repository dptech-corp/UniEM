#!/usr/bin/env bash
# ============================================================
# Z-Image LoRA Fine-tuning —— 荧光数据集 (filter_free / class_tag)
# ============================================================
# 与 train_lora.sh 的差异（全部因数据集而起）：
#   1. caption 取 jsonl 的 class_tag 字段（该 jsonl 没有 detailed_caption/text，
#      不指定 --caption_field 会静默训成空 prompt）
#   2. --native_crop：源图 2448x2048，跳过「短边缩到 512」，直接原分辨率随机裁 512
#   3. --gradient_checkpointing：24GB 卡上必须开，否则任何配置都 OOM
#   4. 不做分层采样：该 jsonl 路径第一段全是 filter_free，分层退化成单类且会关掉 shuffle
#   5. 不跑 validation：验证会把 text encoder(7.6GB) 搬回 GPU，24GB 卡装不下
#
# Usage:
#   bash scripts/train/train_lora_fluorescence_classtag.sh              # 自动检测所有可用 GPU
#   bash scripts/train/train_lora_fluorescence_classtag.sh 4            # 4 卡（GPU 0-3）
#   bash scripts/train/train_lora_fluorescence_classtag.sh 4 "0,1,2,3"  # 指定 GPU
#   MAX_TRAIN_STEPS=20000 bash scripts/train/train_lora_fluorescence_classtag.sh 1   # 短测
#
# 日志：自动 tee 到 ${OUTPUT_DIR}/train_<时间戳>.log，无需 nohup 重定向。
#       后台运行：bash scripts/train/train_lora_fluorescence_classtag.sh 4 &
# ============================================================
set -euo pipefail

# ---------- 环境 ----------
CONDA_ENV="${CONDA_ENV:-zimage}"

# ---------- 模型 ----------
MODEL_PATH="${MODEL_PATH:-/instrument/micro_img/users/wanghuihan/weights/z-image-base}"

# ---------- 数据 ----------
# jsonl 的 images 字段形如 "filter_free/4T1-pi/10x/1-detection-pi.png"（相对路径，
# 已自带 filter_free/ 前缀），因此 DATA_ROOT 必须是 filter_free 的【父目录】。
DATA_ROOT="${DATA_ROOT:-/instrument/micro_img/users/chenjiatian/data}"
METADATA_PATH="${METADATA_PATH:-/instrument/micro_img/users/chenjiatian/code/TIDE_cjt/data_info/0727fluorescence.jsonl}"
CAPTION_FIELD="${CAPTION_FIELD:-class_tag}"

# ---------- 训练超参 ----------
RESOLUTION=512
BATCH_SIZE="${BATCH_SIZE:-1}"          # 每卡 batch
GRAD_ACCUM="${GRAD_ACCUM:-1}"          # 全局 batch = BATCH_SIZE * NUM_GPUS * GRAD_ACCUM
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-100000}"
LR="${LR:-1e-4}"
LR_SCHEDULER="${LR_SCHEDULER:-constant}"
LR_WARMUP="${LR_WARMUP:-500}"
SEED="${SEED:-42}"

# ---------- LoRA ----------
LORA_RANK="${LORA_RANK:-128}"
LORA_ALPHA="${LORA_ALPHA:-128}"

# ---------- 精度 / 性能 ----------
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
DATALOADER_WORKERS="${DATALOADER_WORKERS:-4}"
# 24GB 卡必须开。实测(rank128/512res)：开=17.6~20.1GB，关=任何 batch 都 OOM。
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-true}"

# ---------- 裁剪 ----------
# true = 原分辨率随机裁 512（不缩放）。源图 2448x2048，缩放会丢掉 4 倍细节。
NATIVE_CROP="${NATIVE_CROP:-true}"

# ---------- 噪声 ----------
PYRAMID_NOISE="${PYRAMID_NOISE:-}"     # 填任意非空值启用
NOISE_OFFSET="${NOISE_OFFSET:-0.0}"

# ---------- 输出 ----------
EXP_NAME="${EXP_NAME:-lora_zimage_fluorescence_classtag_v1}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/${EXP_NAME}}"

# ---------- 日志 ----------
REPORT_TO="${REPORT_TO:-swanlab}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-${EXP_NAME}}"
TRACKER_PROJECT="${TRACKER_PROJECT:-z_image_lora}"
SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
export SWANLAB_MODE
# 与仓库其它 .sh 一致：内嵌共用 key。想用自己的 key 就 `export SWANLAB_API_KEY=<key>`
# 覆盖；不想上传云端就 `SWANLAB_MODE=offline`。
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-<your-swanlab-api-key>}"

# ---------- Checkpoint ----------
CKPT_STEPS="${CKPT_STEPS:-5000}"
CKPT_LIMIT="${CKPT_LIMIT:-3}"
RESUME="${RESUME:-}"                   # "latest" 续最新；"" 从头；也可填具体路径

# ---------- 验证（默认关闭，见文件头说明） ----------
VALIDATION_STEPS="${VALIDATION_STEPS:-0}"   # 0 = 关闭周期验证
# ----------------------------------------

# ---- 切到项目根目录 ----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_DIR}"
if [ ! -f "src/zimage/__init__.py" ]; then
    echo "ERROR: 当前目录 $(pwd) 不是 Z-Image 项目根目录，请检查脚本路径" >&2
    exit 1
fi

# ---- 前置校验：早失败好过训到一半才发现 ----
if [ ! -f "${METADATA_PATH}" ]; then
    echo "ERROR: 找不到 jsonl: ${METADATA_PATH}" >&2
    exit 1
fi
if [ ! -d "${DATA_ROOT}" ]; then
    echo "ERROR: 找不到 DATA_ROOT: ${DATA_ROOT}" >&2
    exit 1
fi
mkdir -p "${OUTPUT_DIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${OUTPUT_DIR}/train_${TIMESTAMP}.log"
if [ -e "${OUTPUT_DIR}/train.log" ] && [ ! -L "${OUTPUT_DIR}/train.log" ]; then
    mv "${OUTPUT_DIR}/train.log" "${OUTPUT_DIR}/train_legacy_${TIMESTAMP}.log"
fi
ln -sfn "train_${TIMESTAMP}.log" "${OUTPUT_DIR}/train.log"

# ---- stdout/stderr 同时导到日志和终端 ----
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "[$(date +%F\ %T)] logging to: ${LOG_FILE}"

# ---- 激活 conda 环境 ----
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /instrument/micro_img/users/wanghuihan/envs/${CONDA_ENV}
echo "Python: $(which python)  (env: ${CONDA_DEFAULT_ENV})"
echo "Working directory: $(pwd)"

# ---------- GPU 配置 ----------
if [ -z "${1:-}" ]; then
    NUM_GPUS=$(python -c "import torch; print(torch.cuda.device_count())")
else
    NUM_GPUS="${1}"
fi
if [ -z "${2:-}" ]; then
    GPU_LIST=$(seq -s ',' 0 $((NUM_GPUS - 1)))
else
    GPU_LIST="${2}"
fi

AVAIL_GPUS=$(python -c "import torch; print(torch.cuda.device_count())")
if [ "${NUM_GPUS}" -gt "${AVAIL_GPUS}" ]; then
    echo "ERROR: 请求 ${NUM_GPUS} 卡，但本机只有 ${AVAIL_GPUS} 张可见 GPU" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${GPU_LIST}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# ---------- 存档路径预检 ----------
# accelerator.save_state() 存 checkpoint 时会调 unwrap_model，而 accelerate 的
# extract_model_from_parallel 只要检测到 deepspeed 已安装就无条件 import 它；
# deepspeed 一被 import 就自检"能不能编译 CUDA 算子"，找不到 nvcc 会直接抛
# MissingCUDAException。后果是训练一路正常跑到第一个 CKPT_STEPS 才崩，前面全白费。
# 这里提前把同一条调用路径跑一遍，失败就立刻退出。
# 必须放在 CUDA_VISIBLE_DEVICES 之后：deepspeed 的探测只在 torch.cuda.is_available() 时触发。
if [ "${SKIP_SAVE_PRECHECK:-false}" != "true" ]; then
    set +e
    PRECHECK_OUT="$(python - 2>&1 <<'PY'
import sys
import torch
try:
    from torch.utils.cpp_extension import CUDA_HOME
except Exception:
    CUDA_HOME = None
try:
    import torch.nn as nn
    from accelerate.utils.other import extract_model_from_parallel
    extract_model_from_parallel(nn.Linear(1, 1))
except Exception as exc:
    print(f"{type(exc).__name__}: {exc}")
    print(f"  torch.version.cuda = {torch.version.cuda}")
    print(f"  CUDA_HOME          = {CUDA_HOME}")
    sys.exit(1)
print(f"CUDA_HOME={CUDA_HOME}")
PY
)"
    PRECHECK_RC=$?
    set -e
    if [ "${PRECHECK_RC}" -ne 0 ]; then
        echo "${PRECHECK_OUT}" >&2
        cat >&2 <<'MSG'

ERROR: checkpoint 存档路径预检失败 —— 现在不修，训练会跑到第一个 checkpoint 才崩。

  原因：accelerate 存档时会 import deepspeed，deepspeed 导入时要跑
        $CUDA_HOME/bin/nvcc -V 做编译自检，找不到就抛异常。
        注意这跟"能不能用 GPU 训练"无关：CUDA 运行时是好的，缺的是编译器。

  二选一：
    1) 让本机能找到 CUDA 工具链，确保 $CUDA_HOME/bin/nvcc 存在且可执行。
       torch 依次查找 CUDA_HOME / CUDA_PATH -> /usr/local/cuda -> which nvcc。
       版本不必与 torch 的 cu121 严格一致，12.x 即可（is_compatible 只做软判断）。
    2) 跳过 deepspeed 的编译自检（本训练用的是 accelerate + DDP，不碰 deepspeed）：
       export DS_IGNORE_CUDA_DETECTION=1

  确认环境没问题、想强行跳过本预检：SKIP_SAVE_PRECHECK=true
MSG
        exit 1
    fi
    # 只取最后一行：deepspeed 导入时可能先打出 Triton 缓存之类的警告
    echo "[precheck] checkpoint 存档路径 OK  ($(printf '%s\n' "${PRECHECK_OUT}" | tail -1))"
fi

# ---------- 多卡稳定性 ----------
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# 多卡节点上 IB / P2P 偶尔触发 hang，出现卡死可尝试打开：
# export NCCL_P2P_DISABLE=1
# export NCCL_IB_DISABLE=1

if [ "${NUM_GPUS}" -gt 1 ]; then
    MULTI_GPU_FLAG="--multi_gpu"
else
    MULTI_GPU_FLAG=""
fi

EFFECTIVE_BATCH=$(( BATCH_SIZE * NUM_GPUS * GRAD_ACCUM ))
TOTAL_SAMPLES=$(( MAX_TRAIN_STEPS * EFFECTIVE_BATCH ))
# 实测吞吐：单张 4090 + rank128 + gradient_checkpointing ≈ 1.6 样本/秒
EST_HOURS=$(python -c "print(f'{${TOTAL_SAMPLES} / (1.6 * ${NUM_GPUS}) / 3600:.1f}')")
NUM_IMAGES=$(grep -c '[^[:space:]]' "${METADATA_PATH}")

echo "=========================================="
echo " Z-Image LoRA —— 荧光 (class_tag)"
echo " GPUs         : ${NUM_GPUS} (${GPU_LIST})"
echo " exp          : ${EXP_NAME}"
echo " output       : ${OUTPUT_DIR}"
echo " jsonl        : ${METADATA_PATH}  (${NUM_IMAGES} 行)"
echo " data root    : ${DATA_ROOT}"
echo " caption field: ${CAPTION_FIELD}"
echo " crop mode    : $([ "${NATIVE_CROP}" = "true" ] && echo '原分辨率随机裁 512' || echo '缩放后裁 512')"
echo " batch/gpu    : ${BATCH_SIZE}  x ${GRAD_ACCUM} accum"
echo " global batch : ${EFFECTIVE_BATCH}"
echo " max_steps    : ${MAX_TRAIN_STEPS}   (共 ${TOTAL_SAMPLES} 样本)"
echo " lr           : ${LR} (${LR_SCHEDULER})"
echo " lora rank    : ${LORA_RANK} / alpha ${LORA_ALPHA}"
echo " grad ckpt    : ${GRADIENT_CHECKPOINTING}"
echo " validation   : $([ "${VALIDATION_STEPS}" -eq 0 ] && echo '关闭' || echo "每 ${VALIDATION_STEPS} 步")"
echo " 预计耗时     : 约 ${EST_HOURS} 小时"
echo "=========================================="

# ---- 可选参数 ----
OPTIONAL_ARGS=""
if [ "${GRADIENT_CHECKPOINTING}" = "true" ]; then
    OPTIONAL_ARGS="${OPTIONAL_ARGS} --gradient_checkpointing"
fi
if [ "${NATIVE_CROP}" = "true" ]; then
    OPTIONAL_ARGS="${OPTIONAL_ARGS} --native_crop"
fi
if [ -n "${PYRAMID_NOISE}" ]; then
    OPTIONAL_ARGS="${OPTIONAL_ARGS} --pyramid_noise"
fi
if [ -n "${RESUME}" ]; then
    OPTIONAL_ARGS="${OPTIONAL_ARGS} --resume_from_checkpoint ${RESUME}"
fi

# ---- 启动训练 ----
# 注意：这里【不】传 --validate_at_start，也【不】传 --stratified_sampling，
#       与 train_lora.sh 的区别见文件头。
accelerate launch \
    --num_processes "${NUM_GPUS}" \
    --num_machines 1 \
    ${MULTI_GPU_FLAG} \
    --mixed_precision "${MIXED_PRECISION}" \
    --dynamo_backend no \
    src_lora/train_lora.py \
        --model_path              "${MODEL_PATH}" \
        --train_data_dir          "${DATA_ROOT}" \
        --metadata_path           "${METADATA_PATH}" \
        --caption_field           "${CAPTION_FIELD}" \
        --resolution              "${RESOLUTION}" \
        --random_flip \
        --train_batch_size        "${BATCH_SIZE}" \
        --gradient_accumulation_steps "${GRAD_ACCUM}" \
        --max_train_steps         "${MAX_TRAIN_STEPS}" \
        --learning_rate           "${LR}" \
        --lr_scheduler            "${LR_SCHEDULER}" \
        --lr_warmup_steps         "${LR_WARMUP}" \
        --seed                    "${SEED}" \
        --lora_rank               "${LORA_RANK}" \
        --lora_alpha              "${LORA_ALPHA}" \
        --noise_offset            "${NOISE_OFFSET}" \
        --mixed_precision         "${MIXED_PRECISION}" \
        --allow_tf32 \
        --dataloader_num_workers  "${DATALOADER_WORKERS}" \
        --output_dir              "${OUTPUT_DIR}" \
        --report_to               "${REPORT_TO}" \
        --experiment_name         "${EXPERIMENT_NAME}" \
        --tracker_project_name    "${TRACKER_PROJECT}" \
        --checkpointing_steps     "${CKPT_STEPS}" \
        --checkpoints_total_limit "${CKPT_LIMIT}" \
        --validation_steps        "${VALIDATION_STEPS}" \
        ${OPTIONAL_ARGS}
