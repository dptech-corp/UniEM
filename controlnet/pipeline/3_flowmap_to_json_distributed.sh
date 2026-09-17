# flowmap → 实例 LabelMe JSON（Cellpose-DINO 分割）
# 环境：cellpose-dino 环境（transformers 4.57.1，见 cellpose-dino/README.md）
cd "$(dirname "${BASH_SOURCE[0]}")"

export FLOWLORA_NAME="sdxl_lora_flowmap_v3_detailed_round2"

export INPUT_DIR="/instrument/micro_img/users/yiming/pipeline/flowmap_out/${FLOWLORA_NAME}"
export OUTPUT_DIR="/instrument/micro_img/users/yiming/pipeline/json_out/${FLOWLORA_NAME}"

# cellpose-dino 配置与权重（按需修改 / 环境变量覆盖）
export CELLPOSE_CONFIG="${CELLPOSE_CONFIG:-../cellpose-dino/configs/train_dinov3_cellpose_1024.yaml}"
export CELLPOSE_CHECKPOINT="${CELLPOSE_CHECKPOINT:-/path/to/cellpose_dino_checkpoint}"
export NUM_GPUS="${NUM_GPUS:-1}"

# 每张 flowmap 图旁生成同名 .json（ControlNet 推理的条件来源），
# 同时在 OUTPUT_DIR 下镜像 all_json/ 与 vis/
for ((i = 0; i < NUM_GPUS; i++)); do
  CUDA_VISIBLE_DEVICES=${i} python infer_cellpose_dino.py \
    --datadir="${INPUT_DIR}" \
    --config="${CELLPOSE_CONFIG}" \
    --checkpoint="${CELLPOSE_CHECKPOINT}" \
    --output_json_dir="${OUTPUT_DIR}/all_json" \
    --output_vis_dir="${OUTPUT_DIR}/vis" \
    --shard-id ${i} --num-shards ${NUM_GPUS} &
done
wait
