# 需要先安装 uniaims 包（detectron2 环境）：
#   pip install -e ../../Z-Image-tide/src_seg/particle-recognition
cd "$(dirname "${BASH_SOURCE[0]}")"

export FLOWLORA_NAME="sdxl_lora_flowmap_v3_detailed_round2"


export INPUT_DIR="/instrument/micro_img/users/yiming/pipeline/flowmap_out/${FLOWLORA_NAME}"

export OUTPUT_DIR="/instrument/micro_img/users/yiming/pipeline/json_out/${FLOWLORA_NAME}"
# conda run -p /instrument/micro_img/users/siyuan/conda_env/torch22 python /instrument/micro_img/users/siyuan/particle-recognition/tools/infer.py \
python infer_distributed.py \
 --datadir=$INPUT_DIR \
 --output_json_dir="${OUTPUT_DIR}/all_json" \
 --output_vis_dir="${OUTPUT_DIR}/vis" \
 --target_folder=$INPUT_DIR \
 --cur_fold 0

