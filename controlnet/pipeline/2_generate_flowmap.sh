# source activate
# conda config --add envs_dirs /internfs/yiming/envs/
# conda activate styleshot
cd /instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/20260113_gen_flowmap/

export NUMS=10000

export FLOWLORA_NAME="sdxl_lora_flowmap_v3_detailed_round2"
export LORA_DIR="/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/20260113_gen_flowmap/${FLOWLORA_NAME}/"
export TRAIN_META_DIR="/instrument/micro_img/users/yiming/dataset/round2_src_v3.jsonl"


export META_DIR="/instrument/micro_img/users/yiming/dataset/metada/round2_final_tag.jsonl"



export OUTPUT_DIR="/instrument/micro_img/users/yiming/pipeline/flowmap_out/${FLOWLORA_NAME}"
# conda run -p /internfs/yiming/envs/styleshot python test_flow_map_yiming.py \
accelerate launch --num_processes=4 test_flow_map_yiming.py \
 --output_path=$OUTPUT_DIR \
 --subset_metadata_root=$META_DIR \
 --train_metadata_root=$TRAIN_META_DIR \
 --lora_model_id=$LORA_DIR \
 --nums=$NUMS