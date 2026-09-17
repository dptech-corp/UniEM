# source activate
# conda config --add envs_dirs /internfs/yiming/envs/
# conda activate styleshot
cd /instrument/micro_img/users/yiming/controlnet

export NUMS=10000

# export INPUT_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0617_multisub_cus-prompt/sdxl_lora_flow_map_p512/final_iter_flow'

export FLOWLORA_NAME="sdxl_lora_flowmap_v3_detailed_round2"
export INPUT_DIR="/instrument/micro_img/users/yiming/pipeline/flowmap_out/${FLOWLORA_NAME}"

export MODEL_NAME="/internfs/yiming/huggingface_models/stable-diffusion-xl-base-1.0"
export VAE_PATH="/internfs/yiming/huggingface_models/sdxl-vae-fp16-fix"
export DATA_DIR='/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar/'







export CONTROLNET_NAME="xl-260314_detailed_v3_round2"
export LORA_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/20260105_lora/sdxl_lora_img_p512_v3_detailed_caption_round2/'
export META_DIR='/instrument/micro_img/users/yiming/dataset/metada/round2_final_detailed.jsonl'

export OUTPUT_DIR="/instrument/micro_img/users/yiming/pipeline/controlnet_out/${CONTROLNET_NAME}"
accelerate launch --num_processes=4 test_controlnet_with_genmask_260113.py \
 --controlnet_name=$CONTROLNET_NAME \
 --input_path=$INPUT_DIR \
 --output_path=$OUTPUT_DIR \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --lora_model_id=$LORA_DIR \
 --nums=$NUMS






export CONTROLNET_NAME="xl-260314_tag_v3_round2"
export LORA_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/20260105_lora/sdxl_lora_img_p512_v3_tag_prompt_round2/'
export META_DIR='/instrument/micro_img/users/yiming/dataset/metada/round2_final_tag.jsonl'

export OUTPUT_DIR="/instrument/micro_img/users/yiming/pipeline/controlnet_out/${CONTROLNET_NAME}"
accelerate launch --num_processes=4 test_controlnet_with_genmask_260113.py \
 --controlnet_name=$CONTROLNET_NAME \
 --input_path=$INPUT_DIR \
 --output_path=$OUTPUT_DIR \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --lora_model_id=$LORA_DIR \
 --nums=$NUMS


