export MODEL_NAME="/internfs/yiming/huggingface_models/stable-diffusion-xl-base-1.0"
export VAE_PATH="/internfs/yiming/huggingface_models/sdxl-vae-fp16-fix"
export DATA_DIR='/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar/'
export LORA_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0710_img_SD_prompt/sdxl_lora_img_p512/'
export META_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0710_img_SD_prompt/sd_prompt_subset.jsonl'



python test_controlnet_sdxl_scenarios_lora_1204.py \
 --lora_model_id=$LORA_DIR \
 --controlnet_name="xl-1209-drop-maskloss5-c3-5e-5" \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --nums=100



python test_controlnet_sdxl_scenarios_lora_1204.py \
 --lora_model_id=$LORA_DIR \
 --controlnet_name="xl-1209-drop-maskloss5-c3-1e-5" \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --nums=100

python test_controlnet_sdxl_scenarios_lora_1204.py \
 --lora_model_id=$LORA_DIR \
 --controlnet_name="xl-1209-drop-ins-c3-5e-5" \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --nums=100

python test_controlnet_sdxl_scenarios_lora_1204.py \
 --lora_model_id=$LORA_DIR \
 --controlnet_name="xl-1209-drop-ins-c3-1e-5" \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --nums=100

python test_controlnet_sdxl_scenarios_lora_1204.py \
 --lora_model_id=$LORA_DIR \
 --controlnet_name="xl-1209-wolora-ins-c3-5e-5" \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --nums=100

python test_controlnet_sdxl_scenarios_lora_1204.py \
 --lora_model_id=$LORA_DIR \
 --controlnet_name="xl-1209-wolora-ins-c3-1e-5" \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --nums=100