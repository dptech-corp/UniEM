export MODEL_NAME="/internfs/yiming/huggingface_models/stable-diffusion-xl-base-1.0"
export VAE_PATH="/internfs/yiming/huggingface_models/sdxl-vae-fp16-fix"
export DATA_DIR='/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar/'



export LORA_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/20260105_lora/sdxl_lora_img_p512_v3_tag_prompt/'
export META_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0710_img_SD_prompt/sd_prompt_gemini_v3.jsonl'

python test_controlnet_with_genmask_260113.py \
 --controlnet_name="xl-260107_v3_gemini_over77_newlora_c3" \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --nums=100 \
 --lora_model_id=$LORA_DIR 


export LORA_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/20260105_lora/sdxl_lora_img_p512_v1_tag_prompt_over77/'
export META_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0710_img_SD_prompt/sd_prompt_gemini_v1.jsonl'

python test_controlnet_with_genmask_260113.py \
 --controlnet_name="xl-260107_v1_gemini_over77_newlora_c3" \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --nums=100 \
 --lora_model_id=$LORA_DIR 

export LORA_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/20260105_lora/sdxl_lora_img_p512_v3_detailed_caption/'

export META_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0710_img_SD_prompt/sd_prompt_gemini_detailed_v3.jsonl'

python test_controlnet_with_genmask_260113.py \
 --controlnet_name="xl-260107_v3_detailed_gemini_over77_newlora_c3" \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --nums=100 \
 --lora_model_id=$LORA_DIR 

export LORA_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/20260105_lora/sdxl_lora_img_p512_v1_detailed_caption_over77/'

export META_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0710_img_SD_prompt/sd_prompt_gemini_detailed_v1.jsonl'
python test_controlnet_with_genmask_260113.py \
 --controlnet_name="xl-260107_v1_detailed_gemini_over77_newlora_c3" \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --nums=100 \
 --lora_model_id=$LORA_DIR 



