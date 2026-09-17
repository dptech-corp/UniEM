export MODEL_NAME="/internfs/yiming/huggingface_models/stable-diffusion-xl-base-1.0"
export VAE_PATH="/internfs/yiming/huggingface_models/sdxl-vae-fp16-fix"
export DATA_DIR='/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar/'
export LORA_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/20260105_lora/sdxl_lora_img_p512_v3_detailed_caption_round2/'



export META_DIR='/instrument/micro_img/users/yiming/dataset/metada/round2_final_detailed.jsonl'

export OUTPUT_DIR="./xl-260314_detailed_v3_round2"
# export NCCL_P2P_LEVEL=NVL
# accelerate_cfg='/root/.cache/huggingface/accelerate/default_config.yaml'
# key='num_processes'
# new_value="2"
# sed -i "s/\($key: *\).*/\1$new_value/" "$accelerate_cfg"
# echo "Update num_processes in $accelerate_cfg"
# accelerate launch --multi_gpu train_controlnet_sdxl_scenarios_lora_1230.py \
accelerate launch train_controlnet_sdxl_scenarios_lora_1230.py \
 --pretrained_model_name_or_path=$MODEL_NAME \
 --pretrained_vae_model_name_or_path=$VAE_PATH \
 --output_dir=$OUTPUT_DIR \
 --train_data_dir=$DATA_DIR \
 --mixed_precision="fp16" \
 --enable_xformers_memory_efficient_attention \
 --gradient_checkpointing \
 --use_8bit_adam \
 --resolution=512 \
 --learning_rate=1e-5 \
 --max_train_steps=20000 \
 --checkpointing_steps=10000 \
 --validation_steps=1000000 \
 --train_batch_size=1 \
 --max_grad_norm=1 \
 --lr_warmup_steps=200 \
 --gradient_accumulation_steps=2 \
 --metadata_root=$META_DIR \
 --with_lora=$LORA_DIR 


python test_controlnet_sdxl_scenarios_lora_1230.py \
 --controlnet_name="xl-260314_detailed_v3_round2" \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --nums=100 \
 --lora_model_id=$LORA_DIR 
