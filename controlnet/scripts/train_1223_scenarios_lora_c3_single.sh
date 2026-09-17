export MODEL_NAME="/internfs/yiming/huggingface_models/stable-diffusion-xl-base-1.0"
export VAE_PATH="/internfs/yiming/huggingface_models/sdxl-vae-fp16-fix"
export DATA_DIR='/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar/'
export LORA_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0710_img_SD_prompt/sdxl_lora_img_p512/'



export META_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0710_img_SD_prompt/sd_prompt_ebsd.jsonl'

export OUTPUT_DIR="./xl-1223-ebsd-c3-1e-5"
accelerate launch train_controlnet_sdxl_scenarios_lora.py \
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
 --max_train_steps=10000 \
 --checkpointing_steps=5000 \
 --validation_steps=1000000 \
 --train_batch_size=1 \
 --max_grad_norm=1 \
 --lr_warmup_steps=200 \
 --gradient_accumulation_steps=2 \
 --with_lora=$LORA_DIR \
 --metadata_root=$META_DIR


python test_controlnet_sdxl_scenarios_lora_1204.py \
 --lora_model_id=$LORA_DIR \
 --controlnet_name="xl-1223-ebsd-c3-1e-5" \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --nums=100


export META_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0710_img_SD_prompt/sd_prompt_xbygrs.jsonl'

export OUTPUT_DIR="./xl-1223-xbygrs-c3-1e-5"
accelerate launch train_controlnet_sdxl_scenarios_lora.py \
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
 --max_train_steps=10000 \
 --checkpointing_steps=5000 \
 --validation_steps=1000000 \
 --train_batch_size=1 \
 --max_grad_norm=1 \
 --lr_warmup_steps=200 \
 --gradient_accumulation_steps=2 \
 --with_lora=$LORA_DIR \
 --metadata_root=$META_DIR


python test_controlnet_sdxl_scenarios_lora_1204.py \
 --lora_model_id=$LORA_DIR \
 --controlnet_name="xl-1223-xbygrs-c3-1e-5" \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --nums=100

export META_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0710_img_SD_prompt/sd_prompt_hj_yzhjjm.jsonl'

export OUTPUT_DIR="./xl-1223-hj_yzhjjm-c3-1e-5"
accelerate launch train_controlnet_sdxl_scenarios_lora.py \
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
 --max_train_steps=10000 \
 --checkpointing_steps=5000 \
 --validation_steps=1000000 \
 --train_batch_size=1 \
 --max_grad_norm=1 \
 --lr_warmup_steps=200 \
 --gradient_accumulation_steps=2 \
 --with_lora=$LORA_DIR \
 --metadata_root=$META_DIR


python test_controlnet_sdxl_scenarios_lora_1204.py \
 --lora_model_id=$LORA_DIR \
 --controlnet_name="xl-1223-hj_yzhjjm-c3-1e-5" \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --nums=100