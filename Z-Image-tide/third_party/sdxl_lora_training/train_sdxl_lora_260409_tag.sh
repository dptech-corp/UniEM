export MODEL_NAME="/instrument/micro_img/users/wn/checkpoint/sdxl"
export INSTANCE_DIR='/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/gemini3_generate_caption/交叉线.jsonl'
export OUTPUT_DIR="train_sdxl_lora_260409_tag"
export NCCL_P2P_LEVEL=NVL
accelerate_cfg='/root/.cache/huggingface/accelerate/default_config.yaml'
key='num_processes'
new_value="2"
sed -i "s/\($key: *\).*/\1$new_value/" "$accelerate_cfg"
echo "Update num_processes in $accelerate_cfg"
accelerate launch --multi_gpu train_text_to_image_lora_sdxl.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --pretrained_vae_model_name_or_path='/instrument/micro_img/users/wn/checkpoint/sdxl-vae-fp16-fix' \
  --train_data_dir=$INSTANCE_DIR \
  --dataloader_num_workers=16 \
  --resolution=1024 \
  --crop_size=512 \
  --train_batch_size=4 \
  --gradient_accumulation_steps=8 \
  --max_train_steps=10000 \
  --learning_rate=1e-04 \
  --max_grad_norm=1 \
  --lr_warmup_steps=500 \
  --output_dir=${OUTPUT_DIR} \
  --checkpointing_steps=6000 \
  --mixed_precision='fp16' \
  --train_text_encoder \
  --report_to=tensorboard \
  --caption_column='tag_prompt' \
  --image_column='images' \
  --rank=128 \
