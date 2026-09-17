export MODEL_NAME="/instrument/micro_img/users/wn/checkpoint/FLUX.1-dev"
export INSTANCE_DIR='/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260316/g3_0316uniset_v3.jsonl'
export OUTPUT_DIR="flux_lora_img_p512_v3_detailed_caption_round2"
export NCCL_P2P_LEVEL=NVL
accelerate_cfg='/root/.cache/huggingface/accelerate/default_config.yaml'
key='num_processes'
new_value="2"
sed -i "s/\($key: *\).*/\1$new_value/" "$accelerate_cfg"
echo "Update num_processes in $accelerate_cfg"
accelerate launch train_dreambooth_lora_flux.py \
  --pretrained_model_name_or_path=$MODEL_NAME  \
  --dataset_name=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --mixed_precision="bf16" \
  --instance_prompt="a photo of sks dog" \
  --resolution=512 \
  --train_batch_size=2 \
  --gradient_accumulation_steps=8 \
  --optimizer="prodigy" \
  --learning_rate=1. \
  --lr_scheduler="constant" \
  --lr_warmup_steps=500 \
  --max_train_steps=40000 \
  --checkpointing_steps=10000 \
  --dataloader_num_workers=16 \
  --caption_column='detailed_caption' \
  --image_column='images' \
  --rank=128