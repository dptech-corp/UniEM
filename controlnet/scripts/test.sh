export MODEL_NAME="/vepfs/fs_ckps/wn/checkpoint/sdxl"
export INSTANCE_DIR='/vepfs/fs_users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/lmdb_dataset/filtered_0530/fix_flow_filtered_lmdb_w_prompt'
export OUTPUT_DIR="./xl-test-scenarios"
export NCCL_P2P_LEVEL=NVL
accelerate_cfg='/root/.cache/huggingface/accelerate/default_config.yaml'
key='num_processes'
new_value="1"
sed -i "s/\($key: *\).*/\1$new_value/" "$accelerate_cfg"
echo "Update num_processes in $accelerate_cfg"
accelerate launch --multi_gpu /internfs/yiming/concept_customization/controlnet/train_controlnet_sdxl_wn.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --pretrained_vae_model_name_or_path='/vepfs/fs_ckps/wn/checkpoint/sdxl-vae-fp16-fix' \
  --train_data_dir=$INSTANCE_DIR \
  --dataloader_num_workers=16 \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=8 \
  --max_train_steps=20000 \
  --learning_rate=1e-5 \
  --max_grad_norm=1 \
  --lr_warmup_steps=200 \
  --output_dir=${OUTPUT_DIR} \
  --checkpointing_steps=2000 \
  --mixed_precision='fp16' \
  --quant_flow \
  # --resume_from_checkpoint 'latest'
  # --report_to 'wandb' \
  # --validation_image "/vepfs/fs_users/wn/code/characterization/dataset-generation/dataset/controlnet/img2flow/3flowmaps_benchmark/images_mask/000040.png" \
  # --validation_prompt "convert the flow map to the original image" \
  # --validation_steps=2000 \