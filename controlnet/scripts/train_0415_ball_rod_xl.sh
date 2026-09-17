export MODEL_NAME="/internfs/yiming/huggingface_models/stable-diffusion-xl-base-1.0"
export VAE_PATH="/internfs/yiming/huggingface_models/sdxl-vae-fp16-fix"
export OUTPUT_DIR="./xl-balls-rods5e-5"
export DATA_DIR="/internfs/yiming/concept_customization/controlnet/datasets_controlnet/balls_and_rods_patches"

accelerate launch train_controlnet_sdxl.py \
 --pretrained_model_name_or_path=$MODEL_NAME \
  --pretrained_vae_model_name_or_path=$VAE_PATH \
 --output_dir=$OUTPUT_DIR \
 --train_data_dir=$DATA_DIR \
 --mixed_precision="fp16" \
 --gradient_checkpointing \
 --use_8bit_adam \
 --resolution=512 \
 --crop_size=512 \
 --learning_rate=5e-5 \
 --max_train_steps=10000 \
 --checkpointing_steps 2000 \
 --validation_image "./asset/test_cond_image_0.png" "./asset/test_cond_image_3.png" \
 --validation_prompt "A lot of irregular sks spheres of varying sizes, with smooth textures" "a multitude of sks entangled rods, with thick shapes and rough textures." \
 --validation_steps=100000 \
 --train_batch_size=1 \
 --max_grad_norm=1 \
 --lr_warmup_steps=200 \
 --gradient_accumulation_steps=2 \
 --seed=42 
#  --resume_from_checkpoint="latest"
#  --report_to="wandb" \

python test_controlnet_sdxl.py 