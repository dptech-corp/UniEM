export MODEL_NAME="/internfs/yiming/huggingface_models/stable-diffusion-xl-base-1.0"
export VAE_PATH="/internfs/yiming/huggingface_models/sdxl-vae-fp16-fix"

export DATA_DIR='/vepfs/fs_users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/lmdb_dataset/filtered_0530/fix_flow_filtered_lmdb_w_prompt/'


export OUTPUT_DIR="./xl-scenarios-tokens5e-6"
accelerate launch train_controlnet_sdxl_scenarios_tokens.py \
 --pretrained_model_name_or_path=$MODEL_NAME \
 --pretrained_vae_model_name_or_path=$VAE_PATH \
 --output_dir=$OUTPUT_DIR \
 --train_data_dir=$DATA_DIR \
 --gradient_checkpointing \
 --use_8bit_adam \
 --resolution=512 \
 --learning_rate=1e-5 \
 --max_train_steps=20000 \
 --checkpointing_steps=4000 \
 --validation_steps=1000000 \
 --train_batch_size=4 \
 --max_grad_norm=1 \
 --lr_warmup_steps=200 \
 --gradient_accumulation_steps=2 \
 --quant_flow \
 --train_word_embed \
 --text_encoder_lr=5e-6
#  --mixed_precision="fp16" \

export OUTPUT_DIR="./xl-scenarios-tokens1e-6"
accelerate launch train_controlnet_sdxl_scenarios_tokens.py \
 --pretrained_model_name_or_path=$MODEL_NAME \
 --pretrained_vae_model_name_or_path=$VAE_PATH \
 --output_dir=$OUTPUT_DIR \
 --train_data_dir=$DATA_DIR \
 --gradient_checkpointing \
 --use_8bit_adam \
 --resolution=512 \
 --learning_rate=1e-5 \
 --max_train_steps=20000 \
 --checkpointing_steps=4000 \
 --validation_steps=1000000 \
 --train_batch_size=4 \
 --max_grad_norm=1 \
 --lr_warmup_steps=200 \
 --gradient_accumulation_steps=2 \
 --quant_flow \
 --train_word_embed \
 --text_encoder_lr=1e-6
#  --mixed_precision="fp16" \
#  --seed=42
#  --enable_xformers_memory_efficient_attention \
#  --validation_image "./asset/test_cond_image_0.png" "./asset/test_cond_image_3.png" \
#  --validation_prompt "A lot of irregular sks spheres of varying sizes, with smooth textures" "a multitude of sks entangled rods, with thick shapes and rough textures." \
#  --crop_size=512 \
#  --resume_from_checkpoint="latest"
#  --report_to="wandb" \

# python test_controlnet_sdxl.py 
# source activate
# conda config --add envs_dirs /internfs/yiming/envs/
# conda activate styleshot
# cd /internfs/yiming/concept_customization/controlnet
# sh ./scripts/train_0605_scenarios.sh