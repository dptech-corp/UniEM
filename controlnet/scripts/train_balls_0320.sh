export MODEL_DIR="/internfs/yiming/huggingface_models/stable-diffusion-v1-5"
export OUTPUT_DIR="./balls_patches"
export DATA_DIR="/internfs/yiming/concept_customization/controlnet/datasets_controlnet/balls_loras"

accelerate launch train_controlnet.py \
 --pretrained_model_name_or_path=$MODEL_DIR \
 --output_dir=$OUTPUT_DIR \
 --train_data_dir=$DATA_DIR \
 --resolution=512 \
 --learning_rate=1e-5 \
 --validation_image "./asset/test_cond_image_0.png" "./asset/test_cond_image_1.png" \
 --validation_prompt "A lot of irregular sks spheres of varying sizes, with smooth textures" "A lot of big irregular sks spheres of varying sizes, with rough and granular textures" \
 --train_batch_size=4 \
 --max_train_steps=6000 \
 --checkpointing_steps 1500 