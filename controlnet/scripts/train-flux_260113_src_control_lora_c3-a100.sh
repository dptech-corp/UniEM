export MODEL_NAME="/uniparser/users/wn/ckpt/FLUX.1-dev/"
export DATA_DIR='/uniparser/users/wn/sem_generation/uniem3m/data_v1_all_remove_bar/'
export LORA_DIR='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0710_img_SD_prompt/sdxl_lora_img_p512/'



export META_DIR='/uniparser/users/wn/flux/src_fluxcode_gemini_v3.jsonl'

export OUTPUT_DIR="./flux_model/260113_src_control_lora_c3-a100"

export NCCL_P2P_LEVEL=NVL
accelerate_cfg='/root/.cache/huggingface/accelerate/default_config.yaml'
key='num_processes'
new_value="2"
sed -i "s/\($key: *\).*/\1$new_value/" "$accelerate_cfg"
echo "Update num_processes in $accelerate_cfg"


accelerate launch train_control_lora_flux.py \
 --pretrained_model_name_or_path=$MODEL_NAME \
 --output_dir=$OUTPUT_DIR \
 --mixed_precision="bf16" \
 --rank=64 \
 --use_8bit_adam \
 --resolution=512 \
 --learning_rate=1e-4 \
 --max_train_steps=10000 \
 --checkpointing_steps=6000 \
 --validation_steps=1000000 \
 --train_batch_size=2 \
 --lr_scheduler="constant" \
 --lr_warmup_steps=0 \
 --gradient_accumulation_steps=2 \
 --jsonl_for_train=$META_DIR \
 --seed="0" 
#  --with_lora=$LORA_DIR 
#  --enable_xformers_memory_efficient_attention \
#  --gradient_checkpointing \


export META_DIR='/uniparser/users/wn/flux/sd_prompt_gemini_v3.jsonl'

python test_flux_control_lora_260113.py \
 --flux_name="260113_src_control_lora_c3-a100" \
 --train_data_dir=$DATA_DIR \
 --metadata_root=$META_DIR \
 --nums=100 
#  --lora_model_id=$LORA_DIR 

