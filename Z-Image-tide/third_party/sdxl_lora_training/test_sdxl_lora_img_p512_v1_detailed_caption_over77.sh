accelerate_cfg='/root/.cache/huggingface/accelerate/default_config.yaml'
key='num_processes'
new_value="1"
sed -i "s/\($key: *\).*/\1$new_value/" "$accelerate_cfg"
echo "Update num_processes in $accelerate_cfg"
accelerate launch --multi_gpu distrubuted_inference.py \
  --checkpoint_path='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/20260317_pretrain_lora/sdxl_lora_img_p512_v3_detailed_caption_round2' \
  --prompt_format='detailed_caption' \
  --file_path='/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260316/g3_0316uniset_v3.jsonl'
