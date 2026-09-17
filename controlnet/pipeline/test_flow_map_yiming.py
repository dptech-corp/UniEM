import numpy as np
import matplotlib.pyplot as plt
import cv2
from diffusers import DiffusionPipeline, AutoPipelineForText2Image, DPMSolverMultistepScheduler
import csv
import torch
from accelerate import Accelerator
import os
import json
from PIL import Image
import random
import re
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset

import argparse
import numpy as np
from PIL import Image
from compel import CompelForSDXL

def file_list(path):
    """
    遍历生成path下所有文件的绝对路径
    """
    abspath = []
    for filepath,dirnames,filenames in os.walk(path):
        for filename in filenames:
            abspath.append(os.path.join(filepath, filename))
    return abspath

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default="/instrument/micro_img/users/wn/checkpoint/sdxl",
        help="pretrained model path",
    )
    parser.add_argument(
        "--prompt_format",
        type=str,
        default="detailed_caption",
        help="detailed_caption or tag_prompt",
    )
    parser.add_argument('--output_path', type=str, default="./outputs")
    parser.add_argument(
        "--lora_model_id", type=str,
        default='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/20260113_gen_flowmap/sdxl_lora_flowmap_p512_v1_detailed_caption/',
        help="ziplora path"
    )
    parser.add_argument(
        "--subset_metadata_root",
        type=str,
        default="/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0710_img_SD_prompt/sd_prompt_gemini_v3.jsonl",
        help=(
            "--metadata_root saves the relative path of each images and prompts"
        ),
    )
    parser.add_argument(
        "--train_metadata_root",
        type=str,
        default='/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260105/for_generation/baseline/g3_flowmap_uniset_v1.jsonl',
        help=(
            "--metadata_root saves the relative path of each images and prompts"
        ),
    )
    parser.add_argument(
        "--nums",
        type=int,
        default=100,
        help=("The nums of generated images."),
    )
    return parser.parse_args()


# -------- Dataset -------- #
class PromptDataset(Dataset):
    def __init__(self, metadata):
        self.metadata = metadata

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        item = self.metadata[idx]
        if args.prompt_format == 'detailed_caption':
            return {
                'text': item['detailed_caption'],
                'file_name': item['images']
            }
        else:
            return {
                'text': item['tag_prompt'],
                'file_name': item['images']
            }
args = parse_args()
#### 收集正式subset的相关信息
metadata_root = args.subset_metadata_root
metadata = []
with open(metadata_root, 'r') as f:
    for line in f:
        metadata.append(json.loads(line))

gt_names = []
gt_prompts = []
gen_names = []
scenarios = {}
prompt_scenarios = {}
for item in metadata:
    name = item["file_name"]
    prompt = item["text"]
    gt_names.append(name)
    gt_prompts.append(prompt)
    # gen_names.append([name.replace(".png",f"_{i}.png").replace(gt_root, gen_root) for i in range(1)])

    cls = name.split('/')[0]
    if cls not in scenarios.keys():
        scenarios[cls] = []
        prompt_scenarios[cls] = []
    scenarios[cls].append(name)
    prompt_scenarios[cls].append(prompt)

#### 从当前prompt中随机采样
prompt_soup = []
with open(args.train_metadata_root, 'r', encoding='utf-8') as f:
    for line in f:
        data = json.loads(line.strip())
        cls_name = data['images'].split('data_v1_all_remove_bar/')[-1].split('/')[0]
        if cls_name in scenarios.keys():
            # tmp = {}
            # tmp['file_name'] = data['file_name']
            # tmp['text'] = data['text_detail_prompt']
            prompt_soup.append(data)
####

# -------- Initialize Accelerator -------- #
accelerator = Accelerator(mixed_precision="fp16")

check_num = 10000
batch_size = 6
dataset = PromptDataset(prompt_soup)

num_images_per_prompt = int(np.ceil(args.nums / len(prompt_soup)))
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
dataloader = accelerator.prepare(dataloader)



pipeline = AutoPipelineForText2Image.from_pretrained(args.pretrained_model_name_or_path,torch_dtype=torch.float16).to("cuda")
pipeline.to(accelerator.device)
########################
# checkpoint_path = args.lora_model_id
checkpoint_path = os.path.join(args.lora_model_id, f"checkpoint-{check_num}") if check_num == 'latest' else args.lora_model_id
# save_path = os.path.join(checkpoint_path, 'final_iter_vis')

save_root = args.output_path
########################
pipeline.load_lora_weights(checkpoint_path, weight_name="pytorch_lora_weights.safetensors")
# pipeline.scheduler = DPMSolverMultistepScheduler.from_config(pipeline.scheduler.config)
os.makedirs(save_root, exist_ok=True)

compel = CompelForSDXL(pipeline)
# -------- Generation Loop -------- #
pipeline.set_progress_bar_config(disable=True)
with torch.no_grad():
    for batch in tqdm(dataloader, disable=not accelerator.is_local_main_process):
        texts = batch['text']
        file_names = batch['file_name']
        conditioning = compel(texts)
        images_batch = pipeline(prompt_embeds=conditioning.embeds, 
                        pooled_prompt_embeds=conditioning.pooled_embeds, num_inference_steps=25,
                        num_images_per_prompt=num_images_per_prompt).images
        
        for i, file_name in enumerate(file_names):
                save_path = os.path.join(save_root, '/'.join(file_name.split('/')[-4:]))
                print(save_path)
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                for j in range(num_images_per_prompt):
                    img = images_batch[i * num_images_per_prompt + j]
                    img.save(save_path.replace('.png', f'_{j}.png'))



