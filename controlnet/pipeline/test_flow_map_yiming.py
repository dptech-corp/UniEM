import numpy as np
import matplotlib.pyplot as plt
import cv2
from diffusers import AutoencoderKL, DiffusionPipeline, AutoPipelineForText2Image, DPMSolverMultistepScheduler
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
from pathlib import Path
from paths import image_category, relative_image_path

_COMPONENT_ROOT = Path(__file__).resolve().parents[1]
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
        default=str(_COMPONENT_ROOT / "weights/sdxl-base"),
        help="pretrained model path",
    )
    parser.add_argument(
        "--prompt_format",
        type=str,
        default="text",
        help="JSONL prompt field (default: text)",
    )
    parser.add_argument('--output_path', type=str, default="./outputs")
    parser.add_argument(
        "--lora_model_id", type=str,
        default=str(_COMPONENT_ROOT / "weights/sdxl-controlnet-sem/lora_flowmap"),
        help="ziplora path"
    )
    parser.add_argument(
        "--subset_metadata_root",
        type=str,
        required=True,
        help=(
            "--metadata_root saves the relative path of each images and prompts"
        ),
    )
    parser.add_argument(
        "--train_metadata_root",
        type=str,
        default=None,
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
    parser.add_argument("--pretrained_vae_model_name_or_path", default=None)
    parser.add_argument("--train_data_dir", default="", help="Root for absolute metadata image paths.")
    parser.add_argument("--batch_size", type=int, default=1)
    return parser.parse_args()


# -------- Dataset -------- #
class PromptDataset(Dataset):
    def __init__(self, metadata):
        self.metadata = metadata

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        item = self.metadata[idx]
        return {"text": item["text"], "file_name": item["file_name"]}

args = parse_args()
if args.nums < 1 or args.batch_size < 1:
    raise ValueError("--nums and --batch_size must be positive.")
#### 收集正式subset的相关信息
metadata_root = args.subset_metadata_root
metadata = []
with open(metadata_root, 'r') as f:
    for line in f:
        if line.strip():
            metadata.append(json.loads(line))

gt_names = []
gt_prompts = []
gen_names = []
scenarios = {}
prompt_scenarios = {}
for item in metadata:
    name = relative_image_path(item["file_name"], args.train_data_dir)
    prompt = item["text"]
    gt_names.append(name)
    gt_prompts.append(prompt)
    # gen_names.append([name.replace(".png",f"_{i}.png").replace(gt_root, gen_root) for i in range(1)])

    cls = image_category(name)
    if cls not in scenarios.keys():
        scenarios[cls] = []
        prompt_scenarios[cls] = []
    scenarios[cls].append(name)
    prompt_scenarios[cls].append(prompt)

#### 从当前prompt中随机采样
prompt_soup = []
with open(args.train_metadata_root or args.subset_metadata_root, 'r', encoding='utf-8') as f:
    for line in f:
        if not line.strip():
            continue
        data = json.loads(line)
        name = relative_image_path(data.get('images') or data['file_name'], args.train_data_dir)
        if image_category(name) in scenarios:
            prompt = data.get(args.prompt_format) or data.get('text')
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Missing prompt field {} (or text) for {}".format(args.prompt_format, name))
            prompt_soup.append({'file_name': name, 'text': prompt})
if not prompt_soup:
    raise ValueError("No prompts match the target metadata categories; check DATA_DIR and metadata paths.")
####

# -------- Initialize Accelerator -------- #
accelerator = Accelerator(mixed_precision="fp16")

check_num = 10000
batch_size = args.batch_size
dataset = PromptDataset(prompt_soup)

num_images_per_prompt = int(np.ceil(args.nums / len(prompt_soup)))
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
dataloader = accelerator.prepare(dataloader)



pipeline_options = {"torch_dtype": torch.float16}
if args.pretrained_vae_model_name_or_path:
    pipeline_options["vae"] = AutoencoderKL.from_pretrained(
        args.pretrained_vae_model_name_or_path, torch_dtype=torch.float16
    )
pipeline = AutoPipelineForText2Image.from_pretrained(args.pretrained_model_name_or_path, **pipeline_options)
pipeline.to(accelerator.device)
########################
# checkpoint_path = args.lora_model_id
checkpoint_path = args.lora_model_id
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
                save_path = os.path.join(save_root, file_name)
                print(save_path)
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                for j in range(num_images_per_prompt):
                    img = images_batch[i * num_images_per_prompt + j]
                    img.save(str(Path(save_path).with_name(Path(save_path).stem + f"_{j}.png")))



