import os
import json
from tqdm import tqdm
import torch
from accelerate import Accelerator
from diffusers import AutoPipelineForText2Image
from torch.utils.data import DataLoader, Dataset
import json, random, cv2
import argparse
from compel import CompelForSDXL
import numpy as np
from PIL import Image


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
    parser.add_argument(
        "--checkpoint_path", type=str,
        default='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/20260105_lora/sdxl_lora_img_p512_v1_detailed_caption_over77/',
        help="loar weights path"
    )
    parser.add_argument(
        "--file_path",
        type=str,
        default='/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/Data_Flywheel/20260105/for_generation/g3_uniset_v1.jsonl',
        help=(
            "--file_path saves the path of each images and prompts"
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

def run(check_num):
    # -------- Load Metadata -------- #
    with open(args.file_path, 'r', encoding='utf-8') as f:
        metadata = [json.loads(line.strip()) for line in f]

    if check_num == 'latest':
        pass
    else:
        checkpoint_path = os.path.join(args.checkpoint_path, f"checkpoint-{check_num}")

    random.seed(42)
    metadata = random.sample(metadata, args.nums) if args.nums < len(metadata) else metadata
    # -------- Initialize Accelerator -------- #
    accelerator = Accelerator(mixed_precision="fp16")

    # -------- Load Pipeline on Each Process -------- #
    pipeline = AutoPipelineForText2Image.from_pretrained(args.pretrained_model_name_or_path, torch_dtype=torch.float16)
    pipeline.load_lora_weights(checkpoint_path, weight_name="pytorch_lora_weights.safetensors")
    pipeline.to(accelerator.device)

    # -------- Parallel DataLoader -------- #
    batch_size = 4
    num_images_per_prompt = 1
    dataset = PromptDataset(metadata)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    dataloader = accelerator.prepare(dataloader)

    # -------- Generation Loop -------- #
    pipeline.set_progress_bar_config(disable=True)
    save_root = os.path.join(args.checkpoint_path, f"res-{check_num}")
    os.makedirs(save_root, exist_ok=True)

    compel = CompelForSDXL(pipeline)

    for batch in tqdm(dataloader, disable=not accelerator.is_local_main_process):
        texts = list(batch['text'])
        conditioning = compel(texts)
        file_names = batch['file_name']
        
        images_batch = pipeline(prompt_embeds=conditioning.embeds, 
                 pooled_prompt_embeds=conditioning.pooled_embeds, num_inference_steps=20, num_images_per_prompt=num_images_per_prompt).images
        for i, file_name in enumerate(file_names):
            ori_img = cv2.imread(file_names[i])
            save_path = os.path.join(save_root, '/'.join(file_name.split('/')[-4:]))
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            ori_img = cv2.resize(ori_img, images_batch[i].size)
            im2 = np.concatenate((ori_img, np.array(images_batch[i])), axis = 1) # 横向拼接
            # for j in range(num_images_per_prompt):
            #     img = images_batch[i * num_images_per_prompt + j]
            #     img.save(save_base.replace('.png', f'_{j}.png'))
            Image.fromarray(im2.astype(np.uint8)).save(save_path)
args = parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"
# check_nums = [1000, 2000, 3000, 4000, 5000]
# check_nums = [6000, 8000, 10000, 5000]
check_nums = [12000]
for item in check_nums:
    run(item)