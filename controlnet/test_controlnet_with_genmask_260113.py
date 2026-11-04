from pathlib import Path
from pipeline.paths import image_category, relative_image_path

_COMPONENT_ROOT = Path(__file__).resolve().parent

import torch, os,argparse, random
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import lmdb
import pickle
import cv2
##
from matplotlib.lines import Line2D
from transformers import ViTModel
import re, json
from pypinyin import lazy_pinyin # 您需要先安装这个库: pip install pypinyin
from torchvision import transforms
import xmlrpc
from tqdm import tqdm
import matplotlib.pyplot as pyplot

from diffusers import AutoencoderKL, StableDiffusionXLControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
from diffusers.utils import load_image

from safetensors.torch import load_file
import albumentations as A
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from accelerate import Accelerator
from tqdm import tqdm

##
import re, json, random, cv2
from pypinyin import lazy_pinyin # 您需要先安装这个库: pip install pypinyin
from compel import CompelForSDXL

def load_images_from_directory(root_dir, extensions=('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp')):
    """
    递归获取根目录下所有子目录中的图像文件路径
    
    参数:
        root_dir: 根目录路径
        extensions: 包含的图像文件扩展名元组
        
    返回:
        list: 包含所有图像文件完整路径的列表
    """
    image_paths = []
    
    # 使用os.walk递归遍历目录
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.lower().endswith(extensions):
                # 获取完整路径并添加到列表
                full_path = os.path.join(dirpath, filename)
                image_paths.append(full_path)
    
    return image_paths



def encode_instance_map( instance_map, max_dist_clip=50.0):
        """
        将单通道实例分割图转换为三通道 ControlNet 编码图。

        Args:
            instance_map (np.array): 输入的二维整数数组 (H, W)，0表示背景，其他整数表示实例ID。
                                    ID可以是任意整数，无需连续。
            max_dist_clip (float): 距离归一化的截断阈值。超过这个距离像素值的设为255。
                                根据颗粒大小调整，通常设为颗粒平均半径的一半或三分之一。
                                如果不希望截断，设为 None。

        Returns:
            np.array: 三通道图像 (H, W, 3)，格式为 RGB (uint8)。
                    Channel R: Distance Map (距离变换)
                    Channel G: Binary Mask (二值掩码)
                    Channel B: Boundary Map (边界图)
        """

        # 确保输入是 int 类型
        instance_map = instance_map.astype(np.int32)
        H, W = instance_map.shape

        # ===============================
        # 1. 生成 G 通道: Binary Mask
        # ===============================
        # 所有非0区域即为前景
        binary_mask = (instance_map > 0).astype(np.uint8) * 255

        # ===============================
        # 2. 生成 B 通道: Boundary Map
        # ===============================
        # 使用形态学梯度处理 ID 图，可以一次性找到所有实例之间的边界
        # 即使 ID 是 1 和 100 紧挨着，数值跃变也会被检测到
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

        # 膨胀和腐蚀处理。为了防止ID数值溢出影响计算，先转float或保持int32
        # 这里巧妙利用：边界处的像素，在膨胀后取邻域最大ID，腐蚀后取邻域最小ID
        # 只要 dilated != eroded，说明该像素处于数值变化的边缘
        dilated = cv2.dilate(instance_map.astype(np.float32), kernel)
        eroded = cv2.erode(instance_map.astype(np.float32), kernel)

        # 只要膨胀和腐蚀结果不同，就是边界 (包含了实例内部边界和外部轮廓)
        boundary = np.abs(dilated - eroded) > 0
        boundary_map = boundary.astype(np.uint8) * 255

        # ===============================
        # 3. 生成 R 通道: Distance Map
        # ===============================
        # 关键技巧：在计算距离之前，先用 boundary_map 把 binary_mask "切开"
        # 这样紧挨着的颗粒之间会有一条 0 值缝隙，distance transform 就不会把它们算成一个物体
        separated_mask = binary_mask.copy()

        # 将边界处设为背景 (0)，从而物理隔离粘连颗粒
        separated_mask[boundary_map > 0] = 0

        # 计算距离变换 (L2 Norm)
        dist_map = cv2.distanceTransform(separated_mask, cv2.DIST_L2, 5)

        # 归一化逻辑
        if max_dist_clip is not None:
            # 截断式归一化：让中心区域迅速达到255，增加对比度
            dist_norm = np.clip(dist_map / max_dist_clip, 0, 1) * 255
        else:
            # 全局最大值归一化：最大颗粒中心为255
            mx = dist_map.max()
            if mx > 0:
                dist_norm = (dist_map / mx) * 255
            else:
                dist_norm = dist_map

        dist_map_uint8 = dist_norm.astype(np.uint8)

        combined_img = np.dstack((dist_map_uint8, binary_mask, boundary_map))

        return combined_img

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=str(_COMPONENT_ROOT / "weights/sdxl-base"),
        help="pretrained model path",
    )
    parser.add_argument(
        "--lora_model_id", type=str,
        default=None,
        # default='/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0710_img_SD_prompt/sdxl_lora_img_p512/',
        help="ziplora path"
    )
    parser.add_argument(
        "--controlnet_path", type=str,
        default=str(_COMPONENT_ROOT / "weights/sdxl-controlnet-sem"),
        help="controlnet base path"
    )
    parser.add_argument(
        "--controlnet_name", type=str,
        default='controlnet',
        help="controlnet name"
    )
    parser.add_argument(
        "--metadata_root",
        type=str,
        required=True,
        help=(
            "--train_data_dir save the root dir of dataset, and --metadata_root saves the relative path of each images and prompts"
        ),
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default='',
        help=(
            "A folder containing the training data. Folder contents must follow the structure described in"
            " https://huggingface.co/docs/datasets/image_dataset#imagefolder. In particular, a `metadata.jsonl` file"
            " must exist to provide the captions for the images. Ignored if `dataset_name` is specified."
        ),
    )
    parser.add_argument(
        "--input_path",
        type=str,
        default=str(_COMPONENT_ROOT / "outputs/flowmap"),
        help=(
            "A folder containing the training data. Folder contents must follow the structure described in"
            " https://huggingface.co/docs/datasets/image_dataset#imagefolder. In particular, a `metadata.jsonl` file"
            " must exist to provide the captions for the images. Ignored if `dataset_name` is specified."
        ),
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=str(_COMPONENT_ROOT / "outputs/controlnet"),
    )
    parser.add_argument(
        "--multi_condition",
        default=False,
        action="store_true",
        help="Flag to use multi_condition (distance map, mask map, edge map), if not, only use flow map as condition",
    )
    parser.add_argument(
        "--nums",
        type=int,
        default=100,
        help=("The nums of generated images."),
    )
    parser.add_argument("--pretrained_vae_model_name_or_path", default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    return parser.parse_args()

def json_to_mask(file_path):
    '''
    json_path = json_path.replace('/img/','/json/').replace('.png','.json').replace('.jpg','.json')
    gt_mask = json_to_mask(json_path)
    '''
    with open(file_path, "r", encoding='utf-8') as f:
        labelme_data = json.load(f)
    # Assuming we know the image dimensions, or they are provided in the JSON file
    mask = np.zeros(
        (labelme_data["imageHeight"], labelme_data["imageWidth"]), dtype=np.int32)
    # 绘制标注
    instance_id = 1
    for i, shape in enumerate(labelme_data["shapes"]):
        temp_mask = np.zeros_like(mask)
        points = shape["points"]
        if shape["shape_type"] == "polygon" and len(points)>2:
            cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], color=instance_id)
            instance_id += 1

    return mask

# -------- Dataset -------- #
class JsonPromptDataset(Dataset):
    def __init__(self, sub_list):
        self.metadata = sub_list
        self.image_transforms = self.get_training_augmentation()
        self.only_resize_scenarios = ['s_单个纳米碳管', '雄蕊细胞']
    def __len__(self):
        return len(self.metadata)

    def get_training_augmentation(self):
        train_transform = [
            A.PadIfNeeded(min_height=512, min_width=512, border_mode = cv2.BORDER_CONSTANT, value = [0,0,0], mask_value=[0,0,0,2, 127, 127] if args.multi_condition else [0,0,0]),
            A.CropNonEmptyMaskIfExists(width=512, height=512,p=1),

        ]
        return A.Compose(train_transform)
        
    def __getitem__(self, idx):
        item = self.metadata[idx]

        json_name = item["file_name"]
        instance_gt = json_to_mask(json_name)
        image = np.zeros_like(instance_gt)
        instance_num = instance_gt.max()
        cls = image_category(os.path.relpath(json_name, args.input_path))
        h,w = image.shape[0], image.shape[1]
        if cls in self.only_resize_scenarios:
            scale = 512 / min(h, w)
            new_w = round(w * scale)
            new_h = round(h * scale)
            # image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            # flow_gt = cv2.resize(flow_gt, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            instance_gt = cv2.resize(instance_gt, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            h, w = new_h, new_w  # 更新高度和宽度
        
        # Small demo images must still provide a full 512x512 crop.
        if h < 512 or w < 512:
            instance_gt = cv2.copyMakeBorder(instance_gt, 0, max(0, 512-h), 0, max(0, 512-w), cv2.BORDER_CONSTANT, value=0)
            h, w = instance_gt.shape
        instance_img = encode_instance_map(instance_gt)

        crop_w, crop_h = 512, 512
    
        # 计算随机裁剪的起始坐标
        # 确保不会超出图像边界
        max_x = w - crop_w
        max_y = h - crop_h
        
        left = random.randint(0, max_x)
        top = random.randint(0, max_y)
        right = left + crop_w
        bottom = top + crop_h
        c_img = instance_img[top:bottom,left:right,:]

        # image = np.zeros_like(c_img)

        c_img_t = transforms.ToTensor()(c_img)

        return {
            'text': item['text'],
            'src_name': item['src_name'],
            'c_img_t': c_img_t,
            'crop_h': top,
            'crop_w':left,
            # 'image': image,
            # 'flow_gt': flow_gt,
            'file_name': item['file_name']
        }



def run(check_num):

    # -------- Initialize Accelerator -------- #
    accelerator = Accelerator(mixed_precision="fp16")

    base_model_path = args.pretrained_model_name_or_path
    if check_num == 'latest':
        controlnet_path = os.path.join(args.controlnet_path, args.controlnet_name)
    else:
        controlnet_path = os.path.join(args.controlnet_path, args.controlnet_name, f"checkpoint-{check_num}/controlnet")

    controlnet = ControlNetModel.from_pretrained(controlnet_path, torch_dtype=torch.float16)
    pipeline_options = {"controlnet": controlnet, "torch_dtype": torch.float16}
    if args.pretrained_vae_model_name_or_path:
        pipeline_options["vae"] = AutoencoderKL.from_pretrained(
            args.pretrained_vae_model_name_or_path, torch_dtype=torch.float16
        )
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(base_model_path, **pipeline_options)

    # speed up diffusion process with faster scheduler and memory optimization
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    # remove following line if xformers is not installed or when using Torch 2.0.

    # args.lora_model_id = '/internfs/yiming/concept_customization/noise_opti/dp-loras/img-lora-sdxl-balls-rods5e-5'
    if args.lora_model_id is not None:
        pipe.load_lora_weights(args.lora_model_id)
    pipe.to(device=accelerator.device, dtype=torch.float16)

    # text_encoders = [pipe.text_encoder, pipe.text_encoder_2]
    # tokenizers = [pipe.tokenizer, pipe.tokenizer_2]

    # embedding_path = os.path.join(args.lora_model_id, f"{args.lora_model_id.split('/')[-1]}_emb.safetensors")
    # if os.path.exists(embedding_path):
    #     state_dict = load_file(embedding_path)
    #     # load embeddings of text_encoder 1 (CLIP ViT-L/14)
    #     pipe.load_textual_inversion(state_dict["clip_l"], token=["<R>"], text_encoder=pipe.text_encoder, tokenizer=pipe.tokenizer)
    #     # load embeddings of text_encoder 2 (CLIP ViT-G/14)
    #     pipe.load_textual_inversion(state_dict["clip_g"], token=["<R>"], text_encoder=pipe.text_encoder_2, tokenizer=pipe.tokenizer_2)


    pipe.enable_xformers_memory_efficient_attention()
    # memory optimization.
    # pipe.enable_model_cpu_offload()


    

    batch_size = args.batch_size
    num_images_per_prompt = 1

    dataset = JsonPromptDataset(dataset_list)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    dataloader = accelerator.prepare(dataloader)


    out_path = os.path.join(args.output_path, f'{args.controlnet_name}-{check_num}/')
    os.makedirs(out_path, exist_ok=True)

    compel = CompelForSDXL(pipe)
    iters = int(np.ceil(args.nums/len(dataset_list)))
    
    pipe.set_progress_bar_config(disable=True)

    res_jsondata = []
    for ite in range(iters):
        for batch in tqdm(dataloader, disable=not accelerator.is_local_main_process):
            texts = list(batch['text'])
            c_img_t = batch['c_img_t']
            
            conditioning = compel(texts)
            # flow_gt = batch['flow_gt']
            file_names = batch['file_name']
            src_names = batch['src_name']
            # image = batch['image'].cpu().numpy()
            c_img = c_img_t.cpu().numpy()*255
            c_img = np.transpose(c_img, (0,2,3,1))
            # print(c_img.shape)

            images_batch = pipe(prompt_embeds=conditioning.embeds, 
                        pooled_prompt_embeds=conditioning.pooled_embeds, num_inference_steps=20, image=c_img_t).images
            for i, img_name in enumerate(file_names):
                name = os.path.join(out_path, os.path.relpath(img_name, args.input_path))
                
                im2 = np.concatenate((cv2.cvtColor(c_img[i, :,:,-3:], cv2.COLOR_RGB2BGR), np.array(images_batch[i])), axis = 1) # 横向拼接
                os.makedirs(os.path.dirname(name), exist_ok=True)
                # 生成图片
                print(c_img[i, :,:,-3:].shape, np.array(images_batch[i]).shape,im2.shape, name)
                Image.fromarray(im2.astype(np.uint8)).save(name.replace('.json','_' + str(ite) + '.png'))

                cur_json = {'file_name': name.replace('.json','_' + str(ite) + '.png'),
                        'text': texts[i],
                        'src_name':src_names[i],
                        'crop_h': batch['crop_h'][i].cpu().numpy().item(),
                        'crop_w':batch['crop_w'][i].cpu().numpy().item(),
                          }
                res_jsondata.append(cur_json)
            # break
    accelerator.wait_for_everyone()

    # 1. 获取当前进程的编号 (rank)
    rank = accelerator.process_index 

    # 2. 每个进程保存自己的部分数据（文件名加入 rank 标识）
    temp_json_path = os.path.join(args.output_path, f'temp_metadata_{rank}.jsonl')
    with open(temp_json_path, 'w') as f:
        for entry in res_jsondata:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    # 3. 等待所有进程写完
    accelerator.wait_for_everyone()

    # 4. 仅在主进程中进行合并
    if accelerator.is_main_process:
        final_metadata_path = os.path.join(args.output_path, f'{args.controlnet_name}-{check_num}-metadata.jsonl')
        all_entries = []
        
        # 去重（可选）：如果 dataloader 有 padding，可以通过 file_name 去重
        seen = set()
        # 遍历所有进程产生的临时文件
        for i in range(accelerator.num_processes):
            temp_path = os.path.join(args.output_path, f'temp_metadata_{i}.jsonl')
            if os.path.exists(temp_path):
                with open(temp_path, 'r') as f:
                    for line in f:
                        entry = json.loads(line)
                        if entry['file_name'] not in seen:
                            all_entries.append(entry)
                            seen.add(entry['file_name'])

                os.remove(temp_path)  # 合并后删除临时文件

        # 写入最终的合并文件
        with open(final_metadata_path, 'w') as f:
            for entry in all_entries:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        
        print(f"合并完成！总条数: {len(all_entries)}")



args = parse_args()
if args.nums < 1 or args.batch_size < 1:
    raise ValueError("--nums and --batch_size must be positive.")
device = "cuda" if torch.cuda.is_available() else "cpu"

data_root = args.train_data_dir

metadata_root = args.metadata_root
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

gen_flow_root = args.input_path
gen_flow_path = sorted(load_images_from_directory(gen_flow_root, extensions=('.json',)))

dataset_list = []
for flow_json in gen_flow_path:
    # ins_mask = json_to_mask(flow_json)
    cls_name = image_category(os.path.relpath(flow_json, args.input_path))
    if cls_name in scenarios.keys():
        tmp = {}
        idx = random.randint(0, len(prompt_scenarios[cls_name])-1)
        text = prompt_scenarios[cls_name][idx]
        tmp["file_name"] = flow_json
        tmp["text"] = text
        tmp["src_name"] = scenarios[cls_name][idx]

        dataset_list.append(tmp)

print(f'total length: {len(gen_flow_path)}, in subset nums: {len(dataset_list)}')



if not dataset_list:
    raise ValueError("No conditioning JSONs match the metadata categories. Run step 2 and check INPUT_DIR / DATA_DIR.")

check_nums = ['latest']
for item in check_nums:
    run(item)


