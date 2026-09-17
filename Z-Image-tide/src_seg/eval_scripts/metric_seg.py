import torch, os,argparse, random
import numpy as np
from PIL import Image
import cv2
##
# from transformers import ViTModel
import re, json
from torchvision import transforms
import xmlrpc
from tqdm import tqdm

from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from accelerate import Accelerator
from tqdm import tqdm
import albumentations as A
from torchvision import transforms

##
import re, json, random, cv2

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
    
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--controlnet_name", type=str,
        default='xl-260107_v3_gemini_over77_newlora_c3',
        help="controlnet name"
    )
    
    parser.add_argument(
        "--controlnet_base", type=str,
        default='/instrument/micro_img/users/yiming/pipeline/controlnet_out/',
        help="controlnet base path"
    )
    parser.add_argument(
        "--flowlora_name", type=str,
        default='sdxl_lora_flowmap_p512_v1_detailed_caption',
        help="flowlora name"
    )
    parser.add_argument(
        "--flowlora_base", type=str,
        default='/instrument/micro_img/users/yiming/pipeline/flowmap_out/',
        help="flowlora base path"
    )
    parser.add_argument(
        "--metadata_root",
        type=str,
        default="/instrument/micro_img/users/wn/code/characterization/dataset-generation/diffusers-exp/flow_map/flow_lora/exp_results/0710_img_SD_prompt/sd_prompt_gemini_v3.jsonl",
        help=(
            "--train_data_dir save the root dir of dataset, and --metadata_root saves the relative path of each images and prompts"
        ),
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default='/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar/',
        help=(
            "A folder containing the training data. Folder contents must follow the structure described in"
            " https://huggingface.co/docs/datasets/image_dataset#imagefolder. In particular, a `metadata.jsonl` file"
            " must exist to provide the captions for the images. Ignored if `dataset_name` is specified."
        ),
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default='/instrument/micro_img/users/yiming/pipeline/6_metric_out',
    )
    parser.add_argument(
        "--nums",
        type=int,
        default=10000,
        help=("The nums of generated images."),
    )

    return parser.parse_args()

args = parse_args()

# -------- Initialize Accelerator -------- #
accelerator = Accelerator(mixed_precision="fp16")


#### 收集正式subset的相关信息
metadata_root = args.metadata_root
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

check_num = 'latest'
cn_metadata_root = os.path.join(args.controlnet_base, args.controlnet_name,  f'{args.controlnet_name}-{check_num}-metadata.jsonl')
cn_metadata = []
with open(cn_metadata_root, 'r') as f:
    for line in f:
        cn_metadata.append(json.loads(line))


gen_img_root = os.path.join(args.controlnet_base, args.controlnet_name, args.controlnet_name+'-latest')
gen_json_path = load_images_from_directory(gen_img_root, extensions='.json')

cn_root = os.path.join(args.controlnet_base, args.controlnet_name,  f'{args.controlnet_name}-{check_num}')
flow_map_root = os.path.join(args.flowlora_base, args.flowlora_name)

segmentation_lists = []
for cn_item in cn_metadata:
    json_name = cn_item['file_name'].replace('.png','.json')
    if json_name not in gen_json_path:
        print(json_name, "is not segmented!!!!")
    else:
        tmp = {}
        tmp['file_name'] = cn_item['file_name']
        tmp['gt_json'] = json_name[:-7].replace(cn_root, flow_map_root) + '.json'
        tmp['pred_json'] = json_name
        segmentation_lists.append(tmp)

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
    for i, shape in enumerate(labelme_data["shapes"]):
        temp_mask = np.zeros_like(mask)
        points = shape["points"]
        if shape["shape_type"] == "polygon" and len(points)>2:
            cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], color=255)

    return mask


# -------- Dataset -------- #
class JsonMaskDataset(Dataset):
    def __init__(self, sub_list):
        self.metadata = sub_list
        self.transforms = self.get_transfroms()
    def __len__(self):
        return len(self.metadata)

    def get_transfroms(self):
        # DINO Transforms
        T = transforms.Compose([
            transforms.ToTensor(),
        ])
        return T

    def __getitem__(self, idx):
        item = self.metadata[idx]

        # gt_json_mask = json_to_mask(item['gt_json'])
        # gt_mask = self.transforms(Image.fromarray(gt_json_mask))
        
        gen_name = item["file_name"]
        gen_image = cv2.imread(gen_name)
        gt_mask = gen_image[:,:512,:].mean(2)
        gt_mask = self.transforms(Image.fromarray(gt_mask))


        pred_json_mask = json_to_mask(item['pred_json'])
        pred_mask = self.transforms(Image.fromarray(pred_json_mask))
        
        
        


        return {
            'gt_mask': gt_mask,
            'pred_mask': pred_mask,
            'file_name': item['file_name']
        }

batch_size=32
dataset = JsonMaskDataset(segmentation_lists)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
dataloader = accelerator.prepare(dataloader)


def calculate_torch_iou_dice(mask_gt, mask_pred, smooth=1e-7):
    """
    使用 PyTorch 计算 IoU 和 DICE 系数
    支持输入为 numpy 数组或 torch.Tensor
    
    :param mask_gt: 真实标签掩码, 形状为 (H, W) 或 (B, H, W)
    :param mask_pred: 预测标签掩码, 形状为 (H, W) 或 (B, H, W)
    :param smooth: 平滑因子，防止分母为 0
    :return: iou, dice (如果输入带 Batch 维度，则返回每个样本的平均值)
    """
    # 1. 确保输入是 Tensor 且在同一设备上
    if not isinstance(mask_gt, torch.Tensor):
        mask_gt = torch.from_numpy(mask_gt)
    if not isinstance(mask_pred, torch.Tensor):
        mask_pred = torch.from_numpy(mask_pred)
        
    # device = mask_gt.device
    # mask_pred = mask_pred.to(device)

    # 2. 二值化处理：由于你的代码生成 instance_id，这里 > 0 即为目标
    gt = (mask_gt > 0).float()
    pred = (mask_pred > 0).float()

    # 如果输入是 (H, W)，增加一个 Batch 维度变为 (1, H, W)
    if gt.ndimension() == 2:
        gt = gt.unsqueeze(0)
        pred = pred.unsqueeze(0)

    # 3. 计算交集 (Intersection)
    # 维度 (B, H, W) 在 H 和 W 上求和，得到 (B,)
    intersection = (gt * pred).sum(dim=(1, 2))
    bg_intersection = ((1-gt) * pred).sum(dim=(1, 2))
    bg = (1-gt).sum(dim=(1, 2))

    # 4. 计算并集 (Union) 和 面积总和
    union = (gt + pred).gt(0).float().sum(dim=(1, 2))
    gt_area = gt.sum(dim=(1, 2))
    pred_area = pred.sum(dim=(1, 2))

    # 5. 计算指标 (按 Batch 维度逐个计算)
    iou = (intersection + smooth) / (union + smooth)
    dice = (2. * intersection + smooth) / (gt_area + pred_area + smooth)
    bg = 1 - (bg_intersection + smooth) / (bg + smooth)
    # 6. 返回平均值（如果是 Batch 处理）或单个标量
    return iou, dice, bg



res_jsondata = []
with torch.no_grad():
    for batch in tqdm(dataloader):
        gt_mask = batch["gt_mask"].squeeze(1).to(device=accelerator.device)
        pred_mask = batch["pred_mask"].squeeze(1).to(device=accelerator.device)
        file_names = batch['file_name']
        ious, dices, bgs = calculate_torch_iou_dice(gt_mask, pred_mask)
        # print(style_num)
        
        for i, img_name in enumerate(file_names):
            cur_json = {'file_name': img_name, 'iou':float(ious[i].cpu().numpy().item()), 'dice':float(dices[i].cpu().numpy().item()), 'bg':float(bgs[i].cpu().numpy().item())}
            res_jsondata.append(cur_json)

accelerator.wait_for_everyone()

# 1. 获取当前进程的编号 (rank)
rank = accelerator.process_index 

# 2. 每个进程保存自己的部分数据（文件名加入 rank 标识）
temp_json_path = os.path.join(args.output_path, f'temp_seg_{rank}.jsonl')
os.makedirs(os.path.dirname(temp_json_path), exist_ok=True)
with open(temp_json_path, 'w') as f:
    for entry in res_jsondata:
        f.write(json.dumps(entry, ensure_ascii=False) + '\n')

# 3. 等待所有进程写完
accelerator.wait_for_everyone()

# 4. 仅在主进程中进行合并
if accelerator.is_main_process:
    final_metadata_path = os.path.join(args.output_path, f'{args.controlnet_name}-{check_num}-seg.jsonl')
    all_entries = []
    
    # 去重（可选）：如果 dataloader 有 padding，可以通过 file_name 去重
    seen = set()
    # 遍历所有进程产生的临时文件
    for i in range(accelerator.num_processes):
        temp_path = os.path.join(args.output_path, f'temp_seg_{i}.jsonl')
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