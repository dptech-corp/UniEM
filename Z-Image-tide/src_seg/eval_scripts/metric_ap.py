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
        default='xl-260314_detailed_v3_round2',
        help="controlnet name"
    )
    
    parser.add_argument(
        "--controlnet_base", type=str,
        default='/instrument/micro_img/users/yiming/pipeline/controlnet_out/',
        help="controlnet base path"
    )
    parser.add_argument(
        "--flowlora_name", type=str,
        default='sdxl_lora_flowmap_v3_detailed_round2',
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
        tmp['crop_h'] = cn_item['crop_h']
        tmp['crop_w'] = cn_item['crop_w']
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
    instance_id = 1
    for i, shape in enumerate(labelme_data["shapes"]):
        temp_mask = np.zeros_like(mask)
        points = shape["points"]
        if shape["shape_type"] == "polygon" and len(points)>2:
            cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], color=instance_id)
            instance_id += 1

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

        pred_json_mask = json_to_mask(item['pred_json'])
        # pred_mask = self.transforms(Image.fromarray(pred_json_mask))

        
        gt_json_mask = json_to_mask(item['gt_json'])
        
        crop_h = item['crop_h']
        crop_w = item['crop_w']

        cropped_gt_json_mask = gt_json_mask[crop_h:crop_h+512,crop_w:crop_w+512]
        
        pred_mask = torch.from_numpy(pred_json_mask).long()
        gt_mask = torch.from_numpy(cropped_gt_json_mask).long()

        # gt_mask = self.transforms(Image.fromarray(cropped_gt_json_mask))

        return {
            'gt_mask': gt_mask,
            'pred_mask': pred_mask,
            'file_name': item['file_name']
        }

batch_size=96
num_workers = 16  # 你可以按机器调成 4/8/12/16 试

dataset = JsonMaskDataset(segmentation_lists)
dataloader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=True,
    persistent_workers=(num_workers > 0),
    prefetch_factor=4 if num_workers > 0 else None,
)

# dataset = JsonMaskDataset(segmentation_lists)
# dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
dataloader = accelerator.prepare(dataloader)


# def calculate_torch_ap_threshold(mask_gt, mask_pred, smooth=1e-7):
#     """
#     基于实例掩码计算每张图的三个指标:
#     1) ious: AP@0.5 风格的实例召回 (被任一预测实例以 IoU>=0.5 命中的 GT 实例占比)
#     2) dices: GT 实例与其最佳匹配预测实例的 Dice 平均值
#     3) bgs: 背景(像素值0)的 IoU

#     支持输入为 numpy 数组或 torch.Tensor，形状为 (H, W) 或 (B, H, W)。
#     """
#     if isinstance(mask_gt, np.ndarray):
#         mask_gt = torch.from_numpy(mask_gt)
#     if isinstance(mask_pred, np.ndarray):
#         mask_pred = torch.from_numpy(mask_pred)

#     if mask_gt.ndim == 2:
#         mask_gt = mask_gt.unsqueeze(0)
#     if mask_pred.ndim == 2:
#         mask_pred = mask_pred.unsqueeze(0)

#     if mask_gt.shape != mask_pred.shape:
#         raise ValueError(f"mask_gt.shape {mask_gt.shape} != mask_pred.shape {mask_pred.shape}")

#     mask_gt = mask_gt.long()
#     mask_pred = mask_pred.long()

#     bsz = mask_gt.shape[0]
#     device = mask_gt.device

#     ap_mask = torch.zeros_like(mask_gt.int())

#     for b in range(bsz):
#         gt = mask_gt[b]
#         pred = mask_pred[b]

#         gt_ids = torch.unique(gt)
#         gt_ids = gt_ids[gt_ids > 0]
#         pred_ids = torch.unique(pred)
#         pred_ids = pred_ids[pred_ids > 0]

#         # 无前景实例时的边界情况
#         if gt_ids.numel() == 0:
#             continue



#         for gt_id in gt_ids:
#             gt_inst = gt == gt_id
#             gt_area = gt_inst.sum().float()

#             best_iou = torch.tensor(0.0, device=device)

#             for pred_id in pred_ids:
#                 pred_inst = pred == pred_id
#                 pred_area = pred_inst.sum().float()

#                 inter = (gt_inst & pred_inst).sum().float()
#                 if inter <= 0:
#                     continue

#                 union = (gt_inst | pred_inst).sum().float()
#                 cur_iou = (inter + smooth) / (union + smooth)

#                 if cur_iou > best_iou:
#                     best_iou = cur_iou

#             if best_iou < 0.5:
#                 ap_mask[b][gt == gt_id] = 1

#     # 2. 二值化处理：由于你的代码生成 instance_id，这里 > 0 即为目标
#     gt = (mask_gt > 0).float()
#     pred = (mask_pred > 0).float()


#     # 3. 计算交集 (Intersection)
#     # 维度 (B, H, W) 在 H 和 W 上求和，得到 (B,)
#     intersection = (gt * pred).sum(dim=(1, 2))
#     bg_intersection = ((1-gt) * pred).sum(dim=(1, 2))
#     bg = (1-gt).sum(dim=(1, 2))

#     # 4. 计算并集 (Union) 和 面积总和
#     union = (gt + pred).gt(0).float().sum(dim=(1, 2))
#     gt_area = gt.sum(dim=(1, 2))
#     pred_area = pred.sum(dim=(1, 2))

#     # 5. 计算指标 (按 Batch 维度逐个计算)
#     iou = (intersection + smooth) / (union + smooth)
#     dice = (2. * intersection + smooth) / (gt_area + pred_area + smooth)
#     bg = 1 - (bg_intersection + smooth) / (bg + smooth)
#     # 6. 返回平均值（如果是 Batch 处理）或单个标量
#     return ap_mask, iou, dice, bg

#     # return ap_mask

def calculate_torch_ap_threshold(mask_gt, mask_pred, smooth=1e-7):
    """
    mask_gt, mask_pred: [B, H, W] or [H, W], dtype long/int
    这里保持你原始代码的语义：
    ap_mask 标记的是第一个输入 mask_gt 中，那些没有被第二个输入 mask_pred
    以 IoU >= 0.5 命中的实例区域。
    """
    if isinstance(mask_gt, np.ndarray):
        mask_gt = torch.from_numpy(mask_gt)
    if isinstance(mask_pred, np.ndarray):
        mask_pred = torch.from_numpy(mask_pred)

    if mask_gt.ndim == 2:
        mask_gt = mask_gt.unsqueeze(0)
    if mask_pred.ndim == 2:
        mask_pred = mask_pred.unsqueeze(0)

    if mask_gt.shape != mask_pred.shape:
        raise ValueError(f"mask_gt.shape {mask_gt.shape} != mask_pred.shape {mask_pred.shape}")

    mask_gt = mask_gt.long()
    mask_pred = mask_pred.long()

    B, H, W = mask_gt.shape
    device = mask_gt.device

    ap_mask = torch.zeros((B, H, W), dtype=torch.uint8, device=device)

    # -------- AP mask: GPU 实例级匹配 --------
    for b in range(B):
        gt = mask_gt[b]      # 注意：这里沿用你原本的变量名
        pred = mask_pred[b]

        gt_ids = torch.unique(gt)
        gt_ids = gt_ids[gt_ids > 0]

        pred_ids = torch.unique(pred)
        pred_ids = pred_ids[pred_ids > 0]

        # 没有前景实例，直接跳过
        if gt_ids.numel() == 0:
            continue

        # 如果对方没有任何实例，则当前所有 gt 实例都 unmatched
        if pred_ids.numel() == 0:
            ap_mask[b] = (gt > 0).to(torch.uint8)
            continue

        # 将任意实例 id 压缩到连续编号 1..G / 1..P
        gt_compact = torch.zeros_like(gt, dtype=torch.long)
        pred_compact = torch.zeros_like(pred, dtype=torch.long)

        gt_fg = gt > 0
        pred_fg = pred > 0

        # gt_ids / pred_ids 是升序的，bucketize 可直接做映射
        gt_compact[gt_fg] = torch.bucketize(gt[gt_fg], gt_ids)      # 0..G-1
        pred_compact[pred_fg] = torch.bucketize(pred[pred_fg], pred_ids)  # 0..P-1

        # 为了给 0 留作背景，实例 id 整体 +1
        gt_compact[gt_fg] += 1
        pred_compact[pred_fg] += 1

        G = gt_ids.numel()
        P = pred_ids.numel()

        # pair_hist[g, p] = gt实例g 与 pred实例p 的交集像素数
        pair_index = gt_compact * (P + 1) + pred_compact
        pair_hist = torch.bincount(
            pair_index.view(-1),
            minlength=(G + 1) * (P + 1)
        ).reshape(G + 1, P + 1)

        inter = pair_hist[1:, 1:].float()  # [G, P]

        gt_area = torch.bincount(
            gt_compact.view(-1), minlength=G + 1
        )[1:].float()  # [G]

        pred_area = torch.bincount(
            pred_compact.view(-1), minlength=P + 1
        )[1:].float()  # [P]

        union = gt_area[:, None] + pred_area[None, :] - inter
        iou_mat = (inter + smooth) / (union + smooth)   # [G, P]

        best_iou, _ = iou_mat.max(dim=1)   # 每个 gt 实例找到最佳匹配 pred
        unmatched = best_iou < 0.5         # [G]

        if unmatched.any():
            # gt_compact 是 1..G，对应 unmatched 是 0..G-1
            unmatched_map = torch.zeros(G + 1, dtype=torch.bool, device=device)
            unmatched_map[1:] = unmatched
            ap_mask[b] = unmatched_map[gt_compact].to(torch.uint8)

    # -------- 下面这些像素级指标本来就已经是张量操作，保留并稍微整理 --------
    gt_bin = (mask_gt > 0).float()
    pred_bin = (mask_pred > 0).float()

    intersection = (gt_bin * pred_bin).sum(dim=(1, 2))
    union = ((gt_bin + pred_bin) > 0).float().sum(dim=(1, 2))
    gt_area = gt_bin.sum(dim=(1, 2))
    pred_area = pred_bin.sum(dim=(1, 2))

    bg_intersection = ((1.0 - gt_bin) * pred_bin).sum(dim=(1, 2))
    bg_area = (1.0 - gt_bin).sum(dim=(1, 2))

    iou = (intersection + smooth) / (union + smooth)
    dice = (2.0 * intersection + smooth) / (gt_area + pred_area + smooth)
    bg = 1.0 - (bg_intersection + smooth) / (bg_area + smooth)

    return ap_mask, iou, dice, bg
ap_mask_root = os.path.join(args.output_path, args.controlnet_name)
os.makedirs(os.path.dirname(ap_mask_root), exist_ok=True)

res_jsondata = []
with torch.no_grad():
    for batch in tqdm(dataloader):
        gt_mask = batch["gt_mask"].squeeze(1).to(device=accelerator.device)
        pred_mask = batch["pred_mask"].squeeze(1).to(device=accelerator.device)
        file_names = batch['file_name']
        ap_mask, ious, dices, bgs = calculate_torch_ap_threshold(pred_mask, gt_mask)
        # print(style_num)
        
        for i, img_name in enumerate(file_names):

            ap_name = img_name.replace(cn_root, ap_mask_root)
            os.makedirs(os.path.dirname(ap_name), exist_ok=True)

            
            cur_mask = ap_mask[i]
            ap_value = 1- cur_mask.sum()/(cur_mask.shape[0]*cur_mask.shape[1])
            cur_mask=(cur_mask*255).cpu().numpy().astype(np.uint8)
            cv2.imwrite(ap_name, cur_mask)

            cur_json = {'file_name': img_name, 
                        'iou':float(ious[i].cpu().numpy().item()), 
                        'dice':float(dices[i].cpu().numpy().item()), 
                        'bg':float(bgs[i].cpu().numpy().item()), 
                        'ap':float(ap_value.cpu().numpy().item())}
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