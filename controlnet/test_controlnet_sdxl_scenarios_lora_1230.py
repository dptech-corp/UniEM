from pathlib import Path

_COMPONENT_ROOT = Path(__file__).resolve().parent

from diffusers import AutoencoderKL, StableDiffusionXLControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
from diffusers.utils import load_image
import torch, os,argparse
import numpy as np
from PIL import Image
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
    parser.add_argument("--checkpoints", nargs="+", default=["10000", "latest"])
    parser.add_argument("--output_path", default=str(_COMPONENT_ROOT / "outputs/controlnet"))
    return parser.parse_args()


# -------- Dataset -------- #
class PromptDataset(Dataset):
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

        img_name = item["file_name"]
        image = cv2.imread(os.path.join(args.train_data_dir, img_name))
        flow_gt = cv2.imread(os.path.join(args.train_data_dir, img_name.replace('.png', '_flowmap.png')))
        instance_gt = np.load(os.path.join(args.train_data_dir, img_name.replace('.png', '.npy')))
        instance_num = instance_gt.max()
        
        cls = img_name.split('/')[0]
        h,w = image.shape[0], image.shape[1]
        if cls in self.only_resize_scenarios:
            scale = 512 / min(h, w)
            new_w = round(w * scale)
            new_h = round(h * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            flow_gt = cv2.resize(flow_gt, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            instance_gt = cv2.resize(instance_gt, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            h, w = new_h, new_w  # 更新高度和宽度

        if args.multi_condition:
            instance_img = encode_instance_map(instance_gt)
            c_img = np.concatenate((instance_img, flow_gt), 2)
            sample = self.image_transforms(image=image, mask=c_img)
            image, c_img = sample["image"], sample["mask"]
            c_img_t = transforms.ToTensor()(c_img)
        else:
            instance_img = encode_instance_map(instance_gt)
            sample = self.image_transforms(image=image, mask=instance_img)
            image, c_img = sample["image"], sample["mask"]
            c_img_t = transforms.ToTensor()(c_img)

        return {
            'text': item['text'],
            'c_img_t': c_img_t,
            'image': image,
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
    pipe.to(device=device, dtype=torch.float16)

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
    pipe.enable_model_cpu_offload()

    metadata_root = args.metadata_root

    metadata = []
    with open(metadata_root, 'r') as f:
        for line in f:
            metadata.append(json.loads(line))
    

    random.seed(42)
    sub_list = random.sample(metadata, args.nums) if args.nums < len(metadata) else metadata
    # for item in sub_list:
    #     name = item["file_name"]
    #     prompt = item["text"]
    #     names.append(name)
    #     res.append(prompt)


    batch_size = args.batch_size
    num_images_per_prompt = 1
    
    dataset = PromptDataset(sub_list)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    dataloader = accelerator.prepare(dataloader)

    
    out_path = os.path.join(args.output_path, f'{args.controlnet_name}-{check_num}')
    os.makedirs(out_path, exist_ok=True)
    
    compel = CompelForSDXL(pipe)

    for batch in tqdm(dataloader):
        texts = list(batch['text'])
        c_img_t = batch['c_img_t']
        
        conditioning = compel(texts)
        # flow_gt = batch['flow_gt']
        file_names = batch['file_name']
        image = batch['image'].cpu().numpy()
        c_img = c_img_t.cpu().numpy()*255
        c_img = np.transpose(c_img, (0,2,3,1))
        # print(c_img.shape)

        images_batch = pipe(prompt_embeds=conditioning.embeds, 
                 pooled_prompt_embeds=conditioning.pooled_embeds, num_inference_steps=20, image=c_img_t).images
        for i, img_name in enumerate(file_names):
            name = os.path.join(out_path, img_name)
            
            im2 = np.concatenate((image[i],cv2.cvtColor(c_img[i, :,:,-3:], cv2.COLOR_RGB2BGR), np.array(images_batch[i])), axis = 1) # 横向拼接
            os.makedirs(os.path.dirname(name), exist_ok=True)
            # 生成图片
            print(c_img[i, :,:,-3:].shape, np.array(images_batch[i]).shape,im2.shape, name)
            Image.fromarray(im2.astype(np.uint8)).save(name)
    # for index in range(args.nums):
    #     img_name = sub_list[index]["file_name"]
    #     image = cv2.imread(os.path.join(args.train_data_dir, img_name))
    #     flow_gt = cv2.imread(os.path.join(args.train_data_dir, img_name.replace('.png', '_flowmap.png')))
    #     instance_gt = np.load(os.path.join(args.train_data_dir, img_name.replace('.png', '.npy')))
    #     instance_num = instance_gt.max()

    #     if args.multi_condition:
    #         instance_img = encode_instance_map(instance_gt)
    #         c_img = np.concatenate((instance_img, flow_gt), 2)
    #         sample = image_transforms(image=image, mask=c_img)
    #         image, c_img = sample["image"], sample["mask"]
    #         c_img_t = transforms.ToTensor()(c_img).unsqueeze(0)
    #     else:
    #         sample = image_transforms(image=image, mask=flow_gt)
    #         image, c_img = sample["image"], sample["mask"]
    #         c_img_t = transforms.ToTensor()(c_img).unsqueeze(0)
        
        
    #     # generate image
    #     # generator = torch.manual_seed(123)
    #     generator= None
    #     image = pipe(
    #         sub_list[index]["text"], num_inference_steps=20, generator=generator, image=c_img_t
    #     ).images[0]
    #     name = os.path.join(out_path, img_name)
    #     print(c_img.shape, np.array(image).shape)
    #     im2 = np.concatenate((np.array(c_img[:,:,-3:]), np.array(image)), axis = 1) # 横向拼接
    #     os.makedirs(os.path.dirname(name), exist_ok=True)
    #     # 生成图片
    #     Image.fromarray(im2).save(name)

#     # 1. 人工mask
#     out_path = f'./controlnet_out/balls-rods5e-5-{check_num}/arti'
#     os.makedirs(out_path, exist_ok=True)
#     test_cond = ["./asset/test_cond_image_0.png", "./asset/test_cond_image_1.png", "./asset/test_cond_image_3.png"]
#     prompts = ["A lot of irregular sks spheres of varying sizes, with smooth textures","A lot of big irregular sks spheres of varying sizes, with rough and granular textures", "a multitude of sks entangled rods, with thick shapes and rough textures." ]

#     for i, mask in enumerate(test_cond):
#         prompt = prompts[i]
#         control_image = load_image(mask)

#         # generate image
#         generator = torch.manual_seed(123)
#         image = pipe(
#             prompt, num_inference_steps=20, generator=generator, image=control_image
#         ).images[0]
#         name = os.path.join(out_path, f"{check_num}-{i}.png")

#         im2 = np.concatenate((np.array(control_image), np.array(image)), axis = 1) # 横向拼接

#         # 生成图片
#         Image.fromarray(im2).save(name)


# caption_column, caption_names = process_gpt_captions('/internfs/yiming/concept_customization/cluster/gpt_api/img_prompt.json')
    
args = parse_args()
if args.nums < 1 or args.batch_size < 1:
    raise ValueError("--nums and --batch_size must be positive.")
device = "cuda" if torch.cuda.is_available() else "cpu"
# check_nums = [1000, 2000, 3000, 4000, 5000]
# check_nums = [6000, 8000, 10000, 5000]
check_nums = args.checkpoints
for item in check_nums:
    run(item)
