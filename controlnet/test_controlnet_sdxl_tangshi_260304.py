from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default="/internfs/yiming/huggingface_models/stable-diffusion-xl-base-1.0",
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
        default='/instrument/micro_img/users/yiming/controlnet/',
        help="controlnet base path"
    )
    parser.add_argument(
        "--controlnet_name", type=str,
        default='xl-260107_v3_gemini_over77_newlora_c3',
        help="controlnet name"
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

        img_name = item["image_path"]
        image = cv2.imread(img_name)
        c_img = cv2.imread(item["boundary_mask_path"])
        
        h,w = image.shape[0], image.shape[1]
        sample = self.image_transforms(image=image, mask=c_img)
        image, c_img = sample["image"], sample["mask"]
        c_img = transforms.ToTensor()(c_img)

        return {
            'text': item['text_prompt'],
            'c_img_t': c_img,
            'image': image,
            # 'flow_gt': flow_gt,
            'file_name': item['image_path']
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
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        base_model_path, controlnet=controlnet, torch_dtype=torch.float16
    )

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


    batch_size = 16
    num_images_per_prompt = 1
    
    dataset = PromptDataset(sub_list)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    dataloader = accelerator.prepare(dataloader)

    
    out_path = f'./controlnet_out/{args.controlnet_name}-{check_num}/'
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
            name = os.path.join(out_path, img_name.split('tem_dataset_masks/')[-1])
            
            im2 = np.concatenate((image[i],cv2.cvtColor(c_img[i, :,:,-3:], cv2.COLOR_RGB2BGR), np.array(images_batch[i])), axis = 1) # 横向拼接
            os.makedirs(os.path.dirname(name), exist_ok=True)
            # 生成图片
            print('saved in: ', name)
            Image.fromarray(im2.astype(np.uint8)).save(name)

            
args = parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"
# check_nums = [1000, 2000, 3000, 4000, 5000]
# check_nums = [6000, 8000, 10000, 5000]
check_nums = ['latest']
for item in check_nums:
    run(item)