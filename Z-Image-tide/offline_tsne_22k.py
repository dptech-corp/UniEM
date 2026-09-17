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
from tsne_torch import tsne
import matplotlib.pyplot as pyplot


def process_directory_filenames(directory_path):
    """
    处理指定目录下所有文件的文件名，并打印其缩写。
    """
    res = []
    name_dict = {}
    if not os.path.isdir(directory_path):
        print(f"错误：'{directory_path}' 不是一个有效的目录。")
        return

    # print(f"正在处理目录: {directory_path}")
    for item_name in os.listdir(directory_path):
        item_full_path = os.path.join(directory_path, item_name)
        if os.path.isdir(item_full_path): # 只处理文件
            abbreviation = get_filename_abbreviation(item_name)
            # print(f"文件名: '{item_name}' -> 缩写: '{abbreviation}'")
            tmp = '<'+abbreviation.lower()+'>'
            if tmp in res: tmp = tmp[:-1]+'s>'
            res.append(tmp)
            name_dict[tmp] = item_name
            # print(abbreviation)
    return res, name_dict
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



'''DINO-style similarity code'''

# DINO Transforms
T = transforms.Compose([
    transforms.Resize(256, interpolation=3),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
    
    
def load_image(image_path):
    return Image.open(image_path)

if torch.cuda.is_available():
    device = torch.device("cuda:0")  # 自动选择第一个可用的GPU设备
    print(f"Using GPU device: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("CUDA is not available, using CPU.")

from torch.nn import functional as F

class DINOEvaluator:
    def __init__(self, device, model_name='facebook/dino-vits16'):
        self.device = device
        self.model = ViTModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def get_image_features(self, images):
        inputs = torch.stack([T(image.convert('RGB')) for image in images]).to(self.device)
        print(inputs.shape)
        with torch.no_grad():
            batch_size = 200
            if len(inputs)>batch_size:
                # 初始化空列表存储结果
                all_batch_outputs = []
                # 分批处理
                for i in range(0, len(inputs), batch_size):
                    # 获取当前batch
                    batch_slice = inputs[i:i + batch_size]
                    
                    # 编码当前batch
                    batch_outputs = self.model(batch_slice).last_hidden_state[:, 0, :]
                    
                    # 保存结果
                    all_batch_outputs.append(batch_outputs)

                # 拼接所有结果
                outputs = torch.cat(all_batch_outputs, dim=0)
            else:
                outputs = self.model(inputs).last_hidden_state[:, 0, :]
        return outputs  # 提取 CLS token 的特征

    def img_to_img_similarity(self, src_images, gen_images):
        src_features = self.get_image_features(src_images).mean(0,keepdim=True)
        # print(src_features.shape)
        gen_features = self.get_image_features(gen_images)
        # print(gen_features.shape)
        similarity = F.cosine_similarity(src_features, gen_features, dim=-1)
        # print(similarity.shape)
        return similarity
class ImageDirEvaluator:
    def __init__(self, device, dino_model='facebook/dino-vits16'):
        
        self.dino_evaluator = DINOEvaluator(device, dino_model)
        gen_root = '/internfs/yiming/concept_customization/controlnet/aaai26/metrics/dino-gen.pth'
        gt_root = '/internfs/yiming/concept_customization/controlnet/aaai26/metrics/dino-gt.pth'
        
        self.gen_embs = torch.load(gen_root) if os.path.exists(gen_root) else None
        self.gt_embs = torch.load(gt_root) if os.path.exists(gt_root) else None


    def get_feature(self, src_images_paths, gen_images_paths):
        if self.gen_embs is not None and self.gt_embs is not None:
            src_embs = [self.gt_embs[gt_names.index(path):gt_names.index(path)+1,...] for path in src_images_paths]
            src_features = torch.cat(src_embs, dim=0)

            gen_embs = [self.gen_embs[gen_names_.index(path):gen_names_.index(path)+1,...] for path in gen_images_paths]
            gen_features = torch.cat(gen_embs, dim=0)


            return src_features, gen_features
        


'''预先保存embeddings, for real-data'''
gt_view2_root = '/instrument/micro_img/projects/uniaims/data/open-access-dataset/unlabel/NFFA-EUROPE-SEM-Dataset'
gt_names = load_images_from_directory(gt_view2_root)
if not os.path.exists('/internfs/yiming/concept_customization/controlnet/aaai26/metrics/dino-dataset22k.pth'):
    evaluator = ImageDirEvaluator(device=device, dino_model='/internfs/yiming/huggingface_models/facebook/dino-vits16')



    

    length = len(gt_names)
    grid = length // 6
    for i in range(6):
        print(f'extract the {i}-th embeds')
        if i == 5:
            stx, edx = grid*i, length
        else:
            stx, edx = grid*i, grid*(i+1)
        gen_images = [load_image(path)  for path in gt_names[stx:edx]]
        gen_embeds = evaluator.dino_evaluator.get_image_features(gen_images)
        torch.save(gen_embeds, f'/internfs/yiming/concept_customization/controlnet/aaai26/metrics/dino-dataset22k-{i}.pth')

    res = []
    for i in range(6):
        tmp = torch.load(f'/internfs/yiming/concept_customization/controlnet/aaai26/metrics/dino-dataset22k-{i}.pth')
        res.append(tmp)
    final_emb = torch.cat(res,dim=0)
    torch.save(final_emb, '/internfs/yiming/concept_customization/controlnet/aaai26/metrics/dino-dataset22k.pth')



# evaluator = ImageDirEvaluator(device=device, dino_model='/internfs/yiming/huggingface_models/facebook/dino-vits16')
# src_feats, gen_feats = evaluator.gt_embs, evaluator.gen_embs
'''所有数据的tsne'''

root = '/internfs/yiming/concept_customization/controlnet/aaai26/metrics/tsne'
os.makedirs(root, exist_ok=True)
torch.set_default_tensor_type(torch.cuda.DoubleTensor)
# ida = 0
# abbrev = abbrevs[ida]



gen_root = '/internfs/yiming/concept_customization/controlnet/aaai26/metrics/dino-dataset22k.pth'
gt_root = '/internfs/yiming/concept_customization/controlnet/aaai26/metrics/dino-gt.pth'

gen_feats = torch.load(gen_root) if os.path.exists(gen_root) else None
src_feats = torch.load(gt_root) if os.path.exists(gt_root) else None



# labels =  [1] * len(gen_names_) + [0] * len(gt_names) 
# X = torch.cat([gen_feats, src_feats], dim=0)

labels = [0] * src_feats.shape[0] + [1] * gen_feats.shape[0]
X = torch.cat([src_feats, gen_feats], dim=0)

X =  torch.nn.functional.normalize(X, p=2, dim=1)


res_name = 'tsne_res22k.pth'
if not os.path.exists(res_name):
    with torch.no_grad():
        Y = tsne(X, 2, 50, 20.0)
    torch.save(Y, res_name)
else:
    Y = torch.load(res_name)

Y_ = Y.cpu().numpy()
labels = np.array(labels)          # 1-D: [0,1,2,...] 或 ['A','B',...]
unique = np.unique(labels)
colors = ['orange', 'skyblue']
cdict = {0:'Real', 1:'22k'}
# pyplot.scatter(Y_[:, 0], Y_[:, 1], 10, c=[colors[np.where(unique == l)[0][0]] for l in labels])

gt_nums = src_feats.shape[0]

pyplot.scatter(Y_[gt_nums:, 0], Y_[gt_nums:, 1], 10, c=[colors[np.where(unique == l)[0][0]] for l in labels[gt_nums:]])
pyplot.scatter(Y_[:gt_nums, 0], Y_[:gt_nums, 1], 10, c=[colors[np.where(unique == l)[0][0]] for l in labels[:gt_nums]])
pyplot.xlabel('t-SNE dim 1')  # 设置横轴名称为"图像标号索引"
pyplot.ylabel('t-SNE dim 2')  # 设置横轴名称为"图像标号索引"


handles = [Line2D([], [], marker='o', color='w',
                markerfacecolor=c, markersize=8,
                label=cdict[l]) for c, l in zip(colors, unique)]
plt.legend(handles=handles)
plt.savefig(os.path.join(root, "260128-tsne22k.png"), dpi=300, bbox_inches='tight') 
