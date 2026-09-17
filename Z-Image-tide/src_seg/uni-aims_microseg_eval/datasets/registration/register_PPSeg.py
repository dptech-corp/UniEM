import os
import json
from pathlib import Path
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import load_sem_seg
from functools import lru_cache

def read_segment_dataset(json_path, cache=False):
    with open(json_path, 'r') as f:
        data = json.load(f)
    ret = []
    for item in data:
        if cache:
            pass
        else:
            image_name = None
            mask_name = None
            json_name = None
            if os.path.exists(item.get('image', "")):
                image_name = item['image']
            if os.path.exists(item.get('mask', "")):
                mask_name = item['mask']
            if os.path.exists(item.get('json', "")):
                json_name = item['json']
            ret.append( 
                {
                    "file_name": image_name,
                    "mask_name": mask_name,
                    "json_name": json_name,
                }
            )
    return ret

def register_poreseg_instance(cfg, split='train'):
    if split == 'train':
        json_path = Path(cfg.PORESEG.TRAIN_DATA_PATH)
    elif split == 'benchmark':
        json_path = Path(cfg.PORESEG.BENCHMARK_DATA_PATH)
    else:
        raise ValueError(f"Invalid split: {split}")
    
    @lru_cache()
    def get_list():
        data_list = read_segment_dataset(json_path)
        return data_list
    
    DatasetCatalog.register(
        "PoreSeg_" + split,
        get_list
    )
    MetadataCatalog.get("PoreSeg_" + split).set(
        ignore_label=0,
        evaluator_type='pore_seg'
    )

def register_particleseg_instance(cfg, split='train'):
    if split == 'train':
        json_path = Path(cfg.PARTICLESEG.TRAIN_DATA_PATH)
    elif split == 'benchmark':
        json_path = Path(cfg.PARTICLESEG.BENCHMARK_DATA_PATH)
    else:
        raise ValueError(f"Invalid split: {split}")
    
    @lru_cache()
    def get_list():
        data_list = read_segment_dataset(json_path)
        return data_list
    
    DatasetCatalog.register(
        "ParticleSeg_" + split,
        get_list
    )
    MetadataCatalog.get("ParticleSeg_" + split).set(
        ignore_label=0,
        evaluator_type='particle_seg'
    )
# if __name__ == "__main__":
#     json_path = "/internfs/lql/data/particle_seg/20251203/segmented_results/sam/img_msk_pairs.json"
#     register_poreseg_instance(json_path, split='train')
#     print(DatasetCatalog.get("Poreseg_train"))