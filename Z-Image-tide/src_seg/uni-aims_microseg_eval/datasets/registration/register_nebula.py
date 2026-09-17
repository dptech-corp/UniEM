# Copyright (c) Facebook, Inc. and its affiliates.
from pathlib import Path
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import load_sem_seg
from datasets.utils.datautils import json_load, labelmejson_to_mask, read_file
import tqdm
from functools import lru_cache

def read_Nebula_dataset(
    tdir, 
    images_folder='sem', 
    depth_folder='depth',
    normal_folder='normal',
    mask_folder='mask',
    cache=False
):
    tdir = Path(tdir)
    if not tdir.exists():
        return []
    image_names = [x for x in (tdir / images_folder).iterdir() if x.is_file()]
    ret = []
    for im_dir in image_names:
        depth_name = None
        normal_name = None
        if (tdir / depth_folder).exists():
            depths = [x for x in (tdir / depth_folder).iterdir() if x.name == im_dir.stem + '_dep.png']
            if depths:
                depth_name = depths[0]
        if (tdir / normal_folder).exists():
            normals = [x for x in (tdir / normal_folder).iterdir() if x.name == im_dir.stem + '_norm.png']
            if normals:
                normal_name = normals[0]
        if (tdir / mask_folder).exists():
            masks = [x for x in (tdir / mask_folder).iterdir() if x.name == im_dir.stem + '_mask.png']
            if masks:
                mask_name = masks[0]
        if cache:
            pass
        else:
            ret.append(
                {
                    "file_name": im_dir,
                    "depth_name": depth_name,
                    "normal_name": normal_name,
                    "mask_name": mask_name,
                }
            )
    return ret

def register_nebula_sem_instance(cfg, split='train'):
    root = Path(cfg.Nebula_SEM.ROOT)

    @lru_cache()
    def get_list():
        data_list = read_Nebula_dataset(root)
        return data_list

    DatasetCatalog.register(
        "Nebula_" + split,
        get_list
    )
    MetadataCatalog.get("Nebula_" + split).set(
        ignore_label=0,
        evaluator_type="nebula_sim",
    )


if __name__ == '__main__':
    scenario_root = "/instrument/micro_img/users/xiazhiyi/sem/SEMsimu/repo_refactor/_output/"
    register_nebula_sem_instance(scenario_root)
    print(DatasetCatalog.get("Nebula"))