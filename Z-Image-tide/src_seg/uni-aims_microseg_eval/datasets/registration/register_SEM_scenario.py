# Copyright (c) Facebook, Inc. and its affiliates.
from pathlib import Path
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import load_sem_seg
from datasets.utils.datautils import json_load, labelmejson_to_mask, read_file
import tqdm

def read_SEM_dataset(tdir, images_folder='img', mask_folder='mask', json_folder='json', cache=False):
    tdir = Path(tdir)
    if not tdir.exists():
        return []
    image_names = [x for x in (tdir / images_folder).glob("./*")]
    ret = []
    for im_dir in image_names:
        mask_name = None
        json_name = None
        if (tdir / mask_folder).exists():
            labels = [x for x in (tdir / mask_folder).glob(im_dir.stem + '.*')]
            if labels.__len__() != 1:
                print(im_dir)
                raise Exception 
            mask_name = labels[0]

        if (tdir / json_folder).exists():
            labels = [x for x in (tdir / json_folder).glob(im_dir.stem + '.json')]
            if labels.__len__() != 1:
                print(im_dir)
                raise Exception 
            json_name = labels[0]

        if cache:
            image = read_file(im_dir, channel_to_3=True, range_to_255=False)
            json_gt = json_load(json_name)
            mask_gt = labelmejson_to_mask(json_gt)
            ret.append(
                {
                    "image": image,
                    "mask_gt": mask_gt,
                    "file_name": im_dir,
                    "mask_name": mask_name,
                    "json_name": json_name,
                }
            )
        else:
            ret.append(
                {
                    "file_name": im_dir,
                    "mask_name": mask_name,
                    "json_name": json_name,
                }
            )
    return ret

def register_SEM_scenario_instance(root, cfg=None):
    root = Path(root)
    train_list = []
    benchmark_list = []

    def get_train_list():
        train_list = []
        pbar = tqdm.tqdm([scene for scene in root.glob("./*.dvc")], ncols=0)
        for scene in pbar:
            pbar.set_description(f"Loading {scene.stem}")
            scene = scene.stem
            train_list.extend(read_SEM_dataset(root / scene / 'label'))
        return train_list
    def get_benchmark_list():
        benchmark_list = []
        pbar = tqdm.tqdm([scene for scene in root.glob("./*.dvc")], ncols=0)
        for scene in pbar:
            pbar.set_description(f"Loading {scene.stem}")
            scene = scene.stem
            benchmark_list.extend(read_SEM_dataset(root / scene / 'benchmark'))
        return benchmark_list

    DatasetCatalog.register(
        "SEMScenario_train",
        get_train_list
    )
    MetadataCatalog.get("SEMScenario_train").set(
        ignore_label=0,
    )
    DatasetCatalog.register(
        "SEMScenario_benchmark",
        get_benchmark_list
    )
    MetadataCatalog.get("SEMScenario_benchmark").set(
        ignore_label=0,
    )


scenario_root = "/vepfs/fs_uniaims/em/dataset/collect_data/scenario"
register_SEM_scenario_instance(scenario_root)
if __name__ == '__main__':
    scenario_root = "/vepfs/fs_uniaims/em/dataset/collect_data/scenario"
    register_SEM_scenario_instance(scenario_root)
    print(DatasetCatalog.get("SEM_scenario_instance_train"))