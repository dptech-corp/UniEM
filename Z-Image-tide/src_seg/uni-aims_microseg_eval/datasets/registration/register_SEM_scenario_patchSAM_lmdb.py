# Copyright (c) Facebook, Inc. and its affiliates.
from pathlib import Path
from detectron2.data import DatasetCatalog, MetadataCatalog
from datasets.utils.datautils import json_load, labelmejson_to_mask, read_file, labelme2multichannel_mask
import tqdm
import lmdb
import pickle
import numpy as np
from detectron2.data.detection_utils import read_image
from datasets.dataset_mappers.SEM_scenario_mapper import Normalize99Transform
from detectron2.utils.comm import is_main_process, synchronize, get_local_rank
from models.utils.dynamics import labels_to_flows
from models.utils.dynamics_omni import labels_to_flows_omnipose
from models.utils.dynamics_skl import labels_to_flows_skeleton

import logging
logger = logging.getLogger(__name__)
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
            mask_gt = labelme2multichannel_mask(json_name)
            # mask_gt = labelmejson_to_mask(json_gt)
            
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

def register_SEM_scenario_instance(root):
    root = Path(root)
    train_list = []
    benchmark_list = []

    pbar = tqdm.tqdm([scene for scene in root.glob("./*")], ncols=0)
    for scene in pbar:
        if not scene.is_dir():
            continue
        pbar.set_description(f"Loading {scene.stem}")
        scene = scene.stem
        train_list.extend(read_SEM_dataset(root / scene / 'label'))
        benchmark_list.extend(read_SEM_dataset(root / scene / 'benchmark'))

    DatasetCatalog.register(
        "SEMScenario_patchSAM_train",
        lambda: train_list
    )
    MetadataCatalog.get("SEMScenario_patchSAM_train").set(
        ignore_label=0,
    )
    DatasetCatalog.register(
        "SEMScenario_patchSAM_benchmark",
        lambda: benchmark_list
    )
    MetadataCatalog.get("SEMScenario_patchSAM_benchmark").set(
        ignore_label=0,
    )

import sys
def get_deep_size(obj):  
    """Recursively calculates the total memory usage of an object and its contents."""  
    seen = set()  
    size = 0  
    
    def sizeof(o):  
        if id(o) in seen:  
            return 0  
        seen.add(id(o))  
        s = sys.getsizeof(o)  
        if isinstance(o, np.ndarray):
            s = o.size * o.itemsize
        if isinstance(o, dict):  
            s += sum(sizeof(k) + sizeof(v) for k, v in o.items())  
        elif hasattr(o, '__dict__'):  
            s += sizeof(o.__dict__)  
        elif isinstance(o, (list, tuple, set)):  
            s += sum(sizeof(i) for i in o)  
        return s  
    
    size = sizeof(obj)  
    return size  

class LMDBDataset:
    def __init__(self, 
        lmdb_path, 
        create_if_missing=True, 
        source_data_list=None, 
        mode="ALL",
        white_list=None,
        black_list=None,
        stage='train',
        flow_type="cellpose",
        do_norm=True,
        require_multimask=False
    ):
        """
        Args:
            lmdb_path: LMDB数据库路径
            create_if_missing: 如果数据库不存在，是否创建新的
            source_data_list: 用于生成源数据的函数，仅在create_if_missing=True时使用
        """
        self.lmdb_path = Path(lmdb_path)
        self.do_norm = do_norm
        self.require_multimask = require_multimask

        if flow_type == "cellpose":
            self.labels_to_flows = labels_to_flows
        elif flow_type == "omnipose":
            self.labels_to_flows = labels_to_flows_omnipose
        elif flow_type == "skeleton":
            self.labels_to_flows = labels_to_flows_skeleton
        else:
            raise ValueError(f"Invalid flow type: {flow_type}")
        self.stage = stage
        
        if not self.lmdb_path.exists() and create_if_missing and source_data_list:
            synchronize() # nessary？
            self._create_lmdb(source_data_list)
        # self._create_lmdb(source_data_list)
        self.env = lmdb.open(
            str(self.lmdb_path),
            readonly=True,
            lock=False,
            meminit=False
        )
        self.mode = mode
        self.white_list = white_list
        self.black_list = black_list
        with self.env.begin() as txn:
            self.length = pickle.loads(txn.get(b'length'))
    
    def _create_lmdb(self, source_data_list, distributed=True):
        """创建新的LMDB数据库"""
        if (not distributed) or (is_main_process()):
            print(f"Creating new LMDB at {self.lmdb_path} on rank {get_local_rank()}")
            source_data = source_data_list
            
            # 估计数据库大小 (根据实际情况调整)
            map_size = len(source_data) * 1024 * 1024 * 200  # 假设每个样本约200MB
            
            env = lmdb.open(
                str(self.lmdb_path), 
                map_size=map_size
            )
            
            norm_transform = Normalize99Transform()

            txn = env.begin(write=True)
            txn.put(b'length', pickle.dumps(len(source_data)))
            # 存储每个样本
            pbar = tqdm.tqdm(source_data, desc="Creating LMDB", ncols=0)
            for idx, data in enumerate(pbar):
                # 读取图像和mask
                pbar.set_description(f"Creating LMDB [{'/'.join(Path(data['file_name']).parts[-4:])}]")
                if "image" in data:
                    image = data["image"]
                else:
                    image = read_image(str(data["file_name"]), format="BGR")

                if self.do_norm:
                    image, _ = norm_transform.apply_image_mask_pair(image, None)

                if "mask_gt" in data:
                    mask_gt = data["mask_gt"]
                else:
                    json_name = data["json_name"]
                    json_gt = json_load(json_name)
                    multi_mask_gt = labelme2multichannel_mask(json_name) if self.require_multimask or self.stage == "benchmark" else None
                    mask_gt = labelmejson_to_mask(json_gt)

                flow_gt = self.labels_to_flows(mask_gt[None, ...], use_gpu=True)[0]
                flow_gt = flow_gt[2:]

                if self.require_multimask:
                    non_overlap_mask = ((multi_mask_gt > 0).sum(axis=-1) == 1)
                    overlap_free_mask_gt = (multi_mask_gt * non_overlap_mask[..., None]).astype(multi_mask_gt.dtype)
                    overlap_free_mask_gt = overlap_free_mask_gt.sum(axis=-1)
                    overlap_free_flow_gt = self.labels_to_flows(overlap_free_mask_gt[None, ...], use_gpu=True)[0]
                    overlap_free_flow_gt = overlap_free_flow_gt[2:]
                    overlap_free_flow_gt = overlap_free_flow_gt.astype(np.float16)

                image = image.astype(np.float16)
                flow_gt = flow_gt.astype(np.float16)

                # 打包数据
                sample_data = {
                    "image": image,
                    "mask_gt": mask_gt,
                    "multi_mask_gt": multi_mask_gt,
                    "flow_gt": flow_gt,
                    "file_name": str(data["file_name"]),
                    "mask_name": str(data["mask_name"]) if data["mask_name"] else None,
                    **({"overlap_free_flow_gt": overlap_free_flow_gt} if self.require_multimask else {}),
                }

                # 存储数据
                txn.put(f'{idx}'.encode(), pickle.dumps(sample_data))
                
                # 定期提交事务
                if idx % 100 == 0:
                    txn.commit()
                    txn = env.begin(write=True)
                    
            txn.commit()
            env.close()

        if distributed:
            synchronize()

        return 
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        with self.env.begin() as txn:
            data = pickle.loads(txn.get(f'{idx}'.encode()))
        return data
    
    def get_data_list(self):
        data_list = []
        for i in range(self.length):
            # print(f'load {i}')
            data = self.__getitem__(i)
            # if data["mask_gt"].max() < 5:
            #     continue
            scene_name = Path(data["file_name"]).parent.parent.parent.name
            if self.mode == "ALL":
                data_list.append({"lmdb_path": self.lmdb_path, "idx": i})
            elif self.mode == "WHITE_LIST":
                if scene_name in self.white_list:
                    data_list.append({"lmdb_path": self.lmdb_path, "idx": i})
            elif self.mode == "BLACK_LIST":
                if scene_name not in self.black_list:    
                    data_list.append({"lmdb_path": self.lmdb_path, "idx": i})
        return data_list

def register_sem_scenario_patchSAM_train_lmdb(cfg):
    """
    注册LMDB数据集到Detectron2
    """
    root = Path(cfg.SEM_SCENARIO.ROOT)
    lmdb_root = cfg.SEM_SCENARIO.LMDB_PATH
    lmdb_tag = cfg.SEM_SCENARIO.TAG
    lmdb_dir = Path(lmdb_root) / lmdb_tag
    lmdb_dir.mkdir(exist_ok=True)

    mode = cfg.SEM_SCENARIO.SCENE.MODE
    flow_type = cfg.SEM_SCENARIO.get("FLOW_TYPE", "cellpose")
    do_norm = cfg.SEM_SCENARIO.get("DO_NORM", True)

    white_list = []
    black_list = []
    if mode == "WHITE_LIST":
        cfg_white_list = cfg.SEM_SCENARIO.SCENE.WHITE_LIST
        for item in cfg_white_list:
            if item.startswith("$"):
                white_list.extend(cfg.SEM_SCENARIO.SCENE[item[1:]])
            else:
                white_list.append(item)
    elif mode == "BLACK_LIST":
        cfg_black_list = cfg.SEM_SCENARIO.SCENE.BLACK_LIST
        for item in cfg_black_list:
            if item.startswith("$"):
                black_list.extend(cfg.SEM_SCENARIO.SCENE[item[1:]])
            else:
                black_list.append(item)
    elif mode == "ALL":
        pass

    train_list = []
    pbar = tqdm.tqdm([scene for scene in root.glob("./*")], ncols=0)
    for scene in pbar:
        if not scene.is_dir():
            continue
        pbar.set_description(f"Loading {scene.stem}")
        scene = scene.stem
        train_list.extend(read_SEM_dataset(root / scene / 'label'))
    
    
    # 训练集LMDB
    train_lmdb = LMDBDataset(
        lmdb_dir / "train.lmdb",
        create_if_missing=True,
        source_data_list=train_list,
        mode=mode,
        white_list=white_list,
        black_list=black_list,
        flow_type=flow_type,
        stage='train',
        do_norm=do_norm,
        require_multimask=True
    )

    if "SEMScenario_patchSAM_train_lmdb" in DatasetCatalog:
        DatasetCatalog.remove("SEMScenario_patchSAM_train_lmdb")
        MetadataCatalog.remove("SEMScenario_patchSAM_train_lmdb")
    # 注册数据集
    DatasetCatalog.register(
        "SEMScenario_patchSAM_train_lmdb",
        train_lmdb.get_data_list
    )
    MetadataCatalog.get("SEMScenario_patchSAM_train_lmdb").set(
        thing_classes=["particle"],
        ignore_label=0,
        evaluator_type="scenario_sem_seg",
    )
    

def register_sem_scenario_patchSAM_benchmark_lmdb(cfg):
    """
    注册LMDB数据集到Detectron2
    """
    root = Path(cfg.SEM_SCENARIO.ROOT)
    lmdb_root = cfg.SEM_SCENARIO.LMDB_PATH
    lmdb_tag = cfg.SEM_SCENARIO.TAG
    lmdb_dir = Path(lmdb_root) / lmdb_tag
    lmdb_dir.mkdir(exist_ok=True)

    #mode = "ALL"
    mode = cfg.SEM_SCENARIO.SCENE.MODE
    flow_type = cfg.SEM_SCENARIO.get("FLOW_TYPE", "cellpose")
    do_norm = cfg.SEM_SCENARIO.get("DO_NORM", True)
    white_list = []
    black_list = []
    if mode == "WHITE_LIST":
        cfg_white_list = cfg.SEM_SCENARIO.SCENE.WHITE_LIST
        for item in cfg_white_list:
            if item.startswith("$"):
                white_list.extend(cfg.SEM_SCENARIO.SCENE[item[1:]])
            else:
                white_list.append(item)
    elif mode == "BLACK_LIST":
        cfg_black_list = cfg.SEM_SCENARIO.SCENE.BLACK_LIST
        for item in cfg_black_list:
            if item.startswith("$"):
                black_list.extend(cfg.SEM_SCENARIO.SCENE[item[1:]])
            else:
                black_list.append(item)
    elif mode == "ALL":
        pass

    benchmark_list = []
    pbar = tqdm.tqdm([scene for scene in root.glob("./*")], ncols=0)
    for scene in pbar:
        if not scene.is_dir():
            continue
        if mode == "WHITE_LIST" and scene.stem not in white_list:
            continue
        if mode == "BLACK_LIST" and scene.stem in black_list:
            continue
        pbar.set_description(f"Loading {scene.stem}")
        scene = scene.stem
        benchmark_list.extend(read_SEM_dataset(root / scene / 'benchmark'))
    
    # 验证集LMDB
    benchmark_lmdb = LMDBDataset(
        lmdb_dir / "benchmark.lmdb",
        create_if_missing=True,
        source_data_list=benchmark_list,
        mode=mode,
        white_list=white_list,
        black_list=black_list,
        flow_type=flow_type,
        stage='benchmark',
        do_norm=do_norm,
        require_multimask=True
    )

    if "SEMScenario_patchSAM_benchmark_lmdb" in DatasetCatalog:
        DatasetCatalog.remove("SEMScenario_patchSAM_benchmark_lmdb")
        MetadataCatalog.remove("SEMScenario_patchSAM_benchmark_lmdb")
    DatasetCatalog.register(
        "SEMScenario_patchSAM_benchmark_lmdb",
        benchmark_lmdb.get_data_list
    )
    MetadataCatalog.get("SEMScenario_patchSAM_benchmark_lmdb").set(
        thing_classes=["particle"],
        ignore_label=0,
        evaluator_type="scenario_sem_seg",
    )

# scenario_root = "/vepfs/fs_uniaims/em/dataset/collect_data/scenario"
# register_sem_scenario_lmdb(scenario_root, "0219")
# metadata placeholder, actually load after loading config
# DatasetCatalog.register(
#     "SEMScenario_benchmark_lmdb",
#     lambda: []
# )
# MetadataCatalog.get("SEMScenario_benchmark_lmdb").set(
#     thing_classes=["particle"],
#     ignore_label=0,
#     evaluator_type="scenario_sem_seg",
# )
# DatasetCatalog.register(
#     "SEMScenario_train_lmdb",
#     lambda: []
# )
# MetadataCatalog.get("SEMScenario_train_lmdb").set(
#     thing_classes=["particle"],
#     ignore_label=0,
#     evaluator_type="scenario_sem_seg",
# )
