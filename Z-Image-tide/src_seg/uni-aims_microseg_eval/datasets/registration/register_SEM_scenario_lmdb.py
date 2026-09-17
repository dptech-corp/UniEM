# Copyright (c) Facebook, Inc. and its affiliates.
# Copyright (c) Facebook, Inc. and its affiliates.
from pathlib import Path
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import load_sem_seg
from shapely import length
from datasets.utils.datautils import json_load, labelmejson_to_mask, read_file, labelme2multichannel_mask
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import tqdm
import lmdb
import os
import pickle
import shutil
import time
import numpy as np
import torch
from detectron2.data.detection_utils import read_image
from datasets.dataset_mappers.SEM_scenario_mapper import Normalize99Transform
from detectron2.utils.comm import all_gather, is_main_process, synchronize, get_local_rank
from models.utils.dynamics import labels_to_flows
from models.utils.dynamics_omni import labels_to_flows_omnipose
from models.utils.dynamics_skl import labels_to_flows_skeleton

import logging
logger = logging.getLogger(__name__)

def _cpu_workers():
    return max(1, int(os.environ.get("CPU_WORKERS", min(64, max(4, (os.cpu_count() or 8) * 2)))))

def _lmdb_build_workers():
    return max(1, int(os.environ.get("LMDB_BUILD_WORKERS", min(8, _cpu_workers()))))

def _fmt_seconds(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}h{m:02d}m{s:02d}s"
    return f"{m:02d}m{s:02d}s"

def _progress(stage, done, total, start_time, extra=""):
    elapsed = time.time() - start_time
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 and done < total else 0
    pct = (done / total * 100.0) if total else 100.0
    suffix = f" {extra}" if extra else ""
    print(
        f"[progress][lmdb:{stage}] done={done}/{total} pct={pct:.2f}% "
        f"rate={rate:.2f}/s elapsed={_fmt_seconds(elapsed)} eta={_fmt_seconds(eta)}{suffix}",
        flush=True,
    )

def _collect_scenes_parallel(scenes, load_scene, desc):
    scenes = list(scenes)
    if not scenes:
        return []
    ret = []
    workers = min(_cpu_workers(), len(scenes))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for items in tqdm.tqdm(ex.map(load_scene, scenes), total=len(scenes), desc=desc, ncols=0):
            ret.extend(items)
    return ret

def _labels_to_flows_for_type(flow_type):
    if flow_type == "cellpose":
        return labels_to_flows
    if flow_type == "omnipose":
        return labels_to_flows_omnipose
    if flow_type == "skeleton":
        return labels_to_flows_skeleton
    raise ValueError(f"Invalid flow type: {flow_type}")

def _prepare_lmdb_sample(data, stage, flow_type, do_norm):
    norm_transform = Normalize99Transform()
    if "image" in data:
        image = data["image"]
    else:
        image = read_image(str(data["file_name"]), format="BGR")

    if do_norm:
        image, _ = norm_transform.apply_image_mask_pair(image, None)

    if "mask_gt" in data:
        mask_gt = data["mask_gt"]
        multi_mask_gt = data.get("multi_mask_gt", None)
    else:
        json_name = data.get("json_name")
        if json_name is not None:
            json_gt = json_load(json_name)
            multi_mask_gt = labelme2multichannel_mask(json_name) if stage == "benchmark" else None
            mask_gt = labelmejson_to_mask(json_gt)
        else:
            mask_gt = np.zeros(image.shape[:2], dtype=np.int32)
            multi_mask_gt = None

    if mask_gt.ndim == 2 and mask_gt.max() == 0:
        flow_gt = np.zeros((2, *mask_gt.shape), dtype=np.float32)
    else:
        flow_func = _labels_to_flows_for_type(flow_type)
        flow_gt = flow_func(mask_gt[None, ...], use_gpu=True)[0]
        flow_gt = flow_gt[2:]

    image = image.astype(np.float16)
    flow_gt = flow_gt.astype(np.float16)

    return {
        "image": image,
        "mask_gt": mask_gt,
        "multi_mask_gt": multi_mask_gt,
        "flow_gt": flow_gt,
        "file_name": str(data["file_name"]),
        "mask_name": str(data["mask_name"]) if data["mask_name"] else None,
    }

def _write_lmdb_shard(args):
    shard_path, indexed_source, stage, flow_type, do_norm, map_size = args
    shard_path = Path(shard_path)
    shard_label = shard_path.stem
    start_time = time.time()
    total = len(indexed_source)
    if shard_path.exists():
        shutil.rmtree(shard_path)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(shard_path), map_size=map_size)
    indices = [idx for idx, _ in indexed_source]
    txn = env.begin(write=True)
    txn.put(b'length', pickle.dumps(len(indexed_source)))
    txn.put(b'global_indices', pickle.dumps(indices))
    for local_count, (idx, data) in enumerate(indexed_source, 1):
        sample_data = _prepare_lmdb_sample(data, stage, flow_type, do_norm)
        txn.put(f'{idx}'.encode(), pickle.dumps(sample_data))
        if local_count == 1 or local_count % 100 == 0 or local_count == total:
            _progress(f"shard:{shard_label}", local_count, total, start_time)
        if local_count % 100 == 0:
            txn.commit()
            txn = env.begin(write=True)
    txn.commit()
    env.close()
    return str(shard_path), indices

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

def read_SEM_images_recursive(root, cache=False):
    root = Path(root)
    if not root.exists():
        return []

    image_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
    ret = []
    for im_dir in sorted(root.rglob("*")):
        if not im_dir.is_file() or im_dir.suffix.lower() not in image_exts:
            continue

        # In generated eval roots, annotations are optional. If sibling json/mask
        # folders exist, use matching files; otherwise inference falls back to an
        # empty mask placeholder when creating LMDB.
        mask_name = None
        json_name = None
        if im_dir.parent.name == "img":
            sample_root = im_dir.parent.parent
            json_candidate = sample_root / "json" / f"{im_dir.stem}.json"
            if json_candidate.exists():
                json_name = json_candidate

            mask_dir = sample_root / "mask"
            if mask_dir.exists():
                masks = list(mask_dir.glob(im_dir.stem + ".*"))
                if len(masks) == 1:
                    mask_name = masks[0]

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
        "SEMScenario_train",
        lambda: train_list
    )
    MetadataCatalog.get("SEMScenario_train").set(
        ignore_label=0,
    )
    DatasetCatalog.register(
        "SEMScenario_benchmark",
        lambda: benchmark_list
    )
    MetadataCatalog.get("SEMScenario_benchmark").set(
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
        do_norm=True
    ):
        """
        Args:
            lmdb_path: LMDB数据库路径
            create_if_missing: 如果数据库不存在，是否创建新的
            source_data_list: 用于生成源数据的函数，仅在create_if_missing=True时使用
        """
        self.lmdb_path = Path(lmdb_path)
        self.do_norm = do_norm
        self.flow_type = flow_type
        self.parts_path = self.lmdb_path.with_name(f"{self.lmdb_path.name}.parts")
        self.sharded = False
        self.idx_to_shard = {}
        self.shard_envs = {}
        self.env = None

        if flow_type == "cellpose":
            self.labels_to_flows = labels_to_flows
        elif flow_type == "omnipose":
            self.labels_to_flows = labels_to_flows_omnipose
        elif flow_type == "skeleton":
            self.labels_to_flows = labels_to_flows_skeleton
        else:
            raise ValueError(f"Invalid flow type: {flow_type}")
        self.stage = stage

        if not self.lmdb_path.exists() and self.parts_path.exists():
            if not self._load_sharded_lmdb(validate=True):
                if create_if_missing and source_data_list:
                    shutil.rmtree(self.parts_path)
                else:
                    raise RuntimeError(f"Invalid sharded LMDB parts at {self.parts_path}")

        if not self.lmdb_path.exists() and not self.parts_path.exists() and create_if_missing and source_data_list:
            synchronize()
            self._create_lmdb(source_data_list)
            synchronize()

        if self.parts_path.exists() and not self.lmdb_path.exists():
            if not self._load_sharded_lmdb(validate=True):
                raise RuntimeError(f"Invalid sharded LMDB parts at {self.parts_path}")
        else:
            self.env = lmdb.open(
                str(self.lmdb_path),
                readonly=True,
                lock=False,
                meminit=False
            )
        self.mode = mode
        self.white_list = white_list
        self.black_list = black_list
        if not self.sharded:
            with self.env.begin() as txn:
                self.length = pickle.loads(txn.get(b'length'))

    def _load_sharded_lmdb(self, validate=True):
        shard_paths = sorted(self.parts_path.glob("part*.lmdb"))
        if not shard_paths:
            return False

        idx_to_shard = {}
        for shard_path in shard_paths:
            env = lmdb.open(str(shard_path), readonly=True, lock=False, meminit=False)
            try:
                with env.begin(write=False) as txn:
                    indices_blob = txn.get(b'global_indices')
                    if indices_blob is None:
                        return False
                    indices = pickle.loads(indices_blob)
            finally:
                env.close()
            for idx in indices:
                if idx in idx_to_shard:
                    return False
                idx_to_shard[idx] = shard_path

        if not idx_to_shard:
            return False
        length = max(idx_to_shard) + 1
        if validate and set(idx_to_shard) != set(range(length)):
            return False

        self.sharded = True
        self.length = length
        self.idx_to_shard = idx_to_shard
        print(
            f"[lmdb] using sharded LMDB parts path={self.parts_path} "
            f"shards={len(shard_paths)} length={self.length}",
            flush=True,
        )
        return True

    def _get_shard_env(self, shard_path):
        shard_path = str(shard_path)
        env = self.shard_envs.get(shard_path)
        if env is None:
            env = lmdb.open(shard_path, readonly=True, lock=False, meminit=False)
            self.shard_envs[shard_path] = env
        return env
    
    def _create_lmdb(self, source_data_list, distributed=True):
        """创建新的LMDB数据库"""
        if (not distributed) or (is_main_process()):
            print(f"Creating new LMDB at {self.lmdb_path} on rank {get_local_rank()}")
            source_data = source_data_list
            
            # 估计数据库大小 (根据实际情况调整)
            map_size = len(source_data) * 1024 * 1024 * 200  # 假设每个样本约200MB
            workers = min(_lmdb_build_workers(), max(1, len(source_data)))
            if workers <= 1:
                env = lmdb.open(str(self.lmdb_path), map_size=map_size)
                txn = env.begin(write=True)
                txn.put(b'length', pickle.dumps(len(source_data)))
                pbar = tqdm.tqdm(source_data, desc="Creating LMDB", ncols=0)
                start_time = time.time()
                for idx, data in enumerate(pbar):
                    pbar.set_description(f"Creating LMDB [{'/'.join(Path(data['file_name']).parts[-4:])}]")
                    sample_data = _prepare_lmdb_sample(data, self.stage, self.flow_type, self.do_norm)
                    txn.put(f'{idx}'.encode(), pickle.dumps(sample_data))
                    done = idx + 1
                    if done == 1 or done % 100 == 0 or done == len(source_data):
                        _progress("single", done, len(source_data), start_time, extra=f"path={self.lmdb_path}")
                    if idx % 100 == 0:
                        txn.commit()
                        txn = env.begin(write=True)
                txn.commit()
                env.close()
            else:
                shard_root = self.lmdb_path.with_name(f"{self.lmdb_path.name}.parts")
                if shard_root.exists():
                    shutil.rmtree(shard_root)
                shard_root.mkdir(parents=True, exist_ok=True)

                indexed_source = list(enumerate(source_data))
                shards = [
                    indexed_source[worker_idx::workers]
                    for worker_idx in range(workers)
                ]
                shard_args = []
                for worker_idx, shard_items in enumerate(shards):
                    if not shard_items:
                        continue
                    shard_path = shard_root / f"part{worker_idx:03d}.lmdb"
                    shard_map_size = max(1024 * 1024 * 1024, len(shard_items) * 1024 * 1024 * 200)
                    shard_args.append((
                        str(shard_path),
                        shard_items,
                        self.stage,
                        self.flow_type,
                        self.do_norm,
                        shard_map_size,
                    ))

                shard_infos = []
                with ProcessPoolExecutor(max_workers=len(shard_args)) as ex:
                    futures = [ex.submit(_write_lmdb_shard, args) for args in shard_args]
                    for fut in tqdm.tqdm(as_completed(futures), total=len(futures), desc="Creating LMDB shards", ncols=0):
                        shard_infos.append(fut.result())

                total_indices = sum(len(indices) for _, indices in shard_infos)
                print(
                    f"[progress][lmdb:sharded-ready] shards={len(shard_infos)} "
                    f"samples={total_indices} path={shard_root}",
                    flush=True,
                )

        if distributed:
            synchronize()

        return 
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        if self.sharded:
            shard_path = self.idx_to_shard[idx]
            env = self._get_shard_env(shard_path)
        else:
            env = self.env
        with env.begin() as txn:
            data = pickle.loads(txn.get(f'{idx}'.encode()))
        return data
    
    def get_data_list(self):
        data_list = []
        if self.mode == "ALL":
            for i in range(self.length):
                lmdb_path = self.idx_to_shard[i] if self.sharded else self.lmdb_path
                data_list.append({"lmdb_path": lmdb_path, "idx": i})
            return data_list

        for i in range(self.length):
            # print(f'load {i}')
            data = self.__getitem__(i)
            # if data["mask_gt"].max() < 5:
            #     continue
            scene_name = Path(data["file_name"]).parent.parent.parent.name
            lmdb_path = self.idx_to_shard[i] if self.sharded else self.lmdb_path
            if self.mode == "WHITE_LIST":
                if scene_name in self.white_list:
                    data_list.append({"lmdb_path": lmdb_path, "idx": i})
            elif self.mode == "BLACK_LIST":
                if scene_name not in self.black_list:    
                    data_list.append({"lmdb_path": lmdb_path, "idx": i})
        return data_list

def register_sem_scenario_train_lmdb(cfg):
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

    scenes = [
        scene for scene in root.glob("./*")
        if scene.is_dir()
        and not (mode == "WHITE_LIST" and scene.stem not in white_list)
        and not (mode == "BLACK_LIST" and scene.stem in black_list)
    ]
    train_list = _collect_scenes_parallel(
        scenes,
        lambda scene: read_SEM_dataset(root / scene.stem / 'label'),
        "Loading train scenes",
    )
    
    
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
        do_norm=do_norm
    )

    if "SEMScenario_train_lmdb" in DatasetCatalog:
        DatasetCatalog.remove("SEMScenario_train_lmdb")
        MetadataCatalog.remove("SEMScenario_train_lmdb")
    # 注册数据集
    DatasetCatalog.register(
        "SEMScenario_train_lmdb",
        train_lmdb.get_data_list
    )
    MetadataCatalog.get("SEMScenario_train_lmdb").set(
        thing_classes=["particle"],
        ignore_label=0,
        evaluator_type="scenario_sem_seg",
    )
    

def register_sem_scenario_benchmark_lmdb(cfg):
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

    scenes = [
        scene for scene in root.glob("./*")
        if scene.is_dir()
        and not (mode == "WHITE_LIST" and scene.stem not in white_list)
        and not (mode == "BLACK_LIST" and scene.stem in black_list)
    ]
    benchmark_list = _collect_scenes_parallel(
        scenes,
        read_SEM_images_recursive,
        "Loading benchmark scenes",
    )
    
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
        do_norm=do_norm
    )

    if "SEMScenario_benchmark_lmdb" in DatasetCatalog:
        DatasetCatalog.remove("SEMScenario_benchmark_lmdb")
        MetadataCatalog.remove("SEMScenario_benchmark_lmdb")
    DatasetCatalog.register(
        "SEMScenario_benchmark_lmdb",
        benchmark_lmdb.get_data_list
    )
    MetadataCatalog.get("SEMScenario_benchmark_lmdb").set(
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
def register_crack_train_lmdb(cfg):
    """
    注册LMDB数据集到Detectron2
    """
    root = Path(cfg.Crack.ROOT)
    lmdb_root = cfg.Crack.LMDB_PATH
    lmdb_tag = cfg.Crack.TAG
    lmdb_dir = Path(lmdb_root) / lmdb_tag
    lmdb_dir.mkdir(exist_ok=True)

    mode = cfg.Crack.SCENE.MODE
    flow_type = cfg.Crack.get("FLOW_TYPE", "cellpose")
    do_norm = cfg.Crack.get("DO_NORM", True)

    white_list = []
    black_list = []
    if mode == "WHITE_LIST":
        cfg_white_list = cfg.Crack.SCENE.WHITE_LIST
        for item in cfg_white_list:
            if item.startswith("$"):
                white_list.extend(cfg.Crack.SCENE[item[1:]])
            else:
                white_list.append(item)
    elif mode == "BLACK_LIST":
        cfg_black_list = cfg.Crack.SCENE.BLACK_LIST
        for item in cfg_black_list:
            if item.startswith("$"):
                black_list.extend(cfg.Crack.SCENE[item[1:]])
            else:
                black_list.append(item)
    elif mode == "ALL":
        pass

    train_list = []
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
        do_norm=do_norm
    )

    if "Crack_train" in DatasetCatalog:
        DatasetCatalog.remove("Crack_train")
        MetadataCatalog.remove("Crack_train")
    # 注册数据集
    DatasetCatalog.register(
        "Crack_train",
        train_lmdb.get_data_list
    )
    MetadataCatalog.get("Crack_train").set(
        thing_classes=["particle"],
        ignore_label=0,
        evaluator_type="scenario_sem_seg",
    )
    

def register_crack_benchmark_lmdb(cfg):
    """
    注册LMDB数据集到Detectron2
    """
    root = Path(cfg.Crack.ROOT)
    lmdb_root = cfg.Crack.LMDB_PATH
    lmdb_tag = cfg.Crack.TAG
    lmdb_dir = Path(lmdb_root) / lmdb_tag
    lmdb_dir.mkdir(exist_ok=True)

    #mode = "ALL"
    mode = cfg.Crack.SCENE.MODE
    flow_type = cfg.Crack.get("FLOW_TYPE", "cellpose")
    do_norm = cfg.Crack.get("DO_NORM", True)
    white_list = []
    black_list = []
    if mode == "WHITE_LIST":
        cfg_white_list = cfg.Crack.WHITE_LIST
        for item in cfg_white_list:
            if item.startswith("$"):
                white_list.extend(cfg.Crack.SCENE[item[1:]])
            else:
                white_list.append(item)
    elif mode == "BLACK_LIST":
        cfg_black_list = cfg.Crack.SCENE.BLACK_LIST
        for item in cfg_black_list:
            if item.startswith("$"):
                black_list.extend(cfg.Crack.SCENE[item[1:]])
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
        do_norm=do_norm
    )

    if "Crack_benchmark" in DatasetCatalog:
        DatasetCatalog.remove("Crack_benchmark")
        MetadataCatalog.remove("Crack_benchmark")
    DatasetCatalog.register(
        "Crack_benchmark",
        benchmark_lmdb.get_data_list
    )
    MetadataCatalog.get("Crack_benchmark").set(
        thing_classes=["particle"],
        ignore_label=0,
        evaluator_type="semantic_sem_seg",
    )



def register_agglomeration_train_lmdb(cfg):
    """
    注册LMDB数据集到Detectron2
    """
    root = Path(cfg.Agglomeration.ROOT)
    lmdb_root = cfg.Agglomeration.LMDB_PATH
    lmdb_tag = cfg.Agglomeration.TAG
    lmdb_dir = Path(lmdb_root) / lmdb_tag
    lmdb_dir.mkdir(exist_ok=True)

    mode = cfg.Agglomeration.SCENE.MODE
    flow_type = cfg.Agglomeration.get("FLOW_TYPE", "cellpose")
    do_norm = cfg.Agglomeration.get("DO_NORM", True)

    white_list = []
    black_list = []
    if mode == "WHITE_LIST":
        cfg_white_list = cfg.Agglomeration.SCENE.WHITE_LIST
        for item in cfg_white_list:
            if item.startswith("$"):
                white_list.extend(cfg.Agglomeration.SCENE[item[1:]])
            else:
                white_list.append(item)
    elif mode == "BLACK_LIST":
        cfg_black_list = cfg.Agglomeration.SCENE.BLACK_LIST
        for item in cfg_black_list:
            if item.startswith("$"):
                black_list.extend(cfg.Agglomeration.SCENE[item[1:]])
            else:
                black_list.append(item)
    elif mode == "ALL":
        pass

    train_list = []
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
        do_norm=do_norm
    )

    if "Agglomeration_train" in DatasetCatalog:
        DatasetCatalog.remove("Agglomeration_train")
        MetadataCatalog.remove("Agglomeration_train")
    # 注册数据集
    DatasetCatalog.register(
        "Agglomeration_train",
        train_lmdb.get_data_list
    )
    MetadataCatalog.get("Agglomeration_train").set(
        thing_classes=["particle"],
        ignore_label=0,
        evaluator_type="scenario_sem_seg",
    )
    

def register_agglomeration_benchmark_lmdb(cfg):
    """
    注册LMDB数据集到Detectron2
    """
    root = Path(cfg.Agglomeration.ROOT)
    lmdb_root = cfg.Agglomeration.LMDB_PATH
    lmdb_tag = cfg.Agglomeration.TAG
    lmdb_dir = Path(lmdb_root) / lmdb_tag
    lmdb_dir.mkdir(exist_ok=True)

    #mode = "ALL"
    mode = cfg.Agglomeration.SCENE.MODE
    flow_type = cfg.Agglomeration.get("FLOW_TYPE", "cellpose")
    do_norm = cfg.Agglomeration.get("DO_NORM", True)
    white_list = []
    black_list = []
    if mode == "WHITE_LIST":
        cfg_white_list = cfg.Agglomeration.WHITE_LIST
        for item in cfg_white_list:
            if item.startswith("$"):
                white_list.extend(cfg.Agglomeration.SCENE[item[1:]])
            else:
                white_list.append(item)
    elif mode == "BLACK_LIST":
        cfg_black_list = cfg.Agglomeration.SCENE.BLACK_LIST
        for item in cfg_black_list:
            if item.startswith("$"):
                black_list.extend(cfg.Agglomeration.SCENE[item[1:]])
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
        do_norm=do_norm
    )

    if "Agglomeration_benchmark" in DatasetCatalog:
        DatasetCatalog.remove("Agglomeration_benchmark")
        MetadataCatalog.remove("Agglomeration_benchmark")
    DatasetCatalog.register(
        "Agglomeration_benchmark",
        benchmark_lmdb.get_data_list
    )
    MetadataCatalog.get("Agglomeration_benchmark").set(
        thing_classes=["particle"],
        ignore_label=0,
        evaluator_type="semantic_sem_seg",
    )

def register_direction_train_lmdb(cfg):
    """
    注册LMDB数据集到Detectron2
    """
    root = Path(cfg.GROWTH_DIRECTION.ROOT)
    lmdb_root = cfg.GROWTH_DIRECTION.LMDB_PATH
    lmdb_tag = cfg.GROWTH_DIRECTION.TAG
    lmdb_dir = Path(lmdb_root) / lmdb_tag
    lmdb_dir.mkdir(exist_ok=True)

    mode = cfg.GROWTH_DIRECTION.SCENE.MODE
    flow_type = cfg.GROWTH_DIRECTION.get("FLOW_TYPE", "cellpose")
    do_norm = cfg.GROWTH_DIRECTION.get("DO_NORM", True)

    white_list = []
    black_list = []
    if mode == "WHITE_LIST":
        cfg_white_list = cfg.GROWTH_DIRECTION.SCENE.WHITE_LIST
        for item in cfg_white_list:
            if item.startswith("$"):
                white_list.extend(cfg.GROWTH_DIRECTION.SCENE[item[1:]])
            else:
                white_list.append(item)
    elif mode == "BLACK_LIST":
        cfg_black_list = cfg.GROWTH_DIRECTION.SCENE.BLACK_LIST
        for item in cfg_black_list:
            if item.startswith("$"):
                black_list.extend(cfg.GROWTH_DIRECTION.SCENE[item[1:]])
            else:
                black_list.append(item)
    elif mode == "ALL":
        pass

    train_list = []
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
        do_norm=do_norm
    )

    if "Direction_train" in DatasetCatalog:
        DatasetCatalog.remove("Direction_train")
        MetadataCatalog.remove("Direction_train")
    # 注册数据集
    DatasetCatalog.register(
        "Direction_train",
        train_lmdb.get_data_list
    )
    MetadataCatalog.get("Direction_train").set(
        thing_classes=["particle"],
        ignore_label=0,
        evaluator_type="scenario_sem_seg",
    )

def register_direction_benchmark_lmdb(cfg):
    """
    注册LMDB数据集到Detectron2
    """
    root = Path(cfg.GROWTH_DIRECTION.ROOT)
    lmdb_root = cfg.GROWTH_DIRECTION.LMDB_PATH
    lmdb_tag = cfg.GROWTH_DIRECTION.TAG
    lmdb_dir = Path(lmdb_root) / lmdb_tag
    lmdb_dir.mkdir(exist_ok=True)

    #mode = "ALL"
    mode = cfg.GROWTH_DIRECTION.SCENE.MODE
    flow_type = cfg.GROWTH_DIRECTION.get("FLOW_TYPE", "cellpose")
    do_norm = cfg.GROWTH_DIRECTION.get("DO_NORM", True)
    white_list = []
    black_list = []
    if mode == "WHITE_LIST":
        cfg_white_list = cfg.GROWTH_DIRECTION.SCENE.WHITE_LIST
        for item in cfg_white_list:
            if item.startswith("$"):
                white_list.extend(cfg.GROWTH_DIRECTION.SCENE[item[1:]])
            else:
                white_list.append(item)
    elif mode == "BLACK_LIST":
        cfg_black_list = cfg.GROWTH_DIRECTION.SCENE.BLACK_LIST
        for item in cfg_black_list:
            if item.startswith("$"):
                black_list.extend(cfg.GROWTH_DIRECTION.SCENE[item[1:]])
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
        do_norm=do_norm
    )

    if "Direction_benchmark" in DatasetCatalog:
        DatasetCatalog.remove("Direction_benchmark")
        MetadataCatalog.remove("Direction_benchmark")
    DatasetCatalog.register(
        "Direction_benchmark",
        benchmark_lmdb.get_data_list
    )
    MetadataCatalog.get("Direction_benchmark").set(
        thing_classes=["particle"],
        ignore_label=0,
        evaluator_type="scenario_sem_seg",
    ) 