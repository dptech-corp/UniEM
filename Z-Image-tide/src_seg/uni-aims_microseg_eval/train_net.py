# ------------------------------------------------------------------------
# Copyright (c) MicroSoft, Inc. and its affiliates.
# Modified from OpenSeed https://github.com/IDEA-Research/OpenSeed by Feng Li (fliay@connect.ust.hk).
# ------------------------------------------------------------------------
# 设置环境变量 - 必须在所有import之前设置
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ['ALBUMENTATIONS_DISABLE_VERSION_CHECK'] = '1'
os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'
os.environ["NUMEXPR_MAX_THREADS"] = "16"
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# 添加更多镜像相关环境变量
os.environ['HF_HUB_OFFLINE'] = '0'
# os.environ['TRANSFORMERS_CACHE'] = os.path.expanduser('~/.cache/huggingface')
# os.environ['HF_HOME'] = os.path.expanduser('~/.cache/huggingface')

try:
    from shapely.errors import ShapelyDeprecationWarning
    import warnings
    warnings.filterwarnings('ignore', category=ShapelyDeprecationWarning)
except:
    pass

import copy
import itertools
import logging
#logging.disable(logging.WARNING)  
import time
from pathlib import Path
from typing import Any, Dict, List, Set

from datetime import timedelta
import torch
import wandb
import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg, LazyConfig
from detectron2.projects.deeplab import add_deeplab_config, build_lr_scheduler
from detectron2.utils.logger import setup_logger

# dataloader and evaluator
from datasets import (
    build_train_dataloader,
    build_eval_dataloader,
)
from evaluation import build_evaluator
import random
from detectron2.engine import (
    DefaultTrainer,
    default_argument_parser,
    default_setup,
    hooks,
    launch,
    create_ddp_model,
    AMPTrainer,
    SimpleTrainer
)
import weakref

from models import build_base_model
# from models import build_model
from models.BaseModel import MODELS as base_model_dict
from datasets import register_configed_dataset

logger = logging.getLogger(__name__)
logging.basicConfig(level = logging.INFO)
import json
import numpy as np
from pycocotools import mask as maskUtils

def save_labelme_json(image_path, outputs, class_names):
    """
    image_path: 原图路径
    outputs: 模型输出实例 (Instances)
    class_names: 类别名称列表
    """
    instances = outputs["instances"].to("cpu")
    scores = instances.scores.tolist()
    classes = instances.pred_classes.tolist()
    
    # 初始化 labelme 结构
    labelme_data = {
        "version": "4.5.6",
        "flags": {},
        "shapes": [],
        "imagePath": os.path.basename(image_path),
        "imageData": None,
        "imageHeight": instances.image_size[0],
        "imageWidth": instances.image_size[1],
    }

    # 提取多边形 (Mask -> Polygons)
    if instances.has("pred_masks"):
        masks = instances.pred_masks.numpy()
        for i in range(len(masks)):
            # 将 mask 转换为多边形点集
            import cv2
            mask = masks[i].astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                if len(contour) < 3: continue # 过滤无效点
                points = contour.reshape(-1, 2).tolist()
                
                shape = {
                    "label": class_names[classes[i]],
                    "points": points,
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {}
                }
                labelme_data["shapes"].append(shape)
                
    # 如果只有 box
    elif instances.has("pred_boxes"):
        boxes = instances.pred_boxes.tensor.numpy()
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes[i]
            shape = {
                "label": class_names[classes[i]],
                "points": [[float(x1), float(y1)], [float(x2), float(y2)]],
                "group_id": None,
                "shape_type": "rectangle",
                "flags": {}
            }
            labelme_data["shapes"].append(shape)

    # 保存到原图旁边
    json_path = os.path.splitext(image_path)[0] + ".json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(labelme_data, f, ensure_ascii=False, indent=2)
class Trainer(DefaultTrainer):
    """
    Extension of the Trainer class adapted to MaskFormer.
    """
    def __init__(self, cfg):
        super(DefaultTrainer, self).__init__()
        logger = logging.getLogger("detectron2")
        if not logger.isEnabledFor(logging.INFO):  # setup_logger is not called for d2
            setup_logger()
        cfg = Trainer.auto_scale_workers(cfg, comm.get_world_size())

        # Log training configuration
        if comm.is_main_process():
            logger.info("=" * 50)
            logger.info("Training Configuration:")
            logger.info(f"  World Size (GPUs): {comm.get_world_size()}")
            logger.info(f"  Total Batch Size (train/test): {cfg.TRAIN.BATCH_SIZE_TOTAL}/{cfg.TEST.BATCH_SIZE_TOTAL}")
            logger.info(f"  Per-GPU Batch Size (train/test): {cfg.TRAIN.BATCH_SIZE_TOTAL // comm.get_world_size()}/{cfg.TEST.BATCH_SIZE_TOTAL // comm.get_world_size()}")
            logger.info(f"  Base Learning Rate: {cfg.SOLVER.BASE_LR}")
            logger.info(f"  Max Iterations: {cfg.SOLVER.MAX_ITER}")
            logger.info("=" * 50)

        # Assume these objects must be constructed in this order.
        model = self.build_model(cfg)
        optimizer = self.build_optimizer(cfg, model)
        data_loader = self.build_train_loader(cfg)

        model = create_ddp_model(model, broadcast_buffers=False, find_unused_parameters=True)
        if cfg.SOLVER.AMP.ENABLED:
            dtype = cfg.SOLVER.AMP.get("DTYPE", 'float16')
            if dtype == 'float16':
                dtype = torch.float16
            if dtype == 'bfloat16':
                dtype = torch.bfloat16
            self._trainer = AMPTrainer(model, data_loader, optimizer, precision=dtype)
        else:
            self._trainer = SimpleTrainer(model, data_loader, optimizer)

        self.scheduler = self.build_lr_scheduler(cfg, optimizer)

        # add model EMA
        kwargs = {
            'trainer': weakref.proxy(self),
        }
        # kwargs.update(model_ema.may_get_ema_checkpointer(cfg, model)) TODO: release ema training for large models
        self.checkpointer = DetectionCheckpointer(
            # Assume you want to save checkpoints together with logs/statistics
            model,
            cfg['OUTPUT_DIR'],
            **kwargs,
        )
        self.start_iter = 0
        self.max_iter = cfg['SOLVER']['MAX_ITER']
        self.cfg = cfg

        self.register_hooks(self.build_hooks())
        # TODO: release model conversion checkpointer from DINO to MaskDINO
        self.checkpointer = DetectionCheckpointer(
            # Assume you want to save checkpoints together with logs/statistics
            model,
            cfg['OUTPUT_DIR'],
            **kwargs,
        )
        # TODO: release GPU cluster submit scripts based on submitit for multi-node training

    def build_hooks(self):
        """
        Build a list of default hooks, including timing, evaluation,
        checkpointing, lr scheduling, precise BN, writing events.

        Returns:
            list[HookBase]:
        """
        cfg = copy.deepcopy(self.cfg)
        cfg.DATALOADER.NUM_WORKERS = 0  # save some memory and time for PreciseBN
        ret = [
            hooks.IterationTimer(),
            hooks.LRScheduler(),
            None,
        ]

        # Do PreciseBN before checkpointer, because it updates the model and need to
        # be saved by checkpointer.
        # This is not always the best: if checkpointing has a different frequency,
        # some checkpoints may have more precise statistics than others.
        if comm.is_main_process():
            ret.append(hooks.PeriodicCheckpointer(self.checkpointer, cfg.SOLVER.CHECKPOINT_PERIOD))

        def test_and_save_results():
            self._last_eval_results = self.test(self.cfg, self.model)
            return self._last_eval_results

        # Do evaluation after checkpointer, because then if it fails,
        # we can use the saved checkpoint to debug.
        ret.append(hooks.EvalHook(cfg.TEST.EVAL_PERIOD, test_and_save_results))

        if comm.is_main_process():
            # Here the default print/log frequency of each writer is used.
            # run writers in the end, so that evaluation metrics are written
            ret.append(hooks.PeriodicWriter(self.build_writers(), period=20))
        return ret

    @classmethod
    def build_model(cls, cfg):
        """
        Returns:
            torch.nn.Module:

        It now calls :func:`detectron2.modeling.build_model`.
        Overwrite it if you'd like a different model.
        """
        # model = BaseModel(cfg, build_model(cfg)).cuda()
        model = build_base_model(cfg).cuda()
        logger = logging.getLogger(__name__)
        #logger.info("Model:\n{}".format(model))
        return model

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return build_evaluator(cfg, dataset_name, output_folder=output_folder)

    @classmethod
    def build_train_loader(cls, cfg):
        return build_train_dataloader(cfg, )

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        # import ipdb; ipdb.set_trace()
        loader = build_eval_dataloader(cfg, )
        return loader

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        """
        It now calls :func:`detectron2.solver.build_lr_scheduler`.
        Overwrite it if you'd like a different scheduler.
        """
        return build_lr_scheduler(cfg, optimizer)

    @classmethod
    def build_optimizer(cls, cfg, model):
        cfg_solver = cfg['SOLVER']
        weight_decay_norm = cfg_solver['WEIGHT_DECAY_NORM']
        weight_decay_embed = cfg_solver['WEIGHT_DECAY_EMBED']
        weight_decay_bias = cfg_solver.get('WEIGHT_DECAY_BIAS', 0.0)

        defaults = {}
        defaults["lr"] = cfg_solver['BASE_LR']
        defaults["weight_decay"] = cfg_solver['WEIGHT_DECAY']

        norm_module_types = (
            torch.nn.BatchNorm1d,
            torch.nn.BatchNorm2d,
            torch.nn.BatchNorm3d,
            torch.nn.SyncBatchNorm,
            # NaiveSyncBatchNorm inherits from BatchNorm2d
            torch.nn.GroupNorm,
            torch.nn.InstanceNorm1d,
            torch.nn.InstanceNorm2d,
            torch.nn.InstanceNorm3d,
            torch.nn.LayerNorm,
            torch.nn.LocalResponseNorm,
        )

        lr_multiplier = cfg['SOLVER']['LR_MULTIPLIER']

        params: List[Dict[str, Any]] = []
        memo: Set[torch.nn.parameter.Parameter] = set()
        for module_name, module in model.named_modules():
            for module_param_name, value in module.named_parameters(recurse=False):
                if not value.requires_grad:
                    continue
                # Avoid duplicating parameters
                if value in memo:
                    continue
                memo.add(value)

                hyperparams = copy.copy(defaults)

                for key, lr_mul in lr_multiplier.items():
                    if key in "{}.{}".format(module_name, module_param_name):
                        hyperparams["lr"] = hyperparams["lr"] * lr_mul
                        if comm.is_main_process():
                            logger.info("[{}]: Modify Learning rate of {}: {}".format(key, 
                                "{}.{}".format(module_name, module_param_name), lr_mul))
                        

                if (
                        "relative_position_bias_table" in module_param_name
                        or "absolute_pos_embed" in module_param_name
                ):
                    hyperparams["weight_decay"] = 0.0
                if isinstance(module, norm_module_types):
                    hyperparams["weight_decay"] = weight_decay_norm
                if isinstance(module, torch.nn.Embedding):
                    hyperparams["weight_decay"] = weight_decay_embed
                if "bias" in module_name:
                    hyperparams["weight_decay"] = weight_decay_bias
                params.append({"params": [value], **hyperparams})

        def maybe_add_full_model_gradient_clipping(optim):
            # detectron2 doesn't have full model gradient clipping now
            clip_norm_val = cfg_solver['CLIP_GRADIENTS']['CLIP_VALUE']
            enable = (
                    cfg_solver['CLIP_GRADIENTS']['ENABLED']
                    and cfg_solver['CLIP_GRADIENTS']['CLIP_TYPE'] == "full_model"
                    and clip_norm_val > 0.0
            )

            class FullModelGradientClippingOptimizer(optim):
                def step(self, closure=None):
                    all_params = itertools.chain(*[x["params"] for x in self.param_groups])
                    torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                    super().step(closure=closure)

            return FullModelGradientClippingOptimizer if enable else optim

        optimizer_type = cfg_solver['OPTIMIZER']
        if optimizer_type == "SGD":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
                params, lr=cfg_solver['BASE_LR'], momentum=cfg_solver['MOMENTUM']
            )
        elif optimizer_type == "ADAMW":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
                params, lr=cfg_solver['BASE_LR'], eps=cfg_solver['ADAM_EPS']
            )
        else:
            raise NotImplementedError(f"no optimizer type {optimizer_type}")
        # 对齐weight decay
        #optimizer = torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=1e-4)
        return optimizer

    @staticmethod
    def auto_scale_workers(cfg, num_workers: int):
        """
        Returns:
            CfgNode: a new config. Same as original if ``cfg.SOLVER.REFERENCE_WORLD_SIZE==0``.
        """
        old_world_size = cfg.SOLVER.REFERENCE_WORLD_SIZE
        if old_world_size == 0:
            return cfg
        cfg = copy.deepcopy(cfg)
        # frozen = cfg.is_frozen()
        # cfg.defrost()

        assert (
                cfg.SOLVER.IMS_PER_BATCH % old_world_size == 0
        ), "Invalid REFERENCE_WORLD_SIZE in config!"
        scale = num_workers / old_world_size
        bs = cfg.SOLVER.IMS_PER_BATCH = int(round(cfg.SOLVER.IMS_PER_BATCH * scale))
        cfg.TRAIN.BATCH_SIZE_TOTAL = cfg.TEST.BATCH_SIZE_TOTAL = bs
        lr = cfg.SOLVER.BASE_LR = cfg.SOLVER.BASE_LR * scale
        max_iter = cfg.SOLVER.MAX_ITER = int(round(cfg.SOLVER.MAX_ITER / scale))
        warmup_iter = cfg.SOLVER.WARMUP_ITERS = int(round(cfg.SOLVER.WARMUP_ITERS / scale))
        cfg.SOLVER.STEPS = tuple(int(round(s / scale)) for s in cfg.SOLVER.STEPS)
        cfg.TEST.EVAL_PERIOD = int(round(cfg.TEST.EVAL_PERIOD / scale))
        cfg.SOLVER.CHECKPOINT_PERIOD = int(round(cfg.SOLVER.CHECKPOINT_PERIOD / scale))
        cfg.SOLVER.REFERENCE_WORLD_SIZE = num_workers  # maintain invariant
        
        logger = logging.getLogger(__name__)
        logger.info(
            f"Auto-scaling the config to batch_size={bs}, learning_rate={lr}, "
            f"max_iter={max_iter}, warmup={warmup_iter}."
        )
        return cfg

    
  
    
    
    @classmethod
    def test(cls, cfg, model, evaluators=None):
        from utils.misc import hook_metadata, hook_switcher, hook_opt
        from detectron2.data import MetadataCatalog
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor
        import cv2
        import json
        import numpy as np
        import os
        import torch

        dataset_names = cfg['DATASETS']['TEST']
        dataloaders = cls.build_test_loader(cfg, dataset_name=None)
        model = model.eval().cuda()
        json_workers = max(1, int(os.environ.get("SEG_JSON_WORKERS", min(16, os.cpu_count() or 8))))
        max_pending = max(json_workers, int(os.environ.get("SEG_JSON_MAX_PENDING", json_workers * 4)))

        def resolve_json_path(img_path):
            try:
                rel_path = os.path.relpath(img_path, cfg.SEM_SCENARIO.ROOT)
            except (AttributeError, ValueError):
                rel_path = os.path.basename(img_path)

            parts = rel_path.split(os.sep)
            if parts and parts[0] == "__mask__":
                out_dir = os.environ.get("SEG_COMBINED_MASK_OUTPUT_DIR", cfg.OUTPUT_DIR)
                rel_path = os.path.join(*parts[1:]) if len(parts) > 1 else os.path.basename(img_path)
            elif parts and parts[0] == "__gen__":
                out_dir = os.environ.get("SEG_COMBINED_GEN_OUTPUT_DIR", cfg.OUTPUT_DIR)
                rel_path = os.path.join(*parts[1:]) if len(parts) > 1 else os.path.basename(img_path)
            else:
                out_dir = cfg.OUTPUT_DIR
            json_rel = os.path.splitext(rel_path)[0] + ".json"
            return os.path.join(out_dir, json_rel)

        def save_instance_mask_json(img_path, cur_masks):
            h, w = cur_masks.shape[:2]
            labelme_json = {
                "version": "4.5.6",
                "shapes": [],
                "imagePath": os.path.basename(img_path),
                "imageData": None,
                "imageHeight": h,
                "imageWidth": w,
            }

            unique_ids = np.unique(cur_masks)
            unique_ids = unique_ids[unique_ids != 0]
            for obj_id in unique_ids:
                binary_mask = (cur_masks == obj_id).astype(np.uint8)
                contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    if len(contour) < 3:
                        continue
                    epsilon = 1.0
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    if len(approx) < 3:
                        continue
                    points = approx.reshape(-1, 2).astype(float).tolist()
                    labelme_json["shapes"].append({
                        "label": "Object",
                        "points": points,
                        "group_id": None,
                        "shape_type": "polygon",
                        "flags": {}
                    })

            save_path = resolve_json_path(img_path)
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(labelme_json, f, ensure_ascii=False, indent=2)
            return save_path

        def drain_done(pending, force=False):
            while pending and (force or pending[0].done() or len(pending) >= max_pending):
                fut = pending.popleft()
                fut.result()
        
        for dataloader, dataset_name in zip(dataloaders, dataset_names):
            total = len(dataloader)
            pending_writes = deque()
            submitted_writes = 0
            with ThreadPoolExecutor(max_workers=json_workers) as writer_pool, torch.no_grad():
                for idx, batch in enumerate(dataloader):
                    with torch.autocast(device_type='cuda', enabled=cfg.TEST.AUTOCAST.ENABLED):
                        outputs = model(batch)
                    
                    for i in range(len(batch)):
                        img_path = batch[i]["file_name"]
                        res_per_img = outputs[i]
                        
                        if 'instance_mask' not in res_per_img:
                            continue
                            
                        cur_masks = res_per_img['instance_mask']
                        if isinstance(cur_masks, torch.Tensor):
                            cur_masks = cur_masks.detach().cpu().numpy()
                        pending_writes.append(writer_pool.submit(save_instance_mask_json, img_path, cur_masks))
                        submitted_writes += 1
                        drain_done(pending_writes)

                    if idx % 5 == 0:
                        print(f"进度: {idx}/{total} batch 已处理, json_pending={len(pending_writes)}, json_submitted={submitted_writes}", flush=True)
                drain_done(pending_writes, force=True)
                print(f"[progress][json-writer] completed={submitted_writes} workers={json_workers}", flush=True)

        return {}
    # def test(cls, cfg, model, evaluators=None):
    #     from utils.misc import hook_metadata, hook_switcher, hook_opt
    #     from detectron2.utils.logger import log_every_n_seconds
    #     import datetime
    #     # build dataloade
    #     dataloaders = cls.build_test_loader(cfg, dataset_name=None)
    #     dataset_names = cfg['DATASETS']['TEST']
    #     model = model.eval().cuda()
    #     model_without_ddp = model
    #     if type(model) not in base_model_dict.values():
    #         model_without_ddp = model.module
       

    #     for dataloader, dataset_name in zip(dataloaders, dataset_names):
    #         # build evaluator
    #         evaluator = build_evaluator(cfg, dataset_name, cfg['OUTPUT_DIR'])
    #         evaluator.reset()
    #         with torch.no_grad():
    #             # setup task

    #             hook_switcher(model_without_ddp, dataset_name)
    #             # setup timer
    #             total = len(dataloader)
    #             num_warmup = min(5, total - 1)
    #             start_time = time.perf_counter()
    #             total_data_time = 0
    #             total_compute_time = 0
    #             total_eval_time = 0
    #             start_data_time = time.perf_counter()

    #             for idx, batch in enumerate(dataloader):
    #                 total_data_time += time.perf_counter() - start_data_time
    #                 if idx == num_warmup:
    #                     start_time = time.perf_counter()
    #                     total_data_time = 0
    #                     total_compute_time = 0
    #                     total_eval_time = 0
    #                 start_compute_time = time.perf_counter()

    #                 # forward 
    #                 # fuck you fp16
    #                 #with torch.autocast(device_type='cuda', dtype=torch.float16):
    #                     # import ipdb; ipdb.set_trace()
    #                 with torch.autocast(device_type='cuda', enabled=cfg.TEST.AUTOCAST.ENABLED):
    #                     outputs = model(batch)
                        
                    
                    
    #                 total_compute_time += time.perf_counter() - start_compute_time
    #                 start_eval_time = time.perf_counter()

    #                 evaluator.process(batch, outputs)
    #                 total_eval_time += time.perf_counter() - start_eval_time

    #                 iters_after_start = idx + 1 - num_warmup * int(idx >= num_warmup)
    #                 data_seconds_per_iter = total_data_time / iters_after_start
    #                 compute_seconds_per_iter = total_compute_time / iters_after_start
    #                 eval_seconds_per_iter = total_eval_time / iters_after_start
    #                 total_seconds_per_iter = (time.perf_counter() - start_time) / iters_after_start

    #                 if comm.is_main_process() and (idx >= num_warmup * 2 or compute_seconds_per_iter > 5):
    #                     eta = datetime.timedelta(seconds=int(total_seconds_per_iter * (total - idx - 1)))
    #                     log_every_n_seconds(
    #                         logging.INFO,
    #                         (
    #                             f"Inference done {idx + 1}/{total}. "
    #                             f"Dataloading: {data_seconds_per_iter:.4f} s/iter. "
    #                             f"Inference: {compute_seconds_per_iter:.4f} s/iter. "
    #                             f"Eval: {eval_seconds_per_iter:.4f} s/iter. "
    #                             f"Total: {total_seconds_per_iter:.4f} s/iter. "
    #                             f"ETA={eta}"
    #                         ),
    #                         n=5,
    #                     )
    #                 start_data_time = time.perf_counter()

    #         # evaluate
    #         results = evaluator.evaluate()
    #     model = model.train().cuda()

    def after_train(self):
        super().after_train()
        # Explicitly close LMDB in the mapper to release memory after training
        # if hasattr(self.data_loader.dataset, 'mapper'):
        #     try:
        #         self.data_loader.dataset.mapper.close()
        #         logger.info("Closed LMDB mapper after training.")
        #     except AttributeError:
        #         logger.info("Mapper does not have 'close' method, skipping explicit LMDB cleanup.")

def setup(args):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg()
    cfg = LazyConfig.load(args.config_file)
    cfg = LazyConfig.apply_overrides(cfg, args.opts)
    # cfg.freeze()
    default_setup(cfg, args)
    setup_logger(output=cfg.OUTPUT_DIR, distributed_rank=comm.get_rank(), name="evaluation")
    setup_logger(output=cfg.OUTPUT_DIR, distributed_rank=comm.get_rank(), name="datasets")
    setup_logger(output=cfg.OUTPUT_DIR, distributed_rank=comm.get_rank(), name="semantic_sam")
    return cfg


def main(args=None):
    cfg = setup(args)
    print("Command cfg:", cfg)
    # 默认dataset是在import时自动注册的，但这样无法使用config配置dataset
    # 如果在build期间注册，则multigpu时会重复注册
    # 所以需要一个函数，在load config之后启动trainer之前注册dataset
    register_configed_dataset(cfg)

    if args.eval_only:
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        res = Trainer.test(cfg, model)
        if cfg.TEST.AUG.ENABLED:
            res.update(Trainer.test_with_TTA(cfg, model))
        return res
    
    if "WANDB" in cfg and cfg.WANDB.ENABLED and comm.is_main_process():
        project = cfg.WANDB.PROJECT
        name = cfg.WANDB.NAME if cfg.WANDB.NAME else Path(cfg.OUTPUT_DIR).name
        if is_wandb_logged_in():
            logger.info("Logged in to wandb")
        else:
            logger.info("Checking ./configs/_wandb_api_key.txt and env var to find wandb key")
            wandb_login()
        wandb.init(project=project, name=name, sync_tensorboard=True, resume="auto")

    trainer = Trainer(cfg)
    if len(args.lang_weight)>0:
        # load language weight for semantic
        import copy
        weight = copy.deepcopy(trainer.cfg.MODEL.WEIGHTS)
        trainer.cfg.MODEL.WEIGHTS = args.lang_weight
        print("load original language language weight!!!!!!")
        trainer.resume_or_load(resume=args.resume)
        trainer.cfg.MODEL.WEIGHTS = weight
    print("load pretrained model weight!!!!!!")
    trainer.resume_or_load(resume=args.resume)
    
    return trainer.train()

def is_wandb_logged_in():
    try:
        return wandb.api.api_key is not None and len(wandb.api.api_key) > 0
    except:
        return False

def wandb_login(api_key_file="./configs/_wandb_api_key.txt", key=None):
    if key is None:
        key = get_wandb_api_key(api_key_file)
    wandb.login(key=key)

def get_wandb_api_key(api_key_file="./config/_wandb_api_key.txt"):
    import os
    try:
        return os.environ["WANDB_API_KEY"]
    except KeyError:
        with open(api_key_file, "r") as f:
            key = f.read()
        return key.strip()
                
if __name__ == "__main__":
    # main()
    parser = default_argument_parser()
    parser.add_argument('--eval_only', action='store_true')
    parser.add_argument('--EVAL_FLAG', type=int, default=1)
    parser.add_argument('--lang_weight', type=str, default='')
    args = parser.parse_args()
    port = random.randint(1000, 20000)
    args.dist_url = 'tcp://127.0.0.1:' + str(port)
    print("Command Line Args:", args)
    print("pwd:", os.getcwd())

    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
        timeout=timedelta(minutes=240) # 4 hours making lmdb
    )
