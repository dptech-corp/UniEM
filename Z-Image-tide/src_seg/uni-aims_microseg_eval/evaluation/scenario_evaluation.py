import os
import time
import lmdb
import pickle
import logging
import itertools
from os.path import dirname, basename
import numpy as np
from pathlib import Path
from typing import Dict, List
from detectron2.utils.comm import all_gather, is_main_process, synchronize, get_local_rank
from detectron2.evaluation.evaluator import DatasetEvaluator
from uniaims.analysis.benchmark import ScenarioEvaluator

def unnormalize_image(image):
    # Unnormalize image from normalized range to [0, 255]
    # Assumes image is a numpy array or tensor with shape (C, H, W) or (H, W, C)
    if image.ndim == 3 and image.shape[0] <= 3:  # (C, H, W) format
        for c in range(image.shape[0]):
            if image[c].max() != image[c].min():
                image[c] = (image[c] - image[c].min()) / (image[c].max() - image[c].min()) * 255
    else:  # (H, W) or (H, W, C) format
        if image.ndim == 3:  # (H, W, C)
            for c in range(image.shape[2]):
                if image[..., c].max() != image[..., c].min():
                    image[..., c] = (image[..., c] - image[..., c].min()) / (image[..., c].max() - image[..., c].min()) * 255
        else:  # (H, W)
            if image.max() != image.min():
                image = (image - image.min()) / (image.max() - image.min()) * 255

    return image.astype(np.uint8)

class ScenarioSegEvaluator(DatasetEvaluator):
    """
    Evaluate semantic segmentation metrics for scenario-based datasets.
    Follows the interface of DatasetEvaluator.
    """

    def __init__(
            self, 
            dataset_name, 
            cfg,
            tasks=None,
            distributed=True,
            output_dir=None,
        ):
        """
        Args:
            data_dir (str): Path to the dataset directory
            output_dir (str): Directory to save evaluation results
        """
        super().__init__()
        #self._logger = logger
        self._logger = logging.getLogger(__name__)
        self._output_dir = output_dir
        self.output_vis = cfg.EVALUATOR.OUTPUT_VIS
        self.output_csv = cfg.EVALUATOR.OUTPUT_CSV
        lmdb_dir = cfg.SEM_SCENARIO.LMDB_PATH + '/' + cfg.SEM_SCENARIO.TAG + '/benchmark.lmdb'
        self._scenario_evaluator = ScenarioEvaluator('', scenario_list=self.get_data_list(cfg))
        self._distributed = distributed
        self._tasks = tasks
        self.predictions = []
        self.metainfo = {
            "imgs": {},
            "names": {}
        }
        self._logger.info(f"Evaluator %{get_local_rank()} Initialized")

    @staticmethod
    def get_scenario_list_from_lmdb(cfg):
        data_dir = cfg.SEM_SCENARIO.LMDB_PATH + '/' + cfg.SEM_SCENARIO.TAG + '/benchmark.lmdb'
        folders = set()
        with lmdb.open(data_dir, readonly=True, lock=False) as env:
            with env.begin() as txn:
                cursor = txn.cursor()
                for _, raw in cursor:
                    try:
                        val = pickle.loads(raw)
                        file_path = val['file_name']
                        
                        # 提取倒数第三个文件夹名
                        parent_dir = dirname(dirname(dirname(file_path)))
                        folder_name = basename(parent_dir)
                        
                        folders.add(folder_name)  # 自动去重
                    except Exception as e:
                        pass # lmdb会有一条不是数据
        unique_folders: list[str] = list(folders)
        return unique_folders


    def get_data_list(self, cfg):
        mode = cfg.SEM_SCENARIO.SCENE.MODE
        white_list = []
        if mode == "WHITE_LIST":
            cfg_white_list = cfg.SEM_SCENARIO.SCENE.WHITE_LIST
            for item in cfg_white_list:
                if item.startswith("$"):
                    white_list.extend(cfg.SEM_SCENARIO.SCENE[item[1:]])
                else:
                    white_list.append(item)
        elif mode == "BLACK_LIST":
            white_list = self.get_scenario_list_from_lmdb(cfg)
            black_list = []
            cfg_black_list = cfg.SEM_SCENARIO.SCENE.BLACK_LIST
            for item in cfg_black_list:
                if item.startswith("$"):
                    black_list.extend(cfg.SEM_SCENARIO.SCENE[item[1:]])
                else:
                    black_list.append(item)
            white_list = [item for item in white_list if item not in black_list]

        elif mode == "ALL":
            return self.get_scenario_list_from_lmdb(cfg)
        else:
            raise ValueError(f"Invalid mode: {mode}")
        return white_list if white_list else None

    def reset(self):
        """
        Reset the evaluator for new evaluation.
        """
        self._scenario_evaluator.reset()
        self.metainfo = {
            "imgs": {},
            "names": {}
        }

    def process(self, inputs: List[Dict], outputs: List[Dict]):
        """
        Process the inputs and outputs for evaluation.

        Args:
            inputs (List[Dict]): List of inputs containing file_name and other metadata
            outputs (List[Dict]): List of outputs containing semantic segmentation predictions
        """
        for input, output in zip(inputs, outputs):
            if 'multi_mask_gt' in input:
                mask_gt = input['multi_mask_gt'].numpy().astype(np.uint32)
            else:
                mask_gt = input['mask_gt'].numpy().astype(np.uint32).transpose(1, 2, 0)
            file_name = input["file_name"]
            pred_mask = output["instance_mask"]
            # print(file_name)
            # print(Path(file_name).parent.parent.parent.name, pred_mask.shape)
            unnormalized_image = unnormalize_image(input["original_image"]) if self.output_vis else None
            scene_name = Path(file_name).parent.parent.parent.name
            if scene_name in self._scenario_evaluator.scenario_list:
                self.predictions.append({
                    "scenario_name": scene_name,
                    "pred": pred_mask,
                    "name": Path(file_name).stem,
                    "image": unnormalized_image,
                    "mask_gt": mask_gt
                })
            # self._scenario_evaluator._update_data(
            #     scenario_name=scene_name,
            #     pred=pred_mask,
            #     name=Path(file_name).stem,
            #     image=unnormalized_image
            # )

    def evaluate(self) -> Dict[str, float]:
        """
        Evaluate and return metrics.

        Returns:
            Dict[str, float]: Dictionary of evaluation metrics
        """
        if self._distributed:
            synchronize()
            self.predictions = all_gather(self.predictions)
            self.predictions = list(itertools.chain(*self.predictions))
            synchronize()
            if not is_main_process():
                return
            
        # Evaluate using scenario evaluator
        self._logger.info(f"Loading ground truth ...")
        start_time = time.time()
        for pred in self.predictions:
            self._scenario_evaluator._update_data(
                scenario_name=pred["scenario_name"],
                pred=pred["pred"],
                name=pred["name"],
                image=pred["image"],
                gt=pred["mask_gt"]
            )
        self._logger.info(f"Loading ground truth done in {time.time() - start_time:.2f} seconds")

        overall_ap, results_dict = self._scenario_evaluator._eval(
            names={},  # Names is saved while updating data
            imgs={},   # Images not needed for evaluation
            out_csv_path=os.path.join(self._output_dir, "scenario_seg_results_ap50.csv") if self.output_csv else None,
            out_vis_path=os.path.join(self._output_dir, "visualization") if self.output_vis else None, #no imgs
            iou_th=0.5
        )

        res = {}
        for thresh, ap_list in overall_ap.items():
            res[f"AP@{thresh:.2f}"] = float(np.mean(ap_list)) * 100
        # Log results
        self._logger.info("Scenario Segmentation Evaluation Results:")
        for metric, value in res.items():
            self._logger.info(f"{metric}: {value:.2f}")

        overall_ap, results_dict = self._scenario_evaluator._eval(
            names={},  # Names is saved while updating data
            imgs={},   # Images not needed for evaluation
            out_csv_path=os.path.join(self._output_dir, "scenario_seg_results_ap70.csv") if self.output_csv else None,
            out_vis_path=None, #no imgs
            iou_th=0.7
        )

        res = {}
        for thresh, ap_list in overall_ap.items():
            res[f"AP@{thresh:.2f}"] = float(np.mean(ap_list)) * 100
        # Log results
        self._logger.info("Scenario Segmentation Evaluation Results:")
        for metric, value in res.items():
            self._logger.info(f"{metric}: {value:.2f}")

        overall_ap, results_dict = self._scenario_evaluator._eval(
            names={},  # Names is saved while updating data
            imgs={},   # Images not needed for evaluation
            out_csv_path=os.path.join(self._output_dir, "scenario_seg_results_ap90.csv") if self.output_csv else None,
            out_vis_path=None, #no imgs
            iou_th=0.9
        )

        res = {}
        for thresh, ap_list in overall_ap.items():
            res[f"AP@{thresh:.2f}"] = float(np.mean(ap_list)) * 100
        # Log results
        self._logger.info("Scenario Segmentation Evaluation Results:")
        for metric, value in res.items():
            self._logger.info(f"{metric}: {value:.2f}")

        return {"scenario_seg": res}
