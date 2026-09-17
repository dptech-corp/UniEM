import os
import time
import logging
import itertools
import numpy as np
from typing import Dict, List
from detectron2.utils.comm import get_local_rank, all_gather, is_main_process, synchronize
from detectron2.evaluation.evaluator import DatasetEvaluator
import cv2
from .evaluation_utils import visualize_combined_report_overlay, _calculate_iou_np

# from .build import EVALUATOR_REGISTRY
# @EVALUATOR_REGISTRY.register()
class PoreSegEvaluator(DatasetEvaluator):
    """
    Evaluate pore segmentation metrics for pore segmentation datasets.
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
        self._distributed = distributed
        self._vis_output = output_dir + '/prob_vis' + '/poreseg'
        self._tasks = tasks
        self.predictions = []
        self.metainfo = {
            "imgs": {},
            "names": {}
        }
        self._logger.info(f"Evaluator %{get_local_rank()} Initialized")

    def reset(self):
        """
        Reset the evaluator for new evaluation.
        """
        self.predictions = []
        self.metainfo = {
            "imgs": {},
            "names": {}
        }
    def process(self, inputs: List[Dict], outputs: List[Dict]):
        """
        Process the inputs and outputs for evaluation.

        Args:
            inputs (List[Dict]): List of inputs containing file_name and other metadata
            outputs (List[Dict]): List of outputs containing pore segmentation predictions
        """
        for input, output in zip(inputs, outputs):
            if 'multi_mask_gt' in input:
                mask_gt = input['multi_mask_gt'].numpy().astype(np.uint32).squeeze()
            else:
                mask_gt_all_channels = input['pore_gt'].numpy().astype(np.uint32)
                # mask_gt = mask_gt_all_channels[0, :, :] 
                mask_gt = mask_gt_all_channels
            if mask_gt.ndim == 3:
                # 这是一个额外的保险，以防 (H, W, C) 格式
                mask_gt = mask_gt[..., 0] # 只取第 0 通道
            file_name = input["file_name"]
            pad_info = input.get("pad_info", None)
            prob_map_tensor = output["pore_head_prob_mask"]
            
            # 转换为 numpy 数组
            if hasattr(prob_map_tensor, 'cpu'):
                prob_map_np = prob_map_tensor.squeeze().cpu().numpy()
            elif hasattr(prob_map_tensor, 'numpy'):
                prob_map_np = prob_map_tensor.squeeze().numpy()
            else:
                prob_map_np = np.array(prob_map_tensor).squeeze()
            
            # 收集预测结果，而不是直接可视化
            pred_record = {
                "file_name": file_name,
                "prob_map": prob_map_np,
                "pore_gt": mask_gt
            }
            if pad_info is not None:
                pred_record["pad_info"] = pad_info
            self.predictions.append(pred_record)
    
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
                return {}
        
        self._logger.info(f"Evaluating {len(self.predictions)} predictions...")
        start_time = time.time()
        
        # 计算指标和进行可视化
        iou_scores = []
        
        for pred in self.predictions:
            file_name = pred["file_name"]
            prob_map_np = pred["prob_map"]
            mask_gt = pred["pore_gt"]
            pad_info = pred.get("pad_info", None)
            
            if pad_info is not None:
                y0 = int(pad_info["y0"])
                x0 = int(pad_info["x0"])
                h0 = int(pad_info["h"])
                w0 = int(pad_info["w"])
                prob_map_np_cropped = prob_map_np[y0:y0 + h0, x0:x0 + w0]
                mask_gt_cropped = mask_gt[y0:y0 + h0, x0:x0 + w0]
            else:
                prob_map_np_cropped = prob_map_np
                mask_gt_cropped = mask_gt
            # 进行可视化
            if self.output_vis:
                visualize_combined_report_overlay(
                    prob_map_np_cropped, mask_gt_cropped, file_name, self._vis_output
                )
            
            # 计算 IoU
            iou = _calculate_iou_np(prob_map_np_cropped, mask_gt_cropped)
            iou_scores.append(iou)
        
        # 计算平均指标
        mean_iou = np.mean(iou_scores) if iou_scores else 0.0
        std_iou = np.std(iou_scores) if iou_scores else 0.0
        
        self._logger.info(f"Evaluation done in {time.time() - start_time:.2f} seconds")
        
        # 保存 CSV 结果
        if self.output_csv:
            import csv
            csv_path = os.path.join(self._output_dir, "poreseg_results.csv")
            with open(csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['file_name', 'IoU'])
                for pred, iou in zip(self.predictions, iou_scores):
                    writer.writerow([pred["file_name"], f"{iou:.4f}"])
            self._logger.info(f"Results saved to {csv_path}")
        
        # 构建结果字典
        results = {
            "pore_seg_mean_iou": mean_iou * 100,  # 转换为百分比
            "pore_seg_std_iou": std_iou * 100,
        }
        
        # 记录结果
        self._logger.info("Pore Segmentation Evaluation Results:")
        for metric, value in results.items():
            self._logger.info(f"{metric}: {value:.2f}")
        
        return results
    