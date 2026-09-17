import os
import logging
import numpy as np
from typing import Dict, List
from detectron2.utils.comm import get_local_rank
from detectron2.evaluation.evaluator import DatasetEvaluator
import cv2
from .evaluation_utils import visualize_combined_report_overlay, _calculate_iou_np

# from .build import EVALUATOR_REGISTRY
# @EVALUATOR_REGISTRY.register()
class SemanticSegEvaluator(DatasetEvaluator):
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
        self._distributed = distributed
        self._vis_output = output_dir + '/' +'prob_vis'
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
                mask_gt = input['multi_mask_gt'].numpy().astype(np.uint32).squeeze()
            else:
                mask_gt_all_channels = input['mask_gt'].numpy().astype(np.uint32)
                mask_gt = mask_gt_all_channels[0, :, :] 
            if mask_gt.ndim == 3:
                # 这是一个额外的保险，以防 (H, W, C) 格式
                mask_gt = mask_gt[..., 0] # 只取第 0 通道
            file_name = input["file_name"]
            # import pdb
            # pdb.set_trace()
            prob_map_tensor = output["crack_head_prob_mask"] 
            prob_map_np = prob_map_tensor.squeeze()
            visualize_combined_report_overlay(prob_map_np, 
                                           mask_gt,
                                           file_name, 
                                           self._vis_output)