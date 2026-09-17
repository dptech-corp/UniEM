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
class ParticleSegEvaluator(DatasetEvaluator):
    """
    Evaluate particle segmentation metrics for particle segmentation datasets.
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
        self._vis_output = output_dir + '/prob_vis' + '/particleseg'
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
            outputs (List[Dict]): List of outputs containing particle segmentation predictions
        """
        for input, output in zip(inputs, outputs):
            if 'multi_mask_gt' in input:
                mask_gt = input['multi_mask_gt'].numpy().astype(np.uint32).squeeze()
            else:
                mask_gt_all_channels = input['particle_gt'].numpy().astype(np.uint32)
                # mask_gt = mask_gt_all_channels[0, :, :] 
                mask_gt = mask_gt_all_channels
            if mask_gt.ndim == 3:
                # 这是一个额外的保险，以防 (H, W, C) 格式
                mask_gt = mask_gt[..., 0] # 只取第 0 通道
            file_name = input["file_name"]
            pad_info = input.get("pad_info", None)
            instance_map_tensor = output["particle_head_instance_mask"]
            
            # 转换为 numpy 数组
            if hasattr(instance_map_tensor, 'cpu'):
                instance_map_np = instance_map_tensor.squeeze().cpu().numpy()
            elif hasattr(instance_map_tensor, 'numpy'):
                instance_map_np = instance_map_tensor.squeeze().numpy()
            else:
                instance_map_np = np.array(instance_map_tensor).squeeze()
            
            pred_record = {
                "file_name": file_name,
                "instance_map": instance_map_np,
                "particle_gt": mask_gt,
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
            instance_map_np = pred["instance_map"]
            mask_gt = pred["particle_gt"]
            pad_info = pred.get("pad_info", None)

            if pad_info is not None:
                y0 = int(pad_info["y0"])
                x0 = int(pad_info["x0"])
                h0 = int(pad_info["h"])
                w0 = int(pad_info["w"])

                instance_map_np_cropped = instance_map_np[y0:y0 + h0, x0:x0 + w0]
                mask_gt_cropped = mask_gt[y0:y0 + h0, x0:x0 + w0]
            else:
                instance_map_np_cropped = instance_map_np
                mask_gt_cropped = mask_gt
            
            # 进行可视化
            if self.output_vis:
                # 读取原始图像以获取尺寸
                original_image_bgr = cv2.imread(str(file_name))
                if original_image_bgr is None:
                    self._logger.warning(f"无法读取原始图像: {file_name}, 跳过可视化")
                else:
                    h_img, w_img = original_image_bgr.shape[:2]
                    basename = os.path.splitext(os.path.basename(file_name))[0]
                                     
                    # 将裁剪后的 instance_map_np_cropped 中的每个实例都可视化
                    unique_instances = np.unique(instance_map_np_cropped)
                    unique_instances = unique_instances[unique_instances > 0]  # 排除背景（标签0）
                    
                    i = 0
                    for instance_id in unique_instances:
                        instance_mask = (instance_map_np_cropped == instance_id).astype(np.uint8) * 255
                        
                        # 确保实例掩码尺寸与原始图像尺寸一致
                        if instance_mask.shape != (h_img, w_img):
                            raise ValueError(f"实例掩码尺寸不匹配: {instance_mask.shape} != ({h_img}, {w_img})")
                        # 转换为BGR格式
                        instance_mask_bgr = cv2.cvtColor(instance_mask, cv2.COLOR_GRAY2BGR)
                        # 叠加到原始图像上
                        instance_vis = cv2.addWeighted(instance_mask_bgr, 0.5, original_image_bgr, 0.5, 0)
                        # 保存可视化结果
                        cv2.imwrite(os.path.join(self._vis_output, f"{basename}_instance_{i}.png"), instance_vis)
                        i += 1
                    # 可视化所有实例的叠加结果（使用裁剪后的掩码和 GT）
                    visualize_combined_report_overlay(
                        instance_map_np_cropped, mask_gt_cropped, file_name, self._vis_output
                    )
            
            # 计算 IoU
            iou = _calculate_iou_np(instance_map_np_cropped, mask_gt_cropped)
            iou_scores.append(iou)
        
        # 计算平均指标
        mean_iou = np.mean(iou_scores) if iou_scores else 0.0
        std_iou = np.std(iou_scores) if iou_scores else 0.0
        
        self._logger.info(f"Evaluation done in {time.time() - start_time:.2f} seconds")
        
        # 保存 CSV 结果
        if self.output_csv:
            import csv
            csv_path = os.path.join(self._output_dir, "particleseg_results.csv")
            with open(csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['file_name', 'IoU'])
                for pred, iou in zip(self.predictions, iou_scores):
                    writer.writerow([pred["file_name"], f"{iou:.4f}"])
            self._logger.info(f"Results saved to {csv_path}")
        
        # 构建结果字典
        results = {
            "particle_seg_mean_iou": mean_iou * 100,  # 转换为百分比
            "particle_seg_std_iou": std_iou * 100,
        }
        
        # 记录结果
        self._logger.info("Particle Segmentation Evaluation Results:")
        for metric, value in results.items():
            self._logger.info(f"{metric}: {value:.2f}")
        
        return results
    