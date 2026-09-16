from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch

from . import dynamics, transforms


@dataclass
class PostprocessConfig:
    cellprob_threshold: float = 0.0
    flow_threshold: float = 0.4
    niter: int = 1000
    min_size: int = 15
    interp: bool = True
    resample: bool = True
    restore_to_original: bool = True


def restore_mask_to_original(mask: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """Map an instance mask from preprocess crop space back to the original image."""
    orig_h, orig_w = meta["orig_size"]
    crop_top, crop_left, crop_h, crop_w = meta["crop"]
    pad_top, pad_bottom, pad_left, pad_right = meta["pad"]

    padded_h = orig_h + pad_top + pad_bottom
    padded_w = orig_w + pad_left + pad_right
    canvas = np.zeros((padded_h, padded_w), dtype=mask.dtype)
    canvas[crop_top : crop_top + crop_h, crop_left : crop_left + crop_w] = mask
    return canvas[pad_top : pad_top + orig_h, pad_left : pad_left + orig_w]


class Flow2MaskPostprocessor:
    """Convert flow + cell probability predictions into cellpose instance masks."""

    def __init__(self, config: Optional[PostprocessConfig] = None):
        self.config = config or PostprocessConfig()

    def _to_numpy(self, value: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    def run_flow2mask(
        self,
        flow_pred: np.ndarray,
        prob_pred: np.ndarray,
        image_shape: Tuple[int, int],
        device: Optional[torch.device] = None,
    ) -> np.ndarray:
        device = device or torch.device("cpu")

        flow = self._to_numpy(flow_pred)
        prob = self._to_numpy(prob_pred)
        if flow.ndim == 4 and flow.shape[0] == 1:
            flow = flow[0]
        if prob.ndim == 4 and prob.shape[0] == 1:
            prob = prob[0]
        if prob.ndim == 2:
            prob = prob[None, ...]

        target_h, target_w = int(image_shape[0]), int(image_shape[1])
        if self.config.resample:
            flow = transforms.resize_image(
                flow.transpose(1, 2, 0), target_h, target_w
            ).transpose(2, 0, 1)
            prob = transforms.resize_image(
                prob.transpose(1, 2, 0), target_h, target_w
            )
            if prob.ndim == 2:
                prob = prob[None, ...]
            elif prob.ndim == 3 and prob.shape[-1] == 1:
                prob = prob.transpose(2, 0, 1)

        resize = [target_h, target_w] if not self.config.resample else None
        mask, _ = dynamics.resize_and_compute_masks(
            flow,
            prob,
            niter=self.config.niter,
            cellprob_threshold=self.config.cellprob_threshold,
            flow_threshold=self.config.flow_threshold,
            interp=self.config.interp,
            resize=resize,
            min_size=self.config.min_size,
            device=device,
        )
        return mask.squeeze()

    def __call__(
        self,
        model_outputs: Dict[str, torch.Tensor],
        preprocess_meta: Optional[Dict[str, Any]] = None,
        device: Optional[torch.device] = None,
    ) -> Dict[str, np.ndarray]:
        flow_pred = model_outputs["flow_pred"]
        prob_pred = model_outputs["prob_pred"]

        if preprocess_meta is not None:
            image_size = preprocess_meta.get("image_size", flow_pred.shape[-1])
            image_shape = (image_size, image_size)
        else:
            image_shape = (flow_pred.shape[-2], flow_pred.shape[-1])

        instance_mask = self.run_flow2mask(flow_pred, prob_pred, image_shape, device=device)

        if (
            self.config.restore_to_original
            and preprocess_meta is not None
            and "orig_size" in preprocess_meta
        ):
            instance_mask = restore_mask_to_original(instance_mask, preprocess_meta)

        return {
            "instance_mask": instance_mask,
            "flow_pred": self._to_numpy(flow_pred),
            "prob_pred": self._to_numpy(prob_pred),
        }
