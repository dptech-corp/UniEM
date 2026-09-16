from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..preprocess.image_preprocess import Mode
from .normalize99 import percentile_normalize


def _pad_hw(array: np.ndarray, pad_top: int, pad_bottom: int, pad_left: int, pad_right: int, pad_value: float) -> np.ndarray:
    if array.ndim == 2:
        return np.pad(
            array,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="constant",
            constant_values=pad_value,
        )
    if array.ndim == 3 and array.shape[0] in (1, 2, 3):
        return np.pad(
            array,
            ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right)),
            mode="constant",
            constant_values=pad_value,
        )
    if array.ndim == 3:
        return np.pad(
            array,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode="constant",
            constant_values=pad_value,
        )
    raise ValueError(f"Unsupported array shape for spatial transform: {array.shape}")


def _crop_hw(array: np.ndarray, crop_top: int, crop_left: int, crop_h: int, crop_w: int) -> np.ndarray:
    if array.ndim == 2:
        return array[crop_top : crop_top + crop_h, crop_left : crop_left + crop_w]
    if array.ndim == 3 and array.shape[0] in (1, 2, 3):
        return array[:, crop_top : crop_top + crop_h, crop_left : crop_left + crop_w]
    if array.ndim == 3:
        return array[crop_top : crop_top + crop_h, crop_left : crop_left + crop_w, :]
    raise ValueError(f"Unsupported array shape for spatial transform: {array.shape}")


def apply_spatial_meta(array: np.ndarray, meta: dict[str, Any], pad_value: float = 0.0) -> np.ndarray:
    pad_top, pad_bottom, pad_left, pad_right = meta["pad"]
    if any(meta["pad"]):
        array = _pad_hw(array, pad_top, pad_bottom, pad_left, pad_right, pad_value)
    crop_top, crop_left, crop_h, crop_w = meta["crop"]
    return _crop_hw(array, crop_top, crop_left, crop_h, crop_w)


def spatial_fit_arrays(
    image: np.ndarray,
    mask: np.ndarray,
    flow: np.ndarray,
    image_size: int,
    mode: Mode,
    pad_value: float = 0.0,
    rng: random.Random | None = None,
    recompute_flow_after_crop: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply the same pad/crop policy as ImagePreprocessor to image/mask/flow.

    When the image is larger than ``image_size`` and gets cropped, flow is
    recomputed on GPU during training from the cropped instance mask so partial
    instances at crop boundaries get correct supervision.
    """
    rng = rng or random.Random()
    target = image_size
    orig_h, orig_w = image.shape[:2]

    pad_h = max(0, target - orig_h)
    pad_w = max(0, target - orig_w)
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    if pad_h > 0 or pad_w > 0:
        image = _pad_hw(image, pad_top, pad_bottom, pad_left, pad_right, pad_value)
        mask = _pad_hw(mask, pad_top, pad_bottom, pad_left, pad_right, 0)
        flow = _pad_hw(flow, pad_top, pad_bottom, pad_left, pad_right, 0.0)

    h, w = image.shape[:2]
    max_y = max(0, h - target)
    max_x = max(0, w - target)
    needs_crop = max_y > 0 or max_x > 0
    if mode == "train":
        crop_top = rng.randint(0, max_y) if max_y > 0 else 0
        crop_left = rng.randint(0, max_x) if max_x > 0 else 0
    else:
        crop_top = max_y // 2
        crop_left = max_x // 2

    image = _crop_hw(image, crop_top, crop_left, target, target)
    mask = _crop_hw(mask, crop_top, crop_left, target, target)
    flow = _crop_hw(flow, crop_top, crop_left, target, target)

    meta = {
        "orig_size": (orig_h, orig_w),
        "image_size": target,
        "mode": mode,
        "pad": (pad_top, pad_bottom, pad_left, pad_right),
        "crop": (crop_top, crop_left, target, target),
        "needs_flow_recompute": bool(recompute_flow_after_crop and needs_crop),
    }
    return image, mask, flow, meta


@dataclass
class LMDBSampleConfig:
    image_size: int = 1024
    mode: Mode = "train"
    pad_value: float = 0.0
    renormalize: bool = True
    recompute_flow_after_crop: bool = True


def prepare_lmdb_sample(
    sample: dict[str, Any],
    config: LMDBSampleConfig,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    image = sample["image"].astype(np.float32)
    if config.renormalize:
        image = percentile_normalize(image)

    mask_gt = sample["mask_gt"]
    flow_gt = sample["flow_gt"].astype(np.float32)
    ignore_mask = sample.get("ignore_mask")

    image, mask_gt, flow_gt, meta = spatial_fit_arrays(
        image=image,
        mask=mask_gt,
        flow=flow_gt,
        image_size=config.image_size,
        mode=config.mode,
        pad_value=config.pad_value,
        rng=rng,
        recompute_flow_after_crop=config.recompute_flow_after_crop,
    )

    if ignore_mask is not None:
        ignore_mask = apply_spatial_meta(ignore_mask.astype(np.float32), meta, pad_value=0.0)
        ignore_mask = (ignore_mask > 0).astype(np.float32)
    else:
        ignore_mask = None

    pixel_values = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float()
    flow_tensor = torch.from_numpy(np.ascontiguousarray(flow_gt)).float()
    mask_tensor = torch.from_numpy((mask_gt > 0).astype(np.float32)).unsqueeze(0)

    output = {
        "pixel_values": pixel_values,
        "flow_gt": flow_tensor,
        "mask_gt": mask_tensor,
        "file_name": sample.get("file_name"),
        "meta": meta,
    }
    if config.recompute_flow_after_crop:
        output["instance_mask"] = torch.from_numpy(mask_gt.astype(np.int32))
    if ignore_mask is not None:
        output["ignore_mask"] = torch.from_numpy(ignore_mask).unsqueeze(0).float()
    return output
