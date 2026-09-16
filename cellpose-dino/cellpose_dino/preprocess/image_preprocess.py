from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

Mode = Literal["train", "eval"]


@dataclass
class PreprocessConfig:
    image_size: int = 1024
    mode: Mode = "train"
    normalize: bool = True
    mean: Tuple[float, float, float] = IMAGENET_MEAN
    std: Tuple[float, float, float] = IMAGENET_STD
    rgb_to_gray: bool = False
    pad_value: float = 0.0

    def __post_init__(self) -> None:
        if self.image_size not in (512, 1024):
            raise ValueError(f"image_size must be 512 or 1024, got {self.image_size}")
        if self.mode not in ("train", "eval"):
            raise ValueError(f"mode must be 'train' or 'eval', got {self.mode}")


def apply_spatial_transform(
    array: np.ndarray,
    meta: Dict[str, Any],
    pad_value: float = 0.0,
) -> np.ndarray:
    """Apply the same pad/crop recorded in preprocess meta to a label array."""
    array = np.asarray(array)
    pad_top, pad_bottom, pad_left, pad_right = meta["pad"]
    if any(meta["pad"]):
        if array.ndim == 2:
            array = np.pad(
                array,
                ((pad_top, pad_bottom), (pad_left, pad_right)),
                mode="constant",
                constant_values=pad_value,
            )
        elif array.ndim == 3:
            array = np.pad(
                array,
                ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right)),
                mode="constant",
                constant_values=pad_value,
            )
        else:
            raise ValueError(f"Unsupported label shape for spatial transform: {array.shape}")

    crop_top, crop_left, crop_h, crop_w = meta["crop"]
    if array.ndim == 2:
        return array[crop_top : crop_top + crop_h, crop_left : crop_left + crop_w]
    if array.ndim == 3:
        return array[:, crop_top : crop_top + crop_h, crop_left : crop_left + crop_w]
    raise ValueError(f"Unsupported label shape for spatial transform: {array.shape}")


class ImagePreprocessor:
    """
    Training / LMDB-eval preprocessing:

    - Smaller than target: center-pad to target size.
    - Larger than target: random crop in train mode, center crop in eval mode.

    For deployment inference on raw images, use ``CellposeDINOPredictor`` instead
    (pad to 1024 if smaller, sliding window if larger, restore mask to orig size).
    """

    def __init__(self, config: Optional[PreprocessConfig] = None):
        self.config = config or PreprocessConfig()

    def _to_rgb_array(self, image: Union[np.ndarray, Image.Image]) -> np.ndarray:
        if isinstance(image, Image.Image):
            arr = np.asarray(image.convert("RGB"))
        else:
            arr = np.asarray(image)
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            elif arr.ndim == 3 and arr.shape[2] == 1:
                arr = np.repeat(arr, 3, axis=2)
            elif arr.ndim == 3 and arr.shape[2] >= 3:
                arr = arr[..., :3]
            else:
                raise ValueError(f"Unsupported image shape: {arr.shape}")
        return arr.astype(np.float32)

    def _spatial_fit(
        self,
        image: np.ndarray,
        rng: random.Random,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        target = self.config.image_size
        orig_h, orig_w = image.shape[:2]
        image = image.copy()

        pad_h = max(0, target - orig_h)
        pad_w = max(0, target - orig_w)
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        if pad_h > 0 or pad_w > 0:
            image = np.pad(
                image,
                ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode="constant",
                constant_values=self.config.pad_value,
            )

        h, w = image.shape[:2]
        max_y = max(0, h - target)
        max_x = max(0, w - target)
        if self.config.mode == "train":
            crop_top = rng.randint(0, max_y) if max_y > 0 else 0
            crop_left = rng.randint(0, max_x) if max_x > 0 else 0
        else:
            crop_top = max_y // 2
            crop_left = max_x // 2

        image = image[crop_top : crop_top + target, crop_left : crop_left + target]

        meta: Dict[str, Any] = {
            "orig_size": (orig_h, orig_w),
            "image_size": target,
            "mode": self.config.mode,
            "pad": (pad_top, pad_bottom, pad_left, pad_right),
            "crop": (crop_top, crop_left, target, target),
        }
        return image, meta

    def _normalize(self, image: np.ndarray) -> np.ndarray:
        image = image / 255.0
        if self.config.rgb_to_gray:
            gray = 0.2989 * image[..., 0] + 0.5870 * image[..., 1] + 0.1140 * image[..., 2]
            image = np.stack([gray, gray, gray], axis=-1)
        if self.config.normalize:
            mean = np.asarray(self.config.mean, dtype=np.float32)
            std = np.asarray(self.config.std, dtype=np.float32)
            image = (image - mean) / std
        return image

    def __call__(self, image: Union[np.ndarray, Image.Image]) -> Dict[str, Any]:
        arr = self._to_rgb_array(image)
        fitted, meta = self._spatial_fit(arr, random.Random())
        tensor = torch.from_numpy(self._normalize(fitted)).permute(2, 0, 1).unsqueeze(0).float()
        return {"pixel_values": tensor, "meta": meta}

    def preprocess_batch(
        self,
        images,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        rng = random.Random(seed)
        outputs = []
        for image in images:
            arr = self._to_rgb_array(image)
            fitted, meta = self._spatial_fit(arr, rng)
            tensor = torch.from_numpy(self._normalize(fitted)).permute(2, 0, 1).float()
            outputs.append({"pixel_values": tensor, "meta": meta})
        return {
            "pixel_values": torch.stack([item["pixel_values"] for item in outputs], dim=0),
            "meta": [item["meta"] for item in outputs],
        }
