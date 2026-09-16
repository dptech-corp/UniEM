from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image

from ..dataset.image_io import read_image_bgr
from ..dataset.normalize99 import normalize99, percentile_normalize


def to_rgb_float(image: np.ndarray | Image.Image) -> np.ndarray:
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    else:
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[..., :3]
        else:
            raise ValueError(f"Unsupported image shape: {arr.shape}")
    return arr


def read_infer_image(path: str) -> np.ndarray:
    """Read image as HWC float32 RGB in 0-255 range."""
    bgr = read_image_bgr(path)
    rgb = bgr[..., ::-1].astype(np.float32)
    return rgb


def normalize_infer_image(
    image: np.ndarray,
    use_percentile: bool = True,
) -> np.ndarray:
    """Match LMDB training normalization: normalize99 (+ optional percentile)."""
    image = image.astype(np.float32, copy=False)
    out = np.zeros_like(image, dtype=np.float32)
    for c in range(image.shape[2]):
        out[..., c] = normalize99(image[..., c])
    if use_percentile:
        out = percentile_normalize(out)
    return out


def center_pad_image_to_size(
    image: np.ndarray,
    target_size: int,
    pad_value: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Center-pad image to target_size x target_size; meta matches training preprocess."""
    orig_h, orig_w = image.shape[:2]
    pad_h = max(0, target_size - orig_h)
    pad_w = max(0, target_size - orig_w)
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    if pad_h > 0 or pad_w > 0:
        image = np.pad(
            image,
            ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
            mode="constant",
            constant_values=pad_value,
        )
    meta: dict[str, Any] = {
        "orig_size": (orig_h, orig_w),
        "image_size": target_size,
        "mode": "eval",
        "pad": (pad_top, pad_bottom, pad_left, pad_right),
        "crop": (0, 0, target_size, target_size),
    }
    return image, meta


def pad_to_patch_size(
    image: np.ndarray,
    patch_size: int = 16,
    pad_value: float = 0.0,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Pad H/W up to patch_size multiples. Returns padded image and (pad_h, pad_w)."""
    h, w = image.shape[:2]
    new_h = ((h + patch_size - 1) // patch_size) * patch_size
    new_w = ((w + patch_size - 1) // patch_size) * patch_size
    pad_h = new_h - h
    pad_w = new_w - w
    if pad_h == 0 and pad_w == 0:
        return image, (0, 0)
    padded = np.pad(
        image,
        ((0, pad_h), (0, pad_w), (0, 0)),
        mode="constant",
        constant_values=pad_value,
    )
    return padded, (pad_h, pad_w)


def pad_tile_to_size(
    tile: np.ndarray,
    tile_size: int,
    pad_value: float = 0.0,
) -> tuple[np.ndarray, int, int]:
    """Pad a tile to square tile_size. Returns padded tile and valid (h, w) before pad."""
    h, w = tile.shape[:2]
    if h == tile_size and w == tile_size:
        return tile, h, w
    out = np.full((tile_size, tile_size, tile.shape[2]), pad_value, dtype=tile.dtype)
    out[:h, :w] = tile
    return out, h, w


def to_model_tensor(image_hwc: np.ndarray, device: torch.device) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(image_hwc.transpose(2, 0, 1))).float()
    return tensor.unsqueeze(0).to(device)


def to_model_tensor_batch(images_hwc: list[np.ndarray], device: torch.device) -> torch.Tensor:
    if len(images_hwc) == 1:
        return to_model_tensor(images_hwc[0], device)
    batch = np.stack(
        [np.ascontiguousarray(image.transpose(2, 0, 1)) for image in images_hwc],
        axis=0,
    )
    return torch.from_numpy(batch).float().to(device)
