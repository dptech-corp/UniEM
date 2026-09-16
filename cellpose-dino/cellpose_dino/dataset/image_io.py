from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read_img(file_name: str | Path) -> np.ndarray:
    return np.array(Image.open(file_name))


def read_gif(file_name: str | Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(file_name))
    ret, image = cap.read()
    cap.release()
    if not ret:
        raise ValueError(f"Failed to read gif: {file_name}")
    return image


def read_image_bgr(file_name: str | Path) -> np.ndarray:
    image = cv2.imread(str(file_name), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read image: {file_name}")
    return image


def read_file(file_name: str | Path, channel_to_3: bool = False, range_to_255: bool = False) -> np.ndarray:
    file_name = Path(file_name)
    extension = file_name.suffix.lower().lstrip(".")

    if extension in {"jpg", "jpeg", "png", "tif", "tiff", "webp"}:
        img = read_img(file_name)
    elif extension == "gif":
        img = read_gif(file_name)
    elif extension == "npy":
        img = np.load(file_name)
    else:
        img = read_img(file_name)

    if channel_to_3:
        if img.ndim == 2:
            img = np.expand_dims(img, axis=-1)
        if img.ndim == 3:
            if img.shape[-1] == 1:
                img = np.concatenate([img, img, img], axis=-1)
            elif img.shape[-1] >= 3:
                img = img[:, :, :3]

    if range_to_255:
        if img.max() == img.min():
            img = np.zeros_like(img, dtype=np.uint8)
        else:
            img = (img - img.min()) / (img.max() - img.min()) * 255.0
            img = img.astype(np.uint8)
    return img
