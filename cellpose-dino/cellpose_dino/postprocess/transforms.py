"""Image resize helpers for cellpose dynamics."""

from __future__ import annotations

import cv2
import numpy as np


def resize_image(
    img0: np.ndarray,
    Ly: int | None = None,
    Lx: int | None = None,
    rsz=None,
    interpolation=cv2.INTER_LINEAR,
    no_channels: bool = False,
) -> np.ndarray:
    if Ly is None and rsz is None:
        raise ValueError("must give size to resize to or factor to use for resizing")

    if Ly is None:
        if not isinstance(rsz, (list, np.ndarray)):
            rsz = [rsz, rsz]
        if no_channels:
            Ly = int(img0.shape[-2] * rsz[-2])
            Lx = int(img0.shape[-1] * rsz[-1])
        else:
            Ly = int(img0.shape[-3] * rsz[-2])
            Lx = int(img0.shape[-2] * rsz[-1])

    if (img0.ndim > 2 and no_channels) or (img0.ndim == 4 and not no_channels):
        if Ly == 0 or Lx == 0:
            raise ValueError("anisotropy too high / low -- not enough pixels to resize to ratio")
        if no_channels:
            imgs = np.zeros((img0.shape[0], Ly, Lx), np.float32)
        else:
            imgs = np.zeros((img0.shape[0], Ly, Lx, img0.shape[-1]), np.float32)
        for i, img in enumerate(img0):
            imgs[i] = cv2.resize(img, (Lx, Ly), interpolation=interpolation)
    else:
        imgs = cv2.resize(img0, (Lx, Ly), interpolation=interpolation)
    return imgs
