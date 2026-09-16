from __future__ import annotations

import numpy as np


def normalize99(y: np.ndarray, lower: float = 1.0, upper: float = 99.0, copy: bool = True) -> np.ndarray:
    """Map the lower/upper percentiles to 0/1."""
    x = y.copy() if copy else y
    x01 = np.percentile(x, lower)
    x99 = np.percentile(x, upper)
    if x99 - x01 > 1e-3:
        x = (x - x01) / (x99 - x01)
    else:
        x[:] = 0
    return x


def percentile_normalize(x: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    p_low = np.quantile(x, low / 100.0)
    p_high = np.quantile(x, high / 100.0)
    if p_high - p_low < 1e-3:
        return x * 0
    return (x - p_low) / (p_high - p_low)


class Normalize99Transform:
    def __init__(self, percentile: tuple[float, float] = (1.0, 99.0)):
        self.percentile = percentile

    def apply_image_mask_pair(self, image: np.ndarray, mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
        image = image.astype(np.float32, copy=False)
        if image.ndim == 2:
            image = normalize99(image, lower=self.percentile[0], upper=self.percentile[1])
        elif image.ndim == 3:
            for channel in range(image.shape[2]):
                image[:, :, channel] = normalize99(
                    image[:, :, channel],
                    lower=self.percentile[0],
                    upper=self.percentile[1],
                )
        return image, mask
