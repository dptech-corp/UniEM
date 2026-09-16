from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

import numpy as np
import torch

from ..model import CellposeDINO
from ..postprocess.flow2mask import Flow2MaskPostprocessor, restore_mask_to_original
from .preprocess import (
    center_pad_image_to_size,
    normalize_infer_image,
    pad_tile_to_size,
    read_infer_image,
    to_model_tensor_batch,
    to_rgb_float,
)
from .tta import make_tiles, pad_image_nd, stitch_tta_output
from .tiling import TileWindow, iter_tile_windows, stitch_flow_prob_maps


@dataclass
class InferenceConfig:
    tile_size: int = 1024
    tile_overlap: float = 0.1
    tile_batch_size: int = 1
    use_percentile_norm: bool = True
    patch_size: int = 16
    pad_value: float = 0.0
    tta: bool = False
    tta_directive: tuple[str, ...] = ("flow_pred",)
    amp_enabled: bool = False
    amp_dtype: str = "bfloat16"


class CellposeDINOPredictor:
    """
    Inference rules:
    - Both sides <= tile_size: center-pad to tile_size (1024), infer, restore mask to orig size.
    - Either side > tile_size: sliding windows, stitch flow/prob with taper mask, flow2mask once.
    """

    def __init__(
        self,
        model: CellposeDINO,
        postprocessor: Flow2MaskPostprocessor,
        config: InferenceConfig | None = None,
        device: str | torch.device | None = None,
    ):
        self.model = model
        self.postprocessor = postprocessor
        self.config = config or InferenceConfig()
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def _forward_tiles(self, tiles_hwc: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if not tiles_hwc:
            raise ValueError("tiles_hwc must not be empty")
        tensor = to_model_tensor_batch(tiles_hwc, self.device)
        amp_dtype = torch.float16 if self.config.amp_dtype == "float16" else torch.bfloat16
        amp_enabled = self.config.amp_enabled and self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=amp_enabled):
            outputs = self.model(tensor)
        flow = outputs["flow_pred"].detach().float().cpu().numpy()
        prob = outputs["prob_pred"].detach().float().cpu().numpy()
        return flow, prob

    @torch.no_grad()
    def _forward_tile(self, image_hwc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._forward_tiles([image_hwc])

    def _flowprob_to_mask(self, flow: np.ndarray, prob: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        mask = self.postprocessor.run_flow2mask(
            flow,
            prob,
            shape,
            device=self.device,
        )
        th, tw = shape
        return mask[:th, :tw]

    def _predict_small(self, image: np.ndarray) -> np.ndarray:
        padded, meta = center_pad_image_to_size(
            image,
            target_size=self.config.tile_size,
            pad_value=self.config.pad_value,
        )
        flow, prob = self._forward_tile(padded)
        mask = self._flowprob_to_mask(flow, prob, (self.config.tile_size, self.config.tile_size))
        return restore_mask_to_original(mask, meta)

    def _predict_tta(self, image: np.ndarray) -> np.ndarray:
        """Cellpose-style TTA: flip tiles, un-augment flow vectors, average with taper."""
        orig_h, orig_w = image.shape[:2]
        img = np.transpose(image, (2, 0, 1))
        img, ysub, xsub = pad_image_nd(img, div=self.config.patch_size)
        img_tiles, ysub_t, xsub_t, ly, lx = make_tiles(
            img,
            bsize=self.config.tile_size,
            augment=True,
        )
        ny, nx, _, tile_h, tile_w = img_tiles.shape
        flat_tiles = np.reshape(img_tiles, (ny * nx, img_tiles.shape[2], tile_h, tile_w))

        batch_size = max(1, int(self.config.tile_batch_size))
        flow_batches: list[np.ndarray] = []
        prob_batches: list[np.ndarray] = []
        for start in range(0, flat_tiles.shape[0], batch_size):
            batch_chw = flat_tiles[start : start + batch_size]
            batch_hwc = [np.transpose(tile, (1, 2, 0)) for tile in batch_chw]
            flow, prob = self._forward_tiles(batch_hwc)
            flow_batches.append(flow)
            prob_batches.append(prob)

        flow_tiles = np.concatenate(flow_batches, axis=0)
        prob_tiles = np.concatenate(prob_batches, axis=0)
        flow_flip = "flow_pred" in self.config.tta_directive
        prob_flip = "prob_pred" in self.config.tta_directive
        flow_stitched = stitch_tta_output(
            flow_tiles,
            ysub_t,
            xsub_t,
            ly,
            lx,
            ny,
            nx,
            is_directive=flow_flip,
        )
        prob_stitched = stitch_tta_output(
            prob_tiles,
            ysub_t,
            xsub_t,
            ly,
            lx,
            ny,
            nx,
            is_directive=prob_flip,
        )
        flow_stitched = flow_stitched[:, : img.shape[1], : img.shape[2]]
        prob_stitched = prob_stitched[:, : img.shape[1], : img.shape[2]]
        flow_stitched = flow_stitched[:, ysub[0] : ysub[-1] + 1, xsub[0] : xsub[-1] + 1]
        prob_stitched = prob_stitched[:, ysub[0] : ysub[-1] + 1, xsub[0] : xsub[-1] + 1]
        return self._flowprob_to_mask(
            flow_stitched[np.newaxis],
            prob_stitched[np.newaxis],
            (orig_h, orig_w),
        )

    def _predict_tiled(self, image: np.ndarray) -> np.ndarray:
        orig_h, orig_w = image.shape[:2]
        windows = list(
            iter_tile_windows(
                orig_h,
                orig_w,
                tile_size=self.config.tile_size,
                overlap=self.config.tile_overlap,
            )
        )
        tile_flows: list[np.ndarray] = []
        tile_probs: list[np.ndarray] = []
        batch_size = max(1, int(self.config.tile_batch_size))
        batch_tiles: list[np.ndarray] = []
        batch_meta: list[tuple[int, int]] = []

        def flush_batch() -> None:
            if not batch_tiles:
                return
            flow, prob = self._forward_tiles(batch_tiles)
            for tile_idx, (valid_h, valid_w) in enumerate(batch_meta):
                tile_flows.append(flow[tile_idx, :, :valid_h, :valid_w])
                tile_probs.append(prob[tile_idx, :, :valid_h, :valid_w])
            batch_tiles.clear()
            batch_meta.clear()

        for window in windows:
            tile = image[window.y0 : window.y1, window.x0 : window.x1]
            padded_tile, valid_h, valid_w = pad_tile_to_size(
                tile,
                tile_size=self.config.tile_size,
                pad_value=self.config.pad_value,
            )
            batch_tiles.append(padded_tile)
            batch_meta.append((valid_h, valid_w))
            if len(batch_tiles) >= batch_size:
                flush_batch()
        flush_batch()

        flow_stitched, prob_stitched = stitch_flow_prob_maps(
            tile_flows,
            tile_probs,
            windows,
            out_h=orig_h,
            out_w=orig_w,
            tile_size=self.config.tile_size,
            overlap=self.config.tile_overlap,
        )
        return self._flowprob_to_mask(
            flow_stitched[np.newaxis],
            prob_stitched[np.newaxis],
            (orig_h, orig_w),
        )

    def predict_normalized(self, image_hwc: np.ndarray) -> dict[str, Any]:
        """Run inference on an already normalized HWC float image (e.g. from LMDB)."""
        norm = image_hwc.astype(np.float32, copy=False)
        h, w = norm.shape[:2]
        if self.config.tta:
            instance_mask = self._predict_tta(norm)
            strategy = "tta"
        elif h <= self.config.tile_size and w <= self.config.tile_size:
            instance_mask = self._predict_small(norm)
            strategy = "pad_to_tile"
        else:
            instance_mask = self._predict_tiled(norm)
            strategy = "sliding_window"
        return {
            "instance_mask": instance_mask.astype(np.uint16),
            "orig_size": (h, w),
            "strategy": strategy,
        }

    def predict(self, image: Union[np.ndarray, str, Path]) -> dict[str, Any]:
        if isinstance(image, (str, Path)):
            rgb = read_infer_image(str(image))
        else:
            rgb = to_rgb_float(image)

        norm = normalize_infer_image(rgb, use_percentile=self.config.use_percentile_norm)
        return self.predict_normalized(norm)
