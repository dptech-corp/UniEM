from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class TileWindow:
    y0: int
    x0: int
    y1: int
    x1: int

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def width(self) -> int:
        return self.x1 - self.x0


def iter_tile_windows(
    height: int,
    width: int,
    tile_size: int = 1024,
    overlap: float = 0.1,
) -> list[TileWindow]:
    """Generate sliding windows covering an image (cellpose-style linspace tiling)."""
    if height <= tile_size and width <= tile_size:
        return [TileWindow(0, 0, height, width)]

    overlap = min(0.5, max(0.05, overlap))
    bsize_y = min(tile_size, height)
    bsize_x = min(tile_size, width)
    ny = 1 if height <= tile_size else int(np.ceil((1.0 + 2 * overlap) * height / tile_size))
    nx = 1 if width <= tile_size else int(np.ceil((1.0 + 2 * overlap) * width / tile_size))
    ystart = np.linspace(0, height - bsize_y, ny).astype(int)
    xstart = np.linspace(0, width - bsize_x, nx).astype(int)

    windows: list[TileWindow] = []
    for y0 in ystart:
        for x0 in xstart:
            y1 = min(height, y0 + bsize_y)
            x1 = min(width, x0 + bsize_x)
            windows.append(TileWindow(y0, x0, y1, x1))
    return windows


def taper_mask(tile_h: int, tile_w: int, sig: float = 7.5) -> np.ndarray:
    """Sigmoid taper weights peaking at tile center (cellpose average_tiles)."""
    bsize = max(224, max(tile_h, tile_w))
    xm = np.arange(bsize, dtype=np.float32)
    xm = np.abs(xm - xm.mean())
    mask = 1.0 / (1.0 + np.exp((xm - (bsize / 2 - 20)) / sig))
    mask = mask * mask[:, np.newaxis]
    y0 = bsize // 2 - tile_h // 2
    x0 = bsize // 2 - tile_w // 2
    return mask[y0 : y0 + tile_h, x0 : x0 + tile_w].astype(np.float32)


def tile_blend_weight(
    tile_h: int,
    tile_w: int,
    y0: int,
    x0: int,
    image_h: int,
    image_w: int,
    tile_size: int,
    overlap: float,
) -> np.ndarray:
    """Backward-compatible alias for taper_mask (position args ignored)."""
    del y0, x0, image_h, image_w, tile_size, overlap
    return taper_mask(tile_h, tile_w)


def stitch_flow_prob_maps(
    tile_flows: list[np.ndarray],
    tile_probs: list[np.ndarray],
    windows: list[TileWindow],
    out_h: int,
    out_w: int,
    tile_size: int = 1024,
    overlap: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted-average per-tile flow/prob with taper mask, then run flow2mask once."""
    del tile_size, overlap
    if len(tile_flows) != len(windows) or len(tile_probs) != len(windows):
        raise ValueError("tile_flows, tile_probs and windows must have the same length")
    if len(tile_flows) == 1:
        return tile_flows[0], tile_probs[0]

    flow_acc = np.zeros((2, out_h, out_w), dtype=np.float32)
    prob_acc = np.zeros((1, out_h, out_w), dtype=np.float32)
    weight_acc = np.zeros((out_h, out_w), dtype=np.float32)

    for flow, prob, window in zip(tile_flows, tile_probs, windows):
        th, tw = flow.shape[1], flow.shape[2]
        mask = taper_mask(th, tw)
        y0, x0 = window.y0, window.x0
        y1, x1 = y0 + th, x0 + tw
        for c in range(2):
            flow_acc[c, y0:y1, x0:x1] += flow[c] * mask
        prob_acc[0, y0:y1, x0:x1] += prob[0] * mask
        weight_acc[y0:y1, x0:x1] += mask

    weight_acc = np.maximum(weight_acc, 1e-8)
    flow_acc /= weight_acc[np.newaxis, ...]
    prob_acc /= weight_acc[np.newaxis, ...]
    return flow_acc, prob_acc


def stitch_instance_masks(
    tile_masks: list[np.ndarray],
    windows: list[TileWindow],
    out_h: int,
    out_w: int,
    tile_size: int = 1024,
    overlap: float = 0.1,
) -> np.ndarray:
    """Merge per-tile instance masks; overlap pixels use the tile with highest blend weight."""
    if len(tile_masks) != len(windows):
        raise ValueError("tile_masks and windows must have the same length")
    if len(tile_masks) == 1:
        return tile_masks[0].astype(np.uint16, copy=False)

    owner = np.full((out_h, out_w), -1, dtype=np.int32)
    owner_w = np.zeros((out_h, out_w), dtype=np.float32)

    for tile_idx, (mask, window) in enumerate(zip(tile_masks, windows)):
        th, tw = mask.shape[:2]
        weight = tile_blend_weight(
            th, tw, window.y0, window.x0, out_h, out_w, tile_size, overlap
        )
        y0, x0 = window.y0, window.x0
        y1, x1 = y0 + th, x0 + tw
        sub_owner_w = owner_w[y0:y1, x0:x1]
        better = weight > sub_owner_w
        owner[y0:y1, x0:x1][better] = tile_idx
        sub_owner_w[better] = weight[better]

    canvas = np.zeros((out_h, out_w), dtype=np.uint16)
    next_id = 1
    for tile_idx, (mask, window) in enumerate(zip(tile_masks, windows)):
        mask = np.asarray(mask)
        y0, x0 = window.y0, window.x0
        y1, x1 = y0 + mask.shape[0], x0 + mask.shape[1]
        owned = (owner[y0:y1, x0:x1] == tile_idx) & (mask > 0)
        for inst_id in np.unique(mask[owned]):
            if inst_id == 0:
                continue
            region = owned & (mask == inst_id)
            canvas[y0:y1, x0:x1][region] = next_id
            next_id += 1
    return canvas


def core_region_in_tile(
    window: TileWindow,
    image_h: int,
    image_w: int,
    tile_size: int,
    overlap: float,
) -> tuple[int, int, int, int]:
    """Return core slice (y0, x0, y1, x1) inside a tile mask to paste into the canvas."""
    margin = int(round(tile_size * overlap * 0.5))
    ty0 = 0 if window.y0 == 0 else margin
    tx0 = 0 if window.x0 == 0 else margin
    ty1 = window.height if window.y1 == image_h else window.height - margin
    tx1 = window.width if window.x1 == image_w else window.width - margin
    ty1 = max(ty1, ty0 + 1)
    tx1 = max(tx1, tx0 + 1)
    return ty0, tx0, ty1, tx1


def stitch_instance_masks(
    tile_masks: list[np.ndarray],
    windows: list[TileWindow],
    out_h: int,
    out_w: int,
    tile_size: int = 1024,
    overlap: float = 0.1,
) -> np.ndarray:
    """Merge per-tile instance masks into one label map with fresh global IDs."""
    if len(tile_masks) != len(windows):
        raise ValueError("tile_masks and windows must have the same length")
    if len(tile_masks) == 1:
        return tile_masks[0].astype(np.uint16, copy=False)

    canvas = np.zeros((out_h, out_w), dtype=np.uint16)
    next_id = 1
    for mask, window in zip(tile_masks, windows):
        mask = np.asarray(mask)
        cy0, cx0, cy1, cx1 = core_region_in_tile(window, out_h, out_w, tile_size, overlap)
        core = mask[cy0:cy1, cx0:cx1]
        gy0 = window.y0 + cy0
        gx0 = window.x0 + cx0
        gy1 = gy0 + core.shape[0]
        gx1 = gx0 + core.shape[1]

        for inst_id in np.unique(core):
            if inst_id == 0:
                continue
            region = core == inst_id
            target = canvas[gy0:gy1, gx0:gx1]
            write_mask = region & (target == 0)
            if not write_mask.any():
                continue
            canvas[gy0:gy1, gx0:gx1][write_mask] = next_id
            next_id += 1
    return canvas
