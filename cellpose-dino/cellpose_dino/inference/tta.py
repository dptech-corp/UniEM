"""Test-time augmentation tiling (cellpose-style), ported from uni-aims_microseg."""

from __future__ import annotations

import numpy as np


def pad_image_nd(
    img0: np.ndarray,
    div: int = 16,
    extra: int = 1,
    min_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad CHW image so H/W are multiples of ``div``."""
    if min_size is None or img0.shape[-2] >= min_size[-2]:
        lpad = int(div * np.ceil(img0.shape[-2] / div) - img0.shape[-2])
    else:
        lpad = min_size[-2] - img0.shape[-2]
    xpad1 = extra * div // 2 + lpad // 2
    xpad2 = extra * div // 2 + lpad - lpad // 2

    if min_size is None or img0.shape[-1] >= min_size[-1]:
        lpad = int(div * np.ceil(img0.shape[-1] / div) - img0.shape[-1])
    else:
        lpad = min_size[-1] - img0.shape[-1]
    ypad1 = extra * div // 2 + lpad // 2
    ypad2 = extra * div // 2 + lpad - lpad // 2

    if img0.ndim > 3:
        pads = np.array([[0, 0], [0, 0], [xpad1, xpad2], [ypad1, ypad2]])
    else:
        pads = np.array([[0, 0], [xpad1, xpad2], [ypad1, ypad2]])

    image = np.pad(img0, pads, mode="constant")
    ly, lx = img0.shape[-2:]
    ysub = np.arange(xpad1, xpad1 + ly)
    xsub = np.arange(ypad1, ypad1 + lx)
    return image, ysub, xsub


def make_tiles(
    imgi: np.ndarray,
    bsize: int = 224,
    augment: bool = False,
    tile_overlap: float = 0.1,
) -> tuple[np.ndarray, list, list, int, int]:
    """Make tiles of a CHW image. ``augment=True`` enables TTA flips."""
    nchan, ly, lx = imgi.shape
    if augment:
        bsize = int(bsize)
        if ly < bsize:
            imgi = np.concatenate((imgi, np.zeros((nchan, bsize - ly, lx), dtype=imgi.dtype)), axis=1)
            ly = bsize
        if lx < bsize:
            imgi = np.concatenate((imgi, np.zeros((nchan, ly, bsize - lx), dtype=imgi.dtype)), axis=2)
            lx = imgi.shape[-1]
        ly, lx = imgi.shape[-2:]
        ny = max(2, int(np.ceil(2.0 * ly / bsize)))
        nx = max(2, int(np.ceil(2.0 * lx / bsize)))
        ystart = np.linspace(0, ly - bsize, ny).astype(int)
        xstart = np.linspace(0, lx - bsize, nx).astype(int)

        ysub: list = []
        xsub: list = []
        img_tiles = np.zeros((len(ystart), len(xstart), nchan, bsize, bsize), np.float32)
        for j in range(len(ystart)):
            for i in range(len(xstart)):
                ysub.append([ystart[j], ystart[j] + bsize])
                xsub.append([xstart[i], xstart[i] + bsize])
                img_tiles[j, i] = imgi[:, ysub[-1][0] : ysub[-1][1], xsub[-1][0] : xsub[-1][1]]
                if j % 2 == 0 and i % 2 == 1:
                    img_tiles[j, i] = img_tiles[j, i, :, ::-1, :]
                elif j % 2 == 1 and i % 2 == 0:
                    img_tiles[j, i] = img_tiles[j, i, :, :, ::-1]
                elif j % 2 == 1 and i % 2 == 1:
                    img_tiles[j, i] = img_tiles[j, i, :, ::-1, ::-1]
    else:
        tile_overlap = min(0.5, max(0.05, tile_overlap))
        bsize_y, bsize_x = min(bsize, ly), min(bsize, lx)
        bsize_y = int(bsize_y)
        bsize_x = int(bsize_x)
        ny = 1 if ly <= bsize else int(np.ceil((1.0 + 2 * tile_overlap) * ly / bsize))
        nx = 1 if lx <= bsize else int(np.ceil((1.0 + 2 * tile_overlap) * lx / bsize))
        ystart = np.linspace(0, ly - bsize_y, ny).astype(int)
        xstart = np.linspace(0, lx - bsize_x, nx).astype(int)

        ysub = []
        xsub = []
        img_tiles = np.zeros((len(ystart), len(xstart), nchan, bsize_y, bsize_x), np.float32)
        for j in range(len(ystart)):
            for i in range(len(xstart)):
                ysub.append([ystart[j], ystart[j] + bsize_y])
                xsub.append([xstart[i], xstart[i] + bsize_x])
                img_tiles[j, i] = imgi[:, ysub[-1][0] : ysub[-1][1], xsub[-1][0] : xsub[-1][1]]

    return img_tiles, ysub, xsub, ly, lx


def unaugment_tiles(y: np.ndarray, is_directive: bool = False) -> np.ndarray:
    """Reverse TTA flips. For flow outputs, also flip vector signs."""
    for j in range(y.shape[0]):
        for i in range(y.shape[1]):
            if j % 2 == 0 and i % 2 == 1:
                y[j, i] = y[j, i, :, ::-1, :]
                if is_directive:
                    y[j, i, 0] *= -1
            elif j % 2 == 1 and i % 2 == 0:
                y[j, i] = y[j, i, :, :, ::-1]
                if is_directive:
                    y[j, i, 1] *= -1
            elif j % 2 == 1 and i % 2 == 1:
                y[j, i] = y[j, i, :, ::-1, ::-1]
                if is_directive:
                    y[j, i, 0] *= -1
                    y[j, i, 1] *= -1
    return y


def average_tiles(
    y: np.ndarray,
    ysub: list,
    xsub: list,
    ly: int,
    lx: int,
) -> np.ndarray:
    """Average network outputs over tiles with taper weighting."""
    navg = np.zeros((ly, lx), dtype=np.float32)
    yf = np.zeros((y.shape[1], ly, lx), dtype=np.float32)
    mask = _taper_mask(ly=y.shape[-2], lx=y.shape[-1])
    for j in range(len(ysub)):
        yf[:, ysub[j][0] : ysub[j][1], xsub[j][0] : xsub[j][1]] += y[j] * mask
        navg[ysub[j][0] : ysub[j][1], xsub[j][0] : xsub[j][1]] += mask
    yf /= navg
    return yf


def _taper_mask(ly: int = 224, lx: int = 224, sig: float = 7.5) -> np.ndarray:
    bsize = max(224, max(ly, lx))
    xm = np.arange(bsize, dtype=np.float32)
    xm = np.abs(xm - xm.mean())
    mask = 1.0 / (1.0 + np.exp((xm - (bsize / 2 - 20)) / sig))
    mask = mask * mask[:, np.newaxis]
    mask = mask[
        bsize // 2 - ly // 2 : bsize // 2 + ly // 2 + ly % 2,
        bsize // 2 - lx // 2 : bsize // 2 + lx // 2 + lx % 2,
    ]
    return mask.astype(np.float32)


def stitch_tta_output(
    tiles: np.ndarray,
    ysub_t: list,
    xsub_t: list,
    ly: int,
    lx: int,
    ny: int,
    nx: int,
    *,
    is_directive: bool,
) -> np.ndarray:
    """Reshape flat tile predictions, un-augment, and average."""
    yt = np.reshape(tiles, (ny, nx, *tiles.shape[1:]))
    yt = unaugment_tiles(yt, is_directive=is_directive)
    yt = np.reshape(yt, (-1, *yt.shape[2:]))
    yf = average_tiles(yt, ysub_t, xsub_t, ly, lx)
    return yf
