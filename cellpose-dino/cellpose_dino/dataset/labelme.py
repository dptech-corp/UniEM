from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import fastremap
import numpy as np

try:
    from pycocotools import mask as mask_utils
except ImportError:  # pragma: no cover
    mask_utils = None


def json_load(filename: str | Path) -> dict[str, Any]:
    with open(filename, "r", encoding="utf-8") as file:
        return json.load(file)


def shape_to_binary_mask(shape: dict[str, Any], image_height: int, image_width: int) -> np.ndarray | None:
    shape_type = shape.get("shape_type")
    if shape_type == "polygon":
        points = shape.get("points", [])
        if len(points) <= 2:
            return None
        mask = np.zeros((image_height, image_width), dtype=np.uint8)
        pts = np.array(points, dtype=np.int32)
        cv2.fillPoly(mask, [pts], 1)
        return mask.astype(bool)

    if shape_type == "rle":
        if mask_utils is None:
            raise ImportError("pycocotools is required to decode labelme RLE shapes")
        rle = shape.get("rle")
        if not isinstance(rle, dict) or "size" not in rle or "counts" not in rle:
            return None
        decoded = mask_utils.decode({"size": rle["size"], "counts": rle["counts"]})
        if decoded.shape != (image_height, image_width):
            return None
        return decoded.astype(bool)

    return None


def labelmejson_to_mask_with_ignore(labelmejson: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    image_width = int(labelmejson["imageWidth"])
    image_height = int(labelmejson["imageHeight"])

    mask = np.zeros((image_height, image_width), dtype=np.uint16)
    ignore_mask = np.zeros((image_height, image_width), dtype=np.uint8)
    index_cnt = 0
    for shape in labelmejson.get("shapes", []):
        binary_mask = shape_to_binary_mask(shape, image_height, image_width)
        if binary_mask is None:
            continue
        label = str(shape.get("label", "")).strip().lower()
        if label == "ignore":
            ignore_mask[binary_mask] = 1
        else:
            index_cnt += 1
            mask[binary_mask] = index_cnt

    mask = (mask * (ignore_mask == 0)).astype(np.uint16)
    return mask, ignore_mask


def labelmejson_to_mask(labelmejson: dict[str, Any]) -> np.ndarray:
    mask, _ = labelmejson_to_mask_with_ignore(labelmejson)
    return mask


def labelme2multichannel_mask(jsonfile: str | Path, max_ch: int = 50) -> np.ndarray:
    jsonfile = Path(jsonfile)
    with open(jsonfile, "r", encoding="utf-8") as file:
        labelme_data = json.load(file)

    overlay = np.zeros(
        (max_ch, int(labelme_data["imageHeight"]), int(labelme_data["imageWidth"])),
        dtype=np.uint16,
    )
    draw_mask = np.zeros(
        (int(labelme_data["imageHeight"]), int(labelme_data["imageWidth"])),
        dtype=np.uint16,
    )
    index_cnt = 0
    max_ptr = 0
    for shape in labelme_data.get("shapes", []):
        points = shape.get("points", [])
        draw_mask[:] = 0
        if shape.get("shape_type") == "polygon" and len(points) > 2:
            cv2.fillPoly(draw_mask, [np.array(points, dtype=np.int32)], color=1)
        else:
            continue
        ch_ptr = 0
        while (ch_ptr < max_ch) and (overlay[ch_ptr] * draw_mask).max() != 0:
            ch_ptr += 1
        if ch_ptr >= max_ch:
            raise ValueError(f"Exceeded max_ch={max_ch} while rasterizing {jsonfile}")
        max_ptr = max(max_ptr, ch_ptr)
        overlay[ch_ptr] = overlay[ch_ptr] + draw_mask * (index_cnt + 1)
        index_cnt += 1

    overlay = fastremap.renumber(overlay)[0]
    return overlay[: max_ptr + 1].transpose(1, 2, 0)
