from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..dataset.image_io import read_image_bgr


def read_image_bgr_uint8(image_path: str | Path) -> np.ndarray:
    image = read_image_bgr(image_path)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def mask_to_vis(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)

    overlay = np.zeros_like(image_bgr)
    mask = mask.astype(np.uint16)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    minfilter = cv2.erode(mask, kernel)
    maxfilter = cv2.dilate(mask, kernel)
    equal_regions = minfilter == maxfilter
    object_mask = equal_regions & (mask > 0)
    edge = np.uint8(mask > 0) - object_mask.astype(np.uint8)
    overlay[object_mask, 2] = 100
    overlay[edge == 1] = [0, 0, 255]
    overlay = np.minimum(overlay, 255)
    return cv2.addWeighted(overlay, 0.5, image_bgr, 0.5, 0).astype(np.uint8)


def mask_to_labelme(
    mask: np.ndarray,
    image_name: str,
    label: str = "Object",
    version: str = "4.5.0",
) -> dict[str, Any]:
    h, w = mask.shape[:2]
    labelme_json: dict[str, Any] = {
        "version": version,
        "flags": {},
        "shapes": [],
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": int(h),
        "imageWidth": int(w),
    }

    for inst_id in np.unique(mask):
        if inst_id == 0:
            continue
        contours, _ = cv2.findContours(
            (mask == inst_id).astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        for contour in contours:
            if len(contour) < 3:
                continue
            polygon_points = contour.reshape(-1, 2).astype(np.int32).tolist()
            labelme_json["shapes"].append(
                {
                    "label": label,
                    "points": polygon_points,
                    "group_id": int(inst_id),
                    "shape_type": "polygon",
                    "flags": {},
                }
            )
    return labelme_json


def save_vis(
    mask: np.ndarray,
    image_path: str | Path,
    output_dir: str | Path,
) -> Path:
    image_path = Path(image_path)
    vis_dir = Path(output_dir) / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    image_bgr = read_image_bgr_uint8(image_path)
    if image_bgr.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Mask shape {mask.shape[:2]} does not match image shape {image_bgr.shape[:2]} "
            f"for {image_path}"
        )

    vis_path = vis_dir / f"{image_path.stem}.png"
    cv2.imwrite(str(vis_path), mask_to_vis(image_bgr, mask))
    return vis_path


def save_vis_and_json(
    mask: np.ndarray,
    image_path: str | Path,
    output_dir: str | Path,
    label: str = "Object",
) -> tuple[Path, Path]:
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    vis_dir = output_dir / "vis"
    json_dir = output_dir / "json"
    vis_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    image_bgr = read_image_bgr_uint8(image_path)
    if image_bgr.shape[:2] != mask.shape[:2]:
        raise ValueError(
            f"Mask shape {mask.shape[:2]} does not match image shape {image_bgr.shape[:2]} "
            f"for {image_path}"
        )

    stem = image_path.stem
    vis_path = vis_dir / f"{stem}.png"
    json_path = json_dir / f"{stem}.json"

    cv2.imwrite(str(vis_path), mask_to_vis(image_bgr, mask))
    labelme = mask_to_labelme(mask, image_path.name, label=label)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(labelme, f, indent=2, ensure_ascii=False)
    return vis_path, json_path
