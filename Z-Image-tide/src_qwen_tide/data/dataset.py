"""Full-condition dataset for Qwen-Image TIDE training."""

import json
import os
from typing import List

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms


def encode_instance_map(instance_map: np.ndarray, max_dist_clip: float = 50.0) -> np.ndarray:
    instance_map = instance_map.astype(np.int32)
    binary_mask = (instance_map > 0).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(instance_map.astype(np.float32), kernel)
    eroded = cv2.erode(instance_map.astype(np.float32), kernel)
    boundary_map = (np.abs(dilated - eroded) > 0).astype(np.uint8) * 255

    separated_mask = binary_mask.copy()
    separated_mask[boundary_map > 0] = 0
    dist_map = cv2.distanceTransform(separated_mask, cv2.DIST_L2, 5)
    if max_dist_clip is not None:
        dist_norm = np.clip(dist_map / max_dist_clip, 0, 1) * 255
    else:
        mx = dist_map.max()
        dist_norm = (dist_map / mx * 255) if mx > 0 else dist_map
    return np.dstack([dist_norm.astype(np.uint8), binary_mask, boundary_map])


def process_metadata(metadata_path: str) -> tuple[List[str], List[str]]:
    prompts, names = [], []
    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            names.append(item.get("sample_key") or item["file_name"])
            prompts.append(item.get("text", ""))
    return prompts, names


class QwenTIDEFullConditionDataset(Dataset):
    """Image + mask + flow condition dataset.

    Input metadata follows the converted Z-Image TIDE format:
    {"file_name": "...", "text": "...", "use_depth_mask": true}
    """

    def __init__(
        self,
        data_root: str,
        metadata_path: str,
        resolution: int = 512,
        max_dist_clip: float = 50.0,
    ) -> None:
        self.data_root = data_root
        self.resolution = resolution
        self.max_dist_clip = max_dist_clip

        with open(metadata_path, "r", encoding="utf-8") as f:
            self.annotations = [json.loads(line) for line in f if line.strip()]

        self.image_transforms = A.Compose([
            A.RandomScale(scale_limit=0.1, p=0.6),
            A.PadIfNeeded(
                min_height=resolution,
                min_width=resolution,
                border_mode=cv2.BORDER_CONSTANT,
                value=[0, 0, 0],
                mask_value=[0, 0, 0, 2, 127, 127],
            ),
            A.CropNonEmptyMaskIfExists(width=resolution, height=resolution, p=1),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
        ])
        self.train_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self) -> int:
        return len(self.annotations)

    def __getitem__(self, index: int) -> dict:
        ann = self.annotations[index]
        img_name = ann["file_name"]
        img_path = os.path.join(self.data_root, img_name)

        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        flow_path = os.path.join(self.data_root, img_name.replace(".png", "_flowmap.png"))
        flow = cv2.imread(flow_path)
        if flow is None:
            flow = np.zeros_like(image)
        else:
            flow = cv2.cvtColor(flow, cv2.COLOR_BGR2RGB)

        npy_path = os.path.join(self.data_root, img_name.replace(".png", ".npy"))
        instance = np.load(npy_path) if os.path.exists(npy_path) else np.zeros(image.shape[:2], dtype=np.int32)

        h, w = image.shape[:2]
        if min(h, w) > 768 and int(instance.max()) < 250:
            scale = 768 / min(h, w)
            new_w, new_h = round(w * scale), round(h * scale)
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            flow = cv2.resize(flow, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            instance = cv2.resize(instance, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        mask = encode_instance_map(instance, self.max_dist_clip)
        cond = np.concatenate([mask, flow], axis=2)
        sample = self.image_transforms(image=image, mask=cond)
        image = sample["image"]
        cond = sample["mask"]

        return {
            "pixel_values": self.train_transforms(image),
            "mask_pixel_values": transforms.ToTensor()(cond[:, :, :3]),
            "flow_pixel_values": transforms.ToTensor()(cond[:, :, 3:]),
            "prompt": ann.get("text", ""),
            "image_path": img_name,
        }


def collate_fn(examples: List[dict]) -> dict:
    return {
        "pixel_values": torch.stack([e["pixel_values"] for e in examples]).contiguous().float(),
        "mask_pixel_values": torch.stack([e["mask_pixel_values"] for e in examples]).contiguous().float(),
        "flow_pixel_values": torch.stack([e["flow_pixel_values"] for e in examples]).contiguous().float(),
        "prompts": [e["prompt"] for e in examples],
        "image_paths": [e["image_path"] for e in examples],
    }
