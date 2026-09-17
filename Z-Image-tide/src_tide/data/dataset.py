"""Dataset for Z-Image TIDE training.

Closely follows TIDE_cjt/tide/train_tide_dp_cjt.py's ControlNetDataset design:
  - Text embeddings (input_ids + attention_mask) are pre-computed before training
    and stored as numpy arrays in the dataset, avoiding redundant tokenization.
  - ControlNetDatasetImageOnly zeros out all condition tensors (mask/flow),
    used for the "image-only" Dataset B path (p_split).

Key adaptation for Z-Image:
  - Tokenization uses tokenizer.apply_chat_template (Qwen-style) instead of T5.
  - text_encoder is called in the training loop with hidden_states[-2].

Data format:
  jsonl: {"file_name": "rel/path/img.png", "text": "...", ...}
  optional: "sample_key" can disambiguate multiple prompt variants for one file.
  depth : img.replace('.png', '_flowmap.png')
  mask  : img.replace('.png', '.npy')  (instance ID map)
"""

import json
import os
from typing import Dict, List, Optional

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms


# ============================================================
# Instance map encoding (copied from TIDE_cjt verbatim)
# ============================================================

def encode_instance_map(instance_map: np.ndarray, max_dist_clip: float = 50.0) -> np.ndarray:
    """Convert single-channel instance ID map to 3-channel control image.

    Channel R: Distance Transform  (particle centers bright)
    Channel G: Binary Mask         (foreground)
    Channel B: Boundary Map        (instance boundaries)
    """
    instance_map = instance_map.astype(np.int32)

    binary_mask = (instance_map > 0).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(instance_map.astype(np.float32), kernel)
    eroded  = cv2.erode(instance_map.astype(np.float32), kernel)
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


# ============================================================
# Pre-compute tokenization (Z-Image chat_template style)
# ============================================================

def precompute_tokenizations(
    prompts: List[str],
    tokenizer,
    max_length: int,
    proportion_empty_prompts: float = 0.0,
    batch_size: int = 200,
) -> Dict[str, np.ndarray]:
    """Pre-tokenize all prompts using Z-Image's chat_template convention.

    Returns dict with 'input_ids' and 'attention_mask' as numpy arrays,
    shape (N, max_length), so they can be stored in the Dataset and
    retrieved in __getitem__ without re-tokenizing.

    Args:
        prompts: list of raw text strings.
        tokenizer: Z-Image tokenizer (Qwen family with apply_chat_template).
        max_length: max token length.
        proportion_empty_prompts: fraction randomly replaced with "".
        batch_size: tokenize in chunks to avoid OOM on huge lists.
    """
    import random

    all_input_ids = []
    all_attention_mask = []

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        formatted = []
        for p in batch:
            text = "" if random.random() < proportion_empty_prompts else p
            msgs = [{"role": "user", "content": text}]
            formatted.append(
                tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
            )

        inputs = tokenizer(
            formatted,
            padding="max_length",
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
        )
        all_input_ids.append(inputs.input_ids.numpy())
        all_attention_mask.append(inputs.attention_mask.numpy())

    return {
        "input_ids":      np.concatenate(all_input_ids, axis=0),
        "attention_mask": np.concatenate(all_attention_mask, axis=0),
    }


def process_metadata(metadata_path: str):
    """Parse jsonl metadata. Returns (prompts, file_names)."""
    prompts, names = [], []
    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            names.append(item.get("sample_key") or item["file_name"])
            prompts.append(item.get("text", ""))
    return prompts, names


COLOR_STYLE_TEMPLATES = {
    "neutral grayscale": "grayscale",
    "dark red tint": ((10, 0, 0), (185, 42, 38)),
    "light red tint": ((245, 222, 222), (255, 118, 112)),
    "deep crimson tint": ((18, 0, 4), (210, 30, 72)),
    "soft pink tint": ((252, 226, 236), (255, 134, 178)),
    "orange tint": ((28, 8, 0), (235, 112, 28)),
    "amber yellow tint": ((28, 20, 0), (238, 188, 45)),
    "warm sepia tint": ((26, 14, 4), (178, 120, 62)),
    "dark blue tint": ((0, 4, 18), (45, 88, 210)),
    "light blue tint": ((222, 238, 255), (105, 174, 255)),
    "cyan tint": ((0, 18, 22), (45, 202, 220)),
    "teal tint": ((0, 16, 15), (36, 178, 154)),
    "dark green tint": ((0, 12, 3), (36, 155, 72)),
    "light green tint": ((224, 246, 226), (116, 215, 130)),
    "lime green tint": ((10, 24, 0), (142, 230, 60)),
    "purple tint": ((12, 0, 20), (142, 76, 220)),
    "lavender tint": ((236, 228, 255), (170, 132, 245)),
    "magenta tint": ((22, 0, 18), (218, 60, 190)),
}


def apply_color_style(image: np.ndarray, color_style: str) -> np.ndarray:
    """Map image luminance to a fixed tint while preserving structure."""
    style = (color_style or "").strip().lower()
    if style not in COLOR_STYLE_TEMPLATES:
        return image

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if COLOR_STYLE_TEMPLATES[style] == "grayscale":
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    low_rgb, high_rgb = COLOR_STYLE_TEMPLATES[style]
    gray = cv2.equalizeHist(gray)
    weight = (gray.astype(np.float32) / 255.0)[..., None]
    low = np.asarray(low_rgb, dtype=np.float32)
    high = np.asarray(high_rgb, dtype=np.float32)
    tinted = low * (1.0 - weight) + high * weight
    return np.clip(tinted, 0, 255).astype(np.uint8)


# ============================================================
# Dataset A: full conditions (image + mask + flow)
# ============================================================

class ControlNetDataset(Dataset):
    """Training dataset with full conditions.

    Mirrors TIDE_cjt's ControlNetDataset. Key design choices:
      - Tokenized input_ids/attention_mask are pre-computed and passed in
        as numpy arrays, looked up by file_name index using a dict.
      - Images and conditions loaded from disk per-item; augmented jointly.

    Args:
        data_root: Root directory of images/flowmaps/npy files.
        metadata_path: Path to jsonl metadata file.
        added_embeddings: dict with 'input_ids' and 'attention_mask',
            each numpy array of shape (N, max_length).
        file_names: ordered list of file_name strings matching added_embeddings.
        resolution: training crop size.
        multi_condition: if True, use both mask (3ch) and flow (3ch) = 6ch control;
            otherwise only mask (3ch).
        max_dist_clip: distance transform clip for instance map encoding.
    """

    def __init__(
        self,
        data_root: str,
        metadata_path: str,
        added_embeddings: Dict[str, np.ndarray],
        file_names: List[str],
        resolution: int = 512,
        multi_condition: bool = True,
        max_dist_clip: float = 50.0,
        color_style_augment: bool = False,
    ):
        self.data_root = data_root
        self.resolution = resolution
        self.multi_condition = multi_condition
        self.max_dist_clip = max_dist_clip
        self.color_style_augment = color_style_augment

        with open(metadata_path, "r", encoding="utf-8") as f:
            self.annotations = [json.loads(line) for line in f if line.strip()]

        self._length = len(self.annotations)
        print(f"数据集总长度：{self._length}")

        self.embeddings = added_embeddings
        # Build O(1) lookup: sample_key/file_name -> index in added_embeddings
        self.name_to_idx: Dict[str, int] = {name: i for i, name in enumerate(file_names)}

        # Torchvision transforms
        self.train_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

        # Albumentations augmentation pipeline (same as TIDE_cjt)
        mask_pad_value = [0, 0, 0, 2, 127, 127] if multi_condition else [0, 0, 0]
        self.image_transforms = A.Compose([
            A.RandomScale(scale_limit=0.1, p=0.6),
            A.PadIfNeeded(
                min_height=resolution,
                min_width=resolution,
                border_mode=cv2.BORDER_CONSTANT,
                value=[0, 0, 0],
                mask_value=mask_pad_value,
            ),
            A.CropNonEmptyMaskIfExists(width=resolution, height=resolution, p=1),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
        ])

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index: int) -> dict:
        ann = self.annotations[index]
        img_name = ann["file_name"]

        # ---- Load images ----
        image = cv2.imread(os.path.join(self.data_root, img_name))
        if image is None:
            raise FileNotFoundError(f"Image not found: {os.path.join(self.data_root, img_name)}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        flow_path = os.path.join(self.data_root, img_name.replace(".png", "_flowmap.png"))
        flow_gt = cv2.imread(flow_path)
        if flow_gt is None:
            flow_gt = np.zeros_like(image)
        else:
            flow_gt = cv2.cvtColor(flow_gt, cv2.COLOR_BGR2RGB)

        npy_path = os.path.join(self.data_root, img_name.replace(".png", ".npy"))
        instance_gt = np.load(npy_path) if os.path.exists(npy_path) else np.zeros(image.shape[:2], dtype=np.int32)
        instance_num = int(instance_gt.max())

        # ---- Optional downscale for very large images ----
        h, w = image.shape[:2]
        if min(h, w) > 768 and instance_num < 250:
            scale = 768 / min(h, w)
            new_w, new_h = round(w * scale), round(h * scale)
            image      = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            flow_gt    = cv2.resize(flow_gt, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            instance_gt = cv2.resize(instance_gt, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        # ---- Encode instance map and build control image ----
        instance_img = encode_instance_map(instance_gt, self.max_dist_clip)  # (H, W, 3) uint8

        if self.multi_condition:
            c_img = np.concatenate([instance_img, flow_gt], axis=2)  # (H, W, 6)
        else:
            c_img = instance_img  # (H, W, 3)

        # ---- Joint augmentation ----
        sample = self.image_transforms(image=image, mask=c_img)
        image  = sample["image"]   # (H, W, 3)
        c_img  = sample["mask"]    # (H, W, 3 or 6)

        if self.color_style_augment:
            image = apply_color_style(image, ann.get("image_color_style") or ann.get("color_style", ""))

        # ---- To tensors ----
        c_tensor   = transforms.ToTensor()(c_img)          # [0, 1]
        img_tensor = self.train_transforms(image)           # [-1, 1]

        example = {
            "pixel_values":      img_tensor,
            "mask_pixel_values": c_tensor[:3],
            "flow_pixel_values": c_tensor[3:] if self.multi_condition
                                 else torch.zeros(3, self.resolution, self.resolution),
        }

        # ---- Look up pre-computed tokenization ----
        embed_key = ann.get("sample_key") or img_name
        idx = self.name_to_idx[embed_key]
        example["input_ids"]             = self.embeddings["input_ids"][idx]
        example["attention_mask"]        = self.embeddings["attention_mask"][idx]
        return example


# ============================================================
# Dataset B: image-only (conditions zeroed out)
# ============================================================

class ControlNetDatasetImageOnly(ControlNetDataset):
    """Dataset B: same as Dataset A but all condition tensors are zeros.

    Used for the image-only training path (p_split). Only image + text prompt
    participate in the loss; depth/mask branches receive no gradient.
    """

    def __getitem__(self, index: int) -> dict:
        example = super().__getitem__(index)
        example["mask_pixel_values"] = torch.zeros_like(example["mask_pixel_values"])
        example["flow_pixel_values"] = torch.zeros_like(example["flow_pixel_values"])
        return example


# ============================================================
# Collate function
# ============================================================

def collate_fn(examples: List[dict]) -> dict:
    """Stack all fields into batch tensors.

    input_ids and attention_mask come from numpy arrays; convert to tensor here.
    """
    pixel_values = torch.stack([e["pixel_values"] for e in examples])
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()

    flow_pixel_values = torch.stack([e["flow_pixel_values"] for e in examples])
    flow_pixel_values = flow_pixel_values.to(memory_format=torch.contiguous_format).float()

    mask_pixel_values = torch.stack([e["mask_pixel_values"] for e in examples])
    mask_pixel_values = mask_pixel_values.to(memory_format=torch.contiguous_format).float()

    input_ids      = torch.stack([torch.tensor(e["input_ids"])      for e in examples])
    attention_mask = torch.stack([torch.tensor(e["attention_mask"]) for e in examples])

    return {
        "pixel_values":      pixel_values,
        "flow_pixel_values": flow_pixel_values,
        "mask_pixel_values": mask_pixel_values,
        "input_ids":         input_ids,
        "attention_mask":    attention_mask,
    }
