"""Dataset for Z-Image LoRA fine-tuning.

Supported jsonl formats:
  Format A: {"file_name": "rel/path/img.png", "text": "caption ..."}
  Format B: {"images": "/abs/path/img.png", "detailed_caption": "...", "tag_prompt": "..."}
  Format C: any record whose prompt key is named explicitly via ``caption_field``
            (e.g. {"images": "...", "class_tag": "cell type: hela; ..."})

Each line is an image-text pair. Images are loaded from disk, resized/cropped
to the target resolution, and returned as normalized tensors.
"""

import json
import os
import random
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms


def _get_image_path(item: dict) -> str:
    """Extract image path from a jsonl record (supports both formats)."""
    if "images" in item:
        return item["images"]
    return item["file_name"]


def _get_caption(item: dict, caption_field: Optional[str] = None) -> str:
    """Extract caption from a jsonl record.

    When ``caption_field`` is given, that key is read directly (Format C, e.g.
    ``class_tag``). Otherwise fall back to auto-detection over formats A and B.
    """
    if caption_field:
        return item.get(caption_field, "")
    if "detailed_caption" in item:
        return item["detailed_caption"]
    return item.get("text", "")


def process_metadata(metadata_path: str, caption_field: Optional[str] = None):
    """Parse jsonl metadata. Returns (prompts, image_paths).

    Supports three formats:
      A: {"file_name": "...", "text": "..."}
      B: {"images": "/abs/path/...", "detailed_caption": "...", "tag_prompt": "..."}
      C: any record, with ``caption_field`` naming the prompt key explicitly.
    """
    prompts, names = [], []
    empty = 0
    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            names.append(_get_image_path(item))
            caption = _get_caption(item, caption_field)
            if not caption:
                empty += 1
            prompts.append(caption)

    # Training on empty prompts silently collapses the LoRA to unconditional
    # generation. Hard-fail only when the caller named a field explicitly (a
    # typo'd key is always a bug); otherwise just warn, to keep the historical
    # auto-detection path non-breaking.
    if empty:
        msg = (f"{empty}/{len(prompts)} records in {metadata_path} produced an "
               f"empty caption (caption_field={caption_field!r}).")
        if caption_field:
            raise ValueError(msg + " Check that the jsonl actually has this key.")
        print(f"[WARNING] {msg} Those samples will train unconditionally.")
    return prompts, names


def extract_subcategories(names: List[str], data_root: Optional[str] = None) -> List[str]:
    """Extract subcategory (first path segment) for each image.

    Works for both absolute paths (stripping data_root prefix if matched) and
    relative paths. For this project the expected layout is:
        <data_root>/<subcategory>/<split>/img/<filename>
    Subcategory = first path segment of the relative path.
    """
    subcats: List[str] = []
    root_norm = data_root.rstrip("/") + "/" if data_root else None
    for n in names:
        rel = n
        if root_norm and n.startswith(root_norm):
            rel = n[len(root_norm):]
        elif os.path.isabs(n):
            # Fallback: assume layout ends in <subcat>/<split>/img/<file>, so
            # take the 4th-to-last path segment.
            parts = n.strip("/").split("/")
            if len(parts) >= 4:
                rel = "/".join(parts[-4:])
            else:
                rel = parts[-1]
        subcats.append(rel.split("/")[0])
    return subcats


def precompute_tokenizations(
    prompts: List[str],
    tokenizer,
    max_length: int,
    proportion_empty_prompts: float = 0.0,
    batch_size: int = 200,
) -> Dict[str, np.ndarray]:
    """Pre-tokenize all prompts using Z-Image's chat_template convention."""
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
                    msgs, tokenize=False,
                    add_generation_prompt=True, enable_thinking=True,
                )
            )

        inputs = tokenizer(
            formatted, padding="max_length", max_length=max_length,
            truncation=True, return_tensors="pt",
        )
        all_input_ids.append(inputs.input_ids.numpy())
        all_attention_mask.append(inputs.attention_mask.numpy())

    return {
        "input_ids": np.concatenate(all_input_ids, axis=0),
        "attention_mask": np.concatenate(all_attention_mask, axis=0),
    }


class ImageTextDataset(Dataset):
    """Simple image-text dataset for LoRA fine-tuning.

    Args:
        data_root: Root directory of images.
        metadata_path: Path to jsonl metadata file.
        resolution: Training crop/resize resolution.
        center_crop: Use center crop instead of random crop.
        random_flip: Apply random horizontal flip.
        native_crop: Skip the resize-to-short-side step and crop straight out of
            the image at its native resolution. Use for large source images
            (e.g. 2448x2048 fluorescence) where the default resize would throw
            away most of the detail. Smaller images are zero-padded up to
            ``resolution`` so the crop stays valid.
    """

    def __init__(
        self,
        data_root: Optional[str],
        metadata_path: str,
        added_embeddings: Dict[str, np.ndarray],
        file_names: List[str],
        resolution: int = 512,
        center_crop: bool = False,
        random_flip: bool = True,
        native_crop: bool = False,
    ):
        self.data_root = data_root
        self.resolution = resolution

        with open(metadata_path, "r", encoding="utf-8") as f:
            self.annotations = [json.loads(line) for line in f if line.strip()]

        self.embeddings = added_embeddings
        self.name_to_idx: Dict[str, int] = {name: i for i, name in enumerate(file_names)}

        self.train_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

        aug_list = []
        if not native_crop:
            aug_list.append(
                transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR)
            )
        if center_crop:
            aug_list.append(transforms.CenterCrop(resolution))
        else:
            aug_list.append(transforms.RandomCrop(resolution, pad_if_needed=native_crop))
        if random_flip:
            aug_list.append(transforms.RandomHorizontalFlip())
        self.aug_transforms = transforms.Compose(aug_list)

    def __len__(self) -> int:
        return len(self.annotations)

    def _resolve_image_path(self, ann: dict) -> str:
        """Resolve image path: absolute paths used directly, relative paths joined with data_root."""
        img_path = _get_image_path(ann)
        if os.path.isabs(img_path):
            return img_path
        return os.path.join(self.data_root, img_path)

    def __getitem__(self, index: int) -> dict:
        ann = self.annotations[index]
        img_key = _get_image_path(ann)
        img_path = self._resolve_image_path(ann)

        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        from PIL import Image as PILImage
        image = PILImage.fromarray(image)
        image = self.aug_transforms(image)
        pixel_values = self.train_transforms(image)

        idx = self.name_to_idx[img_key]
        return {
            "pixel_values": pixel_values,
            "input_ids": self.embeddings["input_ids"][idx],
            "attention_mask": self.embeddings["attention_mask"][idx],
        }


class TextEmbedDataset(Dataset):
    """Wraps ImageTextDataset to replace tokenized text with pre-computed embeddings."""

    def __init__(self, base_dataset: ImageTextDataset, text_embeds_dict: dict):
        self.base = base_dataset
        self.text_embeds = text_embeds_dict

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        example = self.base[idx]
        fn = _get_image_path(self.base.annotations[idx])
        example["text_embed"] = self.text_embeds[fn]
        example.pop("input_ids", None)
        example.pop("attention_mask", None)
        return example


def collate_fn(examples: List[dict]) -> dict:
    """Collate: stack pixel tensors, collect text embeds as list."""
    return {
        "pixel_values": torch.stack([e["pixel_values"] for e in examples]).contiguous().float(),
        "text_embeds": [e["text_embed"] for e in examples],
    }
