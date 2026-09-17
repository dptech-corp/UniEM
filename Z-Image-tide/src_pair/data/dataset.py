"""Synchronized paired-image dataset for Z-Image pair training."""

from __future__ import annotations

import json
import os
import random
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

TextEmbedStore = Union[Mapping[str, torch.Tensor], Sequence[torch.Tensor]]


def _require_cv2():
    try:
        import cv2
    except ImportError as error:
        raise ImportError(
            "PairedImageDataset requires OpenCV (`opencv-python`)."
        ) from error
    return cv2


def load_pair_metadata(
    metadata_path: str,
    prompt_field: str = "class_tag",
    image_a_field: str = "image_a",
    image_b_field: str = "image_b",
) -> List[dict]:
    """Read and validate pair JSONL records."""

    records: List[dict] = []
    with open(metadata_path, "r", encoding="utf-8") as metadata_file:
        for line_number, line in enumerate(metadata_file, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            missing = [
                field
                for field in (image_a_field, image_b_field, prompt_field)
                if field not in record
            ]
            if missing:
                raise ValueError(
                    f"{metadata_path}:{line_number} is missing fields: {missing}."
                )
            if not record[prompt_field]:
                raise ValueError(
                    f"{metadata_path}:{line_number} has an empty "
                    f"{prompt_field!r} prompt."
                )
            records.append(record)

    if not records:
        raise ValueError(f"No pair records found in {metadata_path}.")
    return records


def process_pair_metadata(
    metadata_path: str,
    prompt_field: str = "class_tag",
    image_a_field: str = "image_a",
    image_b_field: str = "image_b",
) -> Tuple[List[str], List[str], List[str]]:
    """Return aligned ``(prompts, image_a_paths, image_b_paths)`` lists."""

    records = load_pair_metadata(
        metadata_path=metadata_path,
        prompt_field=prompt_field,
        image_a_field=image_a_field,
        image_b_field=image_b_field,
    )
    return (
        [record[prompt_field] for record in records],
        [record[image_a_field] for record in records],
        [record[image_b_field] for record in records],
    )


class PairedImageDataset(Dataset):
    """Load aligned A/B images and apply exactly the same spatial transform.

    The default field names match ``0730fluorescence_pairs.jsonl``.  Branch
    semantics are deliberately not encoded in the class: A and B are simply
    two equal-status paired RGB targets.

    ``native_crop=True`` keeps the original microscopy resolution and crops
    directly from it.  When disabled, both images are first resized using the
    same scale computed from branch A.
    """

    def __init__(
        self,
        data_root: Optional[str],
        metadata_path: str,
        resolution: int = 512,
        prompt_field: str = "class_tag",
        image_a_field: str = "image_a",
        image_b_field: str = "image_b",
        native_crop: bool = True,
        center_crop: bool = False,
        random_horizontal_flip: bool = True,
        random_vertical_flip: bool = True,
        allow_resize_mismatch: bool = False,
        text_embeds: Optional[TextEmbedStore] = None,
        text_embed_key_field: Optional[str] = None,
    ):
        if resolution <= 0:
            raise ValueError("resolution must be positive.")

        self.data_root = data_root
        self.resolution = resolution
        self.prompt_field = prompt_field
        self.image_a_field = image_a_field
        self.image_b_field = image_b_field
        self.native_crop = native_crop
        self.center_crop = center_crop
        self.random_horizontal_flip = random_horizontal_flip
        self.random_vertical_flip = random_vertical_flip
        self.allow_resize_mismatch = allow_resize_mismatch
        self.text_embeds = text_embeds
        self.text_embed_key_field = text_embed_key_field or image_a_field
        self.records = load_pair_metadata(
            metadata_path=metadata_path,
            prompt_field=prompt_field,
            image_a_field=image_a_field,
            image_b_field=image_b_field,
        )

        if (
            text_embeds is not None
            and not isinstance(text_embeds, Mapping)
            and len(text_embeds) != len(self.records)
        ):
            raise ValueError(
                "Sequence text_embeds must have one entry per metadata record."
            )

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_path(self, path: str) -> str:
        if os.path.isabs(path):
            return path
        if self.data_root is None:
            raise ValueError(
                f"Relative image path {path!r} requires a data_root."
            )
        return os.path.join(self.data_root, path)

    @staticmethod
    def _load_rgb(path: str) -> np.ndarray:
        cv2 = _require_cv2()
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Failed to read paired image: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _pad_to_resolution(
        image: np.ndarray,
        resolution: int,
    ) -> np.ndarray:
        cv2 = _require_cv2()
        height, width = image.shape[:2]
        pad_height = max(0, resolution - height)
        pad_width = max(0, resolution - width)
        if pad_height == 0 and pad_width == 0:
            return image
        return cv2.copyMakeBorder(
            image,
            top=0,
            bottom=pad_height,
            left=0,
            right=pad_width,
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )

    def _synchronized_transform(
        self,
        image_a: np.ndarray,
        image_b: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        cv2 = _require_cv2()
        if image_a.shape[:2] != image_b.shape[:2]:
            if not self.allow_resize_mismatch:
                raise ValueError(
                    "Paired images have different spatial sizes and would not "
                    "receive an aligned crop: "
                    f"A={image_a.shape[:2]}, B={image_b.shape[:2]}. "
                    "Set allow_resize_mismatch=True only if resizing B onto A "
                    "is scientifically acceptable."
                )
            image_b = cv2.resize(
                image_b,
                (image_a.shape[1], image_a.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )

        if not self.native_crop:
            height, width = image_a.shape[:2]
            scale = self.resolution / min(height, width)
            resized_width = max(self.resolution, round(width * scale))
            resized_height = max(self.resolution, round(height * scale))
            target_size = (resized_width, resized_height)
            image_a = cv2.resize(
                image_a, target_size, interpolation=cv2.INTER_LINEAR
            )
            image_b = cv2.resize(
                image_b, target_size, interpolation=cv2.INTER_LINEAR
            )

        image_a = self._pad_to_resolution(image_a, self.resolution)
        image_b = self._pad_to_resolution(image_b, self.resolution)

        height, width = image_a.shape[:2]
        if self.center_crop:
            crop_y = (height - self.resolution) // 2
            crop_x = (width - self.resolution) // 2
        else:
            crop_y = random.randint(0, height - self.resolution)
            crop_x = random.randint(0, width - self.resolution)

        crop = np.s_[
            crop_y : crop_y + self.resolution,
            crop_x : crop_x + self.resolution,
        ]
        image_a = image_a[crop]
        image_b = image_b[crop]

        if self.random_horizontal_flip and random.random() < 0.5:
            image_a = np.flip(image_a, axis=1)
            image_b = np.flip(image_b, axis=1)
        if self.random_vertical_flip and random.random() < 0.5:
            image_a = np.flip(image_a, axis=0)
            image_b = np.flip(image_b, axis=0)
        return np.ascontiguousarray(image_a), np.ascontiguousarray(image_b)

    @staticmethod
    def _to_normalized_tensor(image: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(image).permute(2, 0, 1).float()
        return tensor.div_(127.5).sub_(1.0)

    def _get_text_embed(self, index: int, record: dict) -> torch.Tensor:
        if isinstance(self.text_embeds, Mapping):
            key = record[self.text_embed_key_field]
            if key not in self.text_embeds:
                raise KeyError(
                    f"Text embedding cache has no entry for {key!r}."
                )
            return self.text_embeds[key]
        return self.text_embeds[index]

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        path_a = self._resolve_path(record[self.image_a_field])
        path_b = self._resolve_path(record[self.image_b_field])
        image_a, image_b = self._synchronized_transform(
            self._load_rgb(path_a),
            self._load_rgb(path_b),
        )

        example: Dict[str, Any] = {
            "pixel_values_a": self._to_normalized_tensor(image_a),
            "pixel_values_b": self._to_normalized_tensor(image_b),
            "prompt": record[self.prompt_field],
            "image_a": record[self.image_a_field],
            "image_b": record[self.image_b_field],
            "pair_index": index,
        }
        if self.text_embeds is not None:
            example["text_embed"] = self._get_text_embed(index, record)
        return example


def paired_collate_fn(examples: List[dict]) -> dict:
    """Stack paired pixels while keeping variable-length text embeddings a list."""

    batch = {
        "pixel_values_a": torch.stack(
            [example["pixel_values_a"] for example in examples]
        )
        .contiguous()
        .float(),
        "pixel_values_b": torch.stack(
            [example["pixel_values_b"] for example in examples]
        )
        .contiguous()
        .float(),
        "prompts": [example["prompt"] for example in examples],
        "image_a": [example["image_a"] for example in examples],
        "image_b": [example["image_b"] for example in examples],
        "pair_indices": torch.tensor(
            [example["pair_index"] for example in examples],
            dtype=torch.long,
        ),
    }
    if "text_embed" in examples[0]:
        batch["text_embeds"] = [
            example["text_embed"] for example in examples
        ]
    return batch


__all__ = [
    "PairedImageDataset",
    "load_pair_metadata",
    "paired_collate_fn",
    "process_pair_metadata",
]
