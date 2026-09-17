"""Dataset helpers for Qwen-Image LoRA training."""

import json
import os
import random
from pathlib import Path
from typing import List, Optional

import cv2
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from torchvision import transforms


CaptionFieldMix = List[tuple[str, float]]


def get_image_path(item: dict) -> str:
    if "images" in item:
        return item["images"]
    return item["file_name"]


def get_caption(item: dict, caption_field: Optional[str] = None) -> str:
    if caption_field:
        return item.get(caption_field, "")
    if "detailed_caption" in item:
        return item["detailed_caption"]
    if "text" in item:
        return item["text"]
    return item.get("tag_prompt", "")


def parse_caption_field_mix(spec: Optional[str]) -> Optional[CaptionFieldMix]:
    if not spec:
        return None

    pairs: CaptionFieldMix = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        field, sep, weight = part.partition(":")
        if not sep:
            raise ValueError(f"Invalid caption field mix item: {part!r}. Expected field:weight.")
        pairs.append((field.strip(), float(weight)))

    total = sum(weight for _, weight in pairs)
    if total <= 0:
        raise ValueError(f"Invalid caption field mix total weight: {total}")
    return [(field, weight / total) for field, weight in pairs]


def choose_caption(
    item: dict,
    caption_field_mix: Optional[CaptionFieldMix] = None,
    caption_field: Optional[str] = None,
) -> str:
    if caption_field_mix:
        r = random.random()
        acc = 0.0
        for field, prob in caption_field_mix:
            acc += prob
            if r <= acc:
                value = item.get(field, "")
                if value:
                    return value
                break

        # If the sampled field is missing/empty, fall back through the mix order.
        for field, _ in caption_field_mix:
            value = item.get(field, "")
            if value:
                return value

    return get_caption(item, caption_field)


def choose_caption_field(
    item: dict,
    caption_field_mix: Optional[CaptionFieldMix] = None,
    caption_field: Optional[str] = None,
) -> str:
    if caption_field_mix:
        r = random.random()
        acc = 0.0
        for field, prob in caption_field_mix:
            acc += prob
            if r <= acc:
                return field
        return caption_field_mix[-1][0]

    if caption_field:
        return caption_field
    if "detailed_caption" in item:
        return "detailed_caption"
    if "text" in item:
        return "text"
    return "tag_prompt"


def torch_load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def process_metadata(metadata_path: str, caption_field: Optional[str] = None) -> tuple[List[str], List[str]]:
    prompts, names = [], []
    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            names.append(get_image_path(item))
            prompts.append(get_caption(item, caption_field))
    return prompts, names


def extract_subcategories(names: List[str], data_root: Optional[str] = None) -> List[str]:
    subcats: List[str] = []
    root_norm = data_root.rstrip("/") + "/" if data_root else None
    for name in names:
        rel = name
        if root_norm and name.startswith(root_norm):
            rel = name[len(root_norm):]
        elif os.path.isabs(name):
            parts = name.strip("/").split("/")
            rel = "/".join(parts[-4:]) if len(parts) >= 4 else parts[-1]
        subcats.append(rel.split("/")[0])
    return subcats


class ImagePromptDataset(Dataset):
    """Read image/prompt pairs from jsonl.

    Supported records:
      - {"file_name": "relative/path.png", "text": "..."}
      - {"images": "/absolute/path.png", "detailed_caption": "..."}
    """

    def __init__(
        self,
        data_root: Optional[str],
        metadata_path: str,
        resolution: int = 512,
        caption_field: Optional[str] = None,
        caption_field_mix: Optional[str] = None,
        text_embed_cache_dir: Optional[str] = None,
        center_crop: bool = False,
        random_flip: bool = True,
        proportion_empty_prompts: float = 0.0,
    ) -> None:
        self.data_root = data_root or ""
        self.caption_field = caption_field
        self.caption_field_mix = parse_caption_field_mix(caption_field_mix)
        self.proportion_empty_prompts = proportion_empty_prompts
        self.text_embed_cache_dir = text_embed_cache_dir
        self.cache_paths: Optional[List[str]] = None

        with open(metadata_path, "r", encoding="utf-8") as f:
            self.annotations = [json.loads(line) for line in f if line.strip()]

        if text_embed_cache_dir:
            cache_dir = Path(text_embed_cache_dir).expanduser()
            index_path = cache_dir / "index.jsonl"
            if not index_path.exists():
                raise FileNotFoundError(f"Text embedding cache index not found: {index_path}")

            self.cache_paths = [""] * len(self.annotations)
            with index_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    sample_index = int(entry["sample_index"])
                    if sample_index >= len(self.cache_paths):
                        continue
                    cache_path = entry.get("cache_path") or str(cache_dir / entry["cache_relpath"])
                    self.cache_paths[sample_index] = cache_path

            missing = [i for i, path in enumerate(self.cache_paths) if not path]
            if missing:
                raise ValueError(
                    f"Text embedding cache is missing {len(missing)} entries; first missing index={missing[0]}"
                )

        aug = [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        ]
        aug.append(transforms.CenterCrop(resolution) if center_crop else transforms.RandomCrop(resolution))
        if random_flip:
            aug.append(transforms.RandomHorizontalFlip())
        self.aug_transforms = transforms.Compose(aug)
        self.pixel_transforms = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self) -> int:
        return len(self.annotations)

    def _resolve_image_path(self, item: dict) -> str:
        img_path = get_image_path(item)
        if os.path.isabs(img_path):
            return img_path
        return os.path.join(self.data_root, img_path)

    def _load_cached_text_embedding(self, index: int, item: dict, field: str) -> tuple[str, torch.Tensor, torch.Tensor]:
        if self.cache_paths is None:
            raise RuntimeError("Text embedding cache is not configured.")

        payload = torch_load(self.cache_paths[index])
        embeds = payload["prompt_embeds"]
        masks = payload["prompt_embeds_mask"]

        if field == "__empty__" and field not in embeds:
            raise KeyError(
                "Empty prompt embedding is missing from cache. "
                "Rebuild cache with --include_empty_prompt or set proportion_empty_prompts=0."
            )

        if field not in embeds:
            fallback_fields = []
            if self.caption_field_mix:
                fallback_fields.extend(f for f, _ in self.caption_field_mix)
            if self.caption_field:
                fallback_fields.append(self.caption_field)
            fallback_fields.extend(["detailed_caption", "text", "tag_prompt"])
            fallback_fields.extend(embeds.keys())

            for candidate in fallback_fields:
                if candidate in embeds:
                    field = candidate
                    break
            else:
                raise KeyError(f"No usable prompt embedding field found in cache: {self.cache_paths[index]}")

        prompt = payload.get("prompts", {}).get(field, "")
        prompt_embeds = embeds[field]
        prompt_embeds_mask = masks[field].to(torch.bool)

        valid_len = int(prompt_embeds_mask.sum().item())
        if valid_len > 0:
            prompt_embeds = prompt_embeds[:valid_len]
            prompt_embeds_mask = prompt_embeds_mask[:valid_len]

        return prompt, prompt_embeds, prompt_embeds_mask

    def __getitem__(self, index: int) -> dict:
        item = self.annotations[index]
        img_path = self._resolve_image_path(item)
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)
        image = self.aug_transforms(image)

        empty_prompt = random.random() < self.proportion_empty_prompts
        if self.cache_paths is not None:
            field = "__empty__" if empty_prompt else choose_caption_field(
                item, self.caption_field_mix, self.caption_field
            )
            prompt, prompt_embeds, prompt_embeds_mask = self._load_cached_text_embedding(index, item, field)
        else:
            prompt = choose_caption(item, self.caption_field_mix, self.caption_field)
            if empty_prompt:
                prompt = ""

        example = {
            "pixel_values": self.pixel_transforms(image),
            "prompt": prompt,
            "image_path": get_image_path(item),
        }
        if self.cache_paths is not None:
            example["prompt_embeds"] = prompt_embeds
            example["prompt_embeds_mask"] = prompt_embeds_mask
        return example


def collate_fn(examples: List[dict]) -> dict:
    batch = {
        "pixel_values": torch.stack([e["pixel_values"] for e in examples]).contiguous().float(),
        "prompts": [e["prompt"] for e in examples],
        "image_paths": [e["image_path"] for e in examples],
    }
    if "prompt_embeds" in examples[0]:
        batch["prompt_embeds"] = pad_sequence(
            [e["prompt_embeds"] for e in examples],
            batch_first=True,
            padding_value=0.0,
        ).contiguous()
        batch["prompt_embeds_mask"] = pad_sequence(
            [e["prompt_embeds_mask"] for e in examples],
            batch_first=True,
            padding_value=False,
        ).contiguous()
    return batch
