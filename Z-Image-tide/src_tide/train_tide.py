"""Z-Image TIDE Training Script.

Three-branch joint generation: image + depth + mask.
Architecture:  Z-Image base (flow matching) + TIDE multi-branch design.
Training:      Accelerate + PEFT LoRA + TAN modules.

=== Cache-accelerated training ===
At startup, this script pre-computes VAE latents and text embeddings for every
sample and stores them under `--cache_root` (default: ../../../data/tide_cache
relative to this script, i.e. /instrument/micro_img/users/wanghuihan/data/tide_cache).

Once the cache is complete, VAE and text_encoder are unloaded from GPU memory
before the training loop starts. The training loop:
  1. Loads latent tensors directly from cache (no VAE encode).
  2. Uses pre-embedded text features directly (no text_encoder forward).
  3. Only adds flow-matching noise and runs the tide_transformer.

=== Dataset strategy (from TIDE_cjt) ===
  - Dataset A (CachedControlNetDataset):          full conditions.
  - Dataset B (CachedControlNetDatasetImageOnly):  image + prompt only.
  - Each step picks A (prob 1-p_split) or B (prob p_split).
  - Dataset B path: image_only=True → only image branch loss.

=== Flow matching loss ===
  - sigma ~ Uniform[0, 1]
  - x_t = (1-sigma)*x_clean + sigma*noise
  - model input timestep: t = 1 - sigma
  - target: v = x_clean - noise
  - loss: MSE(model_pred, v)

Usage:
    accelerate launch src_tide/train_tide.py \
        --model_path /path/to/z-image-base \
        --train_data_dir /path/to/data \
        --metadata_root_a data_info/dataset_a.jsonl \
        --metadata_root_b data_info/dataset_b.jsonl \
        --output_dir ./outputs/tide_exp \
        --resolution 512 --train_batch_size 4 \
        --max_train_steps 200000 --learning_rate 1e-4 \
        --mixed_precision fp16 --multi_condition --p_split 0.5
"""

import argparse
import copy
import gc
import logging
import math
import os
import random
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Union

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

import accelerate
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import (
    DistributedDataParallelKwargs,
    ProjectConfiguration,
    set_seed,
)
from packaging import version
from peft import (
    LoraConfig,
    PeftConfig,
    PeftModel,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from diffusers.optimization import get_scheduler

# ---- Z-Image src ----
_ZIMAGE_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _ZIMAGE_SRC not in sys.path:
    sys.path.insert(0, _ZIMAGE_SRC)

from utils.loader import load_from_local_dir

# ---- src_tide ----
_SRC_TIDE = os.path.abspath(os.path.dirname(__file__))
if _SRC_TIDE not in sys.path:
    sys.path.insert(0, _SRC_TIDE)

from pipeline.mini_transformer import MiniZImageTransformer
from pipeline.tan_modules import TIDE_TANs
from pipeline.tide_transformer import DEFAULT_TARGET_IDS, TIDETransformerModel
from data.precompute_cache import precompute_cache, cache_exists, get_cache_dir
from data.cached_dataset import (
    CachedControlNetDataset,
    CachedControlNetDatasetImageOnly,
    cached_collate_fn,
)
from data.dataset import (
    ControlNetDataset,
    ControlNetDatasetImageOnly,
    collate_fn as token_collate_fn,
    precompute_tokenizations,
    process_metadata,
)

logger = get_logger(__name__, log_level="INFO")

# Default cache root: /instrument/micro_img/users/wanghuihan/data/tide_cache
_DEFAULT_CACHE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "tide_cache")
)


# ============================================================
# Pyramid noise (optional)
# ============================================================

def pyramid_noise_like(x: torch.Tensor, discount: float = 0.9) -> torch.Tensor:
    b, c, w, h = x.shape
    u = torch.nn.Upsample(size=(w, h), mode="bilinear")
    noise = torch.randn_like(x)
    for i in range(10):
        r = random.random() * 2 + 2
        wi, hi = max(1, int(w / r ** i)), max(1, int(h / r ** i))
        noise += u(torch.randn(b, c, wi, hi).to(x)) * discount ** i
        if wi == 1 or hi == 1:
            break
    return noise / noise.std()


# ============================================================
# Flow matching utilities
# ============================================================

def add_flow_noise(clean: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    s = sigma.view(-1, *([1] * (clean.ndim - 1)))
    return (1.0 - s) * clean + s * noise


def flow_velocity_target(clean: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    return clean - noise


# ============================================================
# Iterator helper
# ============================================================

def _get_next_batch(iterator, dataloader):
    try:
        return next(iterator), iterator
    except StopIteration:
        new_iter = iter(dataloader)
        return next(new_iter), new_iter


# ============================================================
# Online encoding helpers (used when VAE cache is disabled)
# ============================================================

@torch.no_grad()
def vae_encode_batch(vae, pixels):
    """Encode a batch of pixel tensors through VAE (reparameterized posterior sample)."""
    h = vae.encoder(pixels)
    if vae.quant_conv is not None:
        h = vae.quant_conv(h)
    mean, logvar = torch.chunk(h, 2, dim=1)
    logvar = torch.clamp(logvar, -30.0, 20.0)
    std = torch.exp(0.5 * logvar)
    latent = mean + std * torch.randn_like(mean)
    scaling_factor = getattr(vae.config, "scaling_factor", 0.18215)
    shift_factor = getattr(vae.config, "shift_factor", None) or 0.0
    return (latent - shift_factor) * scaling_factor


def load_text_embeds_from_cache(cache_root, metadata_path, resolution, multi_condition, names):
    """Try loading text embeddings from existing cache .pt files.

    Returns dict {file_name: text_embed_tensor} if ALL samples found,
    or None if any sample is missing (caller should fall back to text_encoder).
    """
    from data.precompute_cache import _file_hash

    cache_dir = get_cache_dir(cache_root, metadata_path, resolution, multi_condition)
    text_embeds = {}
    for fn in names:
        pt_path = os.path.join(cache_dir, _file_hash(fn) + ".pt")
        if not os.path.exists(pt_path):
            return None
        if fn not in text_embeds:
            data = torch.load(pt_path, map_location="cpu", weights_only=True)
            text_embeds[fn] = data["text_embed"]
    return text_embeds


@torch.no_grad()
def precompute_text_embeddings(
    names, added_embeddings, text_encoder, device, weight_dtype, batch_size=32,
):
    """Compute text embeddings via text_encoder (fallback when cache unavailable)."""
    text_embeds = {}
    input_ids_all = torch.tensor(added_embeddings["input_ids"])
    attn_mask_all = torch.tensor(added_embeddings["attention_mask"])
    n = len(names)

    for i in tqdm(range(0, n, batch_size), desc="Pre-computing text embeddings"):
        j = min(i + batch_size, n)
        ids = input_ids_all[i:j].to(device)
        mask = attn_mask_all[i:j].to(device).bool()

        out = text_encoder(
            input_ids=ids, attention_mask=mask, output_hidden_states=True,
        )
        hidden = out.hidden_states[-2]

        for k in range(j - i):
            name = names[i + k]
            if name not in text_embeds:
                text_embeds[name] = hidden[k][mask[k]].cpu().to(weight_dtype)

    return text_embeds


@torch.no_grad()
def encode_text_batch(text_encoder, input_ids, attention_mask, device, weight_dtype):
    """Encode text for one training batch without building a persistent cache."""
    ids = input_ids.to(device)
    mask = attention_mask.to(device).bool()
    out = text_encoder(input_ids=ids, attention_mask=mask, output_hidden_states=True)
    hidden = out.hidden_states[-2]
    return [hidden[i][mask[i]].to(weight_dtype) for i in range(hidden.shape[0])]


class _TextEmbedDataset(torch.utils.data.Dataset):
    """Wraps a pixel-returning dataset to include pre-computed text embeddings."""

    def __init__(self, base_dataset, text_embeds_dict):
        self.base = base_dataset
        self.text_embeds = text_embeds_dict

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        example = self.base[idx]
        ann = self.base.annotations[idx]
        fn = ann.get("sample_key") or ann["file_name"]
        example["text_embed"] = self.text_embeds[fn]
        return example


def _online_collate_fn(examples):
    """Collate for online mode: stack pixel tensors, collect text embeds as list."""
    return {
        "pixel_values": torch.stack([e["pixel_values"] for e in examples]).contiguous().float(),
        "flow_pixel_values": torch.stack([e["flow_pixel_values"] for e in examples]).contiguous().float(),
        "mask_pixel_values": torch.stack([e["mask_pixel_values"] for e in examples]).contiguous().float(),
        "text_embeds": [e["text_embed"] for e in examples],
    }


# ============================================================
# LoRA initialization helpers
# ============================================================

def _extract_lora_state_dict(peft_model):
    """Extract LoRA-only state dict with a robust fallback path."""
    sd = {}
    try:
        sd = get_peft_model_state_dict(peft_model, adapter_name="default") or {}
    except Exception as e:
        logger.warning(f"  get_peft_model_state_dict failed: {type(e).__name__}: {e}")
        sd = {}

    if not sd:
        full_sd = peft_model.state_dict()
        sd = {
            k: v.detach().cpu().clone()
            for k, v in full_sd.items()
            if ("lora_" in k.lower()) or (".lora" in k.lower())
        }
        logger.warning(
            f"  get_peft_model_state_dict returned empty; "
            f"fallback pattern match recovered {len(sd)} tensors."
        )
    return sd


def _checkpoint_step(path: Path) -> int:
    try:
        return int(path.name.split("-", 1)[1])
    except (IndexError, ValueError):
        return -1


def _find_adapter_config_dir(path: Path) -> Optional[Path]:
    candidates = [path, path / "lora_adapter", path.parent / "lora_adapter"]
    seen = set()
    for candidate in candidates:
        candidate = Path(candidate)
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "adapter_config.json").exists():
            return candidate
    return None


def _iter_lora_weight_candidates(path: Path):
    if path.is_file():
        yield path
        return

    candidates = [
        path / "adapter_model.safetensors",
        path / "adapter_model.bin",
        path / "lora_weights.pth",
        path / "lora_weights" / "lora_weights.pth",
        path / "lora_adapter" / "adapter_model.safetensors",
        path / "lora_adapter" / "adapter_model.bin",
        path / "lora_weights" / "adapter_model.safetensors",
        path / "lora_weights" / "adapter_model.bin",
    ]
    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        yield candidate


def resolve_pretrained_lora_artifacts(lora_path: str) -> tuple[Path, Path]:
    """Resolve a T2I LoRA output/checkpoint dir to (weight_file, adapter_config_dir)."""
    root = Path(lora_path)
    if not root.exists():
        raise FileNotFoundError(f"LoRA path does not exist: {lora_path}")

    search_roots = [root]
    if root.is_dir():
        ckpt_dirs = sorted(
            [d for d in root.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")],
            key=_checkpoint_step,
            reverse=True,
        )
        search_roots.extend(ckpt_dirs)

    found_config_only = None
    for candidate_root in search_roots:
        config_dir = _find_adapter_config_dir(candidate_root if candidate_root.is_dir() else candidate_root.parent)
        if config_dir is not None and found_config_only is None:
            found_config_only = config_dir

        for weight_file in _iter_lora_weight_candidates(candidate_root):
            if not weight_file.exists():
                continue

            if weight_file.name.startswith("adapter_model"):
                config_dir = weight_file.parent if (weight_file.parent / "adapter_config.json").exists() else None
            else:
                config_dir = _find_adapter_config_dir(weight_file.parent)

            if config_dir is None:
                raise FileNotFoundError(
                    f"Found LoRA weights at {weight_file}, but could not find a matching "
                    f"`adapter_config.json` next to it."
                )
            return weight_file, config_dir

    if found_config_only is not None:
        raise FileNotFoundError(
            f"Found `adapter_config.json` under {found_config_only}, but no LoRA weight file "
            f"(`adapter_model.safetensors`, `adapter_model.bin`, or `lora_weights.pth`) "
            f"under {lora_path}."
        )

    raise FileNotFoundError(
        f"No LoRA weights found under {lora_path}. Expected a final output dir, checkpoint dir, "
        f"`lora_adapter` dir, or direct weight file."
    )


def _load_lora_state_dict(weight_file: Path) -> dict:
    if weight_file.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(weight_file), device="cpu")
    return torch.load(weight_file, map_location="cpu", weights_only=True)


def merge_t2i_lora_into_transformer(transformer, lora_path: str):
    """Load a trained T2I LoRA and merge it into the full Z-Image transformer."""
    weight_file, config_dir = resolve_pretrained_lora_artifacts(lora_path)
    logger.info(f"Applying pretrained T2I LoRA from {weight_file}")

    if weight_file.name.startswith("adapter_model"):
        peft_model = PeftModel.from_pretrained(transformer, str(config_dir))
    else:
        peft_config = PeftConfig.from_pretrained(str(config_dir))
        peft_model = get_peft_model(transformer, peft_config)
        set_peft_model_state_dict(peft_model, _load_lora_state_dict(weight_file))

    merged = peft_model.merge_and_unload()
    if hasattr(merged, "peft_config"):
        delattr(merged, "peft_config")
    logger.info(f"Merged T2I LoRA into base transformer using config {config_dir}")
    return merged


def resolve_mini_transformer_weights(mini_path: str) -> Path:
    """Resolve a mini-transformer output dir/checkpoint/file to a state-dict file."""
    root = Path(mini_path)
    if not root.exists():
        raise FileNotFoundError(f"Mini-transformer path does not exist: {mini_path}")

    search_roots = [root]
    if root.is_dir():
        ckpt_dirs = sorted(
            [d for d in root.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")],
            key=_checkpoint_step,
            reverse=True,
        )
        search_roots.extend(ckpt_dirs)

    for candidate_root in search_roots:
        if candidate_root.is_file():
            return candidate_root

        for candidate in (
            candidate_root / "mini_transformer.pth",
            candidate_root / "mini_transformer" / "mini_transformer.pth",
        ):
            if candidate.exists():
                return candidate

    raise FileNotFoundError(
        f"No mini-transformer weights found under {mini_path}. Expected a direct `.pth` file, "
        f"a final output dir containing `mini_transformer.pth`, or a checkpoint dir."
    )


# ============================================================
# Validation
# ============================================================

def _load_validation_reference_samples(args, count: int, seed: Optional[int] = None):
    """Randomly sample validation originals + prompts from validation metadata."""
    import json
    from PIL import Image, ImageDraw

    if count <= 0:
        return []

    samples = []
    candidates = []
    metadata_path = args.validation_metadata_root or args.metadata_root_a or args.metadata_root
    fallback_prompts = args.validation_prompts or [""]
    rng = random.Random(seed) if seed is not None else random

    if metadata_path and os.path.exists(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                file_name = item.get("file_name")
                if not file_name and not item.get("text"):
                    continue
                candidates.append(item)

        grouped_candidates = {}
        for item in candidates:
            source = item.get("source") or Path(str(metadata_path)).stem
            grouped_candidates.setdefault(source, []).append(item)

        for items in grouped_candidates.values():
            rng.shuffle(items)

        source_order = ["old_golden", "new_0508gaomidu", "uniset_extra", "synthetic_combo"]
        ordered_sources = [s for s in source_order if s in grouped_candidates]
        ordered_sources.extend(sorted(s for s in grouped_candidates if s not in ordered_sources))

        if len(ordered_sources) > 1:
            candidates = []
            while any(grouped_candidates[source] for source in ordered_sources):
                for source in ordered_sources:
                    if grouped_candidates[source]:
                        candidates.append(grouped_candidates[source].pop())
        else:
            rng.shuffle(candidates)

        for item in candidates:
            if len(samples) >= count:
                break
            file_name = item.get("file_name") or "synthetic_prompt"
            prompt = item.get("text") or fallback_prompts[len(samples) % len(fallback_prompts)]
            source = item.get("source") or Path(str(metadata_path)).stem
            if item.get("file_name"):
                image_path = os.path.join(args.train_data_dir, file_name)
                try:
                    image_ori = Image.open(image_path).convert("RGB")
                except Exception as exc:
                    logger.warning(
                        f"[VALIDATION] skip reference image {image_path}: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    continue
            else:
                image_ori = Image.new(
                    "RGB",
                    (args.validation_resolution, args.validation_resolution),
                    color=(245, 245, 245),
                )
                draw = ImageDraw.Draw(image_ori)
                draw.text((12, 12), source, fill=(0, 0, 0))
                draw.text((12, 42), prompt[:260], fill=(0, 0, 0))
            samples.append(
                {
                    "image_ori": image_ori,
                    "prompt": prompt,
                    "file_name": file_name,
                    "source": source,
                }
            )

    if samples:
        return samples

    from PIL import Image

    blank = Image.new("RGB", (args.validation_resolution, args.validation_resolution), color=(255, 255, 255))
    return [
        {
            "image_ori": blank.copy(),
            "prompt": fallback_prompts[idx % len(fallback_prompts)],
            "file_name": "N/A",
        }
        for idx in range(count)
    ]


def _make_validation_grid(rows):
    from PIL import Image, ImageDraw

    labels = ["image_ori", "image", "depth", "mask"]
    panels = [
        panel.convert("RGB")
        for row in rows
        for panel in (row["image_ori"], row["image"], row["depth"], row["mask"])
    ]
    width = max(panel.width for panel in panels)
    height = max(panel.height for panel in panels)
    label_height = 28

    row_height = height + label_height
    canvas = Image.new("RGB", (width * 4, row_height * len(rows)), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for row_idx, row in enumerate(rows):
        y0 = row_idx * row_height
        row_panels = [row["image_ori"], row["image"], row["depth"], row["mask"]]
        for col_idx, (label, panel) in enumerate(zip(labels, row_panels)):
            panel = panel.convert("RGB")
            if panel.size != (width, height):
                panel = panel.resize((width, height))
            x0 = col_idx * width
            canvas.paste(panel, (x0, y0 + label_height))
            draw.text((x0 + 8, y0 + 8), label, fill=(0, 0, 0))
            if col_idx > 0:
                draw.line((x0, y0, x0, y0 + row_height), fill=(180, 180, 180), width=1)
        if row_idx > 0:
            draw.line((0, y0, width * 4, y0), fill=(180, 180, 180), width=1)

    return canvas


def _gather_validation_payloads(accelerator, local_payload):
    if accelerator.num_processes == 1:
        return [local_payload]
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return [local_payload]

    gathered_payloads = [None for _ in range(accelerator.num_processes)]
    torch.distributed.all_gather_object(gathered_payloads, local_payload)
    return gathered_payloads


@torch.no_grad()
def log_validation(
    accelerator,
    tide_transformer,
    vae,
    text_encoder,
    tokenizer,
    scheduler,
    args,
    global_step,
    weight_dtype,
):
    """Generate validation 4-column grids and log them to the tracker.

    Robust to partial failures: any exception during generation is caught
    and logged so that the training loop is not killed by a transient
    validation error (e.g. OOM at first call). On multi-GPU runs the caller
    is still responsible for the surrounding barriers.
    """
    logger.info(f"Running validation on rank {accelerator.process_index}...")

    from pipeline.pipeline_tide import generate_tide

    tide_unwrapped = accelerator.unwrap_model(tide_transformer)
    tide_unwrapped.eval()

    val_dir = os.path.join(args.output_dir, f"validation-{global_step}")
    os.makedirs(val_dir, exist_ok=True)

    tracker_images = []
    base_seed = args.seed or 42
    local_rows = []
    local_error = None
    try:
        vae.to(accelerator.device, dtype=torch.float32).eval()
        text_encoder.to(accelerator.device, dtype=weight_dtype).eval()

        references = _load_validation_reference_samples(
            args,
            args.num_validation_images,
            seed=base_seed + int(global_step),
        )
        local_indexed_refs = [
            (idx, sample)
            for idx, sample in enumerate(references)
            if idx % accelerator.num_processes == accelerator.process_index
        ]

        if local_indexed_refs:
            prompts = [sample["prompt"] for _, sample in local_indexed_refs]
            outputs = generate_tide(
                tide_transformer=tide_unwrapped,
                vae=vae,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                scheduler=scheduler,
                prompt=prompts,
                height=args.validation_resolution,
                width=args.validation_resolution,
                num_inference_steps=args.validation_steps_inference,
                guidance_scale=args.validation_guidance_scale,
                negative_prompt=args.validation_negative_prompt,
                num_images_per_prompt=1,
                generator=torch.Generator(accelerator.device).manual_seed(
                    base_seed + int(global_step) + accelerator.process_index
                ),
            )

            for (idx, sample), image, depth, mask in zip(
                local_indexed_refs, outputs["image"], outputs["depth"], outputs["mask"]
            ):
                local_rows.append(
                    {
                        "idx": idx,
                        "file_name": sample["file_name"],
                        "prompt": sample["prompt"],
                        "image_ori": sample["image_ori"],
                        "image": image,
                        "depth": depth,
                        "mask": mask,
                    }
                )
    except Exception as exc:
        local_error = (
            f"rank={accelerator.process_index}: "
            f"{type(exc).__name__}: {exc}"
        )

    try:
        payloads = _gather_validation_payloads(
            accelerator,
            {
                "rank": accelerator.process_index,
                "rows": local_rows,
                "error": local_error,
            },
        )

        if accelerator.is_main_process:
            import swanlab

            for payload in payloads:
                if payload and payload.get("error"):
                    logger.warning(f"[VALIDATION] {payload['error']}")

            rows = []
            for payload in payloads:
                if payload:
                    rows.extend(payload.get("rows", []))
            rows = sorted(rows, key=lambda row: row["idx"])[: args.num_validation_images]

            if rows:
                grid = _make_validation_grid(rows)
                grid_path = os.path.join(val_dir, "validation_4x4.png")
                grid.save(grid_path)
                captions = "\n".join(
                    f"{row['idx']}: [{row.get('source', 'validation')}] "
                    f"{row['file_name']} | {row['prompt'][:120]}"
                    for row in rows
                )
                tracker_images.append(
                    swanlab.Image(grid, caption=f"image_ori | image | depth | mask\n{captions}")
                )

                logger.info(f"Validation images saved to {val_dir}")
                accelerator.log({"validation": tracker_images}, step=global_step)
            else:
                logger.warning(f"[VALIDATION] step={global_step} produced no images.")
    except Exception as exc:
        import traceback
        logger.warning(
            f"[VALIDATION] step={global_step} failed: "
            f"{type(exc).__name__}: {exc}"
        )
        logger.warning(traceback.format_exc())
    finally:
        # Always restore training-side state so that (a) the main process
        # leaves the barrier, (b) the training loop resumes with vae /
        # text_encoder placed exactly where the training code expects.
        try:
            if args.use_vae_cache:
                vae.to("cpu", dtype=torch.float32).eval()
            else:
                vae.to(accelerator.device, dtype=weight_dtype).eval()
            if args.disable_text_embed_cache and not args.use_vae_cache:
                text_encoder.to(accelerator.device, dtype=weight_dtype).eval()
            else:
                text_encoder.to("cpu").eval()
        except Exception as cleanup_exc:
            logger.warning(
                f"[VALIDATION] cleanup failed: "
                f"{type(cleanup_exc).__name__}: {cleanup_exc}"
            )
        torch.cuda.empty_cache()
        tide_unwrapped.train()

    return tracker_images


# ============================================================
# Save hook
# ============================================================

def register_save_load_hooks(accelerator, tide_transformer):
    def save_model_hook(models, weights, output_dir):
        if not accelerator.is_main_process:
            weights.clear()
            return
        unwrapped = accelerator.unwrap_model(tide_transformer)
        for name, model in [
            ("image_transformer_lora", unwrapped.transformer_image),
            ("depth_transformer_lora", unwrapped.transformer_depth),
            ("mask_transformer_lora",  unwrapped.transformer_mask),
        ]:
            d = os.path.join(output_dir, name)
            os.makedirs(d, exist_ok=True)
            torch.save(
                _extract_lora_state_dict(model),
                os.path.join(d, "lora_weights.pth"),
            )
        unwrapped.featctrl_modules.save_pretrained(os.path.join(output_dir, "tan_modules"))
        weights.clear()

    def load_model_hook(models, input_dir):
        unwrapped = accelerator.unwrap_model(tide_transformer)
        for name, model in [
            ("image_transformer_lora", unwrapped.transformer_image),
            ("depth_transformer_lora", unwrapped.transformer_depth),
            ("mask_transformer_lora",  unwrapped.transformer_mask),
        ]:
            lora_path = os.path.join(input_dir, name, "lora_weights.pth")
            if os.path.exists(lora_path):
                sd = torch.load(lora_path, map_location="cpu", weights_only=True)
                set_peft_model_state_dict(model, sd)
                logger.info(f"  Loaded LoRA weights: {name}")
            else:
                logger.warning(f"  LoRA weights not found: {lora_path}")

        tan_dir = os.path.join(input_dir, "tan_modules")
        if os.path.exists(tan_dir):
            tan_sd = torch.load(
                os.path.join(tan_dir, "tan_modules.pth"),
                map_location="cpu",
                weights_only=True,
            )
            unwrapped.featctrl_modules.load_state_dict(tan_sd)
            logger.info(f"  Loaded TAN modules from: {tan_dir}")
        else:
            logger.warning(f"  TAN modules not found: {tan_dir}")

        models.clear()

    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)


# ============================================================
# Argument parser
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Z-Image TIDE training (cache-accelerated).")

    # Model
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--pretrained_lora_path", type=str, default=None,
                        help="Optional T2I LoRA used to initialize the image branch. "
                             "Accepts a final output dir, checkpoint dir, adapter dir, "
                             "or direct weight file.")
    parser.add_argument("--mini_init_source", type=str, default="base",
                        choices=["base", "lora"],
                        help="Initialize mini depth/mask transformers from the original "
                             "Z-Image base weights or from the LoRA-merged weights.")
    parser.add_argument("--mini_transformer_path", type=str, default=None,
                        help="Optional pretrained mini-transformer. Accepts a direct "
                             "`.pth` file, a final output dir, or a checkpoint dir.")
    parser.add_argument("--tan_path", type=str, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)

    # Data
    parser.add_argument("--train_data_dir", type=str, required=True)
    parser.add_argument("--metadata_root",   type=str, default=None,
                        help="Fallback jsonl when _a/_b not set.")
    parser.add_argument("--metadata_root_a", type=str, default=None,
                        help="Jsonl for Dataset A (full conditions).")
    parser.add_argument("--metadata_root_b", type=str, default=None,
                        help="Jsonl for Dataset B (image-only).")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--multi_condition", action="store_true")
    parser.add_argument("--proportion_empty_prompts", type=float, default=0.0)
    parser.add_argument("--color_style_augment", action="store_true",
                        help="Tint target images according to metadata color_style. "
                             "Only supported when --use_vae_cache is off.")

    # Cache
    parser.add_argument("--use_vae_cache", action="store_true",
                        help="Use pre-computed VAE latent cache. When off (default), "
                             "encode through VAE online with full data augmentation.")
    parser.add_argument("--disable_text_embed_cache", action="store_true",
                        help="In online mode, do not read/write or precompute text "
                             "embedding cache; keep text_encoder loaded and encode "
                             "text per batch.")
    parser.add_argument("--cache_root", type=str, default=_DEFAULT_CACHE_ROOT,
                        help="Root directory for pre-computed latent/embedding cache. "
                             f"Default: {_DEFAULT_CACHE_ROOT}")
    parser.add_argument("--force_recompute_cache", action="store_true",
                        help="Ignore existing cache and recompute from scratch.")

    # p_split
    parser.add_argument("--p_split", type=float, default=0.5)

    # Training
    parser.add_argument("--output_dir", type=str, default="./outputs/tide")
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_sequence_length", type=int, default=512)

    # Noise
    parser.add_argument("--pyramid_noise", action="store_true")
    parser.add_argument("--noise_offset", type=float, default=0.0)

    # Optimizer
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--scale_lr", action="store_true")
    parser.add_argument("--lr_scheduler", type=str, default="linear")
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--use_8bit_adam", action="store_true")

    # LoRA
    parser.add_argument("--lora_rank_image", type=int, default=32)
    parser.add_argument("--lora_rank_depth", type=int, default=64)
    parser.add_argument("--lora_rank_mask",  type=int, default=64)

    # TAN
    parser.add_argument("--num_tan_layers", type=int, default=10)
    parser.add_argument("--tan_hidden_dim", type=int, default=None)

    # Precision / memory
    parser.add_argument("--mixed_precision", type=str, default="fp16",
                        choices=["no", "fp16", "bf16"])
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        help="Enable gradient checkpointing to save GPU memory at the cost of speed.")
    parser.add_argument("--dataloader_num_workers", type=int, default=4)

    # Logging / checkpointing
    parser.add_argument("--report_to", type=str, default="swanlab")
    parser.add_argument("--experiment_name", type=str, default=None,
                        help="SwanLab experiment name (run name).")
    parser.add_argument("--tracker_project_name", type=str, default="z_image_tide")
    parser.add_argument("--checkpointing_steps", type=int, default=50000)
    parser.add_argument("--checkpoints_total_limit", type=int, default=None)
    parser.add_argument("--validation_steps", type=int, default=10000)
    parser.add_argument("--validation_prompts", type=str, nargs="+", default=[
        "A scanning electron microscope (SEM) photograph of spherical metal powder. "
        "Monochrome, high contrast, scientific realism.",
    ])
    parser.add_argument("--num_validation_images", type=int, default=1)
    parser.add_argument("--validation_resolution", type=int, default=512)
    parser.add_argument("--validation_steps_inference", type=int, default=50)
    parser.add_argument("--validation_guidance_scale", type=float, default=4.0)
    parser.add_argument("--validation_negative_prompt", type=str, default=None)
    parser.add_argument("--validation_metadata_root", type=str, default=None,
                        help="Optional jsonl used only for validation visualization. "
                             "When unset, validation samples are drawn from metadata_root_a.")
    parser.add_argument("--validate_at_start", action="store_true")

    args = parser.parse_args()

    if args.metadata_root_a is None:
        args.metadata_root_a = args.metadata_root
    if args.metadata_root_b is None:
        args.metadata_root_b = args.metadata_root
    if args.metadata_root_a is None:
        raise ValueError("Provide --metadata_root or --metadata_root_a")
    if args.metadata_root_b is None:
        args.metadata_root_b = args.metadata_root_a
    if args.color_style_augment and args.use_vae_cache:
        raise ValueError("--color_style_augment requires online mode; do not use --use_vae_cache")
    if args.mini_init_source == "lora" and not args.pretrained_lora_path:
        raise ValueError("--mini_init_source lora requires --pretrained_lora_path")

    return args


# ============================================================
# Main
# ============================================================

def main(args):
    logging_dir = Path(args.output_dir) / args.logging_dir
    project_config = ProjectConfiguration(
        project_dir=args.output_dir, logging_dir=str(logging_dir)
    )
    # NOTE (multi-GPU): the Dataset-B path (p_split) only forwards the image
    # branch, so the LoRA + TAN parameters attached to the depth / mask
    # transformers have no grad on those steps. With DDP's default
    # find_unused_parameters=False that would hang the allreduce. Enable
    # find_unused_parameters so DDP tolerates per-step dynamic graphs.
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=project_config,
        kwargs_handlers=[ddp_kwargs],
    )

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)

    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    weight_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(
        accelerator.mixed_precision, torch.float32
    )

    # ================================================================
    # 1. Load Z-Image base model
    # ================================================================
    logger.info(f"Loading Z-Image base model from {args.model_path}")
    components   = load_from_local_dir(args.model_path, device="cpu")
    transformer  = components["transformer"]
    vae          = components["vae"]
    text_encoder = components["text_encoder"]
    tokenizer    = components["tokenizer"]
    scheduler    = components["scheduler"]
    validation_vae = vae
    validation_text_encoder = text_encoder
    validation_tokenizer = tokenizer
    validation_scheduler = scheduler

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    # ================================================================
    # 2. Data pipeline: cache mode vs online mode
    # ================================================================
    if args.use_vae_cache:
        # --- Cache mode: precompute latents, then unload VAE + text_encoder ---
        logger.info(f"[Cache mode] Cache root: {args.cache_root}")

        with accelerator.main_process_first():
            vae.to(accelerator.device, dtype=weight_dtype)
            text_encoder.to(accelerator.device, dtype=weight_dtype)

            for meta_path, label in [
                (args.metadata_root_a, "Dataset A"),
                (args.metadata_root_b, "Dataset B"),
            ]:
                if args.force_recompute_cache or not cache_exists(
                    args.cache_root, meta_path, args.resolution, args.multi_condition
                ):
                    logger.info(f"[Cache] Precomputing {label}: {meta_path}")
                    precompute_cache(
                        data_root=args.train_data_dir,
                        metadata_path=meta_path,
                        cache_root=args.cache_root,
                        vae=vae,
                        text_encoder=text_encoder,
                        tokenizer=tokenizer,
                        resolution=args.resolution,
                        multi_condition=args.multi_condition,
                        max_sequence_length=args.max_sequence_length,
                        device=accelerator.device,
                        save_dtype=weight_dtype,
                    )
                else:
                    logger.info(f"[Cache] {label} cache already complete. Skipping.")

        logger.info("Unloading VAE, text_encoder, tokenizer, scheduler from memory.")
        vae.to("cpu")
        text_encoder.to("cpu")
        del vae, text_encoder, tokenizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()
    else:
        # --- Online mode: VAE on GPU; text embeddings cached/precomputed unless disabled ---
        import numpy as np
        logger.info("[Online mode] VAE on GPU for online encoding.")
        vae.to(accelerator.device, dtype=weight_dtype).eval()

        _, names_a = process_metadata(args.metadata_root_a)
        _, names_b = process_metadata(args.metadata_root_b)

        _dummy = lambda n: {
            "input_ids": np.zeros((n, 1), dtype=np.int64),
            "attention_mask": np.zeros((n, 1), dtype=np.int64),
        }

        text_cache_a = os.path.join(
            args.cache_root,
            f"text_embeds_{Path(args.metadata_root_a).stem}_{args.max_sequence_length}.pt",
        )
        text_cache_b = os.path.join(
            args.cache_root,
            f"text_embeds_{Path(args.metadata_root_b).stem}_{args.max_sequence_length}.pt",
        )

        # NOTE (VRAM): load_from_local_dir puts text_encoder on GPU (~7 GB).
        # `validation_text_encoder` retains a reference to this object, so a
        # bare `del text_encoder` would only drop the local name while the
        # GPU memory stays pinned for the entire training run. Offload to CPU
        # first; log_validation() later does `.to(accelerator.device)` on
        # demand and restores `.to("cpu")` in its cleanup path.
        text_embeds_dict = None
        same_metadata = os.path.abspath(args.metadata_root_a) == os.path.abspath(args.metadata_root_b)
        if args.disable_text_embed_cache:
            logger.info(
                "[Online mode] --disable_text_embed_cache enabled: "
                "tokenizing prompts and keeping text_encoder on GPU for per-batch encoding."
            )
            text_encoder.to(accelerator.device, dtype=weight_dtype).eval()
            prompts_a, _ = process_metadata(args.metadata_root_a)
            embeddings_a = precompute_tokenizations(
                prompts_a, tokenizer, args.max_sequence_length,
                proportion_empty_prompts=args.proportion_empty_prompts,
            )
            if same_metadata:
                embeddings_b = embeddings_a
            else:
                prompts_b, _ = process_metadata(args.metadata_root_b)
                embeddings_b = precompute_tokenizations(
                    prompts_b, tokenizer, args.max_sequence_length,
                    proportion_empty_prompts=args.proportion_empty_prompts,
                )
        elif os.path.exists(text_cache_a) and os.path.exists(text_cache_b):
            logger.info(f"[Online mode] Loading cached text embeddings from {args.cache_root}")
            te_a = torch.load(text_cache_a, map_location="cpu", weights_only=True)
            te_b = te_a if same_metadata else torch.load(text_cache_b, map_location="cpu", weights_only=True)
            missing = [name for name in set(names_a + names_b) if name not in te_a and name not in te_b]
            if missing:
                logger.warning(
                    "[Online mode] Cached text embeddings are incomplete "
                    f"({len(missing)} missing, e.g. {missing[0]}). Recomputing."
                )
            else:
                text_embeds_dict = {**te_a, **te_b}
                embeddings_a, embeddings_b = _dummy(len(names_a)), _dummy(len(names_b))
                text_encoder.to("cpu")
                del text_encoder, tokenizer, scheduler
                torch.cuda.empty_cache()

        if text_embeds_dict is None and not args.disable_text_embed_cache:
            # Fallback: try loading from VAE cache .pt files
            te_a = load_text_embeds_from_cache(
                args.cache_root, args.metadata_root_a, args.resolution, args.multi_condition, names_a)
            te_b = te_a if same_metadata else load_text_embeds_from_cache(
                args.cache_root, args.metadata_root_b, args.resolution, args.multi_condition, names_b)

            if te_a is not None and te_b is not None:
                logger.info("[Online mode] Text embeddings loaded from VAE cache.")
                text_embeds_dict = {**te_a, **te_b}
                embeddings_a, embeddings_b = _dummy(len(names_a)), _dummy(len(names_b))
                text_encoder.to("cpu")
                del text_encoder, tokenizer, scheduler
                torch.cuda.empty_cache()
            else:
                logger.info("[Online mode] Cache not found — computing text embeddings "
                            "via text_encoder (one-time)...")
                text_encoder.to(accelerator.device, dtype=weight_dtype).eval()
                prompts_a, _ = process_metadata(args.metadata_root_a)
                embeddings_a = precompute_tokenizations(
                    prompts_a, tokenizer, args.max_sequence_length,
                    proportion_empty_prompts=args.proportion_empty_prompts,
                )
                if same_metadata:
                    prompts_b = prompts_a
                    embeddings_b = embeddings_a
                else:
                    prompts_b, _ = process_metadata(args.metadata_root_b)
                    embeddings_b = precompute_tokenizations(
                        prompts_b, tokenizer, args.max_sequence_length,
                        proportion_empty_prompts=args.proportion_empty_prompts,
                    )
                te_computed_a = precompute_text_embeddings(
                    names_a, embeddings_a, text_encoder, accelerator.device, weight_dtype)
                te_computed_b = te_computed_a if same_metadata else precompute_text_embeddings(
                    names_b, embeddings_b, text_encoder, accelerator.device, weight_dtype)
                text_embeds_dict = {**te_computed_a, **te_computed_b}
                text_encoder.to("cpu")
                del text_encoder, tokenizer, scheduler
                torch.cuda.empty_cache()

                if accelerator.is_main_process and not args.disable_text_embed_cache:
                    os.makedirs(args.cache_root, exist_ok=True)
                    torch.save(te_computed_a, text_cache_a)
                    if not same_metadata:
                        torch.save(te_computed_b, text_cache_b)
                    logger.info(f"[Online mode] Text embeddings cached → {text_cache_a}, {text_cache_b}")
                accelerator.wait_for_everyone()

        gc.collect()

    # ================================================================
    # 4. Build TIDE model components
    # ================================================================
    transformer.requires_grad_(False)
    target_ids = DEFAULT_TARGET_IDS

    if args.mini_init_source == "base":
        logger.info("Initializing mini branches from original Z-Image base weights.")
        depth_transformer = MiniZImageTransformer.from_full_model(transformer, target_ids)
    else:
        depth_transformer = None

    if args.pretrained_lora_path:
        transformer = merge_t2i_lora_into_transformer(transformer, args.pretrained_lora_path)
        transformer.requires_grad_(False)
        logger.info("Image branch initialized from T2I LoRA-merged Z-Image weights.")
    else:
        logger.info("Image branch initialized from original Z-Image base weights.")

    if args.mini_init_source == "lora":
        logger.info("Initializing mini branches from LoRA-merged Z-Image weights.")
        depth_transformer = MiniZImageTransformer.from_full_model(transformer, target_ids)

    mask_transformer = copy.deepcopy(depth_transformer)
    transformer.to(weight_dtype)
    depth_transformer.requires_grad_(False).to(weight_dtype)
    mask_transformer.requires_grad_(False).to(weight_dtype)

    if args.mini_transformer_path:
        mini_weight_path = resolve_mini_transformer_weights(args.mini_transformer_path)
        sd = torch.load(mini_weight_path, map_location="cpu", weights_only=True)
        depth_transformer.load_state_dict(sd)
        mask_transformer.load_state_dict(sd)
        logger.info(f"Loaded pretrained mini-transformer weights from {mini_weight_path}")

    tan_dim   = transformer.dim
    tan_adaln = transformer.t_embedder.mlp[-1].out_features
    if args.tan_path:
        tan_modules = TIDE_TANs.from_pretrained(args.tan_path, dim=tan_dim, adaln_dim=tan_adaln)
    else:
        tan_modules = TIDE_TANs(
            num_tan_layers=args.num_tan_layers,
            dim=tan_dim,
            hidden_dim=args.tan_hidden_dim,
            adaln_dim=tan_adaln,
            time_adaptive=True,
        )
    tan_modules.to(accelerator.device).train()

    # Gradient checkpointing — recompute activations during backward to save memory
    if args.gradient_checkpointing:
        for model in [transformer, depth_transformer, mask_transformer]:
            if hasattr(model, "layers"):
                for layer in model.layers:
                    layer._forward = layer.forward
                    layer.forward = lambda *a, _layer=layer, **kw: \
                        torch.utils.checkpoint.checkpoint(_layer._forward, *a, use_reentrant=False, **kw)
        logger.info("Gradient checkpointing enabled for all transformer layers.")

    # LoRA
    _lora_targets = ["to_q", "to_k", "to_v", "to_out.0", "w1", "w2", "w3"]

    transformer.to(accelerator.device)
    depth_transformer.to(accelerator.device)
    mask_transformer.to(accelerator.device)

    transformer_image = get_peft_model(transformer, LoraConfig(
        r=args.lora_rank_image, init_lora_weights="gaussian", target_modules=_lora_targets))
    transformer_depth = get_peft_model(depth_transformer, LoraConfig(
        r=args.lora_rank_depth, init_lora_weights="gaussian", target_modules=_lora_targets))
    transformer_mask  = get_peft_model(mask_transformer, LoraConfig(
        r=args.lora_rank_mask,  init_lora_weights="gaussian", target_modules=_lora_targets))

    # Ensure every trainable parameter (LoRA adapters on all three branches
    # and the fully-trainable TAN modules) is fp32 when running fp16 mixed
    # precision. Mixing fp16 and fp32 in a single AdamW state triggers
    # unstable grad-norm / step updates.
    if accelerator.mixed_precision == "fp16":
        for m in (transformer_image, transformer_depth, transformer_mask, tan_modules):
            for p in m.parameters():
                if p.requires_grad:
                    p.data = p.data.to(torch.float32)

    transformer_image.train()
    transformer_depth.train()
    transformer_mask.train()

    tide_transformer = TIDETransformerModel(
        transformer_image=transformer_image,
        transformer_depth=transformer_depth,
        transformer_mask=transformer_mask,
        tan_modules=tan_modules,
        target_ids=target_ids,
    )
    if accelerator.is_main_process:
        tide_transformer.print_trainable_parameters()

    params_to_optimize = [p for p in tide_transformer.parameters() if p.requires_grad]
    register_save_load_hooks(accelerator, tide_transformer)

    # ================================================================
    # 5. Optimizer
    # ================================================================
    if args.use_8bit_adam:
        import bitsandbytes as bnb
        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    if args.scale_lr:
        args.learning_rate *= (
            args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    optimizer = optimizer_cls(
        params_to_optimize,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # ================================================================
    # 6. Datasets & dataloaders
    # ================================================================
    if args.use_vae_cache:
        cache_dir_a = get_cache_dir(
            args.cache_root, args.metadata_root_a, args.resolution, args.multi_condition
        )
        cache_dir_b = get_cache_dir(
            args.cache_root, args.metadata_root_b, args.resolution, args.multi_condition
        )
        train_dataset_a = CachedControlNetDataset(
            cache_dir=cache_dir_a, metadata_path=args.metadata_root_a,
            hflip=True, vflip=True,
        )
        train_dataset_b = CachedControlNetDatasetImageOnly(
            cache_dir=cache_dir_b, metadata_path=args.metadata_root_b,
            hflip=True, vflip=True,
        )
        _collate = cached_collate_fn
    else:
        base_a = ControlNetDataset(
            data_root=args.train_data_dir,
            metadata_path=args.metadata_root_a,
            added_embeddings=embeddings_a,
            file_names=names_a,
            resolution=args.resolution,
            multi_condition=args.multi_condition,
            color_style_augment=args.color_style_augment,
        )
        base_b = ControlNetDatasetImageOnly(
            data_root=args.train_data_dir,
            metadata_path=args.metadata_root_b,
            added_embeddings=embeddings_b,
            file_names=names_b,
            resolution=args.resolution,
            multi_condition=args.multi_condition,
            color_style_augment=args.color_style_augment,
        )
        if args.disable_text_embed_cache:
            train_dataset_a = base_a
            train_dataset_b = base_b
            _collate = token_collate_fn
        else:
            train_dataset_a = _TextEmbedDataset(base_a, text_embeds_dict)
            train_dataset_b = _TextEmbedDataset(base_b, text_embeds_dict)
            _collate = _online_collate_fn

    train_dataloader_a = torch.utils.data.DataLoader(
        train_dataset_a, shuffle=True, collate_fn=_collate,
        batch_size=args.train_batch_size, num_workers=args.dataloader_num_workers,
    )
    train_dataloader_b = torch.utils.data.DataLoader(
        train_dataset_b, shuffle=True, collate_fn=_collate,
        batch_size=args.train_batch_size, num_workers=args.dataloader_num_workers,
    )

    # ================================================================
    # 7. LR Scheduler
    # ================================================================
    steps_per_epoch = math.ceil(len(train_dataloader_a) / args.gradient_accumulation_steps)
    overrode = False
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * steps_per_epoch
        overrode = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    # ================================================================
    # 8. Accelerator prepare
    # ================================================================
    (tide_transformer, optimizer,
     train_dataloader_a, train_dataloader_b,
     lr_scheduler) = accelerator.prepare(
        tide_transformer, optimizer,
        train_dataloader_a, train_dataloader_b,
        lr_scheduler,
    )

    steps_per_epoch = math.ceil(len(train_dataloader_a) / args.gradient_accumulation_steps)
    if overrode:
        args.max_train_steps = args.num_train_epochs * steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / steps_per_epoch)

    if accelerator.is_main_process:
        accelerator.init_trackers(
            project_name=args.tracker_project_name,
            config=vars(args),
            init_kwargs={"swanlab": {"experiment_name": args.experiment_name or args.tracker_project_name}},
        )

    total_batch = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    mode_str = "cache" if args.use_vae_cache else "online"
    logger.info(f"***** Running training ({mode_str} mode) *****")
    logger.info(f"  Dataset A      : {len(train_dataset_a)} samples")
    logger.info(f"  Dataset B      : {len(train_dataset_b)} samples")
    logger.info(f"  p_split        : {args.p_split}")
    logger.info(f"  Batch/device   : {args.train_batch_size}")
    logger.info(f"  Total batch    : {total_batch}")
    logger.info(f"  Total steps    : {args.max_train_steps}")
    if args.use_vae_cache:
        logger.info(f"  Cache root     : {args.cache_root}")

    # ================================================================
    # 9. Resume
    # ================================================================
    global_step = 0
    first_epoch = 0

    if args.resume_from_checkpoint:
        ckpt = args.resume_from_checkpoint
        if ckpt == "latest":
            dirs = sorted(
                [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint")],
                key=lambda x: int(x.split("-")[1]),
            )
            ckpt = os.path.join(args.output_dir, dirs[-1]) if dirs else None
        if ckpt:
            accelerator.print(f"Resuming from {ckpt}")
            # Primary path: let accelerator restore full state
            # (model + optimizer + LR scheduler + RNG).
            # Fallback: when resuming across a different number of GPUs
            # (e.g. single-card ckpt → multi-card, or vice versa), the
            # optimizer / RNG shard counts mismatch and load_state raises.
            # In that case, rebuild only the trainable weights (LoRA +
            # TAN modules) and fast-forward the LR scheduler so warmup is
            # not silently reset.
            try:
                accelerator.load_state(ckpt)
                accelerator.print(
                    "  Full state restored (model + optimizer + LR + RNG)."
                )
            except Exception as exc:
                accelerator.print(
                    f"  [WARN] accelerator.load_state failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                accelerator.print(
                    "  [WARN] Falling back to LoRA + TAN weights-only resume "
                    "(optimizer / LR scheduler / RNG will be re-initialized)."
                )
                unwrapped = accelerator.unwrap_model(tide_transformer)
                for name, model in [
                    ("image_transformer_lora", unwrapped.transformer_image),
                    ("depth_transformer_lora", unwrapped.transformer_depth),
                    ("mask_transformer_lora",  unwrapped.transformer_mask),
                ]:
                    lora_path = os.path.join(ckpt, name, "lora_weights.pth")
                    if not os.path.exists(lora_path):
                        raise FileNotFoundError(
                            f"Fallback resume failed: LoRA weights not found "
                            f"at {lora_path}"
                        )
                    sd = torch.load(lora_path, map_location="cpu", weights_only=True)
                    set_peft_model_state_dict(model, sd)
                    accelerator.print(f"    Loaded LoRA weights: {name}")

                tan_dir = os.path.join(ckpt, "tan_modules")
                tan_file = os.path.join(tan_dir, "tan_modules.pth")
                if os.path.exists(tan_file):
                    tan_sd = torch.load(
                        tan_file, map_location="cpu", weights_only=True
                    )
                    unwrapped.featctrl_modules.load_state_dict(tan_sd)
                    accelerator.print(f"    Loaded TAN modules: {tan_dir}")
                else:
                    accelerator.print(
                        f"    [WARN] TAN modules not found under {tan_dir}, "
                        "continuing without them."
                    )

                resumed_step = int(Path(ckpt).name.split("-")[1])
                # Advance LR scheduler by optimizer.step() count on this rank.
                for _ in range(resumed_step):
                    lr_scheduler.step()
                accelerator.print(
                    f"    LR scheduler fast-forwarded to step {resumed_step}."
                )

            global_step = int(Path(ckpt).name.split("-")[1])
            first_epoch = global_step // steps_per_epoch

    # Ensure all ranks finish resume bookkeeping before entering the
    # training / validation phase. Without this barrier, a slow rank
    # can lag behind the first collective op on the fast rank.
    accelerator.wait_for_everyone()

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=global_step,
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )

    # ================================================================
    # 10. (Optional) Validate before training
    # ================================================================
    # NOTE (multi-GPU): validation generation runs on all ranks. Each rank
    # handles a slice of the sampled prompts, then gathers rows back to
    # rank 0 for grid assembly and tracker logging.
    if args.validate_at_start and global_step == 0:
        accelerator.wait_for_everyone()
        log_validation(
            accelerator,
            tide_transformer,
            validation_vae,
            validation_text_encoder,
            validation_tokenizer,
            validation_scheduler,
            args,
            global_step,
            weight_dtype,
        )
        accelerator.wait_for_everyone()

    # ================================================================
    # 11. Training loop
    # ================================================================
    # NOTE (multi-GPU): all ranks MUST pick the same use_b per step, otherwise
    # one rank would forward only the image branch while another forwards all
    # three branches — DDP (even with find_unused_parameters=True) would then
    # see inconsistent "unused" sets across ranks and hang the allreduce.
    # Python's `random` state is easily desynced by the DataLoader's shuffle,
    # so we drive the split decision from a dedicated, seeded torch.Generator
    # that is initialized identically on every rank and advanced exactly once
    # per step.
    split_gen = torch.Generator()
    split_gen.manual_seed((args.seed or 42) ^ 0x5D9F3B21)

    for epoch in range(first_epoch, args.num_train_epochs):
        tide_transformer.train()
        loss_total = loss_img = loss_dep = loss_msk = 0.0

        iter_a = iter(train_dataloader_a)
        iter_b = iter(train_dataloader_b)

        for step in range(len(train_dataloader_a)):
            use_b = torch.rand(1, generator=split_gen).item() < args.p_split
            if use_b:
                batch, iter_b = _get_next_batch(iter_b, train_dataloader_b)
            else:
                batch, iter_a = _get_next_batch(iter_a, train_dataloader_a)

            with accelerator.accumulate(tide_transformer):

                # ---- Extract latents + text features ----
                if args.use_vae_cache:
                    image_latents = batch["image_latents"].to(weight_dtype)
                    depth_latents = batch["depth_latents"].to(weight_dtype)
                    mask_latents  = batch["mask_latents"].to(weight_dtype)
                else:
                    image_latents = vae_encode_batch(
                        vae, batch["pixel_values"].to(accelerator.device, dtype=weight_dtype))
                    depth_latents = vae_encode_batch(
                        vae, batch["flow_pixel_values"].to(accelerator.device, dtype=weight_dtype))
                    mask_latents = vae_encode_batch(
                        vae, batch["mask_pixel_values"].to(accelerator.device, dtype=weight_dtype))
                if args.disable_text_embed_cache and not args.use_vae_cache:
                    cap_feats = encode_text_batch(
                        text_encoder,
                        batch["input_ids"],
                        batch["attention_mask"],
                        accelerator.device,
                        weight_dtype,
                    )
                else:
                    cap_feats = [e.to(accelerator.device) for e in batch["text_embeds"]]

                bsz   = image_latents.shape[0]
                sigma = torch.rand(bsz, device=accelerator.device)

                # ---- Sample noise ----
                if args.pyramid_noise:
                    image_noise = pyramid_noise_like(image_latents)
                    depth_noise = pyramid_noise_like(depth_latents)
                    mask_noise  = pyramid_noise_like(mask_latents)
                else:
                    image_noise = torch.randn_like(image_latents)
                    depth_noise = torch.randn_like(depth_latents)
                    mask_noise  = torch.randn_like(mask_latents)

                if args.noise_offset:
                    for lat, ns in [
                        (image_latents, image_noise),
                        (depth_latents, depth_noise),
                        (mask_latents,  mask_noise),
                    ]:
                        ns += args.noise_offset * torch.randn(
                            bsz, lat.shape[1], 1, 1, device=lat.device, dtype=lat.dtype
                        )

                # ---- Forward ----
                if use_b:
                    # Dataset B: image branch only
                    noisy_image  = add_flow_noise(image_latents, image_noise, sigma)
                    image_target = flow_velocity_target(image_latents, image_noise)

                    image_pred_list, _, _ = tide_transformer(
                        x_image=list(noisy_image.unsqueeze(2).unbind(0)),
                        x_depth=None,
                        x_mask=None,
                        t=1.0 - sigma,
                        cap_feats=cap_feats,
                        image_only=True,
                    )
                    image_pred = torch.stack(
                        [p.squeeze(1) for p in image_pred_list]
                    ).float()

                    i_loss = F.mse_loss(image_pred, image_target.float())
                    d_loss = torch.zeros(1, device=accelerator.device)
                    m_loss = torch.zeros(1, device=accelerator.device)
                    loss   = i_loss

                else:
                    # Dataset A: all three branches
                    noisy_image  = add_flow_noise(image_latents, image_noise, sigma)
                    noisy_depth  = add_flow_noise(depth_latents, depth_noise, sigma)
                    noisy_mask   = add_flow_noise(mask_latents,  mask_noise,  sigma)

                    image_target = flow_velocity_target(image_latents, image_noise)
                    depth_target = flow_velocity_target(depth_latents, depth_noise)
                    mask_target  = flow_velocity_target(mask_latents,  mask_noise)

                    def to_list(t):
                        return list(t.unsqueeze(2).unbind(0))

                    img_p, dep_p, msk_p = tide_transformer(
                        x_image=to_list(noisy_image),
                        x_depth=to_list(noisy_depth),
                        x_mask=to_list(noisy_mask),
                        t=1.0 - sigma,
                        cap_feats=cap_feats,
                        use_depth_mask=True,
                    )

                    def stack_preds(lst):
                        return torch.stack([p.squeeze(1) for p in lst]).float()

                    i_loss = F.mse_loss(stack_preds(img_p), image_target.float())
                    d_loss = F.mse_loss(stack_preds(dep_p), depth_target.float())
                    m_loss = F.mse_loss(stack_preds(msk_p), mask_target.float())
                    loss   = i_loss + d_loss + m_loss

                # ---- Logging ----
                g = args.gradient_accumulation_steps
                loss_img   += accelerator.gather(i_loss.repeat(bsz)).mean().item() / g
                loss_dep   += accelerator.gather(d_loss.repeat(bsz)).mean().item() / g
                loss_msk   += accelerator.gather(m_loss.repeat(bsz)).mean().item() / g
                loss_total += accelerator.gather(loss.repeat(bsz)).mean().item()   / g

                # ---- Backward ----
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(params_to_optimize, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # ---- Post-step ----
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                accelerator.log(
                    {
                        "total_loss": loss_total,
                        "image_loss": loss_img,
                        "depth_loss": loss_dep,
                        "mask_loss":  loss_msk,
                        "lr":         lr_scheduler.get_last_lr()[0],
                    },
                    step=global_step,
                )
                loss_total = loss_img = loss_dep = loss_msk = 0.0

                if global_step % args.checkpointing_steps == 0:
                    # Rank 0 prunes old checkpoints first; others wait.
                    if accelerator.is_main_process and args.checkpoints_total_limit is not None:
                        ckpts = sorted(
                            [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint")],
                            key=lambda x: int(x.split("-")[1]),
                        )
                        while len(ckpts) >= args.checkpoints_total_limit:
                            shutil.rmtree(os.path.join(args.output_dir, ckpts.pop(0)))

                    # Barrier BEFORE save_state: every rank must participate
                    # in accelerator.save_state (it writes per-rank shards).
                    accelerator.wait_for_everyone()
                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    accelerator.save_state(save_path)
                    # Barrier AFTER save_state: guarantees subsequent pruning
                    # / logging on rank 0 finishes before any rank proceeds.
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        logger.info(f"Checkpoint saved → {save_path}")

                if args.validation_steps > 0 and global_step % args.validation_steps == 0:
                    # Pre-barrier: align all ranks at the start of validation.
                    accelerator.wait_for_everyone()
                    log_validation(
                        accelerator,
                        tide_transformer,
                        validation_vae,
                        validation_text_encoder,
                        validation_tokenizer,
                        validation_scheduler,
                        args,
                        global_step,
                        weight_dtype,
                    )
                    # Post-barrier: let all ranks finish generating and rank 0
                    # finish grid logging before training resumes.
                    accelerator.wait_for_everyone()

            progress_bar.set_postfix({
                "loss": f"{loss.detach().item():.4f}",
                "lr": f"{lr_scheduler.get_last_lr()[0]:.2e}",
            })

            if global_step >= args.max_train_steps:
                break

        if global_step >= args.max_train_steps:
            break

    # ================================================================
    # 12. Final save
    # ================================================================
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(tide_transformer, keep_fp32_wrapper=False)
        for name, model in [
            ("image_transformer_lora", unwrapped.transformer_image),
            ("depth_transformer_lora", unwrapped.transformer_depth),
            ("mask_transformer_lora",  unwrapped.transformer_mask),
        ]:
            d = os.path.join(args.output_dir, name)
            os.makedirs(d, exist_ok=True)
            torch.save(
                _extract_lora_state_dict(model),
                os.path.join(d, "lora_weights.pth"),
            )
        unwrapped.featctrl_modules.save_pretrained(
            os.path.join(args.output_dir, "tan_modules")
        )
        logger.info(f"Final weights saved → {args.output_dir}")

    accelerator.end_training()


if __name__ == "__main__":
    args = parse_args()
    main(args)
