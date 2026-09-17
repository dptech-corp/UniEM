"""Full fine-tuning for a mini transformer initialized from a trained T2I LoRA.

Pipeline:
  1. Load the Z-Image base model.
  2. Merge a pretrained text-to-image LoRA into the full transformer.
  3. Copy the requested full-model layers into a MiniZImageTransformer.
  4. Reuse the LoRA dataset / text-embedding cache and full-finetune the mini model.

The final artifact is ``mini_transformer.pth`` which can be consumed by
``src_tide/train_tide.py --mini_transformer_path``.
"""

import argparse
import gc
import json
import logging
import math
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

import accelerate
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from packaging import version
from peft import PeftConfig, PeftModel, get_peft_model, set_peft_model_state_dict

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

_ZIMAGE_SRC = os.path.join(_PROJECT_ROOT, "src")
if _ZIMAGE_SRC not in sys.path:
    sys.path.insert(0, _ZIMAGE_SRC)

from utils.loader import load_from_local_dir
from src_lora.data.dataset import (
    ImageTextDataset,
    TextEmbedDataset,
    collate_fn,
    extract_subcategories,
    precompute_tokenizations,
    process_metadata,
)
from src_tide.pipeline.mini_transformer import MiniZImageTransformer
from zimage.pipeline import generate

logger = get_logger(__name__, log_level="INFO")

_DEFAULT_CACHE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "lora_cache")
)


# ============================================================
# Pyramid noise (optional)
# ============================================================

def pyramid_noise_like(x: torch.Tensor, discount: float = 0.9) -> torch.Tensor:
    b, c, w, h = x.shape
    upsample = torch.nn.Upsample(size=(w, h), mode="bilinear")
    noise = torch.randn_like(x)
    for i in range(10):
        ratio = random.random() * 2 + 2
        wi, hi = max(1, int(w / ratio ** i)), max(1, int(h / ratio ** i))
        noise += upsample(torch.randn(b, c, wi, hi).to(x)) * discount ** i
        if wi == 1 or hi == 1:
            break
    return noise / noise.std()


# ============================================================
# Flow matching helpers
# ============================================================

def add_flow_noise(clean: torch.Tensor, noise: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    scale = sigma.view(-1, *([1] * (clean.ndim - 1)))
    return (1.0 - scale) * clean + scale * noise


def flow_velocity_target(clean: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    return clean - noise


@torch.no_grad()
def vae_encode_batch(vae, pixels):
    """Encode a batch of pixels through the VAE."""
    hidden = vae.encoder(pixels)
    if vae.quant_conv is not None:
        hidden = vae.quant_conv(hidden)
    mean, logvar = torch.chunk(hidden, 2, dim=1)
    logvar = torch.clamp(logvar, -30.0, 20.0)
    std = torch.exp(0.5 * logvar)
    latent = mean + std * torch.randn_like(mean)
    scaling_factor = getattr(vae.config, "scaling_factor", 0.18215)
    shift_factor = getattr(vae.config, "shift_factor", None) or 0.0
    return (latent - shift_factor) * scaling_factor


@torch.no_grad()
def precompute_text_embeddings(
    names,
    added_embeddings,
    text_encoder,
    device,
    weight_dtype,
    batch_size: int = 32,
):
    """Compute text embeddings via text_encoder."""
    text_embeds = {}
    input_ids_all = torch.tensor(added_embeddings["input_ids"])
    attn_mask_all = torch.tensor(added_embeddings["attention_mask"])
    total = len(names)

    for start in tqdm(range(0, total, batch_size), desc="Pre-computing text embeddings"):
        end = min(start + batch_size, total)
        input_ids = input_ids_all[start:end].to(device)
        attention_mask = attn_mask_all[start:end].to(device).bool()
        outputs = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden = outputs.hidden_states[-2]

        for idx in range(end - start):
            name = names[start + idx]
            if name not in text_embeds:
                text_embeds[name] = hidden[idx][attention_mask[idx]].cpu().to(weight_dtype)

    return text_embeds


# ============================================================
# LoRA resolution / merge helpers
# ============================================================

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
        checkpoint_dirs = sorted(
            [path for path in root.iterdir() if path.is_dir() and path.name.startswith("checkpoint-")],
            key=_checkpoint_step,
            reverse=True,
        )
        search_roots.extend(checkpoint_dirs)

    found_config_only = None
    for candidate_root in search_roots:
        config_dir = _find_adapter_config_dir(candidate_root if candidate_root.is_dir() else candidate_root.parent)
        if config_dir is not None and found_config_only is None:
            found_config_only = config_dir

        for weight_file in _iter_lora_weight_candidates(candidate_root):
            if not weight_file.exists():
                continue

            if weight_file.name.startswith("adapter_model"):
                config_dir = (
                    weight_file.parent if (weight_file.parent / "adapter_config.json").exists() else None
                )
            else:
                config_dir = _find_adapter_config_dir(weight_file.parent)

            if config_dir is None:
                raise FileNotFoundError(
                    f"Found LoRA weights at {weight_file}, but could not find matching "
                    f"`adapter_config.json`."
                )
            return weight_file, config_dir

    if found_config_only is not None:
        raise FileNotFoundError(
            f"Found `adapter_config.json` under {found_config_only}, but no LoRA weight file "
            f"under {lora_path}."
        )

    raise FileNotFoundError(
        f"No LoRA weights found under {lora_path}. Expected a final output dir, "
        f"checkpoint dir, `lora_adapter` dir, or direct weight file."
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


# ============================================================
# Mini-transformer artifact helpers
# ============================================================

def _mini_metadata(args) -> dict:
    return {
        "model_path": args.model_path,
        "pretrained_lora_path": args.pretrained_lora_path,
        "num_mini_layers": args.num_mini_layers,
        "mini_target_layer_ids": args.mini_target_layer_ids,
        "resolution": args.resolution,
        "max_sequence_length": args.max_sequence_length,
    }


def _write_mini_artifacts(model, output_dir: str, args):
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, "mini_transformer.pth"))
    with open(os.path.join(output_dir, "mini_transformer_config.json"), "w", encoding="utf-8") as file:
        json.dump(_mini_metadata(args), file, indent=2, ensure_ascii=False)


def _resolve_saved_mini_transformer(path: str) -> Path:
    root = Path(path)
    if root.is_file():
        return root

    candidates = [
        root / "mini_transformer.pth",
        root / "mini_transformer" / "mini_transformer.pth",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"No mini-transformer weights found under {path}")


def register_save_load_hooks(accelerator, mini_transformer, args):
    def save_model_hook(models, weights, output_dir):
        if not accelerator.is_main_process:
            weights.clear()
            return
        unwrapped = accelerator.unwrap_model(mini_transformer)
        _write_mini_artifacts(unwrapped, output_dir, args)
        weights.clear()

    def load_model_hook(models, input_dir):
        weight_file = _resolve_saved_mini_transformer(input_dir)
        state_dict = torch.load(weight_file, map_location="cpu", weights_only=True)
        accelerator.unwrap_model(mini_transformer).load_state_dict(state_dict)
        logger.info(f"  Restored mini-transformer weights from {weight_file}")
        models.clear()

    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)


# ============================================================
# Validation
# ============================================================

@torch.no_grad()
def log_validation(
    accelerator,
    mini_transformer,
    vae,
    text_encoder,
    tokenizer,
    scheduler,
    args,
    global_step,
    weight_dtype,
):
    """Generate validation images and log to tracker."""
    logger.info("Running validation...")

    mini_unwrapped = accelerator.unwrap_model(mini_transformer)
    mini_unwrapped.eval()
    vae.to(accelerator.device, dtype=torch.float32)
    text_encoder.to(accelerator.device, dtype=weight_dtype)

    images = []
    for prompt in args.validation_prompts:
        generated = generate(
            transformer=mini_unwrapped,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=scheduler,
            prompt=prompt,
            height=args.validation_resolution,
            width=args.validation_resolution,
            num_inference_steps=args.validation_steps_inference,
            guidance_scale=args.validation_guidance_scale,
            negative_prompt=args.validation_negative_prompt,
            generator=torch.Generator(accelerator.device).manual_seed(args.seed or 42),
        )
        images.extend(generated)

    validation_dir = os.path.join(args.output_dir, f"validation-{global_step}")
    os.makedirs(validation_dir, exist_ok=True)
    for idx, image in enumerate(images):
        image.save(os.path.join(validation_dir, f"{idx:04d}.png"))
    logger.info(f"Validation images saved to {validation_dir}")

    import swanlab

    tracker_images = [
        swanlab.Image(image, caption=args.validation_prompts[idx % len(args.validation_prompts)])
        for idx, image in enumerate(images)
    ]
    accelerator.log({"validation": tracker_images}, step=global_step)

    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to("cpu")
    torch.cuda.empty_cache()
    mini_unwrapped.train()
    return images


# ============================================================
# Argument parser
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Full fine-tuning for a mini transformer initialized from a trained T2I LoRA."
    )

    # Model
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--pretrained_lora_path", type=str, required=True)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)

    # Mini transformer
    parser.add_argument("--num_mini_layers", type=int, default=10)
    parser.add_argument(
        "--mini_target_layer_ids",
        type=int,
        nargs="+",
        default=None,
        help="Full-model layer ids copied into the mini transformer. Defaults to the first N layers.",
    )

    # Data
    parser.add_argument("--train_data_dir", type=str, default="")
    parser.add_argument("--metadata_path", type=str, required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--center_crop", action="store_true")
    parser.add_argument("--random_flip", action="store_true", default=True)
    parser.add_argument("--proportion_empty_prompts", type=float, default=0.0)

    # Stratified sampling
    parser.add_argument("--stratified_sampling", action="store_true")
    parser.add_argument("--sampling_alpha", type=float, default=0.5)
    parser.add_argument("--sampling_min_count", type=int, default=10)

    # Training
    parser.add_argument("--output_dir", type=str, default="./outputs/mini_transformer")
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--max_train_steps", type=int, default=60000)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_sequence_length", type=int, default=512)

    # Noise
    parser.add_argument("--pyramid_noise", action="store_true")
    parser.add_argument("--noise_offset", type=float, default=0.0)

    # Optimizer
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--scale_lr", action="store_true")
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
    )
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--use_8bit_adam", action="store_true")

    # Precision / memory
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--dataloader_num_workers", type=int, default=4)

    # Logging / checkpointing
    parser.add_argument("--report_to", type=str, default="swanlab")
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--tracker_project_name", type=str, default="z_image_mini")
    parser.add_argument("--checkpointing_steps", type=int, default=10000)
    parser.add_argument("--checkpoints_total_limit", type=int, default=3)

    # Cache
    parser.add_argument("--cache_root", type=str, default=_DEFAULT_CACHE_ROOT)

    # Validation
    parser.add_argument("--validation_steps", type=int, default=10000)
    parser.add_argument(
        "--validation_prompts",
        type=str,
        nargs="+",
        default=[
            "A scanning electron microscope (SEM) photograph of spherical metal powder. "
            "Monochrome, high contrast, scientific realism.",
        ],
    )
    parser.add_argument("--validation_resolution", type=int, default=512)
    parser.add_argument("--validation_steps_inference", type=int, default=50)
    parser.add_argument("--validation_guidance_scale", type=float, default=4.0)
    parser.add_argument("--validation_negative_prompt", type=str, default=None)
    parser.add_argument("--validate_at_start", action="store_true")

    args = parser.parse_args()

    if args.mini_target_layer_ids is None:
        args.mini_target_layer_ids = list(range(args.num_mini_layers))
    elif len(args.mini_target_layer_ids) != args.num_mini_layers:
        raise ValueError(
            f"--mini_target_layer_ids expects {args.num_mini_layers} ids, "
            f"got {len(args.mini_target_layer_ids)}"
        )

    if len(set(args.mini_target_layer_ids)) != len(args.mini_target_layer_ids):
        raise ValueError("--mini_target_layer_ids contains duplicates")

    return args


# ============================================================
# Main
# ============================================================

def main(args):
    logging_dir = Path(args.output_dir) / args.logging_dir
    project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(logging_dir))
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=project_config,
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
    # 1. Load Z-Image base model + merge LoRA
    # ================================================================
    logger.info(f"Loading Z-Image base model from {args.model_path}")
    components = load_from_local_dir(args.model_path, device="cpu")
    transformer = components["transformer"]
    vae = components["vae"]
    text_encoder = components["text_encoder"]
    tokenizer = components["tokenizer"]
    scheduler = components["scheduler"]

    if max(args.mini_target_layer_ids) >= len(transformer.layers):
        raise ValueError(
            f"mini_target_layer_ids {args.mini_target_layer_ids} exceed transformer depth "
            f"{len(transformer.layers)}"
        )

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    transformer = merge_t2i_lora_into_transformer(transformer, args.pretrained_lora_path)
    transformer.requires_grad_(False)

    # ================================================================
    # 2. Pre-compute text embeddings (with cache)
    # ================================================================
    prompts, names = process_metadata(args.metadata_path)
    text_cache_path = os.path.join(
        args.cache_root,
        f"text_embeds_{Path(args.metadata_path).stem}_{args.max_sequence_length}.pt",
    )

    if os.path.exists(text_cache_path):
        logger.info(f"Loading cached text embeddings from {text_cache_path}")
        text_embeds_dict = torch.load(text_cache_path, map_location="cpu", weights_only=True)
        import numpy as np

        embeddings = {
            "input_ids": np.zeros((len(names), 1), dtype=np.int64),
            "attention_mask": np.zeros((len(names), 1), dtype=np.int64),
        }
    else:
        logger.info("Pre-computing text embeddings...")
        embeddings = precompute_tokenizations(
            prompts,
            tokenizer,
            args.max_sequence_length,
            proportion_empty_prompts=args.proportion_empty_prompts,
        )
        text_encoder.to(accelerator.device, dtype=weight_dtype).eval()
        text_embeds_dict = precompute_text_embeddings(
            names,
            embeddings,
            text_encoder,
            accelerator.device,
            weight_dtype,
        )
        text_encoder.to("cpu")
        torch.cuda.empty_cache()

        if accelerator.is_main_process:
            os.makedirs(os.path.dirname(text_cache_path), exist_ok=True)
            torch.save(text_embeds_dict, text_cache_path)
            logger.info(f"Text embeddings cached → {text_cache_path}")
        accelerator.wait_for_everyone()

    gc.collect()

    # VAE stays on GPU for online encoding.
    vae.to(accelerator.device, dtype=weight_dtype).eval()

    # ================================================================
    # 3. Build mini transformer from LoRA-merged full model
    # ================================================================
    logger.info(f"Initializing mini transformer from full-model layers {args.mini_target_layer_ids}")
    mini_transformer = MiniZImageTransformer.from_full_model(
        transformer, args.mini_target_layer_ids
    )

    del transformer
    gc.collect()
    torch.cuda.empty_cache()

    mini_transformer.to(weight_dtype)
    mini_transformer.to(accelerator.device)

    if args.gradient_checkpointing:
        for module_list in (
            mini_transformer.layers,
            mini_transformer.noise_refiner,
            mini_transformer.context_refiner,
        ):
            for layer in module_list:
                layer._forward = layer.forward
                layer.forward = lambda *a, _layer=layer, **kw: torch.utils.checkpoint.checkpoint(
                    _layer._forward, *a, use_reentrant=False, **kw
                )
        logger.info("Gradient checkpointing enabled.")

    if accelerator.mixed_precision == "fp16":
        for parameter in mini_transformer.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.to(torch.float32)

    mini_transformer.train()
    params_to_optimize = [parameter for parameter in mini_transformer.parameters() if parameter.requires_grad]
    total_params = sum(parameter.numel() for parameter in mini_transformer.parameters())
    trainable_params = sum(parameter.numel() for parameter in params_to_optimize)
    logger.info(
        f"Mini transformer params: total={total_params:,} "
        f"({total_params / 1e9:.3f}B), trainable={trainable_params:,} "
        f"({trainable_params / 1e9:.3f}B)"
    )
    register_save_load_hooks(accelerator, mini_transformer, args)

    # ================================================================
    # 4. Optimizer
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
    # 5. Dataset & dataloader
    # ================================================================
    base_dataset = ImageTextDataset(
        data_root=args.train_data_dir,
        metadata_path=args.metadata_path,
        added_embeddings=embeddings,
        file_names=names,
        resolution=args.resolution,
        center_crop=args.center_crop,
        random_flip=args.random_flip,
    )
    train_dataset = TextEmbedDataset(base_dataset, text_embeds_dict)

    if args.stratified_sampling:
        from collections import Counter

        subcategories = extract_subcategories(names, args.train_data_dir)
        counts = Counter(subcategories)
        weights = torch.tensor(
            [
                1.0 / (max(counts[subcat], args.sampling_min_count) ** args.sampling_alpha)
                for subcat in subcategories
            ],
            dtype=torch.double,
        )
        generator = torch.Generator().manual_seed(args.seed if args.seed is not None else 42)
        train_sampler = torch.utils.data.WeightedRandomSampler(
            weights=weights,
            num_samples=len(train_dataset),
            replacement=True,
            generator=generator,
        )
        if accelerator.is_main_process:
            logger.info(
                f"Stratified sampling enabled "
                f"(alpha={args.sampling_alpha}, min_count={args.sampling_min_count})"
            )
        dataloader_shuffle = False
    else:
        train_sampler = None
        dataloader_shuffle = True

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        sampler=train_sampler,
        shuffle=dataloader_shuffle,
        collate_fn=collate_fn,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
    )

    # ================================================================
    # 6. LR Scheduler
    # ================================================================
    steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    overrode_max_train_steps = False
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    # ================================================================
    # 7. Accelerator prepare
    # ================================================================
    mini_transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        mini_transformer, optimizer, train_dataloader, lr_scheduler
    )

    steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / steps_per_epoch)

    if accelerator.is_main_process:
        accelerator.init_trackers(
            project_name=args.tracker_project_name,
            config=vars(args),
            init_kwargs={
                "swanlab": {
                    "experiment_name": args.experiment_name or args.tracker_project_name
                }
            },
        )

    total_batch = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    logger.info("***** Running mini-transformer full fine-tuning *****")
    logger.info(f"  Dataset size    : {len(train_dataset)} samples")
    logger.info(f"  Init LoRA path  : {args.pretrained_lora_path}")
    logger.info(f"  Target layers   : {args.mini_target_layer_ids}")
    logger.info(f"  Batch/device    : {args.train_batch_size}")
    logger.info(f"  Total batch     : {total_batch}")
    logger.info(f"  Total steps     : {args.max_train_steps}")
    logger.info(f"  LR              : {args.learning_rate}")

    # ================================================================
    # 8. Resume
    # ================================================================
    global_step = 0
    first_epoch = 0

    if args.resume_from_checkpoint:
        checkpoint = args.resume_from_checkpoint
        if checkpoint == "latest":
            checkpoint_dirs = sorted(
                [path for path in os.listdir(args.output_dir) if path.startswith("checkpoint-")],
                key=lambda item: int(item.split("-")[1]),
            )
            checkpoint = os.path.join(args.output_dir, checkpoint_dirs[-1]) if checkpoint_dirs else None

        if checkpoint:
            accelerator.print(f"Resuming from {checkpoint}")
            try:
                accelerator.load_state(checkpoint)
                accelerator.print("  Full state restored (model + optimizer + scheduler + RNG).")
            except Exception as exc:
                accelerator.print(
                    f"  [WARN] accelerator.load_state failed: {type(exc).__name__}: {exc}"
                )
                accelerator.print(
                    "  [WARN] Falling back to mini-transformer-weights-only resume "
                    "(optimizer / LR scheduler / RNG will be re-initialized)."
                )
                weight_file = _resolve_saved_mini_transformer(checkpoint)
                state_dict = torch.load(weight_file, map_location="cpu", weights_only=True)
                accelerator.unwrap_model(mini_transformer).load_state_dict(state_dict)
                resumed_step = int(Path(checkpoint).name.split("-")[1])
                for _ in range(resumed_step):
                    lr_scheduler.step()
                accelerator.print(
                    f"  Mini-transformer weights loaded; LR scheduler fast-forwarded to "
                    f"step {resumed_step}."
                )

            global_step = int(Path(checkpoint).name.split("-")[1])
            first_epoch = global_step // steps_per_epoch

    accelerator.wait_for_everyone()

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=global_step,
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )

    # ================================================================
    # 9. Optional validation at step 0
    # ================================================================
    if args.validate_at_start and global_step == 0:
        if accelerator.is_main_process:
            log_validation(
                accelerator,
                mini_transformer,
                vae,
                text_encoder,
                tokenizer,
                scheduler,
                args,
                global_step,
                weight_dtype,
            )
        accelerator.wait_for_everyone()

    # ================================================================
    # 10. Training loop
    # ================================================================
    for epoch in range(first_epoch, args.num_train_epochs):
        mini_transformer.train()
        train_loss = 0.0

        for _, batch in enumerate(train_dataloader):
            with accelerator.accumulate(mini_transformer):
                pixel_values = batch["pixel_values"].to(accelerator.device, dtype=weight_dtype)
                latents = vae_encode_batch(vae, pixel_values)
                cap_feats = [embed.to(accelerator.device) for embed in batch["text_embeds"]]

                batch_size = latents.shape[0]
                sigma = torch.rand(batch_size, device=accelerator.device)

                if args.pyramid_noise:
                    noise = pyramid_noise_like(latents)
                else:
                    noise = torch.randn_like(latents)

                if args.noise_offset:
                    noise += args.noise_offset * torch.randn(
                        batch_size,
                        latents.shape[1],
                        1,
                        1,
                        device=latents.device,
                        dtype=latents.dtype,
                    )

                noisy_latents = add_flow_noise(latents, noise, sigma)
                target = flow_velocity_target(latents, noise)

                x_input = list(noisy_latents.unsqueeze(2).unbind(0))
                model_pred_list, _ = mini_transformer(
                    x=x_input,
                    t=1.0 - sigma,
                    cap_feats=cap_feats,
                )
                model_pred = torch.stack([pred.squeeze(1) for pred in model_pred_list]).float()
                loss = F.mse_loss(model_pred, target.float())

                grad_accum_steps = args.gradient_accumulation_steps
                avg_loss = accelerator.gather(loss.repeat(batch_size)).mean().item()
                train_loss += avg_loss / grad_accum_steps

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(params_to_optimize, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                accelerator.log(
                    {
                        "train_loss": train_loss,
                        "lr": lr_scheduler.get_last_lr()[0],
                    },
                    step=global_step,
                )
                train_loss = 0.0

                if global_step % args.checkpointing_steps == 0:
                    if accelerator.is_main_process and args.checkpoints_total_limit is not None:
                        checkpoint_dirs = sorted(
                            [path for path in os.listdir(args.output_dir) if path.startswith("checkpoint-")],
                            key=lambda item: int(item.split("-")[1]),
                        )
                        while len(checkpoint_dirs) >= args.checkpoints_total_limit:
                            shutil.rmtree(os.path.join(args.output_dir, checkpoint_dirs.pop(0)))
                    accelerator.wait_for_everyone()

                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    accelerator.save_state(save_path)
                    if accelerator.is_main_process:
                        logger.info(f"Checkpoint saved → {save_path}")

                if args.validation_steps > 0 and global_step % args.validation_steps == 0:
                    if accelerator.is_main_process:
                        log_validation(
                            accelerator,
                            mini_transformer,
                            vae,
                            text_encoder,
                            tokenizer,
                            scheduler,
                            args,
                            global_step,
                            weight_dtype,
                        )
                    accelerator.wait_for_everyone()

            progress_bar.set_postfix(
                {
                    "loss": f"{loss.detach().item():.4f}",
                    "lr": f"{lr_scheduler.get_last_lr()[0]:.2e}",
                }
            )

            if global_step >= args.max_train_steps:
                break

        if global_step >= args.max_train_steps:
            break

    # ================================================================
    # 11. Final save
    # ================================================================
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(mini_transformer, keep_fp32_wrapper=False)
        _write_mini_artifacts(unwrapped, args.output_dir, args)
        logger.info(f"Final mini-transformer weights saved → {args.output_dir}")

    accelerator.end_training()


if __name__ == "__main__":
    main(parse_args())
