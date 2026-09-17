"""Z-Image Base LoRA Fine-tuning Script.

Single-branch text-to-image LoRA training on the Z-Image-base model.
Supports flow matching loss, Accelerate multi-GPU, PEFT LoRA, and
optional validation image generation.

=== Training pipeline ===
  1. Load Z-Image base (transformer, VAE, text_encoder, tokenizer, scheduler).
  2. Pre-compute text embeddings for the full dataset (one-time).
  3. Freeze base weights; inject LoRA adapters into the transformer.
  4. Training loop: flow matching MSE loss on image latents.

=== Flow matching loss ===
  - sigma ~ Uniform[0, 1]  (noise level: 0 = clean, 1 = pure noise)
  - x_t = (1 - sigma) * x_clean + sigma * noise
  - model input timestep: t = 1 - sigma  (matches inference convention)
  - target: u = x_clean - noise  (matches base model output convention)
  - loss: MSE(model_pred, u)

Usage:
    accelerate launch src_lora/train_lora.py \
        --model_path /path/to/z-image-base \
        --train_data_dir /path/to/images \
        --metadata_path data/train.jsonl \
        --output_dir ./outputs/lora_exp \
        --resolution 512 --train_batch_size 2 \
        --max_train_steps 50000 --learning_rate 1e-4 \
        --lora_rank 32 --mixed_precision bf16
"""

import argparse
import gc
import logging
import math
import os
import random
import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

import accelerate
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from packaging import version
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from diffusers.optimization import get_scheduler

# ---- Z-Image src ----
_ZIMAGE_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _ZIMAGE_SRC not in sys.path:
    sys.path.insert(0, _ZIMAGE_SRC)

from utils.loader import load_from_local_dir

# ---- src_lora ----
_SRC_LORA = os.path.abspath(os.path.dirname(__file__))
if _SRC_LORA not in sys.path:
    sys.path.insert(0, _SRC_LORA)

from data.dataset import (
    ImageTextDataset,
    TextEmbedDataset,
    collate_fn,
    extract_subcategories,
    precompute_tokenizations,
    process_metadata,
)

logger = get_logger(__name__, log_level="INFO")

_DEFAULT_CACHE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "lora_cache")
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
# VAE encode helper
# ============================================================

@torch.no_grad()
def vae_encode_batch(vae, pixels):
    """Encode a batch of pixel tensors through VAE."""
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


# ============================================================
# Pre-compute text embeddings
# ============================================================

@torch.no_grad()
def precompute_text_embeddings(
    names, added_embeddings, text_encoder, device, weight_dtype, batch_size=32,
):
    """Compute text embeddings via text_encoder."""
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


# ============================================================
# Save/load hooks
# ============================================================

def _extract_lora_state_dict(peft_model):
    """Extract LoRA-only state dict with a robust fallback path.

    The preferred path uses :func:`peft.get_peft_model_state_dict`. Different
    PEFT versions change the positional argument layout, so we always pass
    ``adapter_name`` as a keyword. If that still returns empty (misconfigured
    adapter name, wrapped model, etc.), we fall back to scanning ``state_dict``
    by parameter name pattern.
    """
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


def register_save_load_hooks(accelerator, lora_transformer):
    def save_model_hook(models, weights, output_dir):
        if not accelerator.is_main_process:
            weights.clear()
            return
        unwrapped = accelerator.unwrap_model(lora_transformer)
        d = os.path.join(output_dir, "lora_weights")
        os.makedirs(d, exist_ok=True)

        lora_sd = _extract_lora_state_dict(unwrapped)
        if not lora_sd:
            logger.error(
                "  [FATAL] No LoRA weights found to save! "
                "This checkpoint will be useless. Continuing anyway."
            )
        torch.save(lora_sd, os.path.join(d, "lora_weights.pth"))

        # Also dump PEFT-native format for direct inference reuse.
        # Wrapped in try/except to never interrupt training on save errors.
        try:
            adapter_dir = os.path.join(output_dir, "lora_adapter")
            unwrapped.save_pretrained(adapter_dir)
        except Exception as e:
            logger.warning(f"  save_pretrained(lora_adapter) failed: {type(e).__name__}: {e}")

        total_params = sum(v.numel() for v in lora_sd.values())
        logger.info(
            f"  Saved LoRA checkpoint: {len(lora_sd)} tensors, {total_params:,} params → {d}"
        )
        weights.clear()

    def load_model_hook(models, input_dir):
        unwrapped = accelerator.unwrap_model(lora_transformer)
        from peft import set_peft_model_state_dict

        # Preferred: raw state dict dumped by save_model_hook.
        lora_path = os.path.join(input_dir, "lora_weights", "lora_weights.pth")
        sd = None
        if os.path.exists(lora_path):
            try:
                sd = torch.load(lora_path, map_location="cpu")
            except Exception as e:
                logger.warning(f"  Failed to load {lora_path}: {type(e).__name__}: {e}")
                sd = None

        # Fallback: read from PEFT-native adapter directory.
        if not sd:
            adapter_dir = os.path.join(input_dir, "lora_adapter")
            adapter_file = os.path.join(adapter_dir, "adapter_model.safetensors")
            adapter_bin = os.path.join(adapter_dir, "adapter_model.bin")
            candidate = adapter_file if os.path.exists(adapter_file) else (
                adapter_bin if os.path.exists(adapter_bin) else None
            )
            if candidate is not None:
                if candidate.endswith(".safetensors"):
                    from safetensors.torch import load_file
                    sd = load_file(candidate, device="cpu")
                else:
                    sd = torch.load(candidate, map_location="cpu")
                logger.info(f"  Loaded LoRA weights from PEFT adapter: {candidate}")

        if sd:
            set_peft_model_state_dict(unwrapped, sd)
            logger.info(f"  Restored {len(sd)} LoRA tensors from checkpoint.")
        else:
            logger.error(
                f"  [FATAL] No LoRA weights found in {input_dir}. "
                f"Model will continue with randomly-initialized adapters."
            )
        models.clear()

    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)


# ============================================================
# Validation
# ============================================================

@torch.no_grad()
def log_validation(
    accelerator, transformer, vae, text_encoder, tokenizer, scheduler,
    args, global_step, weight_dtype,
):
    """Generate validation images and log to tracker."""
    logger.info("Running validation...")

    from zimage.pipeline import generate

    transformer_unwrapped = accelerator.unwrap_model(transformer)
    transformer_unwrapped.eval()
    vae.to(accelerator.device, dtype=torch.float32)
    text_encoder.to(accelerator.device, dtype=weight_dtype)

    images = []
    for prompt in args.validation_prompts:
        gen_images = generate(
            transformer=transformer_unwrapped,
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
        images.extend(gen_images)

    # Save locally
    val_dir = os.path.join(args.output_dir, f"validation-{global_step}")
    os.makedirs(val_dir, exist_ok=True)
    for i, img in enumerate(images):
        img.save(os.path.join(val_dir, f"{i:04d}.png"))
    logger.info(f"Validation images saved to {val_dir}")

    # Log to SwanLab
    import swanlab
    tracker_images = [
        swanlab.Image(img, caption=args.validation_prompts[i % len(args.validation_prompts)])
        for i, img in enumerate(images)
    ]
    accelerator.log({"validation": tracker_images}, step=global_step)

    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to("cpu")
    torch.cuda.empty_cache()

    transformer_unwrapped.train()
    return images


# ============================================================
# Argument parser
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Z-Image Base LoRA fine-tuning.")

    # Model
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to Z-Image base model directory.")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                        help="Resume from checkpoint: 'latest' or path.")

    # Data
    parser.add_argument("--train_data_dir", type=str, default="",
                        help="Root directory of training images. "
                             "Not needed if jsonl contains absolute paths.")
    parser.add_argument("--metadata_path", type=str, required=True,
                        help="Path to training jsonl metadata.")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--center_crop", action="store_true")
    parser.add_argument("--random_flip", action="store_true", default=True)
    parser.add_argument("--caption_field", type=str, default=None,
                        help="Read the prompt from this jsonl key (e.g. class_tag). "
                             "Default: auto-detect detailed_caption -> text.")
    parser.add_argument("--native_crop", action="store_true",
                        help="Crop at the image's native resolution instead of first "
                             "resizing its short side to --resolution. Use for large "
                             "source images where the resize would destroy detail.")
    parser.add_argument("--proportion_empty_prompts", type=float, default=0.0,
                        help="Fraction of prompts randomly replaced with empty string.")

    # Stratified (weighted) sampling by subcategory
    parser.add_argument("--stratified_sampling", action="store_true",
                        help="Enable weighted random sampling to rebalance subcategories.")
    parser.add_argument("--sampling_alpha", type=float, default=0.5,
                        help="Smoothing exponent. 0 = uniform (no rebalancing), "
                             "0.5 = sqrt smoothing, 1.0 = fully balanced per subcategory.")
    parser.add_argument("--sampling_min_count", type=int, default=10,
                        help="Floor for subcategory counts to avoid over-upsampling rare classes.")

    # Training
    parser.add_argument("--output_dir", type=str, default="./outputs/lora")
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train_batch_size", type=int, default=2)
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
    parser.add_argument("--lr_scheduler", type=str, default="linear",
                        choices=["linear", "cosine", "cosine_with_restarts",
                                 "polynomial", "constant", "constant_with_warmup"])
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--use_8bit_adam", action="store_true")

    # LoRA
    parser.add_argument("--lora_rank", type=int, default=32,
                        help="LoRA rank (r). Higher = more parameters.")
    parser.add_argument("--lora_alpha", type=int, default=None,
                        help="LoRA alpha. Defaults to lora_rank.")
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--lora_target_modules", type=str, nargs="+",
                        default=["to_q", "to_k", "to_v", "to_out.0", "w1", "w2", "w3"],
                        help="Target modules for LoRA.")

    # Precision / memory
    parser.add_argument("--mixed_precision", type=str, default="bf16",
                        choices=["no", "fp16", "bf16"])
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--dataloader_num_workers", type=int, default=4)

    # Logging / checkpointing
    parser.add_argument("--report_to", type=str, default="swanlab")
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--tracker_project_name", type=str, default="z_image_lora")
    parser.add_argument("--checkpointing_steps", type=int, default=10000)
    parser.add_argument("--checkpoints_total_limit", type=int, default=3)

    # Cache
    parser.add_argument("--cache_root", type=str, default=_DEFAULT_CACHE_ROOT,
                        help="Root directory for cached text embeddings.")

    # Validation
    parser.add_argument("--validation_steps", type=int, default=10000,
                        help="Run validation every N training steps.")
    parser.add_argument("--validation_prompts", type=str, nargs="+", default=[
        "A scanning electron microscope (SEM) photograph of spherical metal powder. "
        "Monochrome, high contrast, scientific realism.",
    ])
    parser.add_argument("--validation_resolution", type=int, default=1024)
    parser.add_argument("--validation_steps_inference", type=int, default=50)
    parser.add_argument("--validation_guidance_scale", type=float, default=4.0)
    parser.add_argument("--validation_negative_prompt", type=str, default=None)
    parser.add_argument("--validate_at_start", action="store_true",
                        help="Run one validation before training begins (step 0).")

    args = parser.parse_args()

    if args.lora_alpha is None:
        args.lora_alpha = args.lora_rank

    return args


# ============================================================
# Main
# ============================================================

def main(args):
    logging_dir = Path(args.output_dir) / args.logging_dir
    project_config = ProjectConfiguration(
        project_dir=args.output_dir, logging_dir=str(logging_dir)
    )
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
    # 1. Load Z-Image base model
    # ================================================================
    logger.info(f"Loading Z-Image base model from {args.model_path}")
    components = load_from_local_dir(args.model_path, device="cpu")
    transformer = components["transformer"]
    vae = components["vae"]
    text_encoder = components["text_encoder"]
    tokenizer = components["tokenizer"]
    scheduler = components["scheduler"]

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    # ================================================================
    # 2. Pre-compute text embeddings (with cache)
    # ================================================================
    prompts, names = process_metadata(args.metadata_path, caption_field=args.caption_field)

    # The cache key only gains a suffix when a caption field is named, so
    # existing caches keep their historical filenames.
    _cap_tag = f"_{args.caption_field}" if args.caption_field else ""
    text_cache_path = os.path.join(
        args.cache_root,
        f"text_embeds_{Path(args.metadata_path).stem}{_cap_tag}_{args.max_sequence_length}.pt",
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
            prompts, tokenizer, args.max_sequence_length,
            proportion_empty_prompts=args.proportion_empty_prompts,
        )
        text_encoder.to(accelerator.device, dtype=weight_dtype).eval()
        text_embeds_dict = precompute_text_embeddings(
            names, embeddings, text_encoder, accelerator.device, weight_dtype,
        )
        text_encoder.to("cpu")
        torch.cuda.empty_cache()

        if accelerator.is_main_process:
            os.makedirs(os.path.dirname(text_cache_path), exist_ok=True)
            torch.save(text_embeds_dict, text_cache_path)
            logger.info(f"Text embeddings cached → {text_cache_path}")
        accelerator.wait_for_everyone()

    gc.collect()

    # VAE stays on GPU for online encoding
    vae.to(accelerator.device, dtype=weight_dtype).eval()

    # ================================================================
    # 3. Setup LoRA on transformer
    # ================================================================
    transformer.requires_grad_(False)
    transformer.to(weight_dtype)
    transformer.to(accelerator.device)

    if args.gradient_checkpointing:
        if hasattr(transformer, "layers"):
            for layer in transformer.layers:
                layer._forward = layer.forward
                layer.forward = lambda *a, _layer=layer, **kw: \
                    torch.utils.checkpoint.checkpoint(_layer._forward, *a, use_reentrant=False, **kw)
        logger.info("Gradient checkpointing enabled.")

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        init_lora_weights="gaussian",
        target_modules=args.lora_target_modules,
    )
    lora_transformer = get_peft_model(transformer, lora_config)

    # Ensure LoRA weights are in fp32 when training with fp16
    if accelerator.mixed_precision == "fp16":
        for p in lora_transformer.parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.float32)

    lora_transformer.train()

    if accelerator.is_main_process:
        lora_transformer.print_trainable_parameters()

    params_to_optimize = [p for p in lora_transformer.parameters() if p.requires_grad]
    register_save_load_hooks(accelerator, lora_transformer)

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
        native_crop=args.native_crop,
    )
    train_dataset = TextEmbedDataset(base_dataset, text_embeds_dict)

    # ---- (Optional) stratified weighted sampler by subcategory ----
    if args.stratified_sampling:
        from collections import Counter
        subcats = extract_subcategories(names, args.train_data_dir)
        counts = Counter(subcats)
        weights = torch.tensor(
            [1.0 / (max(counts[s], args.sampling_min_count) ** args.sampling_alpha)
             for s in subcats],
            dtype=torch.double,
        )
        gen = torch.Generator().manual_seed(args.seed if args.seed is not None else 42)
        train_sampler = torch.utils.data.WeightedRandomSampler(
            weights=weights,
            num_samples=len(train_dataset),
            replacement=True,
            generator=gen,
        )
        if accelerator.is_main_process:
            top5 = counts.most_common(5)
            bot5 = counts.most_common()[-5:]
            logger.info(
                f"Stratified sampling enabled  "
                f"(alpha={args.sampling_alpha}, min_count={args.sampling_min_count})"
            )
            logger.info(f"  #subcategories  : {len(counts)}")
            logger.info(f"  top-5 subcats   : {top5}")
            logger.info(f"  bottom-5 subcats: {bot5}")
            w_np = weights.numpy()
            logger.info(
                f"  weight range    : min={w_np.min():.4g}, "
                f"max={w_np.max():.4g}, max/min={w_np.max()/w_np.min():.1f}x"
            )
        dl_shuffle = False
    else:
        train_sampler = None
        dl_shuffle = True

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        sampler=train_sampler,
        shuffle=dl_shuffle,
        collate_fn=collate_fn,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
    )

    # ================================================================
    # 6. LR Scheduler
    # ================================================================
    steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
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
    # 7. Accelerator prepare
    # ================================================================
    lora_transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        lora_transformer, optimizer, train_dataloader, lr_scheduler,
    )

    steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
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
    logger.info("***** Running LoRA fine-tuning *****")
    logger.info(f"  Dataset size    : {len(train_dataset)} samples")
    logger.info(f"  LoRA rank       : {args.lora_rank}")
    logger.info(f"  LoRA alpha      : {args.lora_alpha}")
    logger.info(f"  Batch/device    : {args.train_batch_size}")
    logger.info(f"  Total batch     : {total_batch}")
    logger.info(f"  Total steps     : {args.max_train_steps}")
    logger.info(f"  LR              : {args.learning_rate}")
    logger.info(f"  Caption field   : {args.caption_field or 'auto (detailed_caption -> text)'}")
    logger.info(f"  Crop mode       : {'native (no resize)' if args.native_crop else 'resize-then-crop'}")

    # ================================================================
    # 8. Resume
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
            # 正常路径：用 accelerator 恢复全状态（model/optimizer/scheduler/RNG）
            # 跨 GPU 数（如单卡 ckpt → 多卡 resume）时 optimizer/RNG 分片文件数可能不匹配，
            # 此时 fallback 到只恢复 LoRA 权重，optimizer 从头开始。
            try:
                accelerator.load_state(ckpt)
                accelerator.print(f"  Full state restored (model + optimizer + scheduler + RNG).")
            except Exception as e:
                accelerator.print(
                    f"  [WARN] accelerator.load_state failed: {type(e).__name__}: {e}"
                )
                accelerator.print(
                    "  [WARN] Falling back to LoRA-weights-only resume "
                    "(optimizer / LR scheduler / RNG will be re-initialized)."
                )
                lora_path = os.path.join(ckpt, "lora_weights", "lora_weights.pth")
                if not os.path.exists(lora_path):
                    raise FileNotFoundError(
                        f"Fallback resume failed: LoRA weights not found at {lora_path}"
                    )
                from peft import set_peft_model_state_dict
                sd = torch.load(lora_path, map_location="cpu")
                set_peft_model_state_dict(
                    accelerator.unwrap_model(lora_transformer), sd
                )
                # 让 LR scheduler 快进到当前 step，避免 warmup 被重置
                resumed_step = int(Path(ckpt).name.split("-")[1])
                for _ in range(resumed_step * accelerator.num_processes):
                    lr_scheduler.step()
                accelerator.print(
                    f"  LoRA weights loaded; LR scheduler fast-forwarded to step {resumed_step}."
                )

            global_step = int(Path(ckpt).name.split("-")[1])
            first_epoch = global_step // steps_per_epoch

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=global_step,
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )

    # ================================================================
    # 9. (Optional) Validate before training
    # ================================================================
    # NOTE (multi-GPU): validation only runs on rank 0, but all other ranks
    # must wait at a barrier BEFORE entering the training loop, otherwise they
    # would reach the first `accelerator.gather` and wait for rank 0 indefinitely
    # (NCCL watchdog hang). Wrap with wait_for_everyone() on both sides.
    if args.validate_at_start and global_step == 0:
        if accelerator.is_main_process:
            log_validation(
                accelerator, lora_transformer, vae, text_encoder,
                tokenizer, scheduler, args, global_step, weight_dtype,
            )
        accelerator.wait_for_everyone()

    # ================================================================
    # 10. Training loop
    # ================================================================
    for epoch in range(first_epoch, args.num_train_epochs):
        lora_transformer.train()
        train_loss = 0.0

        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(lora_transformer):
                # ---- VAE encode ----
                pixel_values = batch["pixel_values"].to(accelerator.device, dtype=weight_dtype)
                latents = vae_encode_batch(vae, pixel_values)

                # ---- Text embeddings ----
                cap_feats = [e.to(accelerator.device) for e in batch["text_embeds"]]

                bsz = latents.shape[0]
                sigma = torch.rand(bsz, device=accelerator.device)

                # ---- Sample noise ----
                if args.pyramid_noise:
                    noise = pyramid_noise_like(latents)
                else:
                    noise = torch.randn_like(latents)

                if args.noise_offset:
                    noise += args.noise_offset * torch.randn(
                        bsz, latents.shape[1], 1, 1,
                        device=latents.device, dtype=latents.dtype,
                    )

                # ---- Flow matching forward ----
                noisy_latents = add_flow_noise(latents, noise, sigma)
                target = flow_velocity_target(latents, noise)

                # Transformer expects list of [C, 1, H, W]
                x_input = list(noisy_latents.unsqueeze(2).unbind(0))
                model_pred_list, _ = lora_transformer(
                    x=x_input, t=1.0 - sigma, cap_feats=cap_feats,
                )
                model_pred = torch.stack(
                    [p.squeeze(1) for p in model_pred_list]
                ).float()

                loss = F.mse_loss(model_pred, target.float())

                # ---- Logging ----
                g = args.gradient_accumulation_steps
                avg_loss = accelerator.gather(loss.repeat(bsz)).mean().item()
                train_loss += avg_loss / g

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
                        "train_loss": train_loss,
                        "lr": lr_scheduler.get_last_lr()[0],
                    },
                    step=global_step,
                )
                train_loss = 0.0

                # Checkpoint
                # `accelerator.save_state` coordinates across ranks internally,
                # so it must be called from ALL ranks, not only rank 0. The
                # pruning / logging side-effects are gated to rank 0.
                if global_step % args.checkpointing_steps == 0:
                    if accelerator.is_main_process and args.checkpoints_total_limit is not None:
                        ckpts = sorted(
                            [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint")],
                            key=lambda x: int(x.split("-")[1]),
                        )
                        while len(ckpts) >= args.checkpoints_total_limit:
                            shutil.rmtree(os.path.join(args.output_dir, ckpts.pop(0)))
                    accelerator.wait_for_everyone()

                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    accelerator.save_state(save_path)
                    if accelerator.is_main_process:
                        logger.info(f"Checkpoint saved → {save_path}")

                # Validation
                # Only rank 0 runs generation; all other ranks must park at a
                # barrier or they'll reach the next collective and hang.
                if args.validation_steps > 0 and global_step % args.validation_steps == 0:
                    if accelerator.is_main_process:
                        log_validation(
                            accelerator, lora_transformer, vae, text_encoder,
                            tokenizer, scheduler, args, global_step, weight_dtype,
                        )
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
    # 10. Final save
    # ================================================================
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(lora_transformer, keep_fp32_wrapper=False)
        lora_dir = os.path.join(args.output_dir, "lora_weights")
        os.makedirs(lora_dir, exist_ok=True)

        # Use the same robust extractor as the save hook; the positional
        # `get_peft_model_state_dict(unwrapped, "default")` form is broken in
        # recent PEFT versions and silently writes an empty dict.
        final_sd = _extract_lora_state_dict(unwrapped)
        if not final_sd:
            logger.error(
                "[FATAL] Final save: no LoRA weights extracted! "
                "Check PEFT adapter configuration."
            )
        torch.save(final_sd, os.path.join(lora_dir, "lora_weights.pth"))

        # Also save in PEFT-native format for direct inference reuse.
        try:
            unwrapped.save_pretrained(os.path.join(args.output_dir, "lora_adapter"))
        except Exception as e:
            logger.warning(
                f"Final save_pretrained(lora_adapter) failed: "
                f"{type(e).__name__}: {e}"
            )

        logger.info(f"Final LoRA weights saved → {args.output_dir}")

    accelerator.end_training()


if __name__ == "__main__":
    args = parse_args()
    main(args)
