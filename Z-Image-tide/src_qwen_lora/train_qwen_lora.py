"""Qwen-Image LoRA fine-tuning with diffusers.

This is intentionally separate from src_lora/train_lora.py because that file is
bound to the native Z-Image loader and transformer forward API. This trainer
uses diffusers' QwenImagePipeline components and saves LoRA weights in the
native diffusers format.
"""

import argparse
import copy
import gc
import json
import logging
import math
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from diffusers import QwenImagePipeline
from diffusers.optimization import get_scheduler
from diffusers.pipelines.qwenimage.pipeline_qwenimage import calculate_shift, retrieve_timesteps
from diffusers.training_utils import (
    cast_training_params,
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)
from peft import LoraConfig, set_peft_model_state_dict
from peft.utils import get_peft_model_state_dict
from PIL import Image
from tqdm.auto import tqdm

_SRC_QWEN_LORA = os.path.abspath(os.path.dirname(__file__))
if _SRC_QWEN_LORA not in sys.path:
    sys.path.insert(0, _SRC_QWEN_LORA)

from data.dataset import (
    ImagePromptDataset,
    collate_fn,
    extract_subcategories,
    parse_caption_field_mix,
    process_metadata,
)


logger = get_logger(__name__, log_level="INFO")


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen-Image LoRA fine-tuning.")

    # Model
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)

    # Data
    parser.add_argument("--train_data_dir", type=str, default="")
    parser.add_argument("--metadata_path", type=str, required=True)
    parser.add_argument("--caption_field", type=str, default=None)
    parser.add_argument(
        "--caption_field_mix",
        type=str,
        default=None,
        help="Comma-separated field:weight spec, e.g. structural_prompt_gpt:0.65,detailed_caption:0.35.",
    )
    parser.add_argument(
        "--text_embed_cache_dir",
        type=str,
        default=None,
        help="Optional precomputed Qwen text embedding cache directory.",
    )
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--center_crop", action="store_true")
    parser.add_argument("--random_flip", action="store_true", default=True)
    parser.add_argument("--proportion_empty_prompts", type=float, default=0.0)
    parser.add_argument("--max_sequence_length", type=int, default=512)

    # Stratified sampling
    parser.add_argument("--stratified_sampling", action="store_true")
    parser.add_argument("--sampling_alpha", type=float, default=0.5)
    parser.add_argument("--sampling_min_count", type=int, default=10)

    # Training
    parser.add_argument("--output_dir", type=str, default="./outputs/qwen_lora")
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--num_train_timesteps", type=int, default=1000)
    parser.add_argument("--guidance_scale", type=float, default=None)

    # Timestep weighting
    parser.add_argument("--weighting_scheme", type=str, default="none",
                        choices=["none", "logit_normal", "mode", "sigma_sqrt", "cosmap"])
    parser.add_argument("--logit_mean", type=float, default=0.0)
    parser.add_argument("--logit_std", type=float, default=1.0)
    parser.add_argument("--mode_scale", type=float, default=1.29)

    # Optimizer
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--scale_lr", action="store_true")
    parser.add_argument("--lr_scheduler", type=str, default="constant",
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
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=None)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--lora_target_modules", type=str, nargs="+", default=[
        "to_q", "to_k", "to_v", "to_out.0",
        "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
        "img_mlp.net.0.proj", "img_mlp.net.2",
        "txt_mlp.net.0.proj", "txt_mlp.net.2",
    ])

    # Precision / memory
    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--enable_vae_tiling", action="store_true")
    parser.add_argument("--enable_vae_slicing", action="store_true")
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument(
        "--ddp_find_unused_parameters",
        action="store_true",
        help="Enable DDP unused-parameter detection for Qwen blocks whose LoRA params may be skipped.",
    )
    parser.add_argument(
        "--freeze_final_text_lora",
        action="store_true",
        help="Freeze final-block text-stream LoRA params that cannot affect the image loss.",
    )

    # Logging / checkpointing
    parser.add_argument("--report_to", type=str, default="swanlab")
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--tracker_project_name", type=str, default="qwen_image_lora")
    parser.add_argument("--checkpointing_steps", type=int, default=1000)
    parser.add_argument("--checkpoints_total_limit", type=int, default=3)

    # Validation
    parser.add_argument("--validation_steps", type=int, default=1000)
    parser.add_argument("--validation_prompts", type=str, nargs="+", default=[
        "A scanning electron microscope (SEM) photograph of spherical metal powder. "
        "Monochrome, high contrast, scientific realism.",
    ])
    parser.add_argument("--validation_negative_prompt", type=str, default=" ")
    parser.add_argument("--validation_resolution", type=int, default=512)
    parser.add_argument("--validation_steps_inference", type=int, default=50)
    parser.add_argument("--validation_true_cfg_scale", type=float, default=4.0)
    parser.add_argument("--validate_at_start", action="store_true")

    args = parser.parse_args()
    if args.lora_alpha is None:
        args.lora_alpha = args.lora_rank
    return args


def unwrap_model(accelerator: Accelerator, model):
    model = accelerator.unwrap_model(model)
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def encode_images(vae, pixel_values: torch.Tensor) -> torch.Tensor:
    """Encode normalized BCHW images to Qwen VAE latents in BC1HW layout."""
    video_pixels = pixel_values.unsqueeze(2)
    latents = vae.encode(video_pixels).latent_dist.sample()
    latents_mean = torch.tensor(vae.config.latents_mean, device=latents.device, dtype=latents.dtype)
    latents_mean = latents_mean.view(1, vae.config.z_dim, 1, 1, 1)
    latents_std = torch.tensor(vae.config.latents_std, device=latents.device, dtype=latents.dtype)
    latents_std = latents_std.view(1, vae.config.z_dim, 1, 1, 1)
    return (latents - latents_mean) / latents_std


def prepare_timestep_schedule(noise_scheduler, image_seq_len: int, args, device):
    mu = calculate_shift(
        image_seq_len,
        noise_scheduler.config.get("base_image_seq_len", 256),
        noise_scheduler.config.get("max_image_seq_len", 4096),
        noise_scheduler.config.get("base_shift", 0.5),
        noise_scheduler.config.get("max_shift", 1.15),
    )
    sigmas = torch.linspace(1.0, 1.0 / args.num_train_timesteps, args.num_train_timesteps).cpu().numpy()
    noise_scheduler.set_timesteps(sigmas=sigmas, device=device, mu=mu)


def get_sigmas(noise_scheduler, indices: torch.Tensor, n_dim: int, dtype: torch.dtype, device):
    sigmas = noise_scheduler.sigmas.to(device=device, dtype=dtype)[indices]
    while sigmas.ndim < n_dim:
        sigmas = sigmas.unsqueeze(-1)
    return sigmas


def save_lora(transformer, output_dir: str, safe_serialization: bool = True):
    lora_state = get_peft_model_state_dict(transformer)
    QwenImagePipeline.save_lora_weights(
        save_directory=output_dir,
        transformer_lora_layers=lora_state,
        safe_serialization=safe_serialization,
    )
    return lora_state


def freeze_final_text_lora(transformer) -> list[str]:
    """The last Qwen block returns only image tokens, so its final text updates are loss-disconnected."""
    num_blocks = len(transformer.transformer_blocks)
    final_prefix = f"transformer_blocks.{num_blocks - 1}."
    unused_fragments = (
        ".attn.add_q_proj.",
        ".attn.to_add_out.",
        ".txt_mlp.",
    )
    frozen = []
    for name, param in transformer.named_parameters():
        if name.startswith(final_prefix) and any(fragment in name for fragment in unused_fragments):
            if param.requires_grad:
                param.requires_grad_(False)
                frozen.append(name)
    return frozen


def register_save_load_hooks(accelerator: Accelerator, transformer):
    def save_model_hook(models, weights, output_dir):
        if accelerator.is_main_process:
            unwrapped = unwrap_model(accelerator, transformer)
            lora_state = save_lora(unwrapped, output_dir)
            total_params = sum(v.numel() for v in lora_state.values())
            logger.info(
                f"Saved Qwen-Image LoRA checkpoint: {len(lora_state)} tensors, {total_params:,} params"
            )
        weights.clear()

    def load_model_hook(models, input_dir):
        unwrapped = unwrap_model(accelerator, transformer)
        lora_state = QwenImagePipeline.lora_state_dict(input_dir)
        transformer_state = {
            k.replace("transformer.", "", 1): v
            for k, v in lora_state.items()
            if k.startswith("transformer.")
        }
        if not transformer_state:
            transformer_state = lora_state
        incompatible = set_peft_model_state_dict(unwrapped, transformer_state, adapter_name="default")
        if getattr(incompatible, "unexpected_keys", None):
            logger.warning(f"Unexpected LoRA keys while loading: {incompatible.unexpected_keys}")
        logger.info(f"Loaded {len(transformer_state)} LoRA tensors from {input_dir}")
        models.clear()

    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)


def torch_load_cpu(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def crop_cached_prompt_embedding(payload: dict, field: str) -> tuple[str, torch.Tensor, torch.Tensor]:
    embeds = payload["prompt_embeds"]
    masks = payload["prompt_embeds_mask"]
    if field not in embeds:
        field = next(iter(embeds.keys()))

    prompt_embeds = embeds[field]
    prompt_embeds_mask = masks[field].to(torch.bool)
    valid_len = int(prompt_embeds_mask.sum().item())
    if valid_len > 0:
        prompt_embeds = prompt_embeds[:valid_len]
        prompt_embeds_mask = prompt_embeds_mask[:valid_len]
    prompt = payload.get("prompts", {}).get(field, "")
    return prompt, prompt_embeds, prompt_embeds_mask


def load_cache_index(cache_dir: str) -> list[dict]:
    index_path = Path(cache_dir).expanduser() / "index.jsonl"
    with index_path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_image_grid(images: list[Image.Image]) -> Image.Image:
    if not images:
        raise ValueError("No validation images to concatenate.")
    images = [img.convert("RGB") for img in images]
    width = max(img.width for img in images)
    height = max(img.height for img in images)
    grid = Image.new("RGB", (width * len(images), height), color="white")
    for idx, image in enumerate(images):
        grid.paste(image, (idx * width, 0))
    return grid


def generate_cached_validation_image(
    pipe: QwenImagePipeline,
    prompt_embeds: torch.Tensor,
    prompt_embeds_mask: torch.Tensor,
    negative_prompt_embeds: torch.Tensor,
    negative_prompt_embeds_mask: torch.Tensor,
    args,
    generator: torch.Generator,
) -> Image.Image:
    device = prompt_embeds.device
    transformer = pipe.transformer
    height = args.validation_resolution
    width = args.validation_resolution
    batch_size = prompt_embeds.shape[0]
    num_channels_latents = transformer.config.in_channels // 4

    latents = pipe.prepare_latents(
        batch_size,
        num_channels_latents,
        height,
        width,
        prompt_embeds.dtype,
        device,
        generator,
        latents=None,
    )
    img_shapes = [[(1, height // pipe.vae_scale_factor // 2, width // pipe.vae_scale_factor // 2)]] * batch_size

    sigmas = np.linspace(1.0, 1 / args.validation_steps_inference, args.validation_steps_inference)
    image_seq_len = latents.shape[1]
    mu = calculate_shift(
        image_seq_len,
        pipe.scheduler.config.get("base_image_seq_len", 256),
        pipe.scheduler.config.get("max_image_seq_len", 4096),
        pipe.scheduler.config.get("base_shift", 0.5),
        pipe.scheduler.config.get("max_shift", 1.15),
    )
    timesteps, _ = retrieve_timesteps(
        pipe.scheduler,
        args.validation_steps_inference,
        device,
        sigmas=sigmas,
        mu=mu,
    )

    guidance = None
    if transformer.config.guidance_embeds:
        if args.guidance_scale is None:
            raise ValueError("--guidance_scale is required for guidance-distilled Qwen-Image models.")
        guidance = torch.full([batch_size], args.guidance_scale, device=device, dtype=torch.float32)

    do_true_cfg = args.validation_true_cfg_scale > 1
    pipe.scheduler.set_begin_index(0)
    progress_iter = tqdm(
        timesteps,
        total=len(timesteps),
        desc="Validation",
        disable=not torch.distributed.is_available()
        or (torch.distributed.is_initialized() and torch.distributed.get_rank() != 0),
        leave=False,
    )
    for t in progress_iter:
        timestep = t.expand(latents.shape[0]).to(latents.dtype)
        with transformer.cache_context("cond"):
            noise_pred = transformer(
                hidden_states=latents,
                timestep=timestep / 1000,
                guidance=guidance,
                encoder_hidden_states_mask=prompt_embeds_mask,
                encoder_hidden_states=prompt_embeds,
                img_shapes=img_shapes,
                attention_kwargs={},
                return_dict=False,
            )[0]

        if do_true_cfg:
            with transformer.cache_context("uncond"):
                neg_noise_pred = transformer(
                    hidden_states=latents,
                    timestep=timestep / 1000,
                    guidance=guidance,
                    encoder_hidden_states_mask=negative_prompt_embeds_mask,
                    encoder_hidden_states=negative_prompt_embeds,
                    img_shapes=img_shapes,
                    attention_kwargs={},
                    return_dict=False,
                )[0]
            comb_pred = neg_noise_pred + args.validation_true_cfg_scale * (noise_pred - neg_noise_pred)
            cond_norm = torch.norm(noise_pred, dim=-1, keepdim=True)
            noise_norm = torch.norm(comb_pred, dim=-1, keepdim=True)
            noise_pred = comb_pred * (cond_norm / noise_norm)

        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    latents = pipe._unpack_latents(latents, height, width, pipe.vae_scale_factor)
    latents = latents.to(pipe.vae.dtype)
    latents_mean = (
        torch.tensor(pipe.vae.config.latents_mean)
        .view(1, pipe.vae.config.z_dim, 1, 1, 1)
        .to(latents.device, latents.dtype)
    )
    latents_std = 1.0 / torch.tensor(pipe.vae.config.latents_std).view(1, pipe.vae.config.z_dim, 1, 1, 1).to(
        latents.device, latents.dtype
    )
    latents = latents / latents_std + latents_mean
    image = pipe.vae.decode(latents, return_dict=False)[0][:, :, 0]
    return pipe.image_processor.postprocess(image, output_type="pil")[0]


@torch.no_grad()
def log_validation(accelerator, pipe, transformer, args, global_step, weight_dtype):
    logger.info("Running validation...")
    unwrapped_transformer = unwrap_model(accelerator, transformer)
    unwrapped_transformer.eval()
    pipe.transformer = unwrapped_transformer
    pipe.vae.to(accelerator.device, dtype=weight_dtype)

    val_dir = os.path.join(args.output_dir, f"validation-{global_step}")
    os.makedirs(val_dir, exist_ok=True)

    if args.text_embed_cache_dir:
        if accelerator.is_main_process:
            cache_entries = load_cache_index(args.text_embed_cache_dir)
            rng = random.Random((args.seed or 42) + global_step)
            assignments = []
            for rank in range(accelerator.num_processes):
                entry = rng.choice(cache_entries)
                field = rng.choice(entry["fields"])
                assignments.append({
                    "rank": rank,
                    "cache_path": entry.get(
                        "cache_path",
                        str(Path(args.text_embed_cache_dir).expanduser() / entry["cache_relpath"]),
                    ),
                    "field": field,
                    "sample_key": entry.get("sample_key", ""),
                })
            with open(os.path.join(val_dir, "assignments.json"), "w", encoding="utf-8") as f:
                json.dump(assignments, f, ensure_ascii=False, indent=2)

        accelerator.wait_for_everyone()
        with open(os.path.join(val_dir, "assignments.json"), "r", encoding="utf-8") as f:
            assignments = json.load(f)
        assignment = assignments[accelerator.process_index]
        payload = torch_load_cpu(assignment["cache_path"])
        prompt, prompt_embeds, prompt_embeds_mask = crop_cached_prompt_embedding(payload, assignment["field"])

        prompt_embeds = prompt_embeds.unsqueeze(0).to(accelerator.device, dtype=weight_dtype)
        prompt_embeds_mask = prompt_embeds_mask.unsqueeze(0).to(accelerator.device)
        negative_prompt_embeds = torch.zeros(
            (1, 1, prompt_embeds.shape[-1]),
            device=accelerator.device,
            dtype=weight_dtype,
        )
        negative_prompt_embeds_mask = torch.zeros((1, 1), device=accelerator.device, dtype=torch.bool)

        generated = generate_cached_validation_image(
            pipe=pipe,
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            negative_prompt_embeds=negative_prompt_embeds,
            negative_prompt_embeds_mask=negative_prompt_embeds_mask,
            args=args,
            generator=torch.Generator(device=accelerator.device).manual_seed(
                (args.seed or 42) + global_step + accelerator.process_index
            ),
        )

        image_path = os.path.join(val_dir, f"rank{accelerator.process_index:02d}.png")
        meta_path = os.path.join(val_dir, f"rank{accelerator.process_index:02d}.json")
        generated.save(image_path)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "rank": accelerator.process_index,
                    "field": assignment["field"],
                    "sample_key": assignment["sample_key"],
                    "prompt": prompt,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            images = [Image.open(os.path.join(val_dir, f"rank{rank:02d}.png")).convert("RGB") for rank in range(accelerator.num_processes)]
            metas = []
            for rank in range(accelerator.num_processes):
                with open(os.path.join(val_dir, f"rank{rank:02d}.json"), "r", encoding="utf-8") as f:
                    metas.append(json.load(f))
            grid = make_image_grid(images)
            grid_path = os.path.join(val_dir, "grid.png")
            grid.save(grid_path)
            logger.info(f"Validation images saved to {val_dir}")

            try:
                import swanlab

                caption = " | ".join(
                    f"rank{meta['rank']}:{meta['field']}:{meta['prompt'][:120]}" for meta in metas
                )
                accelerator.log({"validation": [swanlab.Image(grid, caption=caption)]}, step=global_step)
            except Exception as e:
                logger.warning(f"Validation tracker logging skipped: {type(e).__name__}: {e}")

        unwrapped_transformer.train()
        torch.cuda.empty_cache()
        return

    pipe.text_encoder.to(accelerator.device, dtype=weight_dtype)
    images = []
    for prompt in args.validation_prompts:
        generated = pipe(
            prompt=prompt,
            negative_prompt=args.validation_negative_prompt,
            width=args.validation_resolution,
            height=args.validation_resolution,
            num_inference_steps=args.validation_steps_inference,
            true_cfg_scale=args.validation_true_cfg_scale,
            generator=torch.Generator(device=accelerator.device).manual_seed(args.seed or 42),
            max_sequence_length=args.max_sequence_length,
        ).images
        images.extend(generated)

    for i, image in enumerate(images):
        image.save(os.path.join(val_dir, f"{i:04d}.png"))
    logger.info(f"Validation images saved to {val_dir}")

    try:
        import swanlab

        tracker_images = [
            swanlab.Image(img, caption=args.validation_prompts[i % len(args.validation_prompts)])
            for i, img in enumerate(images)
        ]
        accelerator.log({"validation": tracker_images}, step=global_step)
    except Exception as e:
        logger.warning(f"Validation tracker logging skipped: {type(e).__name__}: {e}")

    unwrapped_transformer.train()
    if args.text_embed_cache_dir:
        pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()


def main(args):
    logging_dir = Path(args.output_dir) / args.logging_dir
    project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=str(logging_dir))
    kwargs_handlers = []
    if args.ddp_find_unused_parameters:
        kwargs_handlers.append(DistributedDataParallelKwargs(find_unused_parameters=True))
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=project_config,
        kwargs_handlers=kwargs_handlers,
    )

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)

    if args.seed is not None:
        set_seed(args.seed)
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    weight_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(
        accelerator.mixed_precision, torch.float32
    )

    logger.info(f"Loading Qwen-Image pipeline from {args.model_path}")
    pipe = QwenImagePipeline.from_pretrained(
        args.model_path,
        revision=args.revision,
        torch_dtype=weight_dtype,
    )
    transformer = pipe.transformer
    vae = pipe.vae
    text_encoder = pipe.text_encoder
    noise_scheduler = copy.deepcopy(pipe.scheduler)

    transformer.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    if args.enable_vae_tiling:
        vae.enable_tiling()
    if args.enable_vae_slicing:
        vae.enable_slicing()

    vae.to(accelerator.device, dtype=weight_dtype).eval()
    if args.text_embed_cache_dir:
        text_encoder.eval()
        logger.info(f"Using cached text embeddings from {args.text_embed_cache_dir}")
    else:
        text_encoder.to(accelerator.device, dtype=weight_dtype).eval()
    transformer.to(accelerator.device, dtype=weight_dtype)

    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
        logger.info("Gradient checkpointing enabled.")

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        init_lora_weights="gaussian",
        target_modules=args.lora_target_modules,
    )
    transformer.add_adapter(lora_config)
    cast_training_params([transformer], dtype=torch.float32)
    if args.freeze_final_text_lora:
        frozen_final_text_lora = freeze_final_text_lora(transformer)
        logger.info(
            "Frozen final-block text-stream LoRA params that do not affect image loss: "
            f"{len(frozen_final_text_lora)} tensors"
        )
        if accelerator.is_main_process:
            for name in frozen_final_text_lora[:12]:
                logger.info(f"  frozen: {name}")
    transformer.train()

    params_to_optimize = [p for p in transformer.parameters() if p.requires_grad]
    if accelerator.is_main_process:
        trainable = sum(p.numel() for p in params_to_optimize)
        total = sum(p.numel() for p in transformer.parameters())
        logger.info(f"Trainable LoRA params: {trainable:,} / {total:,} ({100 * trainable / total:.4f}%)")
    register_save_load_hooks(accelerator, transformer)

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

    prompts, names = process_metadata(args.metadata_path, args.caption_field)
    caption_field_mix = parse_caption_field_mix(args.caption_field_mix)
    train_dataset = ImagePromptDataset(
        data_root=args.train_data_dir,
        metadata_path=args.metadata_path,
        resolution=args.resolution,
        caption_field=args.caption_field,
        caption_field_mix=args.caption_field_mix,
        text_embed_cache_dir=args.text_embed_cache_dir,
        center_crop=args.center_crop,
        random_flip=args.random_flip,
        proportion_empty_prompts=args.proportion_empty_prompts,
    )
    if accelerator.is_main_process and caption_field_mix:
        logger.info(f"Caption field mix enabled: {caption_field_mix}")

    if args.stratified_sampling:
        subcats = extract_subcategories(names, args.train_data_dir)
        counts = Counter(subcats)
        weights = torch.tensor(
            [1.0 / (max(counts[s], args.sampling_min_count) ** args.sampling_alpha) for s in subcats],
            dtype=torch.double,
        )
        generator = torch.Generator().manual_seed(args.seed if args.seed is not None else 42)
        train_sampler = torch.utils.data.WeightedRandomSampler(
            weights=weights,
            num_samples=len(train_dataset),
            replacement=True,
            generator=generator,
        )
        dl_shuffle = False
        if accelerator.is_main_process:
            logger.info(
                f"Stratified sampling enabled: {len(counts)} subcategories, "
                f"alpha={args.sampling_alpha}, min_count={args.sampling_min_count}"
            )
            logger.info(f"top-5 subcats: {counts.most_common(5)}")
    else:
        train_sampler = None
        dl_shuffle = True

    dataloader_kwargs = {
        "batch_size": args.train_batch_size,
        "num_workers": args.dataloader_num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if args.dataloader_num_workers > 0:
        dataloader_kwargs.update({
            "persistent_workers": True,
            "prefetch_factor": 2,
        })

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        sampler=train_sampler,
        shuffle=dl_shuffle,
        collate_fn=collate_fn,
        **dataloader_kwargs,
    )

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

    transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, train_dataloader, lr_scheduler
    )

    steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / steps_per_epoch)

    if accelerator.is_main_process:
        accelerator.init_trackers(
            project_name=args.tracker_project_name,
            config=vars(args),
            init_kwargs={"swanlab": {"experiment_name": args.experiment_name or args.tracker_project_name}},
        )

    total_batch = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    logger.info("***** Running Qwen-Image LoRA fine-tuning *****")
    logger.info(f"  Dataset size    : {len(train_dataset)} samples")
    logger.info(f"  Prompt records  : {len(prompts)}")
    logger.info(f"  Text cache      : {args.text_embed_cache_dir or '<disabled>'}")
    logger.info(f"  LoRA rank/alpha : {args.lora_rank}/{args.lora_alpha}")
    logger.info(f"  Batch/device    : {args.train_batch_size}")
    logger.info(f"  Total batch     : {total_batch}")
    logger.info(f"  Total steps     : {args.max_train_steps}")
    logger.info(f"  LR              : {args.learning_rate}")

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
            accelerator.load_state(ckpt)
            global_step = int(Path(ckpt).name.split("-")[1])
            first_epoch = global_step // steps_per_epoch

    progress_bar = tqdm(
        range(args.max_train_steps),
        initial=global_step,
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )

    if args.validate_at_start and global_step == 0:
        if args.text_embed_cache_dir:
            log_validation(accelerator, pipe, transformer, args, global_step, weight_dtype)
        elif accelerator.is_main_process:
            log_validation(accelerator, pipe, transformer, args, global_step, weight_dtype)
        accelerator.wait_for_everyone()

    schedule_ready = False
    for epoch in range(first_epoch, args.num_train_epochs):
        transformer.train()
        train_loss = 0.0

        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(transformer):
                pixel_values = batch["pixel_values"].to(
                    accelerator.device, dtype=weight_dtype, non_blocking=True
                )
                with torch.no_grad():
                    model_input = encode_images(vae, pixel_values).to(dtype=weight_dtype)
                    if "prompt_embeds" in batch:
                        prompt_embeds = batch["prompt_embeds"].to(
                            accelerator.device, dtype=weight_dtype, non_blocking=True
                        )
                        prompt_embeds_mask = batch["prompt_embeds_mask"].to(
                            accelerator.device, non_blocking=True
                        )
                    else:
                        prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
                            batch["prompts"],
                            device=accelerator.device,
                            max_sequence_length=args.max_sequence_length,
                        )

                bsz, channels, _, height, width = model_input.shape
                packed_model_input = QwenImagePipeline._pack_latents(
                    model_input.contiguous(), bsz, channels, height, width
                )

                if not schedule_ready:
                    prepare_timestep_schedule(noise_scheduler, packed_model_input.shape[1], args, accelerator.device)
                    schedule_ready = True

                noise = torch.randn_like(model_input)
                u = compute_density_for_timestep_sampling(
                    weighting_scheme=args.weighting_scheme,
                    batch_size=bsz,
                    logit_mean=args.logit_mean,
                    logit_std=args.logit_std,
                    mode_scale=args.mode_scale,
                    device=accelerator.device,
                )
                indices = (u * len(noise_scheduler.timesteps)).long().clamp(max=len(noise_scheduler.timesteps) - 1)
                timesteps = noise_scheduler.timesteps.to(accelerator.device)[indices]
                sigmas = get_sigmas(noise_scheduler, indices, model_input.ndim, model_input.dtype, accelerator.device)

                noisy_model_input = (1.0 - sigmas) * model_input + sigmas * noise
                packed_noisy_model_input = QwenImagePipeline._pack_latents(
                    noisy_model_input.contiguous(), bsz, channels, height, width
                )

                target = noise - model_input
                packed_target = QwenImagePipeline._pack_latents(
                    target.contiguous(), bsz, channels, height, width
                )

                guidance = None
                if unwrap_model(accelerator, transformer).config.guidance_embeds:
                    if args.guidance_scale is None:
                        raise ValueError("--guidance_scale is required for guidance-distilled Qwen-Image models.")
                    guidance = torch.full([bsz], args.guidance_scale, device=accelerator.device, dtype=torch.float32)

                img_shapes = [[(1, height // 2, width // 2)]] * bsz
                model_pred = transformer(
                    hidden_states=packed_noisy_model_input,
                    timestep=timesteps.to(packed_noisy_model_input.dtype) / 1000,
                    guidance=guidance,
                    encoder_hidden_states=prompt_embeds,
                    encoder_hidden_states_mask=prompt_embeds_mask,
                    img_shapes=img_shapes,
                    return_dict=False,
                )[0]

                weighting = compute_loss_weighting_for_sd3(
                    weighting_scheme=args.weighting_scheme,
                    sigmas=get_sigmas(noise_scheduler, indices, model_pred.ndim, model_pred.dtype, accelerator.device),
                )
                loss = torch.mean(
                    (weighting.float() * (model_pred.float() - packed_target.float()) ** 2).reshape(bsz, -1),
                    dim=1,
                ).mean()

                avg_loss = accelerator.gather(loss.repeat(bsz)).mean().item()
                train_loss += avg_loss / args.gradient_accumulation_steps

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(params_to_optimize, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                accelerator.log({"train_loss": train_loss, "lr": lr_scheduler.get_last_lr()[0]}, step=global_step)
                train_loss = 0.0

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
                        logger.info(f"Checkpoint saved -> {save_path}")

                if args.validation_steps > 0 and global_step % args.validation_steps == 0:
                    if args.text_embed_cache_dir:
                        log_validation(accelerator, pipe, transformer, args, global_step, weight_dtype)
                    elif accelerator.is_main_process:
                        log_validation(accelerator, pipe, transformer, args, global_step, weight_dtype)
                    accelerator.wait_for_everyone()

            progress_bar.set_postfix({
                "loss": f"{loss.detach().item():.4f}",
                "lr": f"{lr_scheduler.get_last_lr()[0]:.2e}",
            })

            if global_step >= args.max_train_steps:
                break
        if global_step >= args.max_train_steps:
            break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = unwrap_model(accelerator, transformer).to(torch.float32)
        lora_state = save_lora(unwrapped, args.output_dir)
        logger.info(f"Final Qwen-Image LoRA saved -> {args.output_dir} ({len(lora_state)} tensors)")

    accelerator.end_training()
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main(parse_args())
