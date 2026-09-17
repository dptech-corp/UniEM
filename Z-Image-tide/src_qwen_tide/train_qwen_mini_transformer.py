"""Full fine-tuning for a Qwen-Image mini transformer initialized from a trained LoRA.

Pipeline:
  1. Load the Qwen-Image pipeline.
  2. Merge the pretrained LoRA into the full transformer.
  3. Copy the requested full-model layers into a QwenMiniTransformer.
  4. Full-finetune the mini model on image reconstruction.

The final artifact is ``mini_transformer.pth`` which can be consumed by
``src_qwen_tide/train_qwen_tide.py`` as a warm-started depth/mask branch.
"""

import argparse
import copy
import gc
import json
import logging
import math
import os
import shutil
import sys
from pathlib import Path

import torch
from tqdm.auto import tqdm

import accelerate
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from diffusers import QwenImagePipeline
from diffusers.optimization import get_scheduler
from diffusers.pipelines.qwenimage.pipeline_qwenimage import calculate_shift
from diffusers.training_utils import (
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)
from packaging import version

_SRC_QWEN_TIDE = os.path.abspath(os.path.dirname(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SRC_QWEN_TIDE, ".."))
for _path in (_SRC_QWEN_TIDE, _PROJECT_ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from pipeline.qwen_mini_transformer import QwenMiniTransformer
from pipeline.qwen_tide_transformer import QWEN_TIDE_TARGET_IDS
from src_qwen_lora.data.dataset import (
    ImagePromptDataset,
    collate_fn,
    extract_subcategories,
    process_metadata,
)

logger = get_logger(__name__, log_level="INFO")


# ============================================================
# Helpers
# ============================================================

def encode_images(vae, pixel_values: torch.Tensor) -> torch.Tensor:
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
    with open(os.path.join(output_dir, "mini_transformer_config.json"), "w", encoding="utf-8") as f:
        json.dump(_mini_metadata(args), f, indent=2, ensure_ascii=False)


def _resolve_saved_mini_transformer(path: str) -> Path:
    root = Path(path)
    if root.is_file():
        return root
    candidates = [
        root / "mini_transformer.pth",
        root / "mini_transformer" / "mini_transformer.pth",
    ]
    for c in candidates:
        if c.exists():
            return c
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
def log_validation(accelerator, pipe, mini_transformer, args, global_step, weight_dtype):
    logger.info("Running validation...")
    unwrapped = accelerator.unwrap_model(mini_transformer)
    unwrapped.eval()

    orig_transformer = pipe.transformer
    pipe.transformer = unwrapped
    pipe.vae.to(accelerator.device, dtype=weight_dtype)
    pipe.text_encoder.to(accelerator.device, dtype=weight_dtype)

    val_dir = os.path.join(args.output_dir, f"validation-{global_step}")
    os.makedirs(val_dir, exist_ok=True)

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

    pipe.transformer = orig_transformer
    unwrapped.train()
    torch.cuda.empty_cache()


# ============================================================
# Args
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Full fine-tuning for a Qwen-Image mini transformer initialized from a trained LoRA."
    )

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--pretrained_lora_path", type=str, required=True)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--revision", type=str, default=None)

    parser.add_argument("--num_mini_layers", type=int, default=10)
    parser.add_argument(
        "--mini_target_layer_ids", type=int, nargs="+", default=None,
        help="Full-model layer ids copied into the mini transformer. "
             "Defaults to QWEN_TIDE_TARGET_IDS.",
    )

    parser.add_argument("--train_data_dir", type=str, default="")
    parser.add_argument("--metadata_path", type=str, required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--center_crop", action="store_true")
    parser.add_argument("--random_flip", action="store_true", default=True)
    parser.add_argument("--caption_field", type=str, default=None)
    parser.add_argument("--caption_field_mix", type=str, default=None)
    parser.add_argument("--text_embed_cache_dir", type=str, default=None)
    parser.add_argument("--proportion_empty_prompts", type=float, default=0.0)

    parser.add_argument("--stratified_sampling", action="store_true")
    parser.add_argument("--sampling_alpha", type=float, default=0.5)
    parser.add_argument("--sampling_min_count", type=int, default=10)

    parser.add_argument("--output_dir", type=str, default="./outputs/qwen_mini_transformer")
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--max_train_steps", type=int, default=60000)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--num_train_timesteps", type=int, default=1000)

    parser.add_argument("--weighting_scheme", type=str, default="none",
                        choices=["none", "logit_normal", "mode", "sigma_sqrt", "cosmap"])
    parser.add_argument("--logit_mean", type=float, default=0.0)
    parser.add_argument("--logit_std", type=float, default=1.0)
    parser.add_argument("--mode_scale", type=float, default=1.29)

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

    parser.add_argument("--mixed_precision", type=str, default="bf16",
                        choices=["no", "fp16", "bf16"])
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--enable_vae_tiling", action="store_true")
    parser.add_argument("--enable_vae_slicing", action="store_true")
    parser.add_argument("--dataloader_num_workers", type=int, default=4)

    parser.add_argument("--report_to", type=str, default="swanlab")
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--tracker_project_name", type=str, default="qwen_image_mini")
    parser.add_argument("--checkpointing_steps", type=int, default=10000)
    parser.add_argument("--checkpoints_total_limit", type=int, default=3)

    parser.add_argument("--validation_steps", type=int, default=10000)
    parser.add_argument("--validation_prompts", type=str, nargs="+", default=[
        "A scanning electron microscope (SEM) photograph of spherical metal powder. "
        "Monochrome, high contrast, scientific realism.",
    ])
    parser.add_argument("--validation_resolution", type=int, default=512)
    parser.add_argument("--validation_steps_inference", type=int, default=50)
    parser.add_argument("--validation_true_cfg_scale", type=float, default=4.0)
    parser.add_argument("--validation_negative_prompt", type=str, default=None)
    parser.add_argument("--validate_at_start", action="store_true")
    parser.add_argument("--guidance_scale", type=float, default=None)

    args = parser.parse_args()

    if args.mini_target_layer_ids is None:
        args.mini_target_layer_ids = list(QWEN_TIDE_TARGET_IDS)
        args.num_mini_layers = len(args.mini_target_layer_ids)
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
    project_config = ProjectConfiguration(
        project_dir=args.output_dir, logging_dir=str(logging_dir)
    )
    ddp_kwargs = DistributedDataParallelKwargs(gradient_as_bucket_view=True)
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
    # 1. Load Qwen-Image pipeline + merge LoRA
    # ================================================================
    logger.info(f"Loading Qwen-Image pipeline from {args.model_path}")
    pipe = QwenImagePipeline.from_pretrained(
        args.model_path, revision=args.revision, torch_dtype=weight_dtype,
    )
    transformer = pipe.transformer
    vae = pipe.vae
    text_encoder = pipe.text_encoder
    noise_scheduler = copy.deepcopy(pipe.scheduler)

    if max(args.mini_target_layer_ids) >= len(transformer.transformer_blocks):
        raise ValueError(
            f"mini_target_layer_ids {args.mini_target_layer_ids} exceed transformer depth "
            f"{len(transformer.transformer_blocks)}"
        )

    try:
        logger.info(f"Loading and fusing pretrained LoRA from {args.pretrained_lora_path}")
        pipe.load_lora_weights(args.pretrained_lora_path)
        pipe.fuse_lora(lora_scale=1.0)
        pipe.unload_lora_weights()
        logger.info("LoRA merged into the full transformer.")
    except (OSError, FileNotFoundError) as exc:
        logger.warning(
            f"No usable pretrained LoRA found at {args.pretrained_lora_path}; "
            f"using base weights. Error: {exc}"
        )

    # ================================================================
    # 2. Build mini transformer from LoRA-merged full model
    # ================================================================
    logger.info(f"Initializing mini transformer from layers {args.mini_target_layer_ids}")
    mini_transformer = QwenMiniTransformer.from_full_model(
        transformer, args.mini_target_layer_ids,
    )
    mini_transformer.config = copy.deepcopy(transformer.config)
    mini_transformer.requires_grad_(True)

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    transformer.requires_grad_(False)
    del transformer
    pipe.transformer = None
    gc.collect()
    torch.cuda.empty_cache()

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

    # ================================================================
    # 3. Prepare mini transformer for training
    # ================================================================
    mini_transformer.to(weight_dtype)
    mini_transformer.to(accelerator.device)

    if args.gradient_checkpointing:
        mini_transformer.enable_gradient_checkpointing()
        for block in mini_transformer.transformer_blocks:
            block._forward = block.forward
            block.forward = lambda *a, _b=block, **kw: torch.utils.checkpoint.checkpoint(
                _b._forward, *a, use_reentrant=False, **kw
            )
        logger.info("Gradient checkpointing enabled.")

    if accelerator.mixed_precision == "fp16":
        for p in mini_transformer.parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.float32)

    mini_transformer.train()
    params_to_optimize = [p for p in mini_transformer.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in mini_transformer.parameters())
    trainable_params = sum(p.numel() for p in params_to_optimize)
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
    prompts, names = process_metadata(args.metadata_path, args.caption_field)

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

    if args.stratified_sampling:
        from collections import Counter

        subcats = extract_subcategories(names, args.train_data_dir)
        counts = Counter(subcats)
        weights = torch.tensor(
            [
                1.0 / (max(counts[s], args.sampling_min_count) ** args.sampling_alpha)
                for s in subcats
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
        dl_shuffle = False
        if accelerator.is_main_process:
            logger.info(
                f"Stratified sampling enabled: {len(counts)} subcategories, "
                f"alpha={args.sampling_alpha}, min_count={args.sampling_min_count}"
            )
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
        mini_transformer, optimizer, train_dataloader, lr_scheduler,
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
                    "experiment_name": args.experiment_name or args.tracker_project_name,
                }
            },
        )

    total_batch = (
        args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    )
    logger.info("***** Running Qwen-Image mini-transformer full fine-tuning *****")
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
        ckpt = args.resume_from_checkpoint
        if ckpt == "latest":
            dirs = sorted(
                [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")],
                key=lambda x: int(x.split("-")[1]),
            )
            ckpt = os.path.join(args.output_dir, dirs[-1]) if dirs else None

        if ckpt:
            accelerator.print(f"Resuming from {ckpt}")
            try:
                accelerator.load_state(ckpt)
                accelerator.print("  Full state restored (model + optimizer + scheduler + RNG).")
            except Exception as exc:
                accelerator.print(
                    f"  [WARN] accelerator.load_state failed: {type(exc).__name__}: {exc}"
                )
                accelerator.print(
                    "  [WARN] Falling back to mini-transformer-weights-only resume "
                    "(optimizer / LR scheduler / RNG will be re-initialized)."
                )
                weight_file = _resolve_saved_mini_transformer(ckpt)
                state_dict = torch.load(weight_file, map_location="cpu", weights_only=True)
                accelerator.unwrap_model(mini_transformer).load_state_dict(state_dict)
                resumed_step = int(Path(ckpt).name.split("-")[1])
                for _ in range(resumed_step):
                    lr_scheduler.step()
                accelerator.print(
                    f"  Mini-transformer weights loaded; LR scheduler fast-forwarded to "
                    f"step {resumed_step}."
                )

            global_step = int(Path(ckpt).name.split("-")[1])
            first_epoch = global_step // steps_per_epoch

    accelerator.wait_for_everyone()

    progress_bar = tqdm(
        range(args.max_train_steps),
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
                accelerator, pipe, mini_transformer, args, global_step, weight_dtype,
            )
        accelerator.wait_for_everyone()

    # ================================================================
    # 10. Training loop
    # ================================================================
    schedule_ready = False

    for epoch in range(first_epoch, args.num_train_epochs):
        mini_transformer.train()
        train_loss = 0.0

        for batch in train_dataloader:
            with accelerator.accumulate(mini_transformer):
                pixel_values = batch["pixel_values"].to(
                    accelerator.device, dtype=weight_dtype, non_blocking=True,
                )

                with torch.no_grad():
                    model_input = encode_images(vae, pixel_values).to(dtype=weight_dtype)

                    if "prompt_embeds" in batch:
                        prompt_embeds = batch["prompt_embeds"].to(
                            accelerator.device, dtype=weight_dtype, non_blocking=True,
                        )
                        prompt_embeds_mask = batch["prompt_embeds_mask"].to(
                            accelerator.device, non_blocking=True,
                        )
                    else:
                        prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
                            batch["prompts"],
                            device=accelerator.device,
                            max_sequence_length=args.max_sequence_length,
                        )

                bsz, channels, _, height, width = model_input.shape
                packed_model_input = QwenImagePipeline._pack_latents(
                    model_input.contiguous(), bsz, channels, height, width,
                )

                if not schedule_ready:
                    prepare_timestep_schedule(
                        noise_scheduler, packed_model_input.shape[1], args, accelerator.device,
                    )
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
                indices = (u * len(noise_scheduler.timesteps)).long().clamp(
                    max=len(noise_scheduler.timesteps) - 1,
                )
                timesteps = noise_scheduler.timesteps.to(accelerator.device)[indices]
                sigmas = get_sigmas(
                    noise_scheduler, indices, model_input.ndim, model_input.dtype,
                    accelerator.device,
                )

                noisy_model_input = (1.0 - sigmas) * model_input + sigmas * noise
                packed_noisy = QwenImagePipeline._pack_latents(
                    noisy_model_input.contiguous(), bsz, channels, height, width,
                )

                target = noise - model_input
                packed_target = QwenImagePipeline._pack_latents(
                    target.contiguous(), bsz, channels, height, width,
                )

                guidance = None
                if hasattr(mini_transformer, "config") and getattr(
                    getattr(mini_transformer, "config", None), "guidance_embeds", False
                ):
                    if args.guidance_scale is None:
                        raise ValueError(
                            "--guidance_scale is required for guidance-distilled models."
                        )
                    guidance = torch.full(
                        [bsz], args.guidance_scale,
                        device=accelerator.device, dtype=torch.float32,
                    )

                img_shapes = [[(1, height // 2, width // 2)]] * bsz
                model_pred = mini_transformer(
                    hidden_states=packed_noisy,
                    timestep=timesteps.to(packed_noisy.dtype) / 1000,
                    guidance=guidance,
                    encoder_hidden_states=prompt_embeds,
                    encoder_hidden_states_mask=prompt_embeds_mask,
                    img_shapes=img_shapes,
                    return_dict=False,
                )[0]

                weighting = compute_loss_weighting_for_sd3(
                    weighting_scheme=args.weighting_scheme,
                    sigmas=get_sigmas(
                        noise_scheduler, indices, model_pred.ndim,
                        model_pred.dtype, accelerator.device,
                    ),
                )
                loss = torch.mean(
                    (weighting.float() * (model_pred.float() - packed_target.float()) ** 2)
                    .reshape(bsz, -1),
                    dim=1,
                ).mean()

                if not torch.isfinite(loss):
                    finite_report = {
                        "model_input": torch.isfinite(model_input).all().item(),
                        "packed_noisy": torch.isfinite(packed_noisy).all().item(),
                        "prompt_embeds": torch.isfinite(prompt_embeds).all().item(),
                        "model_pred": torch.isfinite(model_pred).all().item(),
                        "packed_target": torch.isfinite(packed_target).all().item(),
                        "weighting": torch.isfinite(weighting).all().item(),
                    }
                    raise FloatingPointError(
                        f"Non-finite loss at global_step={global_step}, "
                        f"rank={accelerator.process_index}, diagnostics={finite_report}"
                    )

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

                accelerator.log(
                    {"train_loss": train_loss, "lr": lr_scheduler.get_last_lr()[0]},
                    step=global_step,
                )
                train_loss = 0.0

                if global_step % args.checkpointing_steps == 0:
                    if accelerator.is_main_process and args.checkpoints_total_limit is not None:
                        ckpts = sorted(
                            [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")],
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
                    if accelerator.is_main_process:
                        log_validation(
                            accelerator, pipe, mini_transformer, args,
                            global_step, weight_dtype,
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
    # 11. Final save
    # ================================================================
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(mini_transformer, keep_fp32_wrapper=False)
        _write_mini_artifacts(unwrapped, args.output_dir, args)
        logger.info(f"Final mini-transformer weights saved -> {args.output_dir}")

    accelerator.end_training()
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main(parse_args())
