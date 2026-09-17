"""Qwen-Image TIDE training.

This is the Qwen-Image counterpart of the Z-Image golden full-condition TIDE
trainer: image branch starts from a pretrained Qwen LoRA, depth/mask branches
are shallow mini transformers initialized from the Qwen base transformer, and
TAN modules exchange depth/mask/image features at the same 10 interaction
layers used by Z-Image TIDE.
"""

import argparse
import copy
import gc
import logging
import math
import os
import shutil
import sys
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import QwenImagePipeline
from diffusers.optimization import get_scheduler
from diffusers.pipelines.qwenimage.pipeline_qwenimage import calculate_shift
from diffusers.training_utils import (
    cast_training_params,
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from peft.utils import get_peft_model_state_dict
from tqdm.auto import tqdm

_SRC_QWEN_TIDE = os.path.abspath(os.path.dirname(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SRC_QWEN_TIDE, ".."))
for _path in (_SRC_QWEN_TIDE, _PROJECT_ROOT):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from data.dataset import QwenTIDEFullConditionDataset, collate_fn
from pipeline.qwen_mini_transformer import QwenMiniTransformer
from pipeline.qwen_tide_transformer import QWEN_TIDE_TARGET_IDS, QwenTIDETransformerModel
from src_tide.pipeline.tan_modules import TIDE_TANs


logger = get_logger(__name__, log_level="INFO")


def _checkpoint_step(path: Path) -> int:
    try:
        return int(path.name.split("-", 1)[1])
    except (IndexError, ValueError):
        return -1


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
        f"No mini-transformer weights found under {mini_path}. Expected a direct .pth "
        f"file, a final output dir with mini_transformer.pth, or a checkpoint dir."
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen-Image TIDE full-condition training.")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--image_lora_path", type=str, required=True)
    parser.add_argument("--mini_transformer_path", type=str, default=None,
                        help="Pretrained mini-transformer weights for the depth/mask "
                             "branches: a direct .pth, a final output dir, or a "
                             "run/checkpoint dir.")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)

    parser.add_argument("--train_data_dir", type=str, required=True)
    parser.add_argument("--metadata_path", type=str, required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--max_sequence_length", type=int, default=512)

    parser.add_argument("--output_dir", type=str, default="./outputs/qwen_tide")
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--num_train_timesteps", type=int, default=1000)
    parser.add_argument("--guidance_scale", type=float, default=None)

    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lr_scheduler", type=str, default="linear",
                        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"])
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--use_8bit_adam", action="store_true")

    parser.add_argument("--lora_rank_image", type=int, default=32)
    parser.add_argument("--lora_rank_depth", type=int, default=64)
    parser.add_argument("--lora_rank_mask", type=int, default=64)
    parser.add_argument("--lora_alpha_image", type=int, default=None)
    parser.add_argument("--lora_alpha_depth", type=int, default=None)
    parser.add_argument("--lora_alpha_mask", type=int, default=None)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--lora_target_modules", type=str, nargs="+", default=[
        "to_q", "to_k", "to_v", "to_out.0",
        "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out",
        "img_mlp.net.0.proj", "img_mlp.net.2",
        "txt_mlp.net.0.proj", "txt_mlp.net.2",
    ])

    parser.add_argument("--num_tan_layers", type=int, default=10)
    parser.add_argument("--tan_hidden_dim", type=int, default=256)
    parser.add_argument("--tan_kernel_size", type=int, default=1)

    parser.add_argument("--mixed_precision", type=str, default="bf16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--enable_vae_tiling", action="store_true")
    parser.add_argument("--enable_vae_slicing", action="store_true")
    parser.add_argument("--dataloader_num_workers", type=int, default=4)

    parser.add_argument("--weighting_scheme", type=str, default="none",
                        choices=["none", "logit_normal", "mode", "sigma_sqrt", "cosmap"])
    parser.add_argument("--logit_mean", type=float, default=0.0)
    parser.add_argument("--logit_std", type=float, default=1.0)
    parser.add_argument("--mode_scale", type=float, default=1.29)

    parser.add_argument("--report_to", type=str, default="swanlab")
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--tracker_project_name", type=str, default="qwen_image_tide")
    parser.add_argument("--checkpointing_steps", type=int, default=1000)
    parser.add_argument("--checkpoints_total_limit", type=int, default=3)
    args = parser.parse_args()

    args.lora_alpha_image = args.lora_alpha_image or args.lora_rank_image
    args.lora_alpha_depth = args.lora_alpha_depth or args.lora_rank_depth
    args.lora_alpha_mask = args.lora_alpha_mask or args.lora_rank_mask
    return args


def unwrap_model(accelerator: Accelerator, model):
    model = accelerator.unwrap_model(model)
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def _unwrap_peft(model):
    try:
        from peft import PeftModel

        if isinstance(model, PeftModel):
            return model.base_model.model
    except Exception:
        pass
    return model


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


def add_lora(model, rank: int, alpha: int, dropout: float, target_modules: list[str], use_diffusers_adapter: bool):
    cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        init_lora_weights="gaussian",
        target_modules=target_modules,
    )
    if use_diffusers_adapter:
        model.add_adapter(cfg)
        return model
    return get_peft_model(model, cfg)


def save_qwen_tide(tide_model: QwenTIDETransformerModel, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    torch.save(
        {
            "image_lora": get_peft_model_state_dict(tide_model.transformer_image),
            "depth_lora": get_peft_model_state_dict(tide_model.transformer_depth),
            "mask_lora": get_peft_model_state_dict(tide_model.transformer_mask),
            "tan": tide_model.featctrl_modules.state_dict(),
            "target_ids": tide_model.target_ids,
        },
        os.path.join(output_dir, "qwen_tide_weights.pt"),
    )


def register_save_load_hooks(accelerator: Accelerator, tide_model: QwenTIDETransformerModel):
    def save_model_hook(models, weights, output_dir):
        if accelerator.is_main_process:
            save_qwen_tide(unwrap_model(accelerator, tide_model), output_dir)
            logger.info(f"Saved Qwen-TIDE checkpoint -> {output_dir}")
        weights.clear()

    def load_model_hook(models, input_dir):
        state = torch.load(os.path.join(input_dir, "qwen_tide_weights.pt"), map_location="cpu", weights_only=True)
        unwrapped = unwrap_model(accelerator, tide_model)
        set_peft_model_state_dict(unwrapped.transformer_image, state["image_lora"])
        set_peft_model_state_dict(unwrapped.transformer_depth, state["depth_lora"])
        set_peft_model_state_dict(unwrapped.transformer_mask, state["mask_lora"])
        unwrapped.featctrl_modules.load_state_dict(state["tan"])
        models.clear()

    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)


def main(args):
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", level=logging.INFO)
    project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=os.path.join(args.output_dir, args.logging_dir))
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to if args.report_to != "none" else None,
        project_config=project_config,
    )

    if args.seed is not None:
        set_seed(args.seed)
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    weight_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(accelerator.mixed_precision, torch.float32)

    logger.info(f"Loading Qwen-Image pipeline from {args.model_path}")
    pipe = QwenImagePipeline.from_pretrained(args.model_path, revision=args.revision, torch_dtype=weight_dtype)
    vae = pipe.vae
    text_encoder = pipe.text_encoder
    transformer_image = pipe.transformer
    noise_scheduler = copy.deepcopy(pipe.scheduler)

    logger.info("Initializing depth/mask mini branches from the Qwen base transformer")
    transformer_depth = QwenMiniTransformer.from_full_model(transformer_image, QWEN_TIDE_TARGET_IDS)
    transformer_mask = QwenMiniTransformer.from_full_model(transformer_image, QWEN_TIDE_TARGET_IDS)

    if args.mini_transformer_path:
        mini_weight_path = resolve_mini_transformer_weights(args.mini_transformer_path)
        sd = torch.load(mini_weight_path, map_location="cpu", weights_only=True)
        transformer_depth.load_state_dict(sd)
        transformer_mask.load_state_dict(sd)
        logger.info(f"Loaded pretrained mini-transformer weights from {mini_weight_path}")
    else:
        logger.warning(
            "No --mini_transformer_path provided; depth/mask branches remain at the "
            "Qwen base initialization."
        )

    try:
        logger.info(f"Loading and fusing pretrained image LoRA from {args.image_lora_path}")
        pipe.load_lora_weights(args.image_lora_path)
        pipe.fuse_lora(lora_scale=1.0)
        pipe.unload_lora_weights()
    except (OSError, FileNotFoundError) as exc:
        logger.warning(
            "No usable pretrained image LoRA was found at %s; falling back to the Qwen-Image base weights. "
            "Depth/mask mini branches are also initialized from the same base transformer. Original error: %s",
            args.image_lora_path,
            exc,
        )

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    transformer_image.requires_grad_(False)
    if args.enable_vae_tiling:
        vae.enable_tiling()
    if args.enable_vae_slicing:
        vae.enable_slicing()

    vae.to(accelerator.device, dtype=weight_dtype).eval()
    text_encoder.to(accelerator.device, dtype=weight_dtype).eval()
    transformer_image.to(accelerator.device, dtype=weight_dtype)

    transformer_depth.requires_grad_(False)
    transformer_mask.requires_grad_(False)

    transformer_image = add_lora(
        transformer_image, args.lora_rank_image, args.lora_alpha_image,
        args.lora_dropout, args.lora_target_modules, use_diffusers_adapter=True,
    )
    transformer_depth = add_lora(
        transformer_depth, args.lora_rank_depth, args.lora_alpha_depth,
        args.lora_dropout, args.lora_target_modules, use_diffusers_adapter=False,
    )
    transformer_mask = add_lora(
        transformer_mask, args.lora_rank_mask, args.lora_alpha_mask,
        args.lora_dropout, args.lora_target_modules, use_diffusers_adapter=False,
    )

    base_image = _unwrap_peft(transformer_image)
    tan_modules = TIDE_TANs(
        num_tan_layers=args.num_tan_layers,
        dim=base_image.inner_dim,
        hidden_dim=args.tan_hidden_dim,
        adaln_dim=base_image.inner_dim,
        time_adaptive=True,
        ks=args.tan_kernel_size,
        patch_size=1,
        f_patch_size=1,
    )
    tide_model = QwenTIDETransformerModel(
        transformer_image=transformer_image,
        transformer_depth=transformer_depth,
        transformer_mask=transformer_mask,
        tan_modules=tan_modules,
    ).to(accelerator.device, dtype=weight_dtype)

    if args.gradient_checkpointing:
        _unwrap_peft(tide_model.transformer_image).enable_gradient_checkpointing()
        _unwrap_peft(tide_model.transformer_depth).enable_gradient_checkpointing()
        _unwrap_peft(tide_model.transformer_mask).enable_gradient_checkpointing()
        logger.info("Gradient checkpointing enabled for all Qwen-TIDE branches.")

    cast_training_params([tide_model], dtype=torch.float32)
    tide_model.train()

    params_to_optimize = [p for p in tide_model.parameters() if p.requires_grad]
    if accelerator.is_main_process:
        trainable = sum(p.numel() for p in params_to_optimize)
        total = sum(p.numel() for p in tide_model.parameters())
        logger.info(f"Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.4f}%)")
    register_save_load_hooks(accelerator, tide_model)

    if args.use_8bit_adam:
        import bitsandbytes as bnb

        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW
    optimizer = optimizer_cls(
        params_to_optimize,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    train_dataset = QwenTIDEFullConditionDataset(
        data_root=args.train_data_dir,
        metadata_path=args.metadata_path,
        resolution=args.resolution,
    )
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=collate_fn,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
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
    tide_model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        tide_model, optimizer, train_dataloader, lr_scheduler
    )
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    args.num_train_epochs = math.ceil(args.max_train_steps / math.ceil(len(train_dataloader) / args.gradient_accumulation_steps))

    if accelerator.is_main_process:
        accelerator.init_trackers(
            project_name=args.tracker_project_name,
            config=vars(args),
            init_kwargs={"swanlab": {"experiment_name": args.experiment_name or args.tracker_project_name}},
        )

    total_batch = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    logger.info("***** Running Qwen-Image TIDE training *****")
    logger.info(f"  Dataset size : {len(train_dataset)}")
    logger.info(f"  Total batch  : {total_batch}")
    logger.info(f"  Total steps  : {args.max_train_steps}")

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

    progress_bar = tqdm(range(args.max_train_steps), initial=global_step, desc="Steps", disable=not accelerator.is_local_main_process)
    schedule_ready = False

    for epoch in range(first_epoch, args.num_train_epochs):
        tide_model.train()
        loss_total = loss_img = loss_dep = loss_msk = 0.0

        for batch in train_dataloader:
            with accelerator.accumulate(tide_model):
                image_pixels = batch["pixel_values"].to(accelerator.device, dtype=weight_dtype, non_blocking=True)
                depth_pixels = (batch["flow_pixel_values"].to(accelerator.device, dtype=weight_dtype, non_blocking=True) * 2.0 - 1.0)
                mask_pixels = (batch["mask_pixel_values"].to(accelerator.device, dtype=weight_dtype, non_blocking=True) * 2.0 - 1.0)

                with torch.no_grad():
                    image_latents = encode_images(vae, image_pixels).to(dtype=weight_dtype)
                    depth_latents = encode_images(vae, depth_pixels).to(dtype=weight_dtype)
                    mask_latents = encode_images(vae, mask_pixels).to(dtype=weight_dtype)
                    prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
                        batch["prompts"],
                        device=accelerator.device,
                        max_sequence_length=args.max_sequence_length,
                    )

                bsz, channels, _, height, width = image_latents.shape
                packed_image = QwenImagePipeline._pack_latents(image_latents.contiguous(), bsz, channels, height, width)
                if not schedule_ready:
                    prepare_timestep_schedule(noise_scheduler, packed_image.shape[1], args, accelerator.device)
                    schedule_ready = True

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
                sigma = get_sigmas(noise_scheduler, indices, image_latents.ndim, image_latents.dtype, accelerator.device)

                image_noise = torch.randn_like(image_latents)
                depth_noise = torch.randn_like(depth_latents)
                mask_noise = torch.randn_like(mask_latents)
                noisy_image = (1.0 - sigma) * image_latents + sigma * image_noise
                noisy_depth = (1.0 - sigma) * depth_latents + sigma * depth_noise
                noisy_mask = (1.0 - sigma) * mask_latents + sigma * mask_noise

                pack = QwenImagePipeline._pack_latents
                packed_noisy_image = pack(noisy_image.contiguous(), bsz, channels, height, width)
                packed_noisy_depth = pack(noisy_depth.contiguous(), bsz, channels, height, width)
                packed_noisy_mask = pack(noisy_mask.contiguous(), bsz, channels, height, width)
                packed_target_image = pack((image_noise - image_latents).contiguous(), bsz, channels, height, width)
                packed_target_depth = pack((depth_noise - depth_latents).contiguous(), bsz, channels, height, width)
                packed_target_mask = pack((mask_noise - mask_latents).contiguous(), bsz, channels, height, width)

                unwrapped_tide = unwrap_model(accelerator, tide_model)
                guidance = None
                if _unwrap_peft(unwrapped_tide.transformer_image).config.guidance_embeds:
                    if args.guidance_scale is None:
                        raise ValueError("--guidance_scale is required for guidance-distilled Qwen-Image models.")
                    guidance = torch.full([bsz], args.guidance_scale, device=accelerator.device, dtype=torch.float32)

                img_shapes = [[(1, height // 2, width // 2)]] * bsz
                pred_img, pred_dep, pred_msk = tide_model(
                    image_latents=packed_noisy_image,
                    depth_latents=packed_noisy_depth,
                    mask_latents=packed_noisy_mask,
                    timestep=timesteps.to(packed_noisy_image.dtype) / 1000,
                    guidance=guidance,
                    encoder_hidden_states=prompt_embeds,
                    encoder_hidden_states_mask=prompt_embeds_mask,
                    img_shapes=img_shapes,
                    use_depth_mask=True,
                )

                weighting = compute_loss_weighting_for_sd3(
                    weighting_scheme=args.weighting_scheme,
                    sigmas=get_sigmas(noise_scheduler, indices, pred_img.ndim, pred_img.dtype, accelerator.device),
                )

                def weighted_mse(pred, target):
                    return torch.mean(
                        (weighting.float() * (pred.float() - target.float()) ** 2).reshape(bsz, -1),
                        dim=1,
                    ).mean()

                i_loss = weighted_mse(pred_img, packed_target_image)
                d_loss = weighted_mse(pred_dep, packed_target_depth)
                m_loss = weighted_mse(pred_msk, packed_target_mask)
                loss = i_loss + d_loss + m_loss

                g = args.gradient_accumulation_steps
                loss_total += accelerator.gather(loss.repeat(bsz)).mean().item() / g
                loss_img += accelerator.gather(i_loss.repeat(bsz)).mean().item() / g
                loss_dep += accelerator.gather(d_loss.repeat(bsz)).mean().item() / g
                loss_msk += accelerator.gather(m_loss.repeat(bsz)).mean().item() / g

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
                        "total_loss": loss_total,
                        "image_loss": loss_img,
                        "depth_loss": loss_dep,
                        "mask_loss": loss_msk,
                        "lr": lr_scheduler.get_last_lr()[0],
                    },
                    step=global_step,
                )
                loss_total = loss_img = loss_dep = loss_msk = 0.0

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

            progress_bar.set_postfix({
                "loss": f"{loss.detach().item():.4f}",
                "i": f"{i_loss.detach().item():.4f}",
                "d": f"{d_loss.detach().item():.4f}",
                "m": f"{m_loss.detach().item():.4f}",
            })
            if global_step >= args.max_train_steps:
                break
        if global_step >= args.max_train_steps:
            break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_qwen_tide(unwrap_model(accelerator, tide_model), args.output_dir)
        logger.info(f"Final Qwen-TIDE weights saved -> {args.output_dir}")
    accelerator.end_training()
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main(parse_args())
