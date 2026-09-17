"""Train symmetric fluorescence pairs with one shared Z-Image base.

The large 30-layer transformer is stored once.  Each target Linear owns two
explicit low-rank deltas (A/B), and two activation streams interact through
bidirectional Pair-TAN modules.

Typical usage is through:

    bash scripts/train/train_pair_fluorescence_classtag.sh
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers.optimization import get_scheduler
from peft import PeftModel
from tqdm.auto import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_ZIMAGE_SRC = _PROJECT_ROOT / "src"
for import_path in (_PROJECT_ROOT, _ZIMAGE_SRC):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from utils.loader import load_from_local_dir  # noqa: E402

from src_pair.data import (  # noqa: E402
    PairedImageDataset,
    load_pair_metadata,
    paired_collate_fn,
)
from src_pair.pipeline import PairTANs, PairZImageTransformer  # noqa: E402
from src_pair.training import (  # noqa: E402
    DEFAULT_LORA_TARGET_MODULES,
    attach_pair_lora,
    cast_trainable_parameters,
    load_pair_adapters,
    paired_flow_matching_loss,
    register_pair_save_load_hooks,
    save_pair_adapters,
    vae_encode_batch,
)

logger = get_logger(__name__, log_level="INFO")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train aligned A/B fluorescence images with a shared Z-Image base, "
            "branch-specific LoRAs, and bidirectional Pair-TAN."
        )
    )

    # Model initialization.
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument(
        "--pretrained_image_lora",
        type=str,
        default=None,
        help=(
            "Optional PEFT adapter directory from single-image fluorescence "
            "training. It is merged into the shared base before Pair LoRA is "
            "injected. A checkpoint directory containing lora_adapter/ is also "
            "accepted."
        ),
    )

    # Pair data.
    parser.add_argument("--train_data_dir", type=str, default="")
    parser.add_argument("--metadata_path", type=str, required=True)
    parser.add_argument("--caption_field", type=str, default="class_tag")
    parser.add_argument("--image_a_field", type=str, default="image_a")
    parser.add_argument("--image_b_field", type=str, default="image_b")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--native_crop", action="store_true")
    parser.add_argument("--center_crop", action="store_true")
    parser.add_argument("--random_horizontal_flip", action="store_true")
    parser.add_argument("--random_vertical_flip", action="store_true")
    parser.add_argument(
        "--allow_resize_mismatch",
        action="store_true",
        help=(
            "Resize B onto A when pair sizes differ. Leave disabled for "
            "scientifically aligned truth/detection data."
        ),
    )
    parser.add_argument(
        "--proportion_empty_prompts",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--data_dry_run",
        action="store_true",
        help="Read one real pair and exit before loading any model weights.",
    )

    # Text embedding cache.
    parser.add_argument(
        "--prompt_embedding_cache_dir",
        type=str,
        default=str(_PROJECT_ROOT / "text_embedding_cache" / "zimage_pairs"),
    )
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--text_encode_batch_size", type=int, default=8)
    parser.add_argument(
        "--rebuild_prompt_embedding_cache",
        action="store_true",
    )

    # Pair adapters and TAN.
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--lora_alpha", type=float, default=None)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        nargs="+",
        default=list(DEFAULT_LORA_TARGET_MODULES),
    )
    parser.add_argument(
        "--tan_target_ids",
        type=int,
        nargs="+",
        default=[0, 3, 6, 9, 12, 15, 18, 21, 24, 27],
    )
    parser.add_argument("--tan_hidden_dim", type=int, default=256)
    parser.add_argument("--tan_kernel_size", type=int, default=1)
    parser.add_argument("--disable_time_adaptive_tan", action="store_true")
    parser.add_argument(
        "--disable_i2t_attention_sharing",
        action="store_true",
        help=(
            "Ablation: disable symmetric pre-softmax I->T score sharing "
            "between A and B. It is enabled by default."
        ),
    )
    parser.add_argument(
        "--loss_weights",
        type=float,
        nargs=2,
        metavar=("A", "B"),
        default=(1.0, 1.0),
    )

    # Training.
    parser.add_argument("--output_dir", type=str, default="./outputs/zimage_pair")
    parser.add_argument(
        "--skip_final_save",
        action="store_true",
        help="Smoke-test only: do not write final pair adapter weights.",
    )
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument(
        "--stop_after_steps",
        type=int,
        default=None,
        help=(
            "Smoke-test only: stop after this many optimizer steps while "
            "keeping --max_train_steps as the scheduler horizon."
        ),
    )
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--scale_lr", action="store_true")
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant_with_warmup",
        choices=[
            "linear",
            "cosine",
            "cosine_with_restarts",
            "polynomial",
            "constant",
            "constant_with_warmup",
        ],
    )
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--use_8bit_adam", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="bf16",
        choices=["no", "fp16", "bf16"],
    )
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--dataloader_num_workers", type=int, default=4)

    # Noise.
    parser.add_argument("--pyramid_noise", action="store_true")
    parser.add_argument("--noise_offset", type=float, default=0.0)

    # Checkpoint and tracking.
    parser.add_argument("--checkpointing_steps", type=int, default=2000)
    parser.add_argument("--checkpoints_total_limit", type=int, default=3)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--report_to", type=str, default="swanlab")
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="z_image_pair",
    )
    parser.add_argument("--experiment_name", type=str, default=None)

    args = parser.parse_args()
    if args.lora_alpha is None:
        args.lora_alpha = float(args.lora_rank)
    if not 0.0 <= args.proportion_empty_prompts <= 1.0:
        parser.error("--proportion_empty_prompts must be in [0, 1].")
    if args.loss_weights[0] < 0 or args.loss_weights[1] < 0:
        parser.error("--loss_weights must be non-negative.")
    if args.loss_weights[0] == 0 and args.loss_weights[1] == 0:
        parser.error("At least one --loss_weights entry must be positive.")
    if args.checkpointing_steps <= 0:
        parser.error("--checkpointing_steps must be positive.")
    if args.stop_after_steps is not None and args.stop_after_steps <= 0:
        parser.error("--stop_after_steps must be positive.")
    if (
        args.stop_after_steps is not None
        and args.max_train_steps is not None
        and args.stop_after_steps > args.max_train_steps
    ):
        parser.error("--stop_after_steps cannot exceed --max_train_steps.")
    if (
        args.checkpoints_total_limit is not None
        and args.checkpoints_total_limit <= 0
    ):
        parser.error("--checkpoints_total_limit must be positive.")
    if args.max_train_steps is not None and args.max_train_steps <= 0:
        parser.error("--max_train_steps must be positive.")
    if args.text_encode_batch_size <= 0:
        parser.error("--text_encode_batch_size must be positive.")
    if any(layer_id < 0 for layer_id in args.tan_target_ids):
        parser.error("--tan_target_ids must be non-negative.")
    if len(set(args.tan_target_ids)) != len(args.tan_target_ids):
        parser.error("--tan_target_ids must not contain duplicates.")
    if args.tan_target_ids != sorted(args.tan_target_ids):
        parser.error("--tan_target_ids must be sorted.")
    return args


def _resolve_path(root: Optional[str], path: str) -> str:
    if os.path.isabs(path):
        return path
    if not root:
        raise ValueError(f"Relative pair path {path!r} requires --train_data_dir.")
    return os.path.join(root, path)


def _validate_pair_files(args: argparse.Namespace, records: Sequence[dict]) -> None:
    missing: List[str] = []
    for record in records:
        for field in (args.image_a_field, args.image_b_field):
            path = _resolve_path(args.train_data_dir, record[field])
            if not os.path.isfile(path):
                missing.append(path)
                if len(missing) >= 10:
                    break
        if len(missing) >= 10:
            break
    if missing:
        raise FileNotFoundError(
            "Pair metadata contains missing images (first entries):\n  "
            + "\n  ".join(missing)
        )


def _run_data_dry_run(args: argparse.Namespace) -> None:
    dataset = PairedImageDataset(
        data_root=args.train_data_dir or None,
        metadata_path=args.metadata_path,
        resolution=args.resolution,
        prompt_field=args.caption_field,
        image_a_field=args.image_a_field,
        image_b_field=args.image_b_field,
        native_crop=args.native_crop,
        center_crop=args.center_crop,
        random_horizontal_flip=args.random_horizontal_flip,
        random_vertical_flip=args.random_vertical_flip,
        allow_resize_mismatch=args.allow_resize_mismatch,
    )
    example = dataset[0]
    print("Pair data dry-run OK")
    print(f"  pairs   : {len(dataset)}")
    print(f"  image_a : {example['image_a']}")
    print(f"  image_b : {example['image_b']}")
    print(f"  prompt  : {example['prompt']}")
    print(f"  tensor_a: {tuple(example['pixel_values_a'].shape)}")
    print(f"  tensor_b: {tuple(example['pixel_values_b'].shape)}")


def _prompt_cache_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    cache_directory = Path(args.prompt_embedding_cache_dir)
    metadata_key = hashlib.sha1(
        os.path.abspath(args.metadata_path).encode("utf-8")
    ).hexdigest()[:10]
    stem = (
        f"{Path(args.metadata_path).stem}_{args.caption_field}_"
        f"{args.max_sequence_length}_{metadata_key}"
    )
    return (
        cache_directory / f"{stem}.pt",
        cache_directory / f"{stem}.json",
    )


def _prompt_cache_meta(
    args: argparse.Namespace,
    prompts: Sequence[str],
) -> dict:
    return {
        "model_path": os.path.abspath(args.model_path),
        "metadata_path": os.path.abspath(args.metadata_path),
        "caption_field": args.caption_field,
        "max_sequence_length": args.max_sequence_length,
        "prompts": list(prompts),
    }


@torch.no_grad()
def _encode_unique_prompts(
    prompts: Sequence[str],
    tokenizer,
    text_encoder,
    device: torch.device,
    weight_dtype: torch.dtype,
    max_sequence_length: int,
    batch_size: int,
) -> Dict[str, torch.Tensor]:
    encoded: Dict[str, torch.Tensor] = {}
    text_encoder.to(device=device, dtype=weight_dtype).eval()

    for start in tqdm(
        range(0, len(prompts), batch_size),
        desc="Encoding unique pair prompts",
    ):
        batch_prompts = prompts[start : start + batch_size]
        formatted = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            for prompt in batch_prompts
        ]
        inputs = tokenizer(
            formatted,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = inputs.input_ids.to(device)
        attention_mask = inputs.attention_mask.to(device).bool()
        hidden_states = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        ).hidden_states[-2]
        for index, prompt in enumerate(batch_prompts):
            encoded[prompt] = (
                hidden_states[index][attention_mask[index]]
                .detach()
                .cpu()
                .to(weight_dtype)
                .clone()
            )

    text_encoder.to("cpu")
    return encoded


def _build_or_load_prompt_cache(
    args: argparse.Namespace,
    accelerator: Accelerator,
    tokenizer,
    text_encoder,
    records: Sequence[dict],
    weight_dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    prompts = sorted(
        {record[args.caption_field] for record in records} | {""}
    )
    cache_path, meta_path = _prompt_cache_paths(args)
    expected_meta = _prompt_cache_meta(args, prompts)

    if accelerator.is_main_process:
        can_reuse = (
            not args.rebuild_prompt_embedding_cache
            and cache_path.is_file()
            and meta_path.is_file()
        )
        if can_reuse:
            with open(meta_path, encoding="utf-8") as meta_file:
                can_reuse = json.load(meta_file) == expected_meta

        if can_reuse:
            logger.info(f"Reusing prompt embedding cache: {cache_path}")
        else:
            logger.info(
                f"Encoding {len(prompts)} unique prompts into {cache_path}"
            )
            prompt_cache = _encode_unique_prompts(
                prompts=prompts,
                tokenizer=tokenizer,
                text_encoder=text_encoder,
                device=accelerator.device,
                weight_dtype=weight_dtype,
                max_sequence_length=args.max_sequence_length,
                batch_size=args.text_encode_batch_size,
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(prompt_cache, cache_path)
            with open(meta_path, "w", encoding="utf-8") as meta_file:
                json.dump(
                    expected_meta,
                    meta_file,
                    ensure_ascii=False,
                    indent=2,
                )

    accelerator.wait_for_everyone()
    prompt_cache = torch.load(
        cache_path,
        map_location="cpu",
        weights_only=True,
    )
    missing = sorted(set(prompts) - set(prompt_cache))
    if missing:
        raise RuntimeError(
            f"Prompt cache {cache_path} is missing {len(missing)} prompts."
        )
    logger.info(
        f"Prompt cache ready: {cache_path} ({len(prompt_cache)} entries)"
    )
    return prompt_cache


def _resolve_adapter_directory(path: str) -> str:
    direct_config = os.path.join(path, "adapter_config.json")
    nested = os.path.join(path, "lora_adapter")
    nested_config = os.path.join(nested, "adapter_config.json")
    if os.path.isfile(direct_config):
        return path
    if os.path.isfile(nested_config):
        return nested
    raise FileNotFoundError(
        "Expected a PEFT adapter_config.json at either "
        f"{direct_config} or {nested_config}."
    )


def _merge_pretrained_image_lora(
    transformer: torch.nn.Module,
    path: Optional[str],
) -> torch.nn.Module:
    if not path:
        logger.info("No pretrained image LoRA requested; using the raw base.")
        return transformer

    adapter_directory = _resolve_adapter_directory(path)
    logger.info(
        f"Merging shared fluorescence image LoRA: {adapter_directory}"
    )
    transformer = PeftModel.from_pretrained(
        transformer,
        adapter_directory,
        is_trainable=False,
    )
    transformer = transformer.merge_and_unload()
    transformer.requires_grad_(False)
    if hasattr(transformer, "peft_config"):
        try:
            delattr(transformer, "peft_config")
        except Exception:
            pass
    return transformer


def _count_parameters(
    module: torch.nn.Module,
    trainable_only: bool = False,
) -> int:
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad or not trainable_only
    )


def _find_nonfinite_trainables(
    module: torch.nn.Module,
    *,
    gradients: bool = False,
    limit: int = 12,
) -> List[str]:
    """Return a short list of trainable tensors containing NaN or Inf."""

    bad_names = []
    for name, parameter in module.named_parameters():
        if not parameter.requires_grad:
            continue
        tensor = parameter.grad if gradients else parameter.data
        if tensor is None:
            continue
        if not torch.isfinite(tensor).all():
            bad_names.append(name)
            if len(bad_names) >= limit:
                break
    return bad_names


def _checkpoint_directories(output_dir: str) -> List[str]:
    if not os.path.isdir(output_dir):
        return []
    checkpoints = []
    for name in os.listdir(output_dir):
        if not name.startswith("checkpoint-"):
            continue
        try:
            int(name.rsplit("-", 1)[1])
        except ValueError:
            continue
        checkpoints.append(name)
    return sorted(checkpoints, key=lambda name: int(name.rsplit("-", 1)[1]))


def _resolve_resume_checkpoint(
    output_dir: str,
    requested: Optional[str],
) -> Optional[str]:
    if not requested:
        return None
    if requested == "latest":
        checkpoints = _checkpoint_directories(output_dir)
        return (
            os.path.join(output_dir, checkpoints[-1])
            if checkpoints
            else None
        )
    if os.path.isdir(requested):
        return requested
    candidate = os.path.join(output_dir, os.path.basename(requested))
    return candidate if os.path.isdir(candidate) else None


def _prune_checkpoints(output_dir: str, total_limit: Optional[int]) -> None:
    if total_limit is None:
        return
    checkpoints = _checkpoint_directories(output_dir)
    while len(checkpoints) >= total_limit:
        removing = checkpoints.pop(0)
        shutil.rmtree(os.path.join(output_dir, removing))
        logger.info(f"Removed old checkpoint: {removing}")


def main(args: argparse.Namespace) -> None:
    records = load_pair_metadata(
        metadata_path=args.metadata_path,
        prompt_field=args.caption_field,
        image_a_field=args.image_a_field,
        image_b_field=args.image_b_field,
    )
    _validate_pair_files(args, records)
    if args.data_dry_run:
        _run_data_dry_run(args)
        return

    logging_directory = Path(args.output_dir) / args.logging_dir
    project_config = ProjectConfiguration(
        project_dir=args.output_dir,
        logging_dir=str(logging_directory),
    )
    log_with = None if args.report_to.lower() == "none" else args.report_to
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=log_with,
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

    weight_dtype = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }.get(accelerator.mixed_precision, torch.float32)

    # Load once per rank. Text embeddings are cached before the transformer is
    # moved to GPU, then tokenizer/text encoder/scheduler are released.
    logger.info(f"Loading Z-Image components from {args.model_path}")
    components = load_from_local_dir(
        args.model_path,
        device="cpu",
        dtype=weight_dtype,
    )
    transformer = components["transformer"]
    vae = components["vae"]
    text_encoder = components["text_encoder"]
    tokenizer = components["tokenizer"]

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    prompt_cache = _build_or_load_prompt_cache(
        args,
        accelerator,
        tokenizer,
        text_encoder,
        records,
        weight_dtype,
    )
    empty_text_embed = prompt_cache[""]

    del components
    del text_encoder
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Merge the existing single-image domain adapter once, then inject explicit
    # A/B deltas over that single frozen base.
    transformer = _merge_pretrained_image_lora(
        transformer,
        args.pretrained_image_lora,
    )
    transformer.to(dtype=weight_dtype)
    transformer = attach_pair_lora(
        transformer,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        target_modules=args.lora_target_modules,
    )
    adaln_dim = transformer.t_embedder.mlp[-1].out_features
    pair_tans = PairTANs(
        num_tan_layers=len(args.tan_target_ids),
        dim=transformer.dim,
        hidden_dim=args.tan_hidden_dim,
        adaln_dim=adaln_dim,
        time_adaptive=not args.disable_time_adaptive_tan,
        kernel_size=args.tan_kernel_size,
        patch_size=2,
        frame_patch_size=1,
        identity_init=True,
    )
    pair_model = PairZImageTransformer(
        transformer=transformer,
        pair_tans=pair_tans,
        target_ids=args.tan_target_ids,
    )
    if args.gradient_checkpointing:
        pair_model.enable_gradient_checkpointing()
    cast_trainable_parameters([pair_model], dtype=torch.float32)
    pair_model.to(accelerator.device)
    pair_model.train()
    vae.to(device=accelerator.device, dtype=weight_dtype).eval()

    parameters_to_optimize = [
        parameter
        for parameter in pair_model.parameters()
        if parameter.requires_grad
    ]
    if not parameters_to_optimize:
        raise RuntimeError("Pair model has no trainable parameters.")
    register_pair_save_load_hooks(accelerator, pair_model)

    if accelerator.is_main_process:
        total_parameters = _count_parameters(pair_model)
        trainable_parameters = _count_parameters(
            pair_model,
            trainable_only=True,
        )
        tan_parameters = _count_parameters(
            pair_model.pair_tans,
            trainable_only=True,
        )
        logger.info("=" * 72)
        logger.info("Shared-base Z-Image pair parameter statistics")
        logger.info(f"  total model params : {total_parameters:,}")
        logger.info(f"  trainable params   : {trainable_parameters:,}")
        logger.info(f"  Pair-TAN params    : {tan_parameters:,}")
        logger.info(
            f"  Pair-LoRA params   : {trainable_parameters - tan_parameters:,}"
        )
        logger.info("  frozen base copies : 1")
        logger.info("=" * 72)

    if args.scale_lr:
        args.learning_rate *= (
            args.gradient_accumulation_steps
            * args.train_batch_size
            * accelerator.num_processes
        )

    if args.use_8bit_adam:
        import bitsandbytes as bnb

        optimizer_class = bnb.optim.AdamW8bit
    else:
        optimizer_class = torch.optim.AdamW
    optimizer = optimizer_class(
        parameters_to_optimize,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    train_dataset = PairedImageDataset(
        data_root=args.train_data_dir or None,
        metadata_path=args.metadata_path,
        resolution=args.resolution,
        prompt_field=args.caption_field,
        image_a_field=args.image_a_field,
        image_b_field=args.image_b_field,
        native_crop=args.native_crop,
        center_crop=args.center_crop,
        random_horizontal_flip=args.random_horizontal_flip,
        random_vertical_flip=args.random_vertical_flip,
        allow_resize_mismatch=args.allow_resize_mismatch,
        text_embeds=prompt_cache,
        text_embed_key_field=args.caption_field,
    )
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=paired_collate_fn,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
        persistent_workers=args.dataloader_num_workers > 0,
    )

    update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps
    )
    overrode_max_steps = args.max_train_steps is None
    if overrode_max_steps:
        args.max_train_steps = (
            args.num_train_epochs * update_steps_per_epoch
        )
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=(
            args.lr_warmup_steps * accelerator.num_processes
        ),
        num_training_steps=(
            args.max_train_steps * accelerator.num_processes
        ),
    )

    pair_model, optimizer, train_dataloader, lr_scheduler = (
        accelerator.prepare(
            pair_model,
            optimizer,
            train_dataloader,
            lr_scheduler,
        )
    )
    update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps
    )
    if overrode_max_steps:
        args.max_train_steps = (
            args.num_train_epochs * update_steps_per_epoch
        )
    args.num_train_epochs = math.ceil(
        args.max_train_steps / update_steps_per_epoch
    )
    run_stop_step = args.stop_after_steps or args.max_train_steps

    if accelerator.is_main_process and log_with is not None:
        tracker_config = dict(vars(args))
        tracker_config["loss_weights"] = list(args.loss_weights)
        tracker_init_kwargs = {}
        if args.report_to == "swanlab":
            tracker_init_kwargs["swanlab"] = {
                "experiment_name": (
                    args.experiment_name or Path(args.output_dir).name
                )
            }
        accelerator.init_trackers(
            project_name=args.tracker_project_name,
            config=tracker_config,
            init_kwargs=tracker_init_kwargs,
        )

    total_batch_size = (
        args.train_batch_size
        * accelerator.num_processes
        * args.gradient_accumulation_steps
    )
    logger.info("***** Running shared-base Z-Image pair training *****")
    logger.info(f"  Pairs                 : {len(train_dataset)}")
    logger.info(f"  Branch A field        : {args.image_a_field}")
    logger.info(f"  Branch B field        : {args.image_b_field}")
    logger.info(f"  Caption field         : {args.caption_field}")
    logger.info(f"  Batch/device          : {args.train_batch_size}")
    logger.info(f"  Effective batch       : {total_batch_size}")
    logger.info(f"  Optimization steps    : {args.max_train_steps}")
    logger.info(f"  Pair LoRA rank/alpha  : {args.lora_rank}/{args.lora_alpha:g}")
    logger.info(f"  TAN target layers     : {args.tan_target_ids}")
    logger.info(f"  TAN hidden dim        : {args.tan_hidden_dim}")
    logger.info(
        "  Bidirectional I->T    : "
        f"{not args.disable_i2t_attention_sharing}"
    )
    logger.info(f"  Loss weights A/B      : {tuple(args.loss_weights)}")
    logger.info(f"  Gradient checkpointing: {args.gradient_checkpointing}")

    global_step = 0
    first_epoch = 0
    resume_path = _resolve_resume_checkpoint(
        args.output_dir,
        args.resume_from_checkpoint,
    )
    if args.resume_from_checkpoint and resume_path is None:
        accelerator.print(
            "Requested checkpoint was not found; starting from scratch."
        )
    if resume_path is not None:
        accelerator.print(f"Resuming from {resume_path}")
        try:
            accelerator.load_state(resume_path)
            accelerator.print(
                "  Full model/optimizer/scheduler/RNG state restored."
            )
        except Exception as error:
            accelerator.print(
                "  [WARN] Full-state resume failed: "
                f"{type(error).__name__}: {error}"
            )
            accelerator.print(
                "  [WARN] Falling back to Pair LoRA/TAN weights only."
            )
            load_pair_adapters(
                accelerator.unwrap_model(pair_model),
                resume_path,
            )
            resumed_step = int(Path(resume_path).name.rsplit("-", 1)[1])
            for _ in range(resumed_step * accelerator.num_processes):
                lr_scheduler.step()

        global_step = int(Path(resume_path).name.rsplit("-", 1)[1])
        first_epoch = global_step // update_steps_per_epoch

    progress_bar = tqdm(
        range(args.max_train_steps),
        initial=global_step,
        desc="Pair steps",
        disable=not accelerator.is_local_main_process,
    )
    train_total_loss = 0.0
    train_loss_a = 0.0
    train_loss_b = 0.0

    for epoch in range(first_epoch, args.num_train_epochs):
        pair_model.train()
        for batch in train_dataloader:
            with accelerator.accumulate(pair_model):
                pixels_a = batch["pixel_values_a"].to(
                    accelerator.device,
                    dtype=weight_dtype,
                )
                pixels_b = batch["pixel_values_b"].to(
                    accelerator.device,
                    dtype=weight_dtype,
                )
                latents_a = vae_encode_batch(vae, pixels_a)
                latents_b = vae_encode_batch(vae, pixels_b)

                cap_feats = []
                for text_embed in batch["text_embeds"]:
                    if (
                        args.proportion_empty_prompts > 0
                        and random.random()
                        < args.proportion_empty_prompts
                    ):
                        selected = empty_text_embed
                    else:
                        selected = text_embed
                    cap_feats.append(
                        selected.to(
                            accelerator.device,
                            dtype=weight_dtype,
                        )
                    )

                output = paired_flow_matching_loss(
                    model=pair_model,
                    latents_a=latents_a,
                    latents_b=latents_b,
                    cap_feats=cap_feats,
                    loss_weights=tuple(args.loss_weights),
                    use_i2t_attention_sharing=(
                        not args.disable_i2t_attention_sharing
                    ),
                    noise_offset=args.noise_offset,
                    use_pyramid_noise=args.pyramid_noise,
                )
                local_outputs_finite = torch.stack(
                    [
                        torch.isfinite(output.loss),
                        torch.isfinite(output.loss_a),
                        torch.isfinite(output.loss_b),
                    ]
                ).all()
                all_outputs_finite = accelerator.gather(
                    local_outputs_finite.to(torch.int32).reshape(1)
                ).bool().all()
                if not bool(all_outputs_finite.item()):
                    unwrapped = accelerator.unwrap_model(
                        pair_model,
                        keep_fp32_wrapper=False,
                    )
                    bad_parameters = _find_nonfinite_trainables(unwrapped)
                    raise FloatingPointError(
                        "Non-finite pair loss before backward at "
                        f"global_step={global_step}, "
                        f"rank={accelerator.process_index}; "
                        f"loss={output.loss.detach().item()}, "
                        f"loss_a={output.loss_a.detach().item()}, "
                        f"loss_b={output.loss_b.detach().item()}, "
                        f"nonfinite_trainables={bad_parameters or 'none'}"
                    )
                batch_size = latents_a.shape[0]
                gathered_total = accelerator.gather(
                    output.loss.detach().repeat(batch_size)
                ).mean()
                gathered_a = accelerator.gather(
                    output.loss_a.detach().repeat(batch_size)
                ).mean()
                gathered_b = accelerator.gather(
                    output.loss_b.detach().repeat(batch_size)
                ).mean()
                accumulation = args.gradient_accumulation_steps
                train_total_loss += gathered_total.item() / accumulation
                train_loss_a += gathered_a.item() / accumulation
                train_loss_b += gathered_b.item() / accumulation

                accelerator.backward(output.loss)
                grad_norm_value = None
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(
                        parameters_to_optimize,
                        args.max_grad_norm,
                    )
                    grad_norm_tensor = torch.as_tensor(
                        grad_norm,
                        device=accelerator.device,
                        dtype=torch.float32,
                    )
                    grad_norm_value = float(grad_norm_tensor.item())
                    if not bool(torch.isfinite(grad_norm_tensor).item()):
                        unwrapped = accelerator.unwrap_model(
                            pair_model,
                            keep_fp32_wrapper=False,
                        )
                        bad_gradients = _find_nonfinite_trainables(
                            unwrapped,
                            gradients=True,
                        )
                        raise FloatingPointError(
                            "Non-finite gradient norm before optimizer.step at "
                            f"global_step={global_step}, "
                            f"rank={accelerator.process_index}; "
                            f"nonfinite_gradients={bad_gradients or 'none'}"
                        )
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                progress_bar.update(1)
                if log_with is not None:
                    accelerator.log(
                        {
                            "train_loss": train_total_loss,
                            "loss_a": train_loss_a,
                            "loss_b": train_loss_b,
                            "lr": lr_scheduler.get_last_lr()[0],
                            "grad_norm": grad_norm_value,
                        },
                        step=global_step,
                    )
                train_total_loss = 0.0
                train_loss_a = 0.0
                train_loss_b = 0.0

                if global_step % args.checkpointing_steps == 0:
                    if accelerator.is_main_process:
                        _prune_checkpoints(
                            args.output_dir,
                            args.checkpoints_total_limit,
                        )
                    accelerator.wait_for_everyone()
                    save_path = os.path.join(
                        args.output_dir,
                        f"checkpoint-{global_step}",
                    )
                    # Accelerate save_state contains collectives: all ranks call.
                    accelerator.save_state(save_path)
                    if accelerator.is_main_process:
                        logger.info(f"Checkpoint saved: {save_path}")

            progress_bar.set_postfix(
                loss=f"{output.loss.detach().item():.4f}",
                loss_a=f"{output.loss_a.detach().item():.4f}",
                loss_b=f"{output.loss_b.detach().item():.4f}",
                grad_norm=(
                    f"{grad_norm_value:.3g}"
                    if grad_norm_value is not None
                    else "n/a"
                ),
                lr=f"{lr_scheduler.get_last_lr()[0]:.2e}",
            )
            if global_step >= run_stop_step:
                break
        if global_step >= run_stop_step:
            break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process and not args.skip_final_save:
        unwrapped = accelerator.unwrap_model(
            pair_model,
            keep_fp32_wrapper=False,
        )
        save_pair_adapters(unwrapped, args.output_dir)
        logger.info(f"Final pair adapters saved: {args.output_dir}")
    elif accelerator.is_main_process:
        logger.info("Skipping final pair adapter save (--skip_final_save).")
    accelerator.end_training()


if __name__ == "__main__":
    main(parse_args())
