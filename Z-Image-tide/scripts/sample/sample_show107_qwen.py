#!/usr/bin/env python
"""Generate the 107 `show/` prompts with Qwen-Image + a diffusers LoRA.

Mirrors the generation path in ``scripts/sample/sample_qwen_lora_from_plan.py``:
  QwenImagePipeline.from_pretrained -> pipe.load_lora_weights -> pipe(...)

Shares ``show107_plan.py`` with the Z-Image sampler, so both backends run the
exact same prompts in the same order and write the same output layout — the
two output trees can be diffed file-for-file.

Run it via ``scripts/sample/sample_show107_qwen.sh``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.distributed as dist
from diffusers import QwenImagePipeline
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from show107_plan import add_plan_args, ensure_plan, resolve_project_path  # noqa: E402

DEFAULT_MODEL_PATH = "/instrument/micro_img/users/wanghuihan/weights/Qwen-Image"
DEFAULT_LORA_PATH = "outputs/qwen_image_lora_0428uniset_v4_promptmix_v1/checkpoint-29952"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample the 107 show/ prompts with Qwen-Image + LoRA."
    )
    add_plan_args(parser)
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--lora_path",
        type=str,
        default=DEFAULT_LORA_PATH,
        help="Directory holding pytorch_lora_weights.safetensors, or the file itself. "
        "Pass an empty string to sample the base model with no LoRA.",
    )
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--true_cfg_scale", type=float, default=4.0)
    parser.add_argument("--negative_prompt", type=str, default=" ")
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Per-sample seed is seed + global_index. Use -1 for unfixed seeds.",
    )
    parser.add_argument(
        "--torch_dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"]
    )
    parser.add_argument("--enable_vae_tiling", action="store_true")
    parser.add_argument("--enable_vae_slicing", action="store_true")
    parser.add_argument("--cpu_offload", action="store_true")
    return parser.parse_args()


def maybe_init_dist() -> tuple[int, int, int]:
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return 0, 1, 0
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world <= 1:
        return rank, world, local_rank
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return rank, world, local_rank


def barrier(world: int) -> None:
    if world > 1 and dist.is_available() and dist.is_initialized():
        dist.barrier()


def cleanup_dist() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def torch_dtype(name: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def generate(args: argparse.Namespace, plan: dict[str, Any], rank: int, world: int, local_rank: int) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Qwen-Image sampling.")

    device = torch.device(f"cuda:{local_rank}")
    dtype = torch_dtype(args.torch_dtype)
    output_dir = resolve_project_path(args.output_dir)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    print(f"[rank {rank}] loading Qwen-Image from {args.model_path}", flush=True)
    pipe = QwenImagePipeline.from_pretrained(args.model_path, torch_dtype=dtype)
    if args.enable_vae_tiling:
        pipe.vae.enable_tiling()
    if args.enable_vae_slicing:
        pipe.vae.enable_slicing()

    lora_path = (args.lora_path or "").strip()
    if lora_path:
        print(f"[rank {rank}] loading LoRA from {lora_path}", flush=True)
        pipe.load_lora_weights(lora_path)
    else:
        print(f"[rank {rank}] no LoRA path given; sampling the BASE model", flush=True)

    if args.cpu_offload:
        pipe.enable_model_cpu_offload(gpu_id=local_rank)
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    samples = plan["samples"]
    shard = [(i, s) for i, s in enumerate(samples) if i % world == rank]
    pbar = tqdm(shard, desc=f"Qwen show107 r{rank}/{world}", disable=(rank != 0))
    for global_idx, sample in pbar:
        out_path = image_dir / sample["output_relpath"]
        if out_path.exists():
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)

        generator = None
        if args.seed is not None and args.seed >= 0:
            generator = torch.Generator(device=device).manual_seed(args.seed + global_idx)

        image = pipe(
            prompt=sample["text"],
            negative_prompt=args.negative_prompt,
            width=args.resolution,
            height=args.resolution,
            num_inference_steps=args.num_inference_steps,
            true_cfg_scale=args.true_cfg_scale,
            generator=generator,
            max_sequence_length=args.max_sequence_length,
        ).images[0]
        image.save(out_path)
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    rank, world, local_rank = maybe_init_dist()
    output_dir = resolve_project_path(args.output_dir)
    plan_path = (
        resolve_project_path(args.sampling_plan)
        if args.sampling_plan
        else output_dir / "sampling_plan.json"
    )

    try:
        ensure_plan(args, plan_path, rank)
        barrier(world)
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if rank == 0:
            print(
                f"Sampling {plan['total']} images "
                f"({plan['prompt_count']}/{plan['requested_count']} prompts resolved); "
                f"seed={args.seed}",
                flush=True,
            )
        generate(args, plan, rank, world, local_rank)
        barrier(world)
        if rank == 0:
            (output_dir / "_SUCCESS").write_text("ok\n", encoding="utf-8")
            print(f"Done. Images: {output_dir / 'images'}", flush=True)
    finally:
        cleanup_dist()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
