#!/usr/bin/env python
"""Generate the 107 `show/` prompts with Z-Image + a PEFT LoRA adapter.

Mirrors the generation path in ``eval_lora.py``:
  load_from_local_dir -> PeftModel.from_pretrained -> merge_and_unload
  -> zimage.pipeline.generate_with_offload

Launched under ``accelerate launch`` / ``torchrun``; work is sharded by global
index so multi-GPU output is bit-identical to a single-GPU run (filenames and
per-sample seeds are keyed by the global index, not the shard position).

Run it via ``scripts/sample/sample_show107_zimage.sh``.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.distributed as dist
from tqdm.auto import tqdm

# ---- project paths: repo root is two levels up from scripts/sample/ ----
_PROJECT_DIR = Path(__file__).resolve().parents[2]
_ZIMAGE_SRC = str(_PROJECT_DIR / "src")
if _ZIMAGE_SRC not in sys.path:
    sys.path.insert(0, _ZIMAGE_SRC)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from show107_plan import add_plan_args, ensure_plan, resolve_project_path  # noqa: E402

from utils import load_from_local_dir, set_attention_backend  # noqa: E402
from zimage.pipeline import generate_with_offload  # noqa: E402

DEFAULT_MODEL_PATH = "/instrument/micro_img/users/wanghuihan/weights/z-image-base"
DEFAULT_LORA_PATH = "outputs/lora_zimage_base_v2_stratified/lora_adapter"
DEFAULT_NEGATIVE_PROMPT = "low quality, blurry, distorted, watermark, text overlay"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample the 107 show/ prompts with Z-Image + LoRA."
    )
    add_plan_args(parser)
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--lora_path",
        type=str,
        default=DEFAULT_LORA_PATH,
        help="PEFT adapter directory (contains adapter_config.json). "
        "Pass an empty string to sample the base model with no LoRA.",
    )
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=4.0)
    parser.add_argument("--negative_prompt", type=str, default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument(
        "--cfg_normalization", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Per-sample seed is seed + global_index. Use -1 for unfixed seeds.",
    )
    parser.add_argument(
        "--no_cpu_offload",
        action="store_true",
        help="Keep all components resident on GPU (needs ~24GB+; faster).",
    )
    return parser.parse_args()


def maybe_init_dist() -> tuple[int, int, int]:
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return 0, 1, 0
    try:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return dist.get_rank(), dist.get_world_size(), local_rank
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] DDP init failed ({exc}); falling back to single-GPU mode.", flush=True)
        return 0, 1, 0


def barrier(world: int) -> None:
    if world > 1 and dist.is_available() and dist.is_initialized():
        dist.barrier()


def cleanup_dist() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def load_components(args: argparse.Namespace, device: str, rank: int) -> dict[str, Any]:
    cpu_offload = not args.no_cpu_offload
    load_device = "cpu" if cpu_offload else device
    if rank == 0:
        print(
            f"=== Loading Z-Image (path={args.model_path} device={load_device} "
            f"offload={cpu_offload}) ===",
            flush=True,
        )
    components = load_from_local_dir(args.model_path, device=load_device, dtype=torch.bfloat16)
    set_attention_backend(os.environ.get("ZIMAGE_ATTENTION", "_native_flash"))

    lora_path = (args.lora_path or "").strip()
    if lora_path:
        if rank == 0:
            print(f"=== Merging LoRA adapter: {lora_path} ===", flush=True)
        from peft import PeftModel

        transformer = components["transformer"]
        if not cpu_offload:
            transformer.to("cpu")
        lora_model = PeftModel.from_pretrained(transformer, lora_path)
        merged = lora_model.merge_and_unload()
        if not cpu_offload:
            merged.to(device)
        components["transformer"] = merged
        del transformer, lora_model
        gc.collect()
        torch.cuda.empty_cache()
    elif rank == 0:
        print("=== No LoRA path given; sampling the BASE model ===", flush=True)
    return components


def generate(args: argparse.Namespace, plan: dict[str, Any], rank: int, world: int, local_rank: int) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Z-Image sampling.")

    device = f"cuda:{local_rank}"
    cpu_offload = not args.no_cpu_offload
    output_dir = resolve_project_path(args.output_dir)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    components = load_components(args, device, rank)

    samples = plan["samples"]
    shard = [(i, s) for i, s in enumerate(samples) if i % world == rank]
    pbar = tqdm(shard, desc=f"Z-Image show107 r{rank}/{world}", disable=(rank != 0))
    for global_idx, sample in pbar:
        out_path = image_dir / sample["output_relpath"]
        if out_path.exists():
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)

        generator = None
        if args.seed is not None and args.seed >= 0:
            generator = torch.Generator(device).manual_seed(args.seed + global_idx)

        images = generate_with_offload(
            prompt=sample["text"],
            negative_prompt=args.negative_prompt,
            **components,
            height=args.resolution,
            width=args.resolution,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            cfg_normalization=args.cfg_normalization,
            max_sequence_length=args.max_sequence_length,
            generator=generator,
            device=device,
            cpu_offload=cpu_offload,
        )
        images[0].save(out_path)
        torch.cuda.empty_cache()

    del components
    gc.collect()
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
