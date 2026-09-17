#!/usr/bin/env python
"""Sample Qwen-Image LoRA checkpoints on one prompt per Uni leaf folder."""

from __future__ import annotations

import argparse
import json
import os
import random
import secrets
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from diffusers import QwenImagePipeline
from tqdm.auto import tqdm


DEFAULT_MODEL_PATH = "/instrument/micro_img/users/wanghuihan/weights/Qwen-Image"
DEFAULT_JSONL_PATH = "data/0428uniset_v4.jsonl"
DEFAULT_DATA_ROOT = (
    "/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/"
    "1st_remove_watermark/data_v1_all_remove_bar"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Qwen-Image LoRA samples from one prompt per Uni leaf folder."
    )
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--jsonl_path", type=str, default=DEFAULT_JSONL_PATH)
    parser.add_argument("--data_root", type=str, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--sampling_plan", type=str, default=None)
    parser.add_argument("--reuse_existing_plan", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--prompt_field", type=str, default="structural_prompt_gpt")
    parser.add_argument(
        "--prompt_fallback_fields",
        type=str,
        default="structural_prompt_gpt,detailed_caption_gpt,detailed_caption,tag_prompt_gpt",
    )
    parser.add_argument("--max_prompt_folders", type=int, default=0)
    parser.add_argument("--prompts_per_leaf", type=int, default=1)
    parser.add_argument(
        "--prompt_pick_seed",
        type=str,
        default="",
        help="Empty means first prompt per leaf; use an int or 'random' to shuffle leaf/prompt choices.",
    )

    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--true_cfg_scale", type=float, default=4.0)
    parser.add_argument("--negative_prompt", type=str, default=" ")
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=None, help="Optional generation seed base. Omit for unfixed seeds.")
    parser.add_argument("--torch_dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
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


def resolve_project_path(path: str) -> Path:
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return (Path.cwd() / p).resolve()


def image_path_from(item: dict[str, Any]) -> str:
    raw = item.get("images") or item.get("image") or item.get("file_name") or "synthetic_prompt/no_reference.png"
    if isinstance(raw, list):
        raw = raw[0] if raw else "synthetic_prompt/no_reference.png"
    return str(raw)


def relative_image_path(image_path: str, data_root: Path, line_idx: int) -> Path:
    if image_path and image_path != "synthetic_prompt/no_reference.png":
        path = Path(image_path)
        if path.is_absolute():
            try:
                return path.resolve().relative_to(data_root)
            except ValueError:
                return Path(*path.parts[-3:]) if len(path.parts) >= 3 else Path(path.name)
        return path
    return Path("synthetic_prompt") / f"line_{line_idx + 1:06d}.png"


def choose_prompt(item: dict[str, Any], fallback_fields: list[str]) -> tuple[str, str]:
    for field in fallback_fields:
        value = item.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip(), field
    return "", "empty"


def parse_prompt_pick_seed(raw: str) -> int | None:
    raw = (raw or "").strip()
    if not raw:
        return None
    if raw.lower() == "random":
        return secrets.randbits(63)
    return int(raw)


def build_sampling_plan(args: argparse.Namespace, plan_path: Path) -> dict[str, Any]:
    jsonl_path = resolve_project_path(args.jsonl_path)
    data_root = resolve_project_path(args.data_root)
    fallback_fields = [x.strip() for x in args.prompt_fallback_fields.split(",") if x.strip()]
    if args.prompt_field and args.prompt_field not in fallback_fields:
        fallback_fields.insert(0, args.prompt_field)
    if args.prompts_per_leaf <= 0:
        raise ValueError("--prompts_per_leaf must be positive")
    if args.max_prompt_folders < 0:
        raise ValueError("--max_prompt_folders must be >= 0")
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL not found: {jsonl_path}")

    leaf_candidates: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if not line.strip():
                continue
            item = json.loads(line)
            prompt_text, used_field = choose_prompt(item, fallback_fields)
            if not prompt_text:
                continue
            image_path = image_path_from(item)
            rel_image = relative_image_path(image_path, data_root, line_idx)
            leaf_dir = str(rel_image.parent)
            leaf_candidates.setdefault(leaf_dir, []).append(
                {
                    "line_idx": line_idx,
                    "file_name": image_path,
                    "rel_image": str(rel_image),
                    "leaf_dir": leaf_dir,
                    "text": prompt_text,
                    "prompt_field": used_field,
                }
            )

    leaf_items = list(leaf_candidates.items())
    prompt_pick_seed = parse_prompt_pick_seed(args.prompt_pick_seed)
    if prompt_pick_seed is not None:
        rng = random.Random(prompt_pick_seed)
        rng.shuffle(leaf_items)
        for _, candidates in leaf_items:
            rng.shuffle(candidates)

    if args.max_prompt_folders > 0:
        leaf_items = leaf_items[: args.max_prompt_folders]

    samples: list[dict[str, Any]] = []
    for leaf_idx, (_, candidates) in enumerate(leaf_items):
        for leaf_prompt_idx, candidate in enumerate(candidates[: args.prompts_per_leaf]):
            rel_image = Path(candidate["rel_image"])
            output_relpath = str(rel_image)
            samples.append(
                {
                    "index": len(samples),
                    "file_name": candidate["file_name"],
                    "output_relpath": output_relpath,
                    "text": candidate["text"],
                    "sample_id": f"uni_leaf_{leaf_idx:06d}_prompt_{leaf_prompt_idx:02d}",
                    "source_dataset": "uni_0428uniset_v4",
                    "source_line": candidate["line_idx"] + 1,
                    "leaf_dir": candidate["leaf_dir"],
                    "leaf_prompt_idx": leaf_prompt_idx,
                    "leaf_prompt_count": min(len(candidates), args.prompts_per_leaf),
                    "prompt_field": candidate["prompt_field"],
                }
            )

    plan = {
        "total": len(samples),
        "prompt_count": len(samples),
        "leaf_folder_count": len(leaf_candidates),
        "selected_leaf_folder_count": len(leaf_items),
        "source_jsonl": str(jsonl_path),
        "data_root": str(data_root),
        "prompt_field": args.prompt_field,
        "prompt_fallback_fields": fallback_fields,
        "max_prompt_folders": args.max_prompt_folders,
        "prompts_per_leaf": args.prompts_per_leaf,
        "prompt_pick_seed": prompt_pick_seed,
        "fixed_generation_seed": args.seed,
        "samples": samples,
    }
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return plan


def load_plan(args: argparse.Namespace, plan_path: Path, rank: int) -> dict[str, Any] | None:
    if args.reuse_existing_plan and plan_path.exists():
        if rank == 0:
            print(f"Reusing sampling plan: {plan_path}", flush=True)
        return None
    if rank == 0:
        plan = build_sampling_plan(args, plan_path)
        print(f"Wrote sampling plan: {plan_path}", flush=True)
        print(
            f"Leaf folders: {plan['leaf_folder_count']} selected: {plan['selected_leaf_folder_count']} "
            f"samples: {plan['total']}",
            flush=True,
        )
    return None


def torch_dtype(name: str) -> torch.dtype:
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[name]


def output_path_for(output_root: Path, sample: dict[str, Any]) -> Path:
    relpath = Path(sample["output_relpath"])
    suffix = relpath.suffix or ".png"
    if relpath.suffix:
        return output_root / relpath
    return output_root / relpath.with_suffix(suffix)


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

    print(f"[rank {rank}] loading LoRA from {args.lora_path}", flush=True)
    pipe.load_lora_weights(args.lora_path)
    if args.cpu_offload:
        pipe.enable_model_cpu_offload(gpu_id=local_rank)
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    samples = plan["samples"]
    shard = [(i, sample) for i, sample in enumerate(samples) if i % world == rank]
    pbar = tqdm(shard, desc=f"Qwen LoRA sampling r{rank}/{world}", disable=(rank != 0))
    for global_idx, sample in pbar:
        out_path = output_path_for(image_dir, sample)
        if out_path.exists():
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)

        generator = None
        if args.seed is not None:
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
    plan_path = resolve_project_path(args.sampling_plan) if args.sampling_plan else output_dir / "sampling_plan.json"

    try:
        load_plan(args, plan_path, rank)
        barrier(world)
        with plan_path.open("r", encoding="utf-8") as f:
            plan = json.load(f)
        if rank == 0:
            print(f"Sampling {plan['total']} prompts; fixed_generation_seed={args.seed}", flush=True)
        generate(args, plan, rank, world, local_rank)
        barrier(world)
        if rank == 0:
            done_path = output_dir / "_SUCCESS"
            done_path.write_text("ok\n", encoding="utf-8")
            print(f"Done. Images: {output_dir / 'images'}", flush=True)
    finally:
        cleanup_dist()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
