#!/usr/bin/env python
"""Sample the fluorescence class_tag prompt set with Z-Image + a PEFT LoRA adapter.

Validation sampler for the fluorescence LoRA line. The prompt set is the
de-duplicated ``class_tag`` field of the training jsonl (16 combinations of
cell type x magnification x staining x image type), so one round covers every
condition the LoRA was trained on.

Mirrors the generation path in ``sample_show107_zimage.py``:
  load_from_local_dir -> PeftModel.from_pretrained -> merge_and_unload
  -> zimage.pipeline.generate_with_offload

Per-sample seed is ``seed + global_index``, keyed by the global index rather
than the shard position, so output is identical across GPU counts AND stable
across checkpoints -- flipping through checkpoint-N/contact_sheet.png shows
only the model changing, not the noise.

Launched by ``scripts/sample/sample_lora_fluorescence_loop.sh``.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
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

from utils import load_from_local_dir, set_attention_backend  # noqa: E402
from zimage.pipeline import generate_with_offload  # noqa: E402

DEFAULT_MODEL_PATH = "/instrument/micro_img/users/wanghuihan/weights/z-image-base"
DEFAULT_JSONL = (
    "/instrument/micro_img/users/chenjiatian/code/TIDE_cjt/data_info/0727fluorescence.jsonl"
)
DEFAULT_NEGATIVE_PROMPT = "low quality, blurry, distorted, watermark, text overlay"
DEFAULT_FONT = _PROJECT_DIR / "fonts" / "NotoSerifCJKsc-Regular.otf"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sample fluorescence class_tag prompts.")
    p.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    p.add_argument("--lora_path", type=str, default="",
                   help="PEFT adapter dir (contains adapter_config.json). "
                        "Empty = sample the base model with no LoRA.")
    p.add_argument("--jsonl_path", type=str, default=DEFAULT_JSONL,
                   help="Training jsonl; the prompt set is its unique caption values.")
    p.add_argument("--caption_field", type=str, default="class_tag")
    p.add_argument("--output_dir", type=str, required=True)

    p.add_argument("--samples_per_prompt", type=int, default=2)
    p.add_argument("--max_prompts", type=int, default=0, help="0 = all unique prompts.")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=4.0)
    p.add_argument("--negative_prompt", type=str, default=DEFAULT_NEGATIVE_PROMPT)
    p.add_argument("--cfg_normalization", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max_sequence_length", type=int, default=512)
    p.add_argument("--seed", type=int, default=42,
                   help="Per-sample seed is seed + global_index. Use -1 for unfixed.")
    p.add_argument("--no_cpu_offload", action="store_true",
                   help="Keep every component resident on GPU (faster, needs ~20GB+). "
                        "Default offloads sequentially, peaking around 12GB.")
    p.add_argument("--contact_sheet_thumb", type=int, default=256,
                   help="Thumbnail edge in the contact sheet; 0 disables the sheet.")
    return p.parse_args()


# ============================================================
# Prompt set
# ============================================================

def _slugify(caption: str, fallback_idx: int) -> str:
    """`cell type: 4T1; magnification: 10x; ...` -> `4T1_10x_pi_detection`."""
    parts = []
    for chunk in caption.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        value = chunk.split(":", 1)[1] if ":" in chunk else chunk
        value = re.sub(r"[^0-9A-Za-z]+", "-", value.strip()).strip("-")
        if value:
            parts.append(value)
    slug = "_".join(parts)
    return slug[:120] if slug else f"prompt-{fallback_idx:03d}"


def build_plan(args: argparse.Namespace) -> list[dict[str, Any]]:
    """De-duplicate captions into a deterministic, index-stable prompt list.

    Sorted by caption text so the global index of a given prompt never shifts
    between runs -- that is what makes per-sample seeds comparable across
    checkpoints.
    """
    captions: dict[str, int] = {}
    with open(args.jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            cap = item.get(args.caption_field, "")
            if cap:
                captions[cap] = captions.get(cap, 0) + 1
    if not captions:
        raise ValueError(
            f"No non-empty '{args.caption_field}' found in {args.jsonl_path}"
        )

    ordered = sorted(captions)
    if args.max_prompts > 0:
        ordered = ordered[: args.max_prompts]

    plan: list[dict[str, Any]] = []
    for pi, cap in enumerate(ordered):
        slug = _slugify(cap, pi)
        for si in range(args.samples_per_prompt):
            plan.append({
                "global_index": len(plan),
                "prompt_index": pi,
                "sample_index": si,
                "text": cap,
                "slug": slug,
                "train_count": captions[cap],
                "output_relpath": f"{slug}/{si:02d}.png",
            })
    return plan


# ============================================================
# Distributed helpers (same contract as sample_show107_zimage.py)
# ============================================================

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
        print(f"[WARN] DDP init failed ({exc}); falling back to single-GPU.", flush=True)
        return 0, 1, 0


def barrier(world: int) -> None:
    if world > 1 and dist.is_available() and dist.is_initialized():
        dist.barrier()


def cleanup_dist() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# ============================================================
# Model
# ============================================================

def load_components(args: argparse.Namespace, device: str, rank: int) -> dict[str, Any]:
    cpu_offload = not args.no_cpu_offload
    load_device = "cpu" if cpu_offload else device
    if rank == 0:
        print(f"=== Loading Z-Image (device={load_device} offload={cpu_offload}) ===",
              flush=True)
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


def generate(args: argparse.Namespace, plan: list[dict[str, Any]],
             rank: int, world: int, local_rank: int) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Z-Image sampling.")

    device = f"cuda:{local_rank}"
    cpu_offload = not args.no_cpu_offload
    image_dir = Path(args.output_dir) / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    shard = [s for s in plan if s["global_index"] % world == rank]
    todo = [s for s in shard if not (image_dir / s["output_relpath"]).exists()]
    if rank == 0:
        print(f"Shard {rank}/{world}: {len(todo)}/{len(shard)} images to generate "
              f"({len(plan) - len(todo)} already on disk, skipped)", flush=True)
    if not todo:
        return

    components = load_components(args, device, rank)

    for sample in tqdm(todo, desc=f"fluorescence r{rank}/{world}", disable=(rank != 0)):
        out_path = image_dir / sample["output_relpath"]
        out_path.parent.mkdir(parents=True, exist_ok=True)

        generator = None
        if args.seed is not None and args.seed >= 0:
            generator = torch.Generator(device).manual_seed(args.seed + sample["global_index"])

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


# ============================================================
# Contact sheet (one row per prompt) -- never fatal
# ============================================================

def build_contact_sheet(args: argparse.Namespace, plan: list[dict[str, Any]],
                        step_label: str) -> None:
    thumb = args.contact_sheet_thumb
    if thumb <= 0:
        return
    try:
        from PIL import Image, ImageDraw, ImageFont

        image_dir = Path(args.output_dir) / "images"
        rows: dict[int, dict[str, Any]] = {}
        for s in plan:
            rows.setdefault(s["prompt_index"], {"text": s["text"], "paths": []})
            rows[s["prompt_index"]]["paths"].append(image_dir / s["output_relpath"])

        n_rows = len(rows)
        n_cols = max(len(r["paths"]) for r in rows.values())
        label_w, pad, header = 320, 6, 44
        sheet_w = label_w + n_cols * (thumb + pad) + pad
        sheet_h = header + n_rows * (thumb + pad) + pad
        sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
        draw = ImageDraw.Draw(sheet)

        try:
            font = ImageFont.truetype(str(DEFAULT_FONT), 15)
            head_font = ImageFont.truetype(str(DEFAULT_FONT), 22)
        except Exception:  # noqa: BLE001
            font = head_font = ImageFont.load_default()

        draw.text((pad, 10), f"{step_label}   seed={args.seed}   "
                             f"cfg={args.guidance_scale}   steps={args.num_inference_steps}",
                  fill="black", font=head_font)

        for ri, pi in enumerate(sorted(rows)):
            y = header + ri * (thumb + pad)
            # wrap the class_tag onto its own lines, one k:v per line
            lines = [c.strip() for c in rows[pi]["text"].split(";") if c.strip()]
            for li, line in enumerate(lines[:4]):
                draw.text((pad, y + 4 + li * 18), line[:56], fill="black", font=font)
            for ci, path in enumerate(rows[pi]["paths"]):
                x = label_w + ci * (thumb + pad)
                if path.exists():
                    im = Image.open(path).convert("RGB").resize((thumb, thumb))
                    sheet.paste(im, (x, y))
                else:
                    draw.rectangle([x, y, x + thumb, y + thumb], outline="red")

        out = Path(args.output_dir) / "contact_sheet.png"
        sheet.save(out)
        print(f"Contact sheet: {out}", flush=True)
    except Exception as exc:  # noqa: BLE001
        # A broken sheet must never fail the sampling round.
        print(f"[WARN] contact sheet failed: {type(exc).__name__}: {exc}", flush=True)


def main() -> None:
    args = parse_args()
    rank, world, local_rank = maybe_init_dist()
    output_dir = Path(args.output_dir)

    try:
        plan = build_plan(args)
        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "prompts.json").write_text(
                json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
            n_prompts = len({s["prompt_index"] for s in plan})
            print(f"Sampling {len(plan)} images = {n_prompts} unique "
                  f"'{args.caption_field}' x {args.samples_per_prompt}; seed={args.seed}",
                  flush=True)
        barrier(world)

        generate(args, plan, rank, world, local_rank)
        barrier(world)

        if rank == 0:
            build_contact_sheet(args, plan, output_dir.name)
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
