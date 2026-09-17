"""Precompute Qwen-Image prompt embeddings for LoRA/TIDE training.

The default output is a dedicated subdirectory under:
  ../../data/lora_cache/qwen_0428uniset_v4_text_embeddings_bf16

Run from the project root, for example:
  python -m src_qwen_lora.precompute_text_embedding_cache --batch_size 4

For multi-GPU runs, launch with accelerate. Each rank writes a disjoint shard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import torch
from accelerate import Accelerator
from diffusers import QwenImagePipeline
from tqdm.auto import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = "/instrument/micro_img/users/wanghuihan/weights/Qwen-Image"
DEFAULT_METADATA_PATH = "data/0428uniset_v4.jsonl"
DEFAULT_CACHE_ROOT = "../../data/lora_cache"
DEFAULT_CACHE_NAME = "qwen_0428uniset_v4_text_embeddings_bf16"
DEFAULT_PROMPT_FIELDS = (
    "structural_prompt_gpt,detailed_caption_gpt,detailed_caption,tag_prompt_gpt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute Qwen-Image text embedding cache in bf16/fp16/fp32."
    )
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--metadata_path", type=str, default=DEFAULT_METADATA_PATH)
    parser.add_argument(
        "--cache_root",
        type=str,
        default=DEFAULT_CACHE_ROOT,
        help="Root cache directory. Relative paths are resolved from the project root.",
    )
    parser.add_argument(
        "--cache_name",
        type=str,
        default=DEFAULT_CACHE_NAME,
        help="Dedicated subdirectory name created inside cache_root.",
    )
    parser.add_argument(
        "--prompt_fields",
        type=str,
        default=DEFAULT_PROMPT_FIELDS,
        help=(
            "Comma-separated prompt fields to cache. Items may be field names or "
            "field:weight pairs; weights are ignored here."
        ),
    )
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--device", type=str, default=None, help="Override accelerate device, e.g. cpu or cuda.")
    parser.add_argument("--limit", type=int, default=None, help="Optional debug limit.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--include_empty_prompt",
        action="store_true",
        help="Also cache the empty prompt under field name __empty__.",
    )
    return parser.parse_args()


def resolve_path(path: str) -> Path:
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def torch_dtype(name: str) -> torch.dtype:
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[name]


def parse_prompt_fields(spec: str) -> list[str]:
    fields: list[str] = []
    seen: set[str] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        field = part.split(":", 1)[0].strip()
        if field and field not in seen:
            fields.append(field)
            seen.add(field)
    if not fields:
        raise ValueError("--prompt_fields produced no fields")
    return fields


def get_image_path(item: dict) -> str:
    if "images" in item:
        return item["images"]
    return item.get("file_name", "")


def fallback_caption(item: dict) -> str:
    for field in ("detailed_caption", "text", "tag_prompt"):
        value = item.get(field, "")
        if value:
            return str(value)
    return ""


def effective_prompts(item: dict, prompt_fields: Iterable[str], include_empty_prompt: bool) -> OrderedDict[str, str]:
    prompt_fields = list(prompt_fields)
    first_non_empty = ""
    for field in prompt_fields:
        value = item.get(field, "")
        if value:
            first_non_empty = str(value)
            break
    if not first_non_empty:
        first_non_empty = fallback_caption(item)

    prompts: OrderedDict[str, str] = OrderedDict()
    for field in prompt_fields:
        value = item.get(field, "")
        prompts[field] = str(value) if value else first_non_empty
    if include_empty_prompt:
        prompts["__empty__"] = ""
    return prompts


def sample_key(index: int, item: dict) -> str:
    raw = item.get("sample_key") or get_image_path(item) or str(index)
    return str(raw)


def cache_relpath(index: int, key: str) -> str:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    shard = f"{index // 1000:05d}"
    return f"samples/{shard}/{index:08d}_{digest}.pt"


def load_metadata(path: Path, limit: int | None) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records


def encode_batch(
    pipe: QwenImagePipeline,
    prompts: list[str],
    device: torch.device,
    max_sequence_length: int,
    save_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.inference_mode():
        prompt_embeds, prompt_embeds_mask = pipe.encode_prompt(
            prompts,
            device=device,
            max_sequence_length=max_sequence_length,
        )
    return prompt_embeds.detach().cpu().to(save_dtype), prompt_embeds_mask.detach().cpu().to(torch.bool)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")


def index_entry(index: int, item: dict, output_dir: Path, prompt_fields: list[str], include_empty_prompt: bool) -> dict:
    key = sample_key(index, item)
    relpath = cache_relpath(index, key)
    return {
        "sample_index": index,
        "sample_key": key,
        "cache_relpath": relpath,
        "cache_path": str(output_dir / relpath),
        "fields": list(effective_prompts(item, prompt_fields, include_empty_prompt).keys()),
    }


def main() -> None:
    args = parse_args()
    accelerator = Accelerator()
    rank = accelerator.process_index
    world_size = accelerator.num_processes

    metadata_path = resolve_path(args.metadata_path)
    cache_root = resolve_path(args.cache_root)
    output_dir = cache_root / args.cache_name
    save_dtype = torch_dtype(args.dtype)
    prompt_fields = parse_prompt_fields(args.prompt_fields)

    if rank == 0 and output_dir.exists() and args.overwrite:
        shutil.rmtree(output_dir)
    accelerator.wait_for_everyone()
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_metadata(metadata_path, args.limit)
    device = torch.device(args.device) if args.device else accelerator.device

    if rank == 0:
        print(f"Project root : {PROJECT_ROOT}")
        print(f"Metadata     : {metadata_path} ({len(records)} records)")
        print(f"Model        : {args.model_path}")
        print(f"Output       : {output_dir}")
        print(f"Prompt fields: {prompt_fields}")
        print(f"World size   : {world_size}")
        print(f"Storage dtype: {args.dtype}")

    pipe = QwenImagePipeline.from_pretrained(
        args.model_path,
        revision=args.revision,
        torch_dtype=save_dtype,
    )
    pipe.text_encoder.to(device=device, dtype=save_dtype).eval()

    manifest = {
        "format": "qwen_text_embedding_cache_v1",
        "model_path": args.model_path,
        "revision": args.revision,
        "metadata_path": str(metadata_path),
        "num_records": len(records),
        "prompt_fields": prompt_fields,
        "include_empty_prompt": args.include_empty_prompt,
        "max_sequence_length": args.max_sequence_length,
        "dtype": args.dtype,
        "world_size": world_size,
        "samples_dir": "samples",
        "index_file": "index.jsonl",
    }
    if rank == 0:
        write_json(output_dir / "manifest.json", manifest)
    accelerator.wait_for_everyone()

    pending: list[tuple[int, str, str, str, str]] = []
    local_written = 0
    local_skipped = 0

    def flush_pending() -> None:
        nonlocal local_written
        if not pending:
            return

        texts = [item[4] for item in pending]
        embeds, masks = encode_batch(pipe, texts, device, args.max_sequence_length, save_dtype)

        grouped: OrderedDict[int, dict] = OrderedDict()
        for row, (index, key, relpath, field, text) in enumerate(pending):
            if index not in grouped:
                grouped[index] = {
                    "sample_index": index,
                    "sample_key": key,
                    "cache_relpath": relpath,
                    "prompts": OrderedDict(),
                    "prompt_embeds": OrderedDict(),
                    "prompt_embeds_mask": OrderedDict(),
                }
            grouped[index]["prompts"][field] = text
            grouped[index]["prompt_embeds"][field] = embeds[row]
            grouped[index]["prompt_embeds_mask"][field] = masks[row]

        for index, payload in grouped.items():
            sample_path = output_dir / payload["cache_relpath"]
            sample_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, sample_path)
            local_written += 1
        pending.clear()

    shard_records = [(index, item) for index, item in enumerate(records) if index % world_size == rank]
    iterator = tqdm(
        shard_records,
        desc=f"Encoding rank{rank}",
        position=rank,
        disable=not accelerator.is_local_main_process and world_size == 1,
    )
    for index, item in iterator:
        key = sample_key(index, item)
        relpath = cache_relpath(index, key)
        sample_path = output_dir / relpath
        if sample_path.exists() and not args.overwrite:
            local_skipped += 1
            continue

        prompts = effective_prompts(item, prompt_fields, args.include_empty_prompt)

        # Add a whole sample at once so one sample is never split across saves.
        for field, text in prompts.items():
            pending.append((index, key, relpath, field, text))
        if len(pending) >= args.batch_size:
            flush_pending()

    flush_pending()
    accelerator.wait_for_everyone()

    print(f"[rank {rank}/{world_size}] wrote={local_written}, skipped={local_skipped}, shard={len(shard_records)}")

    if rank == 0:
        index_path = output_dir / "index.jsonl"
        with index_path.open("w", encoding="utf-8") as f:
            for index, item in enumerate(records):
                entry = index_entry(index, item, output_dir, prompt_fields, args.include_empty_prompt)
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        print(f"Done. Indexed {len(records)} sample cache files under {output_dir}")
        print(f"Manifest: {output_dir / 'manifest.json'}")
        print(f"Index   : {index_path}")


if __name__ == "__main__":
    main()
