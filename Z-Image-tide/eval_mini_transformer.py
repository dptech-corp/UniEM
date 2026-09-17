"""Evaluate an initialized MiniZImageTransformer vs a fine-tuned one.

The initialized mini model mirrors the training initialization: optionally merge
the pretrained T2I LoRA into Z-Image first, then copy the configured full-model
layers into ``MiniZImageTransformer``.
"""

import argparse
import gc
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

_PROJECT_ROOT = Path(__file__).resolve().parent
_ZIMAGE_SRC = str(_PROJECT_ROOT / "src")
if _ZIMAGE_SRC not in sys.path:
    sys.path.insert(0, _ZIMAGE_SRC)

from eval_lora import (
    _barrier,
    _compute_clip_scores,
    _extract_inception_features,
    _frechet_distance,
    _generate_images,
    _is_main,
    _load_inception,
    _maybe_init_ddp,
    _print_table,
    _get_group,
)
from src_tide.pipeline.mini_transformer import MiniZImageTransformer
from src_tide.train_mini_transformer import resolve_pretrained_lora_artifacts, _load_lora_state_dict
from utils import load_from_local_dir, set_attention_backend


def _record_image_path(record: dict) -> str:
    if "images" in record:
        return record["images"]
    return record["file_name"]


def _record_caption(record: dict) -> str:
    if "detailed_caption" in record:
        return record["detailed_caption"]
    return record.get("text", "")


def _record_relative_path(record: dict, data_root: str) -> str:
    image_path = _record_image_path(record)
    root_norm = data_root.rstrip("/") + "/" if data_root else None
    if root_norm and image_path.startswith(root_norm):
        return image_path[len(root_norm):]
    if os.path.isabs(image_path):
        parts = image_path.strip("/").split("/")
        if len(parts) >= 4:
            return "/".join(parts[-4:])
        return parts[-1]
    return image_path


def _record_subcategory(record: dict, data_root: str) -> str:
    return _record_relative_path(record, data_root).split("/")[0]


def load_and_sample_mini(jsonl_path: str, data_root: str, seed: int, max_per_subcat: int):
    """Load either eval_lora or train_lora metadata format and stratified-sample it."""
    with open(jsonl_path, encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]

    subcats: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        subcats[_record_subcategory(record, data_root)].append(record)

    rng = random.Random(seed)
    samples = []
    for subcat in sorted(subcats):
        items = list(subcats[subcat])
        if max_per_subcat and len(items) > max_per_subcat:
            items = rng.sample(items, max_per_subcat)
        for item in items:
            item = dict(item)
            item["_file_name"] = _record_relative_path(item, data_root)
            item["_image_path"] = _record_image_path(item)
            item["_text"] = _record_caption(item)
            item["file_name"] = item["_file_name"]
            item["text"] = item["_text"]
            item["_subcategory"] = subcat
            item["_group"] = _get_group(subcat)
            samples.append(item)
    return samples


def collect_real_by_group_mini(jsonl_path: str, data_root: str) -> dict[str, list[str]]:
    with open(jsonl_path, encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]

    groups: dict[str, list[str]] = defaultdict(list)
    for record in records:
        subcat = _record_subcategory(record, data_root)
        group = _get_group(subcat)
        image_path = _record_image_path(record)
        if not os.path.isabs(image_path):
            image_path = os.path.join(data_root, image_path)
        if os.path.exists(image_path):
            groups[group].append(image_path)
    return dict(groups)


def _resolve_mini_transformer_weights(path: str) -> Path:
    root = Path(path)
    if root.is_file():
        return root

    candidates = [
        root / "mini_transformer.pth",
        root / "mini_transformer" / "mini_transformer.pth",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"No mini-transformer weights found under {path}")


def _load_mini_transformer(path: str, dtype: torch.dtype) -> MiniZImageTransformer:
    weight_path = _resolve_mini_transformer_weights(path)
    config_path = weight_path.with_name("mini_transformer_config.json")

    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as file:
            config = json.load(file)
        num_mini_layers = int(config.get("num_mini_layers", 10))
    else:
        num_mini_layers = 10

    model = MiniZImageTransformer(num_mini_layers=num_mini_layers)
    state_dict = torch.load(weight_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(dtype=dtype)
    model.eval()
    return model


def _read_mini_config(path: str) -> dict:
    weight_path = _resolve_mini_transformer_weights(path)
    config_path = weight_path.with_name("mini_transformer_config.json")
    if not config_path.exists():
        return {"num_mini_layers": 10, "mini_target_layer_ids": list(range(10))}
    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)
    if "mini_target_layer_ids" not in config:
        num_mini_layers = int(config.get("num_mini_layers", 10))
        config["mini_target_layer_ids"] = list(range(num_mini_layers))
    return config


def _build_init_mini_transformer(
    full_transformer,
    mini_reference_path: str,
    pretrained_lora_path: str,
    dtype: torch.dtype,
) -> MiniZImageTransformer:
    config = _read_mini_config(mini_reference_path)
    if pretrained_lora_path:
        full_transformer = _merge_t2i_lora_into_transformer(full_transformer, pretrained_lora_path)
    mini = MiniZImageTransformer.from_full_model(
        full_transformer,
        [int(layer_id) for layer_id in config["mini_target_layer_ids"]],
    )
    mini.to(dtype=dtype)
    mini.eval()
    return mini


def _merge_t2i_lora_into_transformer(transformer, lora_path: str):
    """Merge the pretrained T2I LoRA without using accelerate's training logger."""
    from peft import PeftConfig, PeftModel, get_peft_model, set_peft_model_state_dict

    weight_file, config_dir = resolve_pretrained_lora_artifacts(lora_path)
    print(f"Applying pretrained T2I LoRA from {weight_file}", flush=True)
    if weight_file.name.startswith("adapter_model"):
        peft_model = PeftModel.from_pretrained(transformer, str(config_dir))
    else:
        peft_config = PeftConfig.from_pretrained(str(config_dir))
        peft_model = get_peft_model(transformer, peft_config)
        set_peft_model_state_dict(peft_model, _load_lora_state_dict(weight_file))

    merged = peft_model.merge_and_unload()
    if hasattr(merged, "peft_config"):
        delattr(merged, "peft_config")
    return merged


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate initialized mini vs fine-tuned mini transformer.")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--pretrained_lora_path", type=str, default="")
    parser.add_argument("--mini_transformer_path", type=str, required=True)
    parser.add_argument("--jsonl_path", type=str, default="data/g3_combined_v4.jsonl")
    parser.add_argument(
        "--data_root",
        type=str,
        default="/instrument/micro_img/users/wn/code/characterization/"
        "Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar",
    )
    parser.add_argument("--output_dir", type=str, default="./outputs/eval_mini_transformer")
    parser.add_argument(
        "--clip_model_path",
        type=str,
        default="/instrument/micro_img/users/chenjiatian/code/PathDiff-main/clip-vit-large-patch14",
    )

    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--max_per_subcat", type=int, default=10)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--phase", choices=["all", "generate", "metrics"], default="all")
    parser.add_argument("--fid_batch_size", type=int, default=64)
    parser.add_argument("--clip_batch_size", type=int, default=32)
    parser.add_argument("--min_images_for_fid", type=int, default=8)
    parser.add_argument("--no_cpu_offload", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    rank, world, local_rank = _maybe_init_ddp()

    if _is_main(rank):
        os.makedirs(args.output_dir, exist_ok=True)
        if world > 1:
            print(f"[DDP] rank={rank} world={world} local_rank={local_rank}")

    if _is_main(rank):
        print("Loading metadata and sampling...")
    samples = load_and_sample_mini(args.jsonl_path, args.data_root, args.seed, args.max_per_subcat)

    gen_indices_by_group: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        gen_indices_by_group[sample["_group"]].append(index)

    group_stats = {group: len(indices) for group, indices in sorted(gen_indices_by_group.items())}
    if _is_main(rank):
        print(f"  Total sampled: {len(samples)} images across {len(group_stats)} groups")
        for group, count in group_stats.items():
            print(f"    {group:12s}  {count:4d}")

    plan = {
        "total": len(samples),
        "groups": group_stats,
        "samples": [
            {
                "index": index,
                "file_name": sample["_file_name"],
                "text": sample["_text"],
                "subcategory": sample["_subcategory"],
                "group": sample["_group"],
            }
            for index, sample in enumerate(samples)
        ],
    }
    plan_path = os.path.join(args.output_dir, "sampling_plan.json")
    if _is_main(rank):
        with open(plan_path, "w", encoding="utf-8") as file:
            json.dump(plan, file, ensure_ascii=False, indent=2)
        print(f"  Sampling plan saved -> {plan_path}")
    _barrier(world)

    gen_mini_init_dir = os.path.join(args.output_dir, "gen_mini_init")
    gen_mini_dir = os.path.join(args.output_dir, "gen_mini")

    if args.phase in ("all", "generate"):
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        cpu_offload = not args.no_cpu_offload
        load_device = "cpu" if cpu_offload else device

        if _is_main(rank):
            print(f"\n=== Loading Z-Image base model (device={load_device}, offload={cpu_offload}) ===")
        components = load_from_local_dir(args.model_path, device=load_device, dtype=torch.bfloat16)
        set_attention_backend(os.environ.get("ZIMAGE_ATTENTION", "_native_flash"))

        full_transformer = components.pop("transformer")
        init_existing = (
            os.path.isdir(gen_mini_init_dir)
            and sum(1 for name in os.listdir(gen_mini_init_dir) if name.endswith(".png")) >= len(samples)
        )
        if not init_existing:
            if _is_main(rank):
                print("\n=== Building initialized MINI transformer ===")
            mini_init_transformer = _build_init_mini_transformer(
                full_transformer,
                args.mini_transformer_path,
                args.pretrained_lora_path,
                torch.bfloat16,
            )
            if not cpu_offload:
                mini_init_transformer.to(device)
            components["transformer"] = mini_init_transformer

            if _is_main(rank):
                print("\n=== Generating with initialized MINI transformer ===")
            _generate_images(
                samples,
                components,
                device,
                args.resolution,
                args.seed,
                gen_mini_init_dir,
                "mini_init",
                args.num_inference_steps,
                args.guidance_scale,
                cpu_offload=cpu_offload,
                rank=rank,
                world=world,
            )

            del mini_init_transformer
            components.pop("transformer", None)
        else:
            if _is_main(rank):
                print("\n=== Initialized MINI images already exist, skipping generation ===")

        del full_transformer
        gc.collect()
        torch.cuda.empty_cache()

        mini_transformer = _load_mini_transformer(args.mini_transformer_path, torch.bfloat16)
        if not cpu_offload:
            mini_transformer.to(device)
        components["transformer"] = mini_transformer

        if _is_main(rank):
            print("\n=== Generating with MINI transformer ===")
        _generate_images(
            samples,
            components,
            device,
            args.resolution,
            args.seed,
            gen_mini_dir,
            "mini",
            args.num_inference_steps,
            args.guidance_scale,
            cpu_offload=cpu_offload,
            rank=rank,
            world=world,
        )

        del components, mini_transformer
        gc.collect()
        torch.cuda.empty_cache()

    _barrier(world)

    if args.phase in ("all", "metrics") and not _is_main(rank):
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()
        return

    if args.phase in ("all", "metrics"):
        if args.phase == "metrics":
            with open(plan_path, encoding="utf-8") as file:
                plan = json.load(file)
            samples_meta = plan["samples"]
            gen_indices_by_group = defaultdict(list)
            for sample in samples_meta:
                gen_indices_by_group[sample["group"]].append(sample["index"])
        else:
            samples_meta = plan["samples"]

        texts = [sample["text"] for sample in samples_meta]
        groups_sorted = sorted(gen_indices_by_group.keys())
        gen_mini_init_paths = [os.path.join(gen_mini_init_dir, f"{index:04d}.png") for index in range(len(samples_meta))]
        gen_mini_paths = [os.path.join(gen_mini_dir, f"{index:04d}.png") for index in range(len(samples_meta))]

        for tag, paths in [("mini_init", gen_mini_init_paths), ("mini", gen_mini_paths)]:
            missing = [path for path in paths if not os.path.exists(path)]
            if missing:
                print(f"[ERROR] {len(missing)} {tag} images missing. Run --phase generate first.")
                if world > 1 and dist.is_initialized():
                    dist.destroy_process_group()
                return

        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        results: dict = {"groups": {}, "overall": {}}

        print("\n=== Computing gFID ===")
        real_by_group = collect_real_by_group_mini(args.jsonl_path, args.data_root)

        try:
            inception = _load_inception(device)
        except Exception as exc:
            print(f"[WARN] Cannot load Inception v3 ({exc}). Skipping FID.")
            inception = None

        if inception is not None:
            print("  Extracting real image features...")
            real_feats_cache: dict[str, np.ndarray] = {}
            for group in groups_sorted:
                real_paths = real_by_group.get(group, [])
                if len(real_paths) >= args.min_images_for_fid:
                    real_feats_cache[group] = _extract_inception_features(
                        inception, real_paths, device, args.fid_batch_size
                    )

            fid_rows = []
            all_real_feats, all_init_feats, all_mini_feats = [], [], []
            for group in groups_sorted:
                indices = gen_indices_by_group[group]
                if group not in real_feats_cache or len(indices) < args.min_images_for_fid:
                    fid_rows.append([group, len(real_by_group.get(group, [])), len(indices), "N/A", "N/A"])
                    continue

                init_paths = [gen_mini_init_paths[index] for index in indices]
                mini_paths = [gen_mini_paths[index] for index in indices]
                init_feats = _extract_inception_features(inception, init_paths, device, args.fid_batch_size)
                mini_feats = _extract_inception_features(inception, mini_paths, device, args.fid_batch_size)
                real_feats = real_feats_cache[group]

                fid_init = _frechet_distance(real_feats, init_feats)
                fid_mini = _frechet_distance(real_feats, mini_feats)
                fid_rows.append([group, len(real_by_group[group]), len(indices), f"{fid_init:.2f}", f"{fid_mini:.2f}"])
                results["groups"].setdefault(group, {})["fid_mini_init"] = fid_init
                results["groups"].setdefault(group, {})["fid_mini"] = fid_mini

                all_real_feats.append(real_feats)
                all_init_feats.append(init_feats)
                all_mini_feats.append(mini_feats)

            if all_real_feats:
                overall_real = np.concatenate(all_real_feats)
                overall_init = np.concatenate(all_init_feats)
                overall_mini = np.concatenate(all_mini_feats)
                fid_overall_init = _frechet_distance(overall_real, overall_init)
                fid_overall_mini = _frechet_distance(overall_real, overall_mini)
                fid_rows.append(
                    ["Overall", len(overall_real), len(overall_init), f"{fid_overall_init:.2f}", f"{fid_overall_mini:.2f}"]
                )
                results["overall"]["fid_mini_init"] = fid_overall_init
                results["overall"]["fid_mini"] = fid_overall_mini

            _print_table(
                "gFID  (lower is better)",
                ["Group", "#Real", "#Gen", "MiniInit", "MiniFT"],
                fid_rows,
                note=f"min_images_for_fid={args.min_images_for_fid}; N/A = too few samples",
            )

            del inception, real_feats_cache
            gc.collect()
            torch.cuda.empty_cache()

        print("\n=== Computing CLIPScore ===")
        try:
            from transformers import CLIPModel, CLIPProcessor

            clip_model = CLIPModel.from_pretrained(args.clip_model_path, local_files_only=True).to(device).eval()
            clip_processor = CLIPProcessor.from_pretrained(args.clip_model_path, local_files_only=True)
        except Exception as exc:
            print(f"[WARN] Cannot load CLIP ({exc}). Skipping CLIPScore.")
            clip_model = None

        if clip_model is not None:
            print("  Computing initialized mini CLIPScores...")
            init_scores = _compute_clip_scores(
                clip_model, clip_processor, gen_mini_init_paths, texts, device, args.clip_batch_size
            )
            print("  Computing mini CLIPScores...")
            mini_scores = _compute_clip_scores(
                clip_model, clip_processor, gen_mini_paths, texts, device, args.clip_batch_size
            )

            clip_rows = []
            for group in groups_sorted:
                indices = gen_indices_by_group[group]
                group_init = [init_scores[index] for index in indices]
                group_mini = [mini_scores[index] for index in indices]
                mean_init = float(np.mean(group_init))
                mean_mini = float(np.mean(group_mini))
                clip_rows.append([group, len(indices), f"{mean_init:.2f}", f"{mean_mini:.2f}"])
                results["groups"].setdefault(group, {})["clip_mini_init"] = mean_init
                results["groups"].setdefault(group, {})["clip_mini"] = mean_mini

            overall_clip_init = float(np.mean(init_scores))
            overall_clip_mini = float(np.mean(mini_scores))
            clip_rows.append(["Overall", len(init_scores), f"{overall_clip_init:.2f}", f"{overall_clip_mini:.2f}"])
            results["overall"]["clip_mini_init"] = overall_clip_init
            results["overall"]["clip_mini"] = overall_clip_mini

            _print_table("CLIPScore  (higher is better)", ["Group", "#Gen", "MiniInit", "MiniFT"], clip_rows)

            del clip_model, clip_processor
            gc.collect()
            torch.cuda.empty_cache()

        results_path = os.path.join(args.output_dir, "results.json")
        with open(results_path, "w", encoding="utf-8") as file:
            json.dump(results, file, ensure_ascii=False, indent=2)
        print(f"\nResults saved -> {results_path}")

    if _is_main(rank):
        print("\nDone.")

    if world > 1 and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
