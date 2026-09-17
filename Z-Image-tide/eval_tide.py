"""Evaluate TIDE checkpoints on the fixed LoRA sampling plan.

Only generated TIDE images are used for metrics. Generated depth/flow and mask
outputs are saved alongside a concat visualization for qualitative inspection.
"""

import argparse
import copy
import gc
import json
import os
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image, ImageDraw

_PROJECT_ROOT = Path(__file__).resolve().parent
_ZIMAGE_SRC = str(_PROJECT_ROOT / "src")
if _ZIMAGE_SRC not in sys.path:
    sys.path.insert(0, _ZIMAGE_SRC)

from eval_common import (
    _barrier,
    _compute_clip_scores,
    _extract_inception_features,
    _frechet_distance,
    _is_main,
    _load_inception,
    _maybe_init_ddp,
    _print_table,
    collect_real_by_group,
)
from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model, set_peft_model_state_dict
from src_tide.pipeline.mini_transformer import MiniZImageTransformer
from src_tide.pipeline.pipeline_tide import _encode_prompt, generate_tide
from src_tide.pipeline.tan_modules import TIDE_TANs
from src_tide.pipeline.tide_transformer import DEFAULT_TARGET_IDS, TIDETransformerModel
from src_tide.train_tide import (
    _load_lora_state_dict,
    resolve_mini_transformer_weights,
    resolve_pretrained_lora_artifacts,
)
from utils import load_from_local_dir, set_attention_backend


_LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "w1", "w2", "w3"]


def load_sampling_plan(plan_path: str) -> list[dict]:
    with open(plan_path, "r", encoding="utf-8") as file:
        plan = json.load(file)
    return plan["samples"]


def _load_lora_weights(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"TIDE LoRA weights not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def _merge_t2i_lora_into_transformer(transformer, lora_path: str):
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


def _load_tide_model(
    model_path: str,
    tide_checkpoint: str,
    pretrained_lora_path: str,
    mini_transformer_path: str,
    device: str,
    dtype: torch.dtype,
    lora_rank_image: int,
    lora_rank_depth: int,
    lora_rank_mask: int,
    low_vram: bool = False,
    skip_text_encoder: bool = False,
):
    components = load_from_local_dir(model_path, device="cpu", dtype=dtype)
    transformer = components["transformer"]

    depth_transformer = MiniZImageTransformer.from_full_model(transformer, DEFAULT_TARGET_IDS)
    if pretrained_lora_path:
        transformer = _merge_t2i_lora_into_transformer(transformer, pretrained_lora_path)
        transformer.requires_grad_(False)

    mask_transformer = copy.deepcopy(depth_transformer)

    if mini_transformer_path:
        mini_weight_path = resolve_mini_transformer_weights(mini_transformer_path)
        mini_state = torch.load(mini_weight_path, map_location="cpu", weights_only=True)
        depth_transformer.load_state_dict(mini_state)
        mask_transformer.load_state_dict(mini_state)
        print(f"Loaded mini-transformer init weights from {mini_weight_path}", flush=True)

    transformer.to(dtype=dtype)
    depth_transformer.to(dtype=dtype)
    mask_transformer.to(dtype=dtype)

    image_branch = get_peft_model(
        transformer,
        LoraConfig(r=lora_rank_image, init_lora_weights="gaussian", target_modules=_LORA_TARGETS),
    )
    depth_branch = get_peft_model(
        depth_transformer,
        LoraConfig(r=lora_rank_depth, init_lora_weights="gaussian", target_modules=_LORA_TARGETS),
    )
    mask_branch = get_peft_model(
        mask_transformer,
        LoraConfig(r=lora_rank_mask, init_lora_weights="gaussian", target_modules=_LORA_TARGETS),
    )

    ckpt = Path(tide_checkpoint)
    set_peft_model_state_dict(
        image_branch,
        _load_lora_weights(ckpt / "image_transformer_lora" / "lora_weights.pth"),
    )
    set_peft_model_state_dict(
        depth_branch,
        _load_lora_weights(ckpt / "depth_transformer_lora" / "lora_weights.pth"),
    )
    set_peft_model_state_dict(
        mask_branch,
        _load_lora_weights(ckpt / "mask_transformer_lora" / "lora_weights.pth"),
    )

    tan_dir = ckpt / "tan_modules"
    if not (tan_dir / "tan_modules.pth").exists():
        raise FileNotFoundError(f"TIDE TAN weights not found: {tan_dir / 'tan_modules.pth'}")

    tan_dim = transformer.dim
    tan_adaln = transformer.t_embedder.mlp[-1].out_features
    if (tan_dir / "config.json").exists():
        tan_modules = TIDE_TANs.from_pretrained(str(tan_dir), dim=tan_dim, adaln_dim=tan_adaln)
    else:
        tan_modules = TIDE_TANs(dim=tan_dim, adaln_dim=tan_adaln)
        tan_modules.load_state_dict(torch.load(tan_dir / "tan_modules.pth", map_location="cpu", weights_only=True))

    if low_vram:
        print("[low_vram] Merging TIDE LoRA weights into base models ...", flush=True)
        image_branch = image_branch.merge_and_unload()
        depth_branch = depth_branch.merge_and_unload()
        mask_branch = mask_branch.merge_and_unload()
        gc.collect()

    tide_transformer = TIDETransformerModel(
        transformer_image=image_branch,
        transformer_depth=depth_branch,
        transformer_mask=mask_branch,
        tan_modules=tan_modules,
        target_ids=DEFAULT_TARGET_IDS,
    )
    if skip_text_encoder:
        print("[text_cache] Skipping text encoder — using pre-computed embeddings", flush=True)
        del components["text_encoder"]
        gc.collect()
        tide_transformer.to(device=device, dtype=dtype).eval()
    elif low_vram:
        print("[low_vram] Loading image branch + TAN to GPU, depth/mask stay on CPU ...", flush=True)
        tide_transformer.transformer_image.to(device=device, dtype=dtype)
        tide_transformer.featctrl_modules.to(device=device, dtype=dtype)
        tide_transformer.transformer_depth.to(dtype=dtype)
        tide_transformer.transformer_mask.to(dtype=dtype)
        tide_transformer.eval()
        torch.cuda.empty_cache()
        tide_transformer.enable_depth_mask_offload(compute_device=device)
    else:
        tide_transformer.to(device=device, dtype=dtype).eval()

    allocated = torch.cuda.memory_allocated() / 1024**3
    print(f"GPU memory after model load: {allocated:.2f} GB", flush=True)

    components["vae"].to(device=device, dtype=torch.float32).eval()
    if skip_text_encoder:
        pass
    elif low_vram:
        print("[low_vram] Keeping text encoder on CPU (will offload during generation)", flush=True)
        components["text_encoder"].eval()
    else:
        components["text_encoder"].to(device=device, dtype=dtype).eval()
    return tide_transformer, components


def _resize_panel(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    if image.size == size:
        return image.convert("RGB")
    return image.convert("RGB").resize(size)


def _make_concat_visual(
    real_path: str,
    image: Image.Image,
    depth: Image.Image,
    mask: Image.Image,
    resolution: int,
    reference_path: str | None = None,
) -> Image.Image:
    labels = ["image_ori", "image", "depth", "mask"]
    if reference_path:
        if not os.path.exists(reference_path):
            raise FileNotFoundError(f"reference image not found: {reference_path}")
        image_ori = Image.open(reference_path).convert("RGB")
        labels[0] = "base_before"
    else:
        try:
            image_ori = Image.open(real_path).convert("RGB")
        except Exception:
            image_ori = Image.new("RGB", (resolution, resolution), color=(255, 255, 255))

    size = (resolution, resolution)
    panels = [_resize_panel(panel, size) for panel in (image_ori, image, depth, mask)]
    label_height = 28
    canvas = Image.new("RGB", (resolution * 4, resolution + label_height), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, panel) in enumerate(zip(labels, panels)):
        x0 = idx * resolution
        canvas.paste(panel, (x0, label_height))
        draw.text((x0 + 8, 8), label, fill=(0, 0, 0))
        if idx > 0:
            draw.line((x0, 0, x0, resolution + label_height), fill=(180, 180, 180), width=1)
    return canvas


def _parse_optional_seed(value: str | None) -> int | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"", "none", "null", "random"}:
        return None
    return int(value)


def _make_generator(device, seed: int | None, idx: int, sample: dict | None = None):
    if seed is None:
        return None
    if sample and sample.get("sample_seed") is not None:
        effective_seed = int(sample["sample_seed"])
    elif sample and sample.get("seed_offset") is not None:
        effective_seed = seed + int(sample["seed_offset"])
    else:
        effective_seed = seed + idx
    return torch.Generator(device).manual_seed(effective_seed)


def _sample_output_name(idx: int, sample: dict) -> str:
    output_relpath = sample.get("output_relpath")
    if isinstance(output_relpath, str) and output_relpath.strip():
        relpath = output_relpath.strip().lstrip("/\\")
        parts = Path(relpath).parts
        if any(part == ".." for part in parts):
            raise ValueError(f"Invalid output_relpath for sample index {idx}: {output_relpath}")
        return relpath
    return f"{idx:04d}.png"


def _default_cpu_workers() -> int:
    return min(64, max(4, (os.cpu_count() or 8) * 2))


def _paths_exist_parallel(paths: list[str], workers: int | None = None) -> list[bool]:
    worker_count = max(1, workers or _default_cpu_workers())
    with ThreadPoolExecutor(max_workers=worker_count) as ex:
        return list(ex.map(os.path.exists, paths))


def _generate_tide_outputs(
    samples: list[dict],
    tide_transformer: TIDETransformerModel,
    components: dict,
    data_root: str,
    output_dir: str,
    resolution: int,
    seed: int | None,
    num_steps: int,
    guidance_scale: float,
    rank: int,
    world: int,
    reference_image_dir: str | None = None,
    reference_image_path: str | None = None,
    reference_prompt: str | None = None,
    low_vram: bool = False,
    text_cache: "TextEmbeddingCache | None" = None,
    swanlab_run=None,
    cpu_workers: int | None = None,
):
    image_dir = os.path.join(output_dir, "gen_tide_image")
    depth_dir = os.path.join(output_dir, "gen_tide_depth")
    mask_dir = os.path.join(output_dir, "gen_tide_mask")
    vis_dir = os.path.join(output_dir, "vis_tide_concat")
    for directory in (image_dir, depth_dir, mask_dir, vis_dir):
        os.makedirs(directory, exist_ok=True)

    if reference_image_dir:
        if reference_prompt:
            os.makedirs(reference_image_dir, exist_ok=True)
        elif not os.path.isdir(reference_image_dir):
            raise FileNotFoundError(f"--reference_image_dir does not exist: {reference_image_dir}")
    if reference_image_path and not os.path.exists(reference_image_path):
        raise FileNotFoundError(f"--reference_image_path does not exist: {reference_image_path}")

    expected_paths = [
        (
            os.path.join(image_dir, _sample_output_name(idx, sample)),
            os.path.join(depth_dir, _sample_output_name(idx, sample)),
            os.path.join(mask_dir, _sample_output_name(idx, sample)),
            os.path.join(vis_dir, _sample_output_name(idx, sample)),
        )
        for idx, sample in enumerate(samples)
    ]
    flat_expected_paths = [path for sample_paths in expected_paths for path in sample_paths]
    complete = all(_paths_exist_parallel(flat_expected_paths, cpu_workers))
    if complete and not reference_image_dir and not reference_image_path:
        if _is_main(rank):
            print("  [tide] all image/depth/mask/concat outputs already exist, skipping generation.")
        return

    from tqdm import tqdm

    device = next(tide_transformer.parameters()).device
    pending = []
    for idx, sample in enumerate(samples):
        output_name = _sample_output_name(idx, sample)
        image_path = os.path.join(image_dir, output_name)
        depth_path = os.path.join(depth_dir, output_name)
        mask_path = os.path.join(mask_dir, output_name)
        vis_path = os.path.join(vis_dir, output_name)
        outputs_exist = all(os.path.exists(path) for path in (image_path, depth_path, mask_path))
        if outputs_exist and not reference_image_dir and os.path.exists(vis_path):
            continue
        pending.append((idx, sample))

    shard = [(idx, sample) for pending_idx, (idx, sample) in enumerate(pending) if pending_idx % world == rank]
    if world > 1:
        print(f"  [tide] rank {rank}/{world} pending shard: {len(shard)}/{len(pending)}", flush=True)
    pbar = tqdm(shard, desc=f"Generating [tide] r{rank}/{world}", disable=(rank != 0))

    for idx, sample in pbar:
        output_name = _sample_output_name(idx, sample)
        image_path = os.path.join(image_dir, output_name)
        depth_path = os.path.join(depth_dir, output_name)
        mask_path = os.path.join(mask_dir, output_name)
        vis_path = os.path.join(vis_dir, output_name)
        for path in (image_path, depth_path, mask_path, vis_path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        if reference_image_path:
            reference_path = reference_image_path
        elif reference_image_dir:
            reference_path = os.path.join(reference_image_dir, output_name)
            if not os.path.exists(reference_path):
                reference_path = os.path.join(reference_image_dir, f"{idx:04d}.png")
        else:
            reference_path = None
        if reference_path and not os.path.exists(reference_path):
            if not reference_prompt:
                raise FileNotFoundError(
                    f"Missing reference image for sample index {idx}: {reference_path}"
                )
            ref_outputs = generate_tide(
                tide_transformer=tide_transformer,
                vae=components["vae"],
                text_encoder=components["text_encoder"],
                tokenizer=components["tokenizer"],
                scheduler=components["scheduler"],
                prompt=reference_prompt,
                height=resolution,
                width=resolution,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                negative_prompt="low quality, blurry, distorted, watermark, text overlay",
                num_images_per_prompt=1,
                generator=_make_generator(device, seed, idx, sample),
                sequential_cfg=low_vram,
                offload_text_encoder=low_vram,
            )
            ref_outputs["image"][0].save(reference_path)
            torch.cuda.empty_cache()
        if all(os.path.exists(path) for path in (image_path, depth_path, mask_path)):
            if reference_image_dir or not os.path.exists(vis_path):
                real_path = os.path.join(data_root, sample["file_name"])
                _make_concat_visual(
                    real_path,
                    Image.open(image_path).convert("RGB"),
                    Image.open(depth_path).convert("RGB"),
                    Image.open(mask_path).convert("RGB"),
                    resolution,
                    reference_path=reference_path,
                ).save(vis_path)
            continue

        tc_kwargs = {}
        if text_cache is not None:
            cap_feats, neg_cap_feats = text_cache.get(idx)
            tc_kwargs = dict(precomputed_cap_feats=cap_feats, precomputed_neg_cap_feats=neg_cap_feats)

        outputs = generate_tide(
            tide_transformer=tide_transformer,
            vae=components["vae"],
            text_encoder=components.get("text_encoder"),
            tokenizer=components.get("tokenizer"),
            scheduler=components["scheduler"],
            prompt=sample["text"],
            height=resolution,
            width=resolution,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            negative_prompt="low quality, blurry, distorted, watermark, text overlay",
            num_images_per_prompt=1,
            generator=_make_generator(device, seed, idx, sample),
            sequential_cfg=low_vram,
            offload_text_encoder=low_vram and text_cache is None,
            **tc_kwargs,
        )
        image = outputs["image"][0]
        depth = outputs["depth"][0]
        mask = outputs["mask"][0]
        image.save(image_path)
        depth.save(depth_path)
        mask.save(mask_path)

        real_path = os.path.join(data_root, sample["file_name"])
        vis_image = _make_concat_visual(
            real_path,
            image,
            depth,
            mask,
            resolution,
            reference_path=reference_path,
        )
        vis_image.save(vis_path)

        if swanlab_run is not None:
            import swanlab
            step_idx = pbar.n
            log_data = {
                "progress/completed": step_idx,
                "progress/total": len(shard),
                "progress/percent": step_idx / max(len(shard), 1) * 100,
                "gpu/memory_allocated_GB": torch.cuda.memory_allocated() / 1024**3,
            }
            if step_idx <= 50 or step_idx % 20 == 0:
                log_data["samples/concat"] = swanlab.Image(vis_image, caption=sample.get("text", "")[:120])
            swanlab_run.log(log_data, step=step_idx)

        torch.cuda.empty_cache()


def _precompute_text_embeddings(
    samples: list[dict],
    model_path: str,
    text_cache_dir: str,
    negative_prompt: str,
    dtype: torch.dtype,
):
    """Pre-compute text embeddings for all unique prompts and save to disk.

    Loads only the text encoder (no transformer/VAE), so memory is minimal.
    """
    from utils import load_from_local_dir as _load

    cache_dir = Path(text_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    model_dir = Path(model_path)
    from transformers import AutoModel, AutoTokenizer

    text_encoder_dir = model_dir / "text_encoder"
    tokenizer_dir = model_dir / "tokenizer"
    print(f"Loading text encoder from {text_encoder_dir} ...", flush=True)
    text_encoder = AutoModel.from_pretrained(str(text_encoder_dir), dtype=dtype, trust_remote_code=True)
    text_encoder.to("cuda").eval()
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_dir) if tokenizer_dir.exists() else str(text_encoder_dir),
        trust_remote_code=True,
    )

    unique_prompts: dict[str, list[int]] = {}
    for idx, sample in enumerate(samples):
        text = sample["text"]
        if text not in unique_prompts:
            unique_prompts[text] = []
        unique_prompts[text].append(idx)
    print(f"Unique prompts: {len(unique_prompts)} (total samples: {len(samples)})", flush=True)

    neg_feats = _encode_prompt(tokenizer, text_encoder, [negative_prompt], 256, "cuda")
    torch.save([f.cpu() for f in neg_feats], cache_dir / "neg_cap_feats.pt")
    print("Saved negative prompt embedding", flush=True)

    from tqdm import tqdm

    prompt_to_file: dict[str, str] = {}
    for prompt_idx, (text, sample_indices) in enumerate(tqdm(unique_prompts.items(), desc="Encoding prompts")):
        cap_feats = _encode_prompt(tokenizer, text_encoder, [text], 256, "cuda")
        fname = f"cap_{prompt_idx:06d}.pt"
        torch.save([f.cpu() for f in cap_feats], cache_dir / fname)
        prompt_to_file[text] = fname

    sample_map = []
    for idx, sample in enumerate(samples):
        sample_map.append({"index": idx, "file": prompt_to_file[sample["text"]]})

    manifest = {"sample_map": sample_map, "negative_prompt": negative_prompt}
    with open(cache_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, ensure_ascii=False)

    print(f"Text cache saved to {cache_dir} ({len(unique_prompts)} embeddings)", flush=True)

    del text_encoder, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


class TextEmbeddingCache:
    """Lazy-loading cache for pre-computed text embeddings."""

    def __init__(self, cache_dir: str):
        self.cache_dir = Path(cache_dir)
        with open(self.cache_dir / "manifest.json") as f:
            manifest = json.load(f)
        self.sample_map = manifest["sample_map"]
        self.neg_cap_feats = torch.load(self.cache_dir / "neg_cap_feats.pt", map_location="cpu", weights_only=True)
        self._file_cache: dict[str, list[torch.Tensor]] = {}

    def get(self, sample_idx: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        entry = self.sample_map[sample_idx]
        fname = entry["file"]
        if fname not in self._file_cache:
            self._file_cache[fname] = torch.load(
                self.cache_dir / fname, map_location="cpu", weights_only=True
            )
        return self._file_cache[fname], self.neg_cap_feats


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate TIDE checkpoint image branch with fixed sampling plan.")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tide_checkpoint", type=str, required=True)
    parser.add_argument("--pretrained_lora_path", type=str, default="./outputs/lora_zimage_base_v2_stratified")
    parser.add_argument("--mini_transformer_path", type=str, default="./checkpoint-286500")
    parser.add_argument("--jsonl_path", type=str, default="data/g3_combined_v4.jsonl")
    parser.add_argument(
        "--data_root",
        type=str,
        default="/instrument/micro_img/users/wn/code/characterization/"
        "Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar",
    )
    parser.add_argument("--sampling_plan", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./outputs/eval_tide")
    parser.add_argument(
        "--reference_image_dir",
        type=str,
        default=None,
        help="Optional generated reference image directory. When set, "
        "vis_tide_concat uses reference_image_dir/<index>.png as the first panel.",
    )
    parser.add_argument(
        "--reference_image_path",
        type=str,
        default=None,
        help="Optional single reference image used as the first panel for all samples.",
    )
    parser.add_argument(
        "--reference_prompt",
        type=str,
        default=None,
        help="Optional prompt used to generate missing reference images in reference_image_dir.",
    )
    parser.add_argument(
        "--reference_prompt_file",
        type=str,
        default=None,
        help="Optional file containing the prompt used to generate missing reference images.",
    )
    parser.add_argument(
        "--clip_model_path",
        type=str,
        default="/instrument/micro_img/users/chenjiatian/code/PathDiff-main/clip-vit-large-patch14",
    )
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=4.0)
    parser.add_argument(
        "--seed",
        type=_parse_optional_seed,
        default=None,
        help="Optional sampling seed. Use 'none' or omit this flag for an unfixed random seed.",
    )
    parser.add_argument("--phase", choices=["all", "generate", "metrics", "precompute_text"], default="all")
    parser.add_argument(
        "--text_cache_dir",
        type=str,
        default=None,
        help="Directory for pre-computed text embeddings. "
        "Use --phase precompute_text to generate, then --phase generate to consume.",
    )
    parser.add_argument("--fid_batch_size", type=int, default=64)
    parser.add_argument("--clip_batch_size", type=int, default=32)
    parser.add_argument("--min_images_for_fid", type=int, default=8)
    parser.add_argument("--lora_rank_image", type=int, default=32)
    parser.add_argument("--lora_rank_depth", type=int, default=64)
    parser.add_argument("--lora_rank_mask", type=int, default=64)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument(
        "--low_vram",
        action="store_true",
        help="Enable low-VRAM optimizations for 24GB GPUs (4090): "
        "text encoder CPU offloading, sequential CFG, and LoRA merge.",
    )
    parser.add_argument(
        "--swanlab_project",
        type=str,
        default=None,
        help="SwanLab project name. If set, logs generation progress to SwanLab.",
    )
    parser.add_argument(
        "--swanlab_experiment",
        type=str,
        default=None,
        help="SwanLab experiment name. Defaults to output_dir basename.",
    )
    parser.add_argument(
        "--swanlab_mode",
        type=str,
        choices=["cloud", "local", "offline", "disabled"],
        default="cloud",
        help="SwanLab mode (cloud/local/offline/disabled).",
    )
    parser.add_argument(
        "--cpu_workers",
        type=int,
        default=None,
        help="CPU workers for filesystem existence checks. Defaults to CPU_WORKERS env or auto.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.cpu_workers is None and os.environ.get("CPU_WORKERS"):
        args.cpu_workers = int(os.environ["CPU_WORKERS"])
    if args.reference_prompt_file:
        with open(args.reference_prompt_file, "r", encoding="utf-8") as file:
            args.reference_prompt = file.read().strip()
    rank, world, local_rank = _maybe_init_ddp()
    if _is_main(rank):
        os.makedirs(args.output_dir, exist_ok=True)
        sampling_plan_copy = os.path.join(args.output_dir, "sampling_plan.json")
        if os.path.abspath(args.sampling_plan) != os.path.abspath(sampling_plan_copy):
            shutil.copy2(args.sampling_plan, sampling_plan_copy)
        if world > 1:
            print(f"[DDP] rank={rank} world={world} local_rank={local_rank}")
    _barrier(world)

    samples_meta = load_sampling_plan(args.sampling_plan)
    gen_indices_by_group: dict[str, list[int]] = defaultdict(list)
    for sample in samples_meta:
        gen_indices_by_group[sample["group"]].append(sample["index"])

    if _is_main(rank):
        print(f"Loaded sampling plan: {len(samples_meta)} samples across {len(gen_indices_by_group)} groups")

    image_dir = os.path.join(args.output_dir, "gen_tide_image")

    if args.phase == "precompute_text":
        if not args.text_cache_dir:
            print("ERROR: --text_cache_dir required for --phase precompute_text", file=sys.stderr)
            sys.exit(1)
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
        _precompute_text_embeddings(
            samples=samples_meta,
            model_path=args.model_path,
            text_cache_dir=args.text_cache_dir,
            negative_prompt="low quality, blurry, distorted, watermark, text overlay",
            dtype=dtype,
        )
        if _is_main(rank):
            print("Done. Run --phase generate --text_cache_dir ... to use cached embeddings.")
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()
        return

    swanlab_run = None
    if args.swanlab_project and _is_main(rank):
        try:
            import swanlab
            exp_name = args.swanlab_experiment or os.path.basename(args.output_dir.rstrip("/"))
            swanlab_run = swanlab.init(
                project=args.swanlab_project,
                experiment_name=exp_name,
                mode=args.swanlab_mode,
                config={
                    "tide_checkpoint": args.tide_checkpoint,
                    "resolution": args.resolution,
                    "num_inference_steps": args.num_inference_steps,
                    "guidance_scale": args.guidance_scale,
                    "low_vram": args.low_vram,
                    "num_samples": len(samples_meta),
                    "seed": args.seed,
                    "phase": args.phase,
                },
            )
        except Exception as e:
            print(f"[WARNING] SwanLab init failed ({e}), continuing without monitoring.", flush=True)
            swanlab_run = None

    if args.phase in ("all", "generate"):
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
        set_attention_backend(os.environ.get("ZIMAGE_ATTENTION", "_native_flash"))

        use_text_cache = args.text_cache_dir is not None and os.path.isdir(args.text_cache_dir)
        text_cache = None

        if _is_main(rank):
            print(f"\n=== Loading TIDE checkpoint {args.tide_checkpoint} ===")
            if use_text_cache:
                print(f"[text_cache] Using pre-computed embeddings from {args.text_cache_dir}")
            elif args.low_vram:
                print("[low_vram] Enabled: text encoder offload + sequential CFG + LoRA merge")

        tide_transformer, components = _load_tide_model(
            model_path=args.model_path,
            tide_checkpoint=args.tide_checkpoint,
            pretrained_lora_path=args.pretrained_lora_path,
            mini_transformer_path=args.mini_transformer_path,
            device=device,
            dtype=dtype,
            lora_rank_image=args.lora_rank_image,
            lora_rank_depth=args.lora_rank_depth,
            lora_rank_mask=args.lora_rank_mask,
            low_vram=args.low_vram,
            skip_text_encoder=use_text_cache,
        )

        if use_text_cache:
            text_cache = TextEmbeddingCache(args.text_cache_dir)

        _generate_tide_outputs(
            samples=samples_meta,
            tide_transformer=tide_transformer,
            components=components,
            data_root=args.data_root,
            output_dir=args.output_dir,
            resolution=args.resolution,
            seed=args.seed,
            num_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            rank=rank,
            world=world,
            reference_image_dir=args.reference_image_dir,
            reference_image_path=args.reference_image_path,
            reference_prompt=args.reference_prompt,
            low_vram=args.low_vram,
            text_cache=text_cache,
            swanlab_run=swanlab_run,
            cpu_workers=args.cpu_workers,
        )
        del tide_transformer, components
        gc.collect()
        torch.cuda.empty_cache()

    _barrier(world)

    if args.phase in ("all", "metrics") and not _is_main(rank):
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()
        return

    if args.phase in ("all", "metrics"):
        samples_meta = load_sampling_plan(os.path.join(args.output_dir, "sampling_plan.json"))
        texts = [sample["text"] for sample in samples_meta]
        gen_tide_paths = [os.path.join(image_dir, f"{index:04d}.png") for index in range(len(samples_meta))]
        exists = _paths_exist_parallel(gen_tide_paths, args.cpu_workers)
        missing = [path for path, ok in zip(gen_tide_paths, exists) if not ok]
        if missing:
            print(f"[ERROR] {len(missing)} TIDE images missing. Run --phase generate first.")
            if world > 1 and dist.is_initialized():
                dist.destroy_process_group()
            return

        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        results: dict = {"groups": {}, "overall": {}}
        groups_sorted = sorted(gen_indices_by_group.keys())

        print("\n=== Computing gFID for TIDE image ===")
        real_by_group = collect_real_by_group(args.jsonl_path, args.data_root)
        try:
            inception = _load_inception(device)
        except Exception as exc:
            print(f"[WARN] Cannot load Inception v3 ({exc}). Skipping FID.")
            inception = None

        if inception is not None:
            real_feats_cache: dict[str, np.ndarray] = {}
            for group in groups_sorted:
                real_paths = real_by_group.get(group, [])
                if len(real_paths) >= args.min_images_for_fid:
                    real_feats_cache[group] = _extract_inception_features(
                        inception, real_paths, device, args.fid_batch_size
                    )

            fid_rows = []
            all_real_feats, all_tide_feats = [], []
            for group in groups_sorted:
                indices = gen_indices_by_group[group]
                if group not in real_feats_cache or len(indices) < args.min_images_for_fid:
                    fid_rows.append([group, len(real_by_group.get(group, [])), len(indices), "N/A"])
                    continue
                tide_paths = [gen_tide_paths[index] for index in indices]
                tide_feats = _extract_inception_features(inception, tide_paths, device, args.fid_batch_size)
                real_feats = real_feats_cache[group]
                fid_tide = _frechet_distance(real_feats, tide_feats)
                fid_rows.append([group, len(real_by_group[group]), len(indices), f"{fid_tide:.2f}"])
                results["groups"].setdefault(group, {})["fid_tide"] = fid_tide
                all_real_feats.append(real_feats)
                all_tide_feats.append(tide_feats)

            if all_real_feats:
                overall_real = np.concatenate(all_real_feats)
                overall_tide = np.concatenate(all_tide_feats)
                fid_overall_tide = _frechet_distance(overall_real, overall_tide)
                fid_rows.append(["Overall", len(overall_real), len(overall_tide), f"{fid_overall_tide:.2f}"])
                results["overall"]["fid_tide"] = fid_overall_tide

            _print_table(
                "gFID  (lower is better)",
                ["Group", "#Real", "#Gen", "TIDE"],
                fid_rows,
                note=f"min_images_for_fid={args.min_images_for_fid}; N/A = too few samples",
            )
            del inception, real_feats_cache
            gc.collect()
            torch.cuda.empty_cache()

        print("\n=== Computing CLIPScore for TIDE image ===")
        try:
            from transformers import CLIPModel, CLIPProcessor

            clip_model = CLIPModel.from_pretrained(args.clip_model_path, local_files_only=True).to(device).eval()
            clip_processor = CLIPProcessor.from_pretrained(args.clip_model_path, local_files_only=True)
        except Exception as exc:
            print(f"[WARN] Cannot load CLIP ({exc}). Skipping CLIPScore.")
            clip_model = None

        if clip_model is not None:
            tide_scores = _compute_clip_scores(
                clip_model, clip_processor, gen_tide_paths, texts, device, args.clip_batch_size
            )
            clip_rows = []
            for group in groups_sorted:
                indices = gen_indices_by_group[group]
                group_scores = [tide_scores[index] for index in indices]
                mean_tide = float(np.mean(group_scores))
                clip_rows.append([group, len(indices), f"{mean_tide:.2f}"])
                results["groups"].setdefault(group, {})["clip_tide"] = mean_tide
            overall_clip_tide = float(np.mean(tide_scores))
            clip_rows.append(["Overall", len(tide_scores), f"{overall_clip_tide:.2f}"])
            results["overall"]["clip_tide"] = overall_clip_tide

            _print_table("CLIPScore  (higher is better)", ["Group", "#Gen", "TIDE"], clip_rows)
            del clip_model, clip_processor
            gc.collect()
            torch.cuda.empty_cache()

        results_path = os.path.join(args.output_dir, "results.json")
        with open(results_path, "w", encoding="utf-8") as file:
            json.dump(results, file, ensure_ascii=False, indent=2)
        print(f"\nResults saved -> {results_path}")

    if swanlab_run is not None:
        swanlab_run.finish()

    if _is_main(rank):
        print("\nDone.")
    if world > 1 and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
