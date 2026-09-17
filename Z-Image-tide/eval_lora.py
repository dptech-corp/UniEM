"""Z-Image LoRA Evaluation Script.

Compares base model vs LoRA-finetuned model using:
  - gFID  (Fréchet Inception Distance, lower is better)
  - CLIPScore  (text-image cosine similarity, higher is better)

Subcategories are merged into major groups for per-group metrics,
plus an overall aggregate.

Workflow
--------
  Phase 1  «generate»   Load model → generate images for both variants
  Phase 2  «metrics»    Compute gFID & CLIPScore per group + overall

The two phases can be run together (--phase all) or independently
so you can re-compute metrics without regenerating images.

Usage
-----
    python eval_lora.py \
        --model_path  /path/to/z-image-base \
        --lora_path   ./outputs/lora_zimage_base_v1/lora_adapter \
        --output_dir  ./outputs/eval_lora
"""

import argparse
import gc
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# ---- Z-Image src ----
_ZIMAGE_SRC = str(Path(__file__).resolve().parent / "src")
if _ZIMAGE_SRC not in sys.path:
    sys.path.insert(0, _ZIMAGE_SRC)

from utils import load_from_local_dir, set_attention_backend
from zimage.pipeline import generate_with_offload


# ====================================================================
# DDP helpers (torchrun launch)
# ====================================================================

def _maybe_init_ddp() -> tuple[int, int, int]:
    """Init NCCL process group if launched via torchrun.

    Returns (rank, world_size, local_rank). When not launched via torchrun
    (no RANK/WORLD_SIZE env vars), returns (0, 1, 0) so the script behaves
    exactly as a single-GPU run.
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        try:
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
            return dist.get_rank(), dist.get_world_size(), local_rank
        except Exception as e:
            print(f"[WARN] DDP init failed ({e}); fallback to single-GPU mode.")
            return 0, 1, 0
    return 0, 1, 0


def _barrier(world: int) -> None:
    """No-op barrier when running single-GPU; real barrier otherwise."""
    if world > 1 and dist.is_available() and dist.is_initialized():
        dist.barrier()


def _is_main(rank: int) -> bool:
    return rank == 0

# ====================================================================
# Group mapping  (subcategory prefix → major group)
# ====================================================================

_GROUP_RULES = [
    ("app_",     "app"),
    ("正极_",    "正极"),
    ("负极_",    "负极"),
    ("TEM_",     "TEM"),
    ("pubdt_",   "pubdt"),
    ("s_",       "s"),
    ("分子筛",   "分子筛"),
    ("磷酸铁锂_", "磷酸铁锂"),
    ("aigc_",    "aigc"),
    ("铺展_",    "铺展"),
    ("合金_",    "合金"),
    ("ebsd_",    "ebsd"),
]


def _get_group(subcategory: str) -> str:
    for prefix, group in _GROUP_RULES:
        if subcategory.startswith(prefix):
            return group
    return "其他"


# ====================================================================
# Data loading & stratified sampling
# ====================================================================

def load_and_sample(jsonl_path: str, seed: int, max_per_subcat: int):
    """Load jsonl, group by subcategory, stratified-sample up to *max_per_subcat* per subcategory."""
    with open(jsonl_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    subcats: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        cat = r["file_name"].split("/")[0]
        subcats[cat].append(r)

    rng = random.Random(seed)
    samples = []
    for cat in sorted(subcats):
        items = list(subcats[cat])
        if max_per_subcat and len(items) > max_per_subcat:
            items = rng.sample(items, max_per_subcat)
        for item in items:
            item["_subcategory"] = cat
            item["_group"] = _get_group(cat)
        samples.extend(items)

    return samples


def collect_real_by_group(jsonl_path: str, data_root: str) -> dict[str, list[str]]:
    """Collect ALL real image paths, grouped by major group (for FID reference set)."""
    with open(jsonl_path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    groups: dict[str, list[str]] = defaultdict(list)
    for r in records:
        cat = r["file_name"].split("/")[0]
        group = _get_group(cat)
        img_path = os.path.join(data_root, r["file_name"])
        if os.path.exists(img_path):
            groups[group].append(img_path)
    return dict(groups)


# ====================================================================
# Image generation
# ====================================================================

def _generate_images(
    samples: list[dict],
    components: dict,
    device: str,
    resolution: int,
    seed: int,
    output_dir: str,
    label: str,
    num_steps: int,
    guidance_scale: float,
    cpu_offload: bool = True,
    rank: int = 0,
    world: int = 1,
):
    """Generate one image per sample; under DDP, each rank handles ``samples[i]``
    where ``i % world == rank``. Filenames and seeds are keyed by the global
    index ``i`` so multi-GPU output is bit-identical to single-GPU output."""

    os.makedirs(output_dir, exist_ok=True)

    existing = sum(1 for f in os.listdir(output_dir) if f.endswith(".png"))
    if existing >= len(samples):
        if _is_main(rank):
            print(f"  [{label}] {existing} images already exist, skipping generation.")
        return

    shard = [(i, s) for i, s in enumerate(samples) if i % world == rank]

    pbar = tqdm(
        shard,
        desc=f"Generating [{label}] r{rank}/{world}",
        disable=(rank != 0),
    )
    for i, sample in pbar:
        out_path = os.path.join(output_dir, f"{i:04d}.png")
        if os.path.exists(out_path):
            continue

        images = generate_with_offload(
            prompt=sample["text"],
            negative_prompt="low quality, blurry, distorted, watermark, text overlay",
            **components,
            height=resolution,
            width=resolution,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            cfg_normalization=True,
            generator=torch.Generator(device).manual_seed(seed + i),
            device=device,
            cpu_offload=cpu_offload,
        )
        images[0].save(out_path)
        torch.cuda.empty_cache()


# ====================================================================
# FID computation  (Inception v3 features + Fréchet distance)
# ====================================================================

_FID_TRANSFORM = transforms.Compose([
    transforms.Resize(299, interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.CenterCrop(299),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])


def _load_inception(device: torch.device):
    from torchvision.models import inception_v3, Inception_V3_Weights

    model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    return model


@torch.no_grad()
def _extract_inception_features(
    model: torch.nn.Module,
    image_paths: list[str],
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    all_feats = []
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        tensors = []
        for p in batch_paths:
            img = Image.open(p).convert("RGB")
            tensors.append(_FID_TRANSFORM(img))
        batch = torch.stack(tensors).to(device)
        feats = model(batch)
        all_feats.append(feats.cpu())
    return torch.cat(all_feats, dim=0).numpy()


def _frechet_distance(feats_a: np.ndarray, feats_b: np.ndarray) -> float:
    from scipy import linalg

    mu_a, mu_b = np.mean(feats_a, axis=0), np.mean(feats_b, axis=0)
    sigma_a = np.cov(feats_a, rowvar=False)
    sigma_b = np.cov(feats_b, rowvar=False)

    diff = mu_a - mu_b
    covmean, _ = linalg.sqrtm(sigma_a @ sigma_b, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    return float(diff @ diff + np.trace(sigma_a + sigma_b - 2 * covmean))


# ====================================================================
# CLIPScore computation
# ====================================================================

@torch.no_grad()
def _compute_clip_scores(
    clip_model,
    clip_processor,
    image_paths: list[str],
    texts: list[str],
    device: torch.device,
    batch_size: int = 32,
) -> list[float]:
    scores: list[float] = []
    for i in range(0, len(image_paths), batch_size):
        batch_imgs = [Image.open(p).convert("RGB") for p in image_paths[i : i + batch_size]]
        batch_texts = texts[i : i + batch_size]
        inputs = clip_processor(
            text=batch_texts, images=batch_imgs,
            return_tensors="pt", padding=True, truncation=True, max_length=77,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = clip_model(**inputs)
        img_feats = F.normalize(outputs.image_embeds, dim=-1)
        txt_feats = F.normalize(outputs.text_embeds, dim=-1)
        sim = (img_feats * txt_feats).sum(dim=-1) * 100.0
        scores.extend(sim.cpu().tolist())
    return scores


# ====================================================================
# Pretty-print results
# ====================================================================

def _print_table(title: str, headers: list[str], rows: list[list], note: str = ""):
    col_widths = [max(len(str(r[j])) for r in [headers] + rows) + 2 for j in range(len(headers))]
    sep = "+".join("-" * w for w in col_widths)

    print(f"\n{'=' * len(sep)}")
    print(f" {title}")
    print(f"{'=' * len(sep)}")
    print("|".join(str(headers[j]).center(col_widths[j]) for j in range(len(headers))))
    print(sep)
    for row in rows:
        cells = []
        for j, val in enumerate(row):
            cells.append(str(val).center(col_widths[j]))
        print("|".join(cells))
    if note:
        print(f"  {note}")
    print(f"{'=' * len(sep)}")


# ====================================================================
# CLI
# ====================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate Z-Image base vs LoRA.")

    p.add_argument("--model_path", type=str, required=True,
                   help="Path to Z-Image base model directory.")
    p.add_argument("--lora_path", type=str, required=True,
                   help="Path to LoRA adapter directory (PEFT format).")
    p.add_argument("--jsonl_path", type=str, default="data/g3_combined_v4.jsonl",
                   help="JSONL metadata for evaluation data.")
    p.add_argument("--data_root", type=str,
                   default="/instrument/micro_img/users/wn/code/characterization/"
                           "Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar",
                   help="Root directory of real images.")
    p.add_argument("--output_dir", type=str, default="./outputs/eval_lora")
    p.add_argument("--clip_model_path", type=str,
                   default="/instrument/micro_img/users/chenjiatian/code/PathDiff-main/clip-vit-large-patch14",
                   help="Path to local CLIP model weights.")

    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--max_per_subcat", type=int, default=10,
                   help="Max samples per subcategory for stratified sampling.")
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--phase", choices=["all", "generate", "metrics"], default="all",
                   help="Run phase: 'generate' only, 'metrics' only, or 'all'.")
    p.add_argument("--fid_batch_size", type=int, default=64)
    p.add_argument("--clip_batch_size", type=int, default=32)
    p.add_argument("--min_images_for_fid", type=int, default=8,
                   help="Skip FID for groups with fewer generated images than this.")
    p.add_argument("--no_cpu_offload", action="store_true",
                   help="Keep all models on GPU (faster, needs ~25GB VRAM).")
    return p.parse_args()


# ====================================================================
# Main
# ====================================================================

def main():
    args = parse_args()
    rank, world, local_rank = _maybe_init_ddp()

    if _is_main(rank):
        os.makedirs(args.output_dir, exist_ok=True)
        if world > 1:
            print(f"[DDP] rank={rank} world={world} local_rank={local_rank}")

    # ------------------------------------------------------------------
    # 1. Stratified sampling (deterministic; all ranks compute the same)
    # ------------------------------------------------------------------
    if _is_main(rank):
        print("Loading metadata and sampling...")
    samples = load_and_sample(args.jsonl_path, args.seed, args.max_per_subcat)

    gen_indices_by_group: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        gen_indices_by_group[s["_group"]].append(i)

    group_stats = {g: len(idxs) for g, idxs in sorted(gen_indices_by_group.items())}
    if _is_main(rank):
        print(f"  Total sampled: {len(samples)} images across {len(group_stats)} groups")
        for g, n in group_stats.items():
            print(f"    {g:12s}  {n:4d}")

    plan = {
        "total": len(samples),
        "groups": group_stats,
        "samples": [
            {"index": i, "file_name": s["file_name"], "text": s["text"],
             "subcategory": s["_subcategory"], "group": s["_group"]}
            for i, s in enumerate(samples)
        ],
    }
    plan_path = os.path.join(args.output_dir, "sampling_plan.json")
    if _is_main(rank):
        with open(plan_path, "w", encoding="utf-8") as f:
            json.dump(plan, f, ensure_ascii=False, indent=2)
        print(f"  Sampling plan saved → {plan_path}")
    _barrier(world)

    gen_base_dir = os.path.join(args.output_dir, "gen_base")
    gen_lora_dir = os.path.join(args.output_dir, "gen_lora")

    # ------------------------------------------------------------------
    # 2. Generate images (sharded across ranks under DDP)
    # ------------------------------------------------------------------
    if args.phase in ("all", "generate"):
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        cpu_offload = not args.no_cpu_offload
        load_device = "cpu" if cpu_offload else device

        if _is_main(rank):
            print(f"\n=== Loading Z-Image base model (device={load_device}, offload={cpu_offload}) ===")
        components = load_from_local_dir(args.model_path, device=load_device, dtype=torch.bfloat16)
        set_attention_backend(os.environ.get("ZIMAGE_ATTENTION", "_native_flash"))

        if _is_main(rank):
            print("\n=== Generating with BASE model ===")
        _generate_images(
            samples, components, device, args.resolution, args.seed,
            gen_base_dir, "base", args.num_inference_steps, args.guidance_scale,
            cpu_offload=cpu_offload, rank=rank, world=world,
        )

        if _is_main(rank):
            print("\n=== Applying LoRA weights ===")
        from peft import PeftModel
        transformer = components["transformer"]
        if not cpu_offload:
            transformer.to("cpu")
        lora_model = PeftModel.from_pretrained(transformer, args.lora_path)
        merged = lora_model.merge_and_unload()
        if not cpu_offload:
            merged.to(device)
        components["transformer"] = merged

        if _is_main(rank):
            print("\n=== Generating with LoRA model ===")
        _generate_images(
            samples, components, device, args.resolution, args.seed,
            gen_lora_dir, "lora", args.num_inference_steps, args.guidance_scale,
            cpu_offload=cpu_offload, rank=rank, world=world,
        )

        del components, transformer, lora_model, merged
        gc.collect()
        torch.cuda.empty_cache()

    # All ranks must finish writing images before rank 0 reads them for metrics
    _barrier(world)

    # ------------------------------------------------------------------
    # 3. Compute metrics  (rank 0 only)
    # ------------------------------------------------------------------
    if args.phase in ("all", "metrics") and not _is_main(rank):
        # Non-main ranks have nothing more to do; tear down and exit
        # *without* an extra barrier (rank 0 must not wait for them again).
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()
        return

    if args.phase in ("all", "metrics"):
        # Re-load sampling plan if running metrics-only
        if args.phase == "metrics":
            with open(plan_path, encoding="utf-8") as f:
                plan = json.load(f)
            samples_meta = plan["samples"]
            gen_indices_by_group = defaultdict(list)
            for s in samples_meta:
                gen_indices_by_group[s["group"]].append(s["index"])
        else:
            samples_meta = plan["samples"]

        texts = [s["text"] for s in samples_meta]
        groups_sorted = sorted(gen_indices_by_group.keys())

        # Build per-image paths
        gen_base_paths = [os.path.join(gen_base_dir, f"{i:04d}.png") for i in range(len(samples_meta))]
        gen_lora_paths = [os.path.join(gen_lora_dir, f"{i:04d}.png") for i in range(len(samples_meta))]

        # Verify images exist
        for tag, paths in [("base", gen_base_paths), ("lora", gen_lora_paths)]:
            missing = [p for p in paths if not os.path.exists(p)]
            if missing:
                print(f"[ERROR] {len(missing)} {tag} images missing. Run --phase generate first.")
                if world > 1 and dist.is_initialized():
                    dist.destroy_process_group()
                return

        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
        results: dict = {"groups": {}, "overall": {}}

        # ---- gFID ----
        print("\n=== Computing gFID ===")
        real_by_group = collect_real_by_group(args.jsonl_path, args.data_root)

        try:
            inception = _load_inception(device)
        except Exception as e:
            print(f"[WARN] Cannot load Inception v3 ({e}). Skipping FID.")
            inception = None

        if inception is not None:
            # Pre-compute real features per group (cached in memory)
            print("  Extracting real image features...")
            real_feats_cache: dict[str, np.ndarray] = {}
            for g in tqdm(groups_sorted, desc="  Real features"):
                real_paths = real_by_group.get(g, [])
                if len(real_paths) >= args.min_images_for_fid:
                    real_feats_cache[g] = _extract_inception_features(
                        inception, real_paths, device, args.fid_batch_size,
                    )

            # Generated features per group & FID
            fid_rows = []
            all_real_feats, all_base_feats, all_lora_feats = [], [], []

            for g in groups_sorted:
                idxs = gen_indices_by_group[g]
                if g not in real_feats_cache or len(idxs) < args.min_images_for_fid:
                    fid_rows.append([g, len(real_by_group.get(g, [])), len(idxs), "N/A", "N/A"])
                    continue

                base_paths = [gen_base_paths[i] for i in idxs]
                lora_paths = [gen_lora_paths[i] for i in idxs]

                base_feats = _extract_inception_features(inception, base_paths, device, args.fid_batch_size)
                lora_feats = _extract_inception_features(inception, lora_paths, device, args.fid_batch_size)
                real_feats = real_feats_cache[g]

                fid_base = _frechet_distance(real_feats, base_feats)
                fid_lora = _frechet_distance(real_feats, lora_feats)

                fid_rows.append([g, len(real_by_group[g]), len(idxs),
                                 f"{fid_base:.2f}", f"{fid_lora:.2f}"])
                results["groups"].setdefault(g, {})["fid_base"] = fid_base
                results["groups"].setdefault(g, {})["fid_lora"] = fid_lora

                all_real_feats.append(real_feats)
                all_base_feats.append(base_feats)
                all_lora_feats.append(lora_feats)

            # Overall FID
            if all_real_feats:
                overall_real = np.concatenate(all_real_feats)
                overall_base = np.concatenate(all_base_feats)
                overall_lora = np.concatenate(all_lora_feats)
                fid_overall_base = _frechet_distance(overall_real, overall_base)
                fid_overall_lora = _frechet_distance(overall_real, overall_lora)
                fid_rows.append(["Overall", len(overall_real), len(overall_base),
                                 f"{fid_overall_base:.2f}", f"{fid_overall_lora:.2f}"])
                results["overall"]["fid_base"] = fid_overall_base
                results["overall"]["fid_lora"] = fid_overall_lora

            _print_table(
                "gFID  (lower is better)",
                ["Group", "#Real", "#Gen", "Base", "LoRA"],
                fid_rows,
                note=f"min_images_for_fid={args.min_images_for_fid}; N/A = too few samples",
            )

            del inception, real_feats_cache
            gc.collect()
            torch.cuda.empty_cache()

        # ---- CLIPScore ----
        print("\n=== Computing CLIPScore ===")
        try:
            from transformers import CLIPModel, CLIPProcessor
            clip_model = CLIPModel.from_pretrained(
                args.clip_model_path, local_files_only=True,
            ).to(device).eval()
            clip_processor = CLIPProcessor.from_pretrained(
                args.clip_model_path, local_files_only=True,
            )
        except Exception as e:
            print(f"[WARN] Cannot load CLIP ({e}). Skipping CLIPScore.")
            clip_model = None

        if clip_model is not None:
            print("  Computing base CLIPScores...")
            base_scores = _compute_clip_scores(
                clip_model, clip_processor, gen_base_paths, texts, device, args.clip_batch_size,
            )
            print("  Computing LoRA CLIPScores...")
            lora_scores = _compute_clip_scores(
                clip_model, clip_processor, gen_lora_paths, texts, device, args.clip_batch_size,
            )

            clip_rows = []
            for g in groups_sorted:
                idxs = gen_indices_by_group[g]
                g_base = [base_scores[i] for i in idxs]
                g_lora = [lora_scores[i] for i in idxs]
                mean_base = np.mean(g_base)
                mean_lora = np.mean(g_lora)
                clip_rows.append([g, len(idxs), f"{mean_base:.2f}", f"{mean_lora:.2f}"])
                results["groups"].setdefault(g, {})["clip_base"] = float(mean_base)
                results["groups"].setdefault(g, {})["clip_lora"] = float(mean_lora)

            overall_clip_base = float(np.mean(base_scores))
            overall_clip_lora = float(np.mean(lora_scores))
            clip_rows.append(["Overall", len(base_scores),
                              f"{overall_clip_base:.2f}", f"{overall_clip_lora:.2f}"])
            results["overall"]["clip_base"] = overall_clip_base
            results["overall"]["clip_lora"] = overall_clip_lora

            _print_table(
                "CLIPScore  (higher is better)",
                ["Group", "#Gen", "Base", "LoRA"],
                clip_rows,
            )

            del clip_model, clip_processor
            gc.collect()
            torch.cuda.empty_cache()

        # ---- Save results ----
        results_path = os.path.join(args.output_dir, "results.json")
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nResults saved → {results_path}")

    if _is_main(rank):
        print("\nDone.")

    # Final cleanup. No barrier here on purpose: in --phase generate, all ranks
    # reach this point together; in --phase all/metrics, non-main ranks have
    # already returned above and only rank 0 is still alive.
    if world > 1 and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
