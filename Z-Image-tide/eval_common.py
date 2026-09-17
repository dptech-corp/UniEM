"""Shared evaluation utilities for Z-Image TIDE.

Provides:
  - DDP helpers (torchrun launch)
  - subcategory → major-group mapping
  - stratified data loading / real-image collection
  - gFID  (Inception v3 features + Fréchet distance)
  - CLIPScore  (text-image cosine similarity)
  - pretty table printing

Can also be run as a CLI to build a sampling plan for eval_tide.py:

    python eval_common.py \
        --jsonl_path /path/to/data.jsonl \
        --output     ./outputs/sampling_plan.json
"""

import argparse
import json
import os
import random
from collections import defaultdict

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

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
# Sampling-plan builder (CLI)
# ====================================================================

def build_sampling_plan(jsonl_path: str, seed: int = 42, max_per_subcat: int = 10) -> dict:
    """Stratified-sample a jsonl and return a plan dict compatible with
    eval_tide.py's --sampling_plan ({"total", "groups", "samples"})."""
    samples = load_and_sample(jsonl_path, seed, max_per_subcat)

    gen_indices_by_group: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        gen_indices_by_group[s["_group"]].append(i)
    group_stats = {g: len(idxs) for g, idxs in sorted(gen_indices_by_group.items())}

    return {
        "total": len(samples),
        "groups": group_stats,
        "samples": [
            {"index": i, "file_name": s["file_name"], "text": s["text"],
             "subcategory": s["_subcategory"], "group": s["_group"]}
            for i, s in enumerate(samples)
        ],
    }


def main():
    p = argparse.ArgumentParser(description="Build a sampling plan for eval_tide.py.")
    p.add_argument("--jsonl_path", type=str, required=True,
                   help="JSONL metadata; each record needs file_name and text.")
    p.add_argument("--output", type=str, default="./outputs/sampling_plan.json")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_per_subcat", type=int, default=10,
                   help="Max samples per subcategory for stratified sampling.")
    args = p.parse_args()

    plan = build_sampling_plan(args.jsonl_path, args.seed, args.max_per_subcat)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)

    print(f"Total sampled: {plan['total']} images across {len(plan['groups'])} groups")
    for g, n in plan["groups"].items():
        print(f"  {g:12s}  {n:4d}")
    print(f"Sampling plan saved → {args.output}")


if __name__ == "__main__":
    main()
