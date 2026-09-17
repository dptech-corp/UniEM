"""Compute structural-consistency metrics (AP@0.5, IoU, Dice) between
mask-derived instances (GT) and generated-image segmentation (pred).

Both mask and gen directories must already contain per-image JSON files
produced by the uni-aims segmentation model.

Usage (multi-GPU):
    accelerate launch --num_processes=4 eval_tide_ap.py \
        --mask_dir  eval_work/seg_mask \
        --gen_dir   eval_work/seg_image \
        --output_dir eval_work/metrics

Usage (single-GPU):
    python eval_tide_ap.py --mask_dir ... --gen_dir ... --output_dir ...
"""

import os
import json
import argparse
import zlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

try:
    from accelerate import Accelerator
    HAS_ACCELERATE = True
except ImportError:
    HAS_ACCELERATE = False

try:
    import swanlab
    HAS_SWANLAB = True
except ImportError:
    HAS_SWANLAB = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def default_cpu_workers():
    return min(64, max(4, (os.cpu_count() or 8) * 2))


def fmt_seconds(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}h{m:02d}m{s:02d}s"
    return f"{m:02d}m{s:02d}s"


def progress(stage, done, total, start_time, extra=""):
    elapsed = time.time() - start_time
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 and done < total else 0
    pct = (done / total * 100.0) if total else 100.0
    suffix = f" {extra}" if extra else ""
    print(
        f"[progress][metrics:{stage}] done={done}/{total} pct={pct:.2f}% "
        f"rate={rate:.2f}/s elapsed={fmt_seconds(elapsed)} eta={fmt_seconds(eta)}{suffix}",
        flush=True,
    )


def iter_files_parallel(root, suffixes, workers):
    """Collect files under top-level subdirectories concurrently."""
    root = Path(root)
    if not root.exists():
        return []

    top_dirs = []
    files = []
    for child in sorted(root.iterdir()):
        if child.is_dir():
            top_dirs.append(child)
        elif child.is_file() and child.suffix.lower() in suffixes:
            files.append(child)

    def collect(base):
        return [
            p for p in base.rglob("*")
            if p.is_file() and p.suffix.lower() in suffixes
        ]

    if top_dirs:
        with ThreadPoolExecutor(max_workers=min(workers, len(top_dirs))) as ex:
            for part in ex.map(collect, top_dirs):
                files.extend(part)

    return sorted(files, key=lambda p: p.as_posix())


def json_to_mask(file_path):
    """Convert a LabelMe-format JSON to an integer instance mask (H, W)."""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    mask = np.zeros((data["imageHeight"], data["imageWidth"]), dtype=np.int32)
    inst_id = 1
    for shape in data["shapes"]:
        pts = shape["points"]
        if shape["shape_type"] == "polygon" and len(pts) > 2:
            cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], color=inst_id)
            inst_id += 1
    return mask


def collect_json_pairs(mask_dir, gen_dir, source_dir=None, shard_id=0, num_shards=1, workers=None):
    """Collect matching JSON pairs, optionally restricted to one input shard."""
    mask_dir = Path(mask_dir)
    gen_dir = Path(gen_dir)
    workers = max(1, workers or default_cpu_workers())
    image_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

    def in_shard(rel_path):
        key = rel_path.as_posix().encode("utf-8")
        return zlib.crc32(key) % num_shards == shard_id

    if source_dir:
        source_dir = Path(source_dir)
        rel_jsons = []
        for img in iter_files_parallel(source_dir, image_exts, workers):
            rel = img.relative_to(source_dir)
            if not in_shard(rel):
                continue
            rel_jsons.append(rel.with_suffix(".json"))
    else:
        rel_jsons = [
            gen_json.relative_to(gen_dir)
            for gen_json in iter_files_parallel(gen_dir, {".json"}, workers)
            if in_shard(gen_json.relative_to(gen_dir))
        ]
    collect_start = time.time()
    print(
        f"[progress][metrics:pair] candidate_jsons={len(rel_jsons)} workers={workers}",
        flush=True,
    )

    def pair_for(rel):
        gen_json = gen_dir / rel
        mask_json = mask_dir / rel
        if gen_json.is_file() and mask_json.is_file():
            return {
                "gt_json": str(mask_json),
                "pred_json": str(gen_json),
                "file_name": str(rel),
            }
        return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        pairs = []
        for i, pair in enumerate(ex.map(pair_for, rel_jsons), 1):
            if pair is not None:
                pairs.append(pair)
            if i == 1 or i % 5000 == 0 or i == len(rel_jsons):
                progress("pair", i, len(rel_jsons), collect_start, extra=f"matched={len(pairs)}")

    print(
        f"Found {len(pairs)} matched JSON pairs "
        f"(shard {shard_id}/{num_shards})"
    )
    return pairs


# ---------------------------------------------------------------------------
# AP / IoU / Dice
# ---------------------------------------------------------------------------

def calculate_torch_ap_threshold(mask_gt, mask_pred, smooth=1e-7):
    if isinstance(mask_gt, np.ndarray):
        mask_gt = torch.from_numpy(mask_gt)
    if isinstance(mask_pred, np.ndarray):
        mask_pred = torch.from_numpy(mask_pred)
    if mask_gt.ndim == 2:
        mask_gt = mask_gt.unsqueeze(0)
    if mask_pred.ndim == 2:
        mask_pred = mask_pred.unsqueeze(0)

    mask_gt = mask_gt.long()
    mask_pred = mask_pred.long()
    B, H, W = mask_gt.shape
    device = mask_gt.device

    ap_mask = torch.zeros((B, H, W), dtype=torch.uint8, device=device)

    for b in range(B):
        gt = mask_gt[b]
        pred = mask_pred[b]

        gt_ids = torch.unique(gt)
        gt_ids = gt_ids[gt_ids > 0]
        pred_ids = torch.unique(pred)
        pred_ids = pred_ids[pred_ids > 0]

        if gt_ids.numel() == 0:
            continue
        if pred_ids.numel() == 0:
            ap_mask[b] = (gt > 0).to(torch.uint8)
            continue

        gt_compact = torch.zeros_like(gt, dtype=torch.long)
        pred_compact = torch.zeros_like(pred, dtype=torch.long)
        gt_fg = gt > 0
        pred_fg = pred > 0

        gt_compact[gt_fg] = torch.bucketize(gt[gt_fg], gt_ids) + 1
        pred_compact[pred_fg] = torch.bucketize(pred[pred_fg], pred_ids) + 1

        G = gt_ids.numel()
        P = pred_ids.numel()

        pair_index = gt_compact * (P + 1) + pred_compact
        pair_hist = torch.bincount(
            pair_index.view(-1), minlength=(G + 1) * (P + 1)
        ).reshape(G + 1, P + 1)

        inter = pair_hist[1:, 1:].float()
        gt_area = torch.bincount(gt_compact.view(-1), minlength=G + 1)[1:].float()
        pred_area = torch.bincount(pred_compact.view(-1), minlength=P + 1)[1:].float()

        union = gt_area[:, None] + pred_area[None, :] - inter
        iou_mat = (inter + smooth) / (union + smooth)
        best_iou, _ = iou_mat.max(dim=1)
        unmatched = best_iou < 0.5

        if unmatched.any():
            unmatched_map = torch.zeros(G + 1, dtype=torch.bool, device=device)
            unmatched_map[1:] = unmatched
            ap_mask[b] = unmatched_map[gt_compact].to(torch.uint8)

    gt_bin = (mask_gt > 0).float()
    pred_bin = (mask_pred > 0).float()
    intersection = (gt_bin * pred_bin).sum(dim=(1, 2))
    union_px = ((gt_bin + pred_bin) > 0).float().sum(dim=(1, 2))
    gt_area_px = gt_bin.sum(dim=(1, 2))
    pred_area_px = pred_bin.sum(dim=(1, 2))
    bg_intersection = ((1.0 - gt_bin) * pred_bin).sum(dim=(1, 2))
    bg_area = (1.0 - gt_bin).sum(dim=(1, 2))

    iou = (intersection + smooth) / (union_px + smooth)
    dice = (2.0 * intersection + smooth) / (gt_area_px + pred_area_px + smooth)
    bg = 1.0 - (bg_intersection + smooth) / (bg_area + smooth)

    return ap_mask, iou, dice, bg


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PairedJsonDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        item = self.pairs[idx]
        gt_mask = json_to_mask(item["gt_json"])
        pred_mask = json_to_mask(item["pred_json"])
        return {
            "gt_mask": torch.from_numpy(gt_mask).long(),
            "pred_mask": torch.from_numpy(pred_mask).long(),
            "file_name": item["file_name"],
        }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mask_dir", required=True,
                   help="Mask segmentation dir (contains per-image JSONs after segmentation)")
    p.add_argument("--gen_dir", required=True,
                   help="Generated-image segmentation dir (contains per-image JSONs after segmentation)")
    p.add_argument("--output_dir", default="eval_tide_metrics",
                   help="Directory to save metric results")
    p.add_argument("--source_dir", default=None,
                   help="Original generated-image root. Used to apply the same shard split as segmentation.")
    p.add_argument("--shard_id", type=int, default=0,
                   help="Shard id for per-shard metrics")
    p.add_argument("--num_shards", type=int, default=1,
                   help="Total shard count for per-shard metrics")
    p.add_argument("--filter_iou_gt", type=float, default=0.9,
                   help="Also save entries with IoU greater than this threshold")
    p.add_argument("--num_workers", type=int, default=None,
                   help="Total CPU DataLoader workers across all GPU processes")
    p.add_argument("--pair_workers", type=int, default=None,
                   help="Workers used for filesystem pair discovery")
    return p.parse_args()


def aggregate_scenarios(all_entries):
    """Return (scenario_metrics_dict, overall_dict)."""
    scenario_metrics = {}
    for e in all_entries:
        scenario = e["file_name"].split("/")[0] if "/" in e["file_name"] else "unknown"
        scenario_metrics.setdefault(scenario, []).append(e)

    results = {}
    total_ap, total_iou, total_dice, total_bg, total_n = 0, 0, 0, 0, 0
    for scn in sorted(scenario_metrics):
        items = scenario_metrics[scn]
        n = len(items)
        r = {
            "ap": sum(x["ap"] for x in items) / n,
            "iou": sum(x["iou"] for x in items) / n,
            "dice": sum(x["dice"] for x in items) / n,
            "bg": sum(x["bg"] for x in items) / n,
            "n": n,
        }
        results[scn] = r
        total_ap += r["ap"] * n
        total_iou += r["iou"] * n
        total_dice += r["dice"] * n
        total_bg += r["bg"] * n
        total_n += n

    overall = {
        "ap": total_ap / total_n,
        "iou": total_iou / total_n,
        "dice": total_dice / total_n,
        "bg": total_bg / total_n,
        "n": total_n,
    }
    return results, overall


def print_report(all_entries):
    results, overall = aggregate_scenarios(all_entries)

    print("\n" + "=" * 70)
    print(f"{'Scenario':<45} {'AP':>7} {'IoU':>7} {'Dice':>7} {'BG':>7}  N")
    print("-" * 70)
    for scn in sorted(results):
        r = results[scn]
        print(f"{scn:<45} {r['ap']:7.4f} {r['iou']:7.4f} {r['dice']:7.4f} {r['bg']:7.4f}  {r['n']}")
    print("-" * 70)
    print(f"{'OVERALL':<45} {overall['ap']:7.4f} {overall['iou']:7.4f} "
          f"{overall['dice']:7.4f} {overall['bg']:7.4f}  {overall['n']}")
    print("=" * 70)

    return results, overall


def log_to_swanlab(results, overall, data_name):
    if not HAS_SWANLAB or not os.environ.get("SWANLAB_API_KEY"):
        return
    try:
        swanlab.init(
            project="z_image_eval",
            experiment_name=f"tide_eval_{data_name}",
            config={"data_name": data_name, "n_samples": overall["n"]},
        )
        swanlab.log({
            "overall/AP": overall["ap"],
            "overall/IoU": overall["iou"],
            "overall/Dice": overall["dice"],
            "overall/BG": overall["bg"],
        })
        for scn, r in results.items():
            swanlab.log({
                f"scenario/{scn}/AP": r["ap"],
                f"scenario/{scn}/IoU": r["iou"],
                f"scenario/{scn}/Dice": r["dice"],
                f"scenario/{scn}/BG": r["bg"],
            })
        swanlab.finish()
        print("SwanLab: metrics logged.")
    except Exception as e:
        print(f"SwanLab logging failed (non-fatal): {e}")


def metric_output_paths(args):
    if args.num_shards > 1:
        suffix = f"shard{args.shard_id}of{args.num_shards}"
        out_file = os.path.join(args.output_dir, f"metrics_{suffix}.jsonl")
        filtered_file = os.path.join(
            args.output_dir,
            f"metrics_iou_gt_{args.filter_iou_gt:g}_{suffix}.jsonl",
        )
    else:
        out_file = os.path.join(args.output_dir, "metrics.jsonl")
        filtered_file = os.path.join(
            args.output_dir,
            f"metrics_iou_gt_{args.filter_iou_gt:g}.jsonl",
        )
    return out_file, filtered_file


def iter_resume_metric_sources(args):
    """Return reusable full-metric jsonl files, never filtered IoU subsets."""
    out_file, _ = metric_output_paths(args)
    output_dir = Path(args.output_dir)
    sources = []
    primary = Path(out_file)
    if primary.is_file():
        sources.append(primary)

    if args.num_shards == 1 and output_dir.exists():
        sources.extend(sorted(output_dir.glob("metrics_shard*of*.jsonl")))

    seen = set()
    deduped = []
    for path in sources:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        deduped.append(path)
    return deduped


def load_resume_entries(args, pairs):
    allowed_names = {p["file_name"] for p in pairs}
    existing = {}
    sources = iter_resume_metric_sources(args)
    required = {"file_name", "ap", "iou", "dice", "bg"}

    for path in sources:
        loaded = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                name = obj.get("file_name")
                if name not in allowed_names or name in existing:
                    continue
                if not required.issubset(obj):
                    continue
                existing[name] = obj
                loaded += 1
        print(
            f"[progress][metrics:resume] source={path} reused_from_source={loaded}",
            flush=True,
        )

    return existing, sources


def main():
    args = parse_args()
    if args.num_shards < 1 or args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError(f"Invalid shard args: shard_id={args.shard_id}, num_shards={args.num_shards}")

    use_accelerate = HAS_ACCELERATE and torch.cuda.device_count() > 1
    if use_accelerate:
        accelerator = Accelerator(mixed_precision="fp16")
        device = accelerator.device
        is_main = accelerator.is_main_process
        num_processes = accelerator.num_processes
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        is_main = True
        num_processes = 1

    total_workers = max(0, args.num_workers if args.num_workers is not None else default_cpu_workers())
    pair_workers = max(1, args.pair_workers if args.pair_workers is not None else total_workers or 1)
    requested_loader_workers = max(0, total_workers // max(num_processes, 1))
    loader_worker_cap = int(os.environ.get("METRICS_LOADER_WORKER_CAP", "32"))
    loader_workers = min(requested_loader_workers, loader_worker_cap) if loader_worker_cap > 0 else requested_loader_workers
    prefetch_factor = max(1, int(os.environ.get("METRICS_PREFETCH_FACTOR", "2")))

    if is_main:
        print(
            f"[progress][metrics:init] device={device} num_processes={num_processes} "
            f"total_workers={total_workers} pair_workers={pair_workers} "
            f"loader_workers={loader_workers} prefetch_factor={prefetch_factor}",
            flush=True,
        )

    pairs = collect_json_pairs(
        args.mask_dir,
        args.gen_dir,
        source_dir=args.source_dir,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        workers=pair_workers,
    ) if is_main else []

    if use_accelerate:
        import pickle
        pairs_bytes = [pickle.dumps(pairs)]
        torch.distributed.broadcast_object_list(pairs_bytes, src=0)
        pairs = pickle.loads(pairs_bytes[0])

    if not pairs:
        if is_main:
            print("No matched JSON pairs found – nothing to evaluate.")
        return

    existing_by_name = {}
    if is_main:
        existing_by_name, resume_sources = load_resume_entries(args, pairs)
        eval_pairs = [p for p in pairs if p["file_name"] not in existing_by_name]
        print(
            f"[progress][metrics:resume] reusable={len(existing_by_name)}/{len(pairs)} "
            f"remaining={len(eval_pairs)} sources={len(resume_sources)}",
            flush=True,
        )
    else:
        eval_pairs = []

    if use_accelerate:
        import pickle
        eval_pairs_bytes = [pickle.dumps(eval_pairs)]
        torch.distributed.broadcast_object_list(eval_pairs_bytes, src=0)
        eval_pairs = pickle.loads(eval_pairs_bytes[0])

    os.makedirs(args.output_dir, exist_ok=True)
    local_entries = []
    new_entries = []

    if not eval_pairs:
        if is_main:
            print("[progress][metrics:resume] all pairs already have metrics, skip AP computation", flush=True)
        if not is_main:
            return
    else:
        dataset = PairedJsonDataset(eval_pairs)
        loader_workers = min(loader_workers, max(1, len(eval_pairs)))
        dataloader_kwargs = {
            "batch_size": 128,
            "shuffle": False,
            "num_workers": loader_workers,
            "pin_memory": True,
        }
        if loader_workers > 0:
            dataloader_kwargs.update(persistent_workers=True, prefetch_factor=prefetch_factor)
        dataloader = DataLoader(dataset, **dataloader_kwargs)

        if use_accelerate:
            dataloader = accelerator.prepare(dataloader)

        total_batches = len(dataloader)
        metrics_start = time.time()
        if is_main:
            print(
                f"[progress][metrics:loader] pairs={len(eval_pairs)} total_batches={total_batches} "
                f"batch_size={dataloader_kwargs['batch_size']} loader_workers={loader_workers}",
                flush=True,
            )
        with torch.no_grad(), torch.cuda.amp.autocast():
            for batch_idx, batch in enumerate(tqdm(dataloader, disable=not is_main), 1):
                gt = batch["gt_mask"].squeeze(1).to(device, non_blocking=True)
                pred = batch["pred_mask"].squeeze(1).to(device, non_blocking=True)
                names = batch["file_name"]

                ap_mask, ious, dices, bgs = calculate_torch_ap_threshold(gt, pred)

                for i, name in enumerate(names):
                    total_px = ap_mask[i].shape[0] * ap_mask[i].shape[1]
                    ap_val = 1.0 - ap_mask[i].sum().float() / total_px
                    local_entries.append({
                        "file_name": name,
                        "ap": float(ap_val.cpu().item()),
                        "iou": float(ious[i].cpu().item()),
                        "dice": float(dices[i].cpu().item()),
                        "bg": float(bgs[i].cpu().item()),
                    })
                if is_main and (batch_idx == 1 or batch_idx % 10 == 0 or batch_idx == total_batches):
                    progress(
                        "ap",
                        batch_idx,
                        total_batches,
                        metrics_start,
                        extra=f"entries={len(local_entries)}",
                    )

        if use_accelerate:
            accelerator.wait_for_everyone()
            all_gathered = [None] * accelerator.num_processes
            torch.distributed.all_gather_object(all_gathered, local_entries)
            if is_main:
                seen = set()
                for entries in all_gathered:
                    for e in entries:
                        if e["file_name"] not in seen:
                            new_entries.append(e)
                            seen.add(e["file_name"])
        else:
            new_entries = local_entries

    if is_main:
        new_by_name = {e["file_name"]: e for e in new_entries}
        all_entries = []
        missing_after_eval = []
        for pair in pairs:
            name = pair["file_name"]
            entry = new_by_name.get(name) or existing_by_name.get(name)
            if entry is None:
                missing_after_eval.append(name)
            else:
                all_entries.append(entry)
        if missing_after_eval:
            preview = ", ".join(missing_after_eval[:5])
            raise RuntimeError(
                f"Metrics missing after resume/eval: {len(missing_after_eval)} examples={preview}"
            )
        results, overall = print_report(all_entries)
        out_file, filtered_file = metric_output_paths(args)
        with open(out_file, "w") as f:
            for e in all_entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"\nDetailed results saved to {out_file}")

        filtered_entries = [e for e in all_entries if e["iou"] > args.filter_iou_gt]
        with open(filtered_file, "w") as f:
            for e in filtered_entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(
            f"Filtered IoU > {args.filter_iou_gt:g}: "
            f"{len(filtered_entries)}/{len(all_entries)} saved to {filtered_file}"
        )

        data_name = Path(args.mask_dir).parent.parent.name
        log_to_swanlab(results, overall, data_name)


if __name__ == "__main__":
    main()
