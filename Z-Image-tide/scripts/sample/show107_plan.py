#!/usr/bin/env python
"""Build a sampling plan for the 107 `show/` images that have prompts in Z-Image/data.

Shared by ``sample_show107_zimage.py`` and ``sample_show107_qwen.py`` so both
backends sample exactly the same prompt set, in the same order, with the same
output layout.

The image list lives in ``data/filelist_show107.txt`` (one basename per line).
Prompts are resolved by matching that basename against the ``images`` /
``file_name`` field of the source JSONLs, in priority order:

  1. data/0428uniset_v4.jsonl                                             (106)
  2. data/data_info/0506golden_subset.jsonl                               (78, overlaps 1)
  3. data/generated/structural_prompt_eval_v1/source_refs/hd0508_source_all.jsonl  (1: 高密度切块)

Together these cover all 107 with the full five-field schema
(detailed_caption / tag_prompt / detailed_caption_gpt / tag_prompt_gpt /
structural_prompt_gpt). Sources 1 and 2 were verified to agree on every
overlapping image, so priority order does not change any prompt text.

Standalone use:
    python scripts/sample/show107_plan.py --output_dir ./outputs/show107_check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_FILELIST = "data/filelist_show107.txt"
DEFAULT_DATA_ROOT = (
    "/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/"
    "1st_remove_watermark/data_v1_all_remove_bar"
)
DEFAULT_SOURCE_JSONLS = ",".join(
    [
        "data/0428uniset_v4.jsonl",
        "data/data_info/0506golden_subset.jsonl",
        "data/generated/structural_prompt_eval_v1/source_refs/hd0508_source_all.jsonl",
    ]
)
DEFAULT_PROMPT_FIELD = "structural_prompt_gpt"
DEFAULT_FALLBACK_FIELDS = (
    "structural_prompt_gpt,detailed_caption_gpt,detailed_caption,tag_prompt_gpt,tag_prompt,text"
)


def add_plan_args(parser: argparse.ArgumentParser) -> None:
    """Register the plan-building flags shared by both samplers."""
    parser.add_argument("--filelist", type=str, default=DEFAULT_FILELIST)
    parser.add_argument("--data_root", type=str, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--source_jsonls", type=str, default=DEFAULT_SOURCE_JSONLS)
    parser.add_argument("--prompt_field", type=str, default=DEFAULT_PROMPT_FIELD)
    parser.add_argument("--prompt_fallback_fields", type=str, default=DEFAULT_FALLBACK_FIELDS)
    parser.add_argument("--samples_per_prompt", type=int, default=1)
    parser.add_argument("--sampling_plan", type=str, default=None)
    parser.add_argument(
        "--reuse_existing_plan", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--allow_missing",
        action="store_true",
        help="Do not fail when some listed images have no prompt in the source JSONLs.",
    )


def resolve_project_path(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (Path.cwd() / p).resolve()


def read_filelist(path: Path) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name = Path(line).name
        if name not in seen:
            seen.add(name)
            names.append(name)
    return names


def image_path_from(item: dict[str, Any]) -> str:
    raw = item.get("images") or item.get("image") or item.get("file_name") or ""
    if isinstance(raw, list):
        raw = raw[0] if raw else ""
    return str(raw)


def relative_image_path(image_path: str, data_root: Path) -> Path:
    """Path of the source image relative to data_root, used as the output layout."""
    path = Path(image_path)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(data_root)
        except ValueError:
            return Path(*path.parts[-4:]) if len(path.parts) >= 4 else Path(path.name)
    return path


def choose_prompt(item: dict[str, Any], fields: list[str]) -> tuple[str, str]:
    for field in fields:
        value = item.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip(), field
    return "", "empty"


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    filelist_path = resolve_project_path(args.filelist)
    data_root = resolve_project_path(args.data_root)
    if not filelist_path.exists():
        raise FileNotFoundError(f"filelist not found: {filelist_path}")
    if args.samples_per_prompt <= 0:
        raise ValueError("--samples_per_prompt must be positive")

    # --prompt_field always wins, even when it also appears in the fallback list.
    fields = [x.strip() for x in args.prompt_fallback_fields.split(",") if x.strip()]
    if args.prompt_field:
        fields = [args.prompt_field] + [f for f in fields if f != args.prompt_field]

    targets = read_filelist(filelist_path)
    target_set = set(targets)
    resolved: dict[str, dict[str, Any]] = {}

    source_paths = [x.strip() for x in args.source_jsonls.split(",") if x.strip()]
    per_source: dict[str, int] = {}
    for source in source_paths:
        source_path = resolve_project_path(source)
        if not source_path.exists():
            print(f"[warn] source jsonl missing, skipped: {source_path}", flush=True)
            continue
        hits = 0
        with source_path.open("r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                if not line.strip():
                    continue
                item = json.loads(line)
                image_path = image_path_from(item)
                if not image_path:
                    continue
                basename = Path(image_path).name
                # First source that yields a prompt for a basename wins.
                if basename not in target_set or basename in resolved:
                    continue
                text, used_field = choose_prompt(item, fields)
                if not text:
                    continue
                rel_image = relative_image_path(image_path, data_root)
                resolved[basename] = {
                    "file_name": image_path,
                    "rel_image": str(rel_image),
                    "leaf_dir": str(rel_image.parent),
                    "text": text,
                    "prompt_field": used_field,
                    "source_jsonl": source,
                    "source_line": line_idx + 1,
                }
                hits += 1
        per_source[source] = hits

    missing = [name for name in targets if name not in resolved]
    if missing and not args.allow_missing:
        raise RuntimeError(
            f"{len(missing)} listed image(s) have no prompt in the source JSONLs: "
            f"{missing[:5]}{' ...' if len(missing) > 5 else ''}. "
            "Pass --allow_missing to sample the rest anyway."
        )

    samples: list[dict[str, Any]] = []
    # Preserve filelist order so plans are stable and diffable across runs.
    for name in targets:
        entry = resolved.get(name)
        if entry is None:
            continue
        rel_image = Path(entry["rel_image"])
        suffix = rel_image.suffix or ".png"
        for repeat_idx in range(args.samples_per_prompt):
            if args.samples_per_prompt > 1:
                out_rel = rel_image.with_name(f"{rel_image.stem}_s{repeat_idx}{suffix}")
            else:
                out_rel = rel_image.with_suffix(suffix)
            samples.append(
                {
                    "index": len(samples),
                    "file_name": entry["file_name"],
                    "basename": name,
                    "output_relpath": str(out_rel),
                    "text": entry["text"],
                    "prompt_field": entry["prompt_field"],
                    "leaf_dir": entry["leaf_dir"],
                    "sample_id": f"show107_{len(samples):05d}",
                    "source_dataset": "siyuan_show_107",
                    "source_jsonl": entry["source_jsonl"],
                    "source_line": entry["source_line"],
                    "repeat_idx": repeat_idx,
                }
            )

    return {
        "total": len(samples),
        "prompt_count": len(resolved),
        "requested_count": len(targets),
        "missing": missing,
        "filelist": str(filelist_path),
        "data_root": str(data_root),
        "source_jsonls": source_paths,
        "source_hits": per_source,
        "prompt_field": args.prompt_field,
        "prompt_fallback_fields": fields,
        "samples_per_prompt": args.samples_per_prompt,
        "samples": samples,
    }


def ensure_plan(args: argparse.Namespace, plan_path: Path, rank: int) -> None:
    """Rank 0 writes the plan (unless reusing); other ranks wait on a barrier."""
    if rank != 0:
        return
    if args.reuse_existing_plan and plan_path.exists():
        print(f"Reusing sampling plan: {plan_path}", flush=True)
        return
    plan = build_plan(args)
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote sampling plan: {plan_path}", flush=True)
    print(
        f"  requested={plan['requested_count']} resolved={plan['prompt_count']} "
        f"samples={plan['total']} missing={len(plan['missing'])}",
        flush=True,
    )
    for source, hits in plan["source_hits"].items():
        print(f"  {hits:4d} from {source}", flush=True)
    if plan["missing"]:
        print(f"  missing: {plan['missing']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the show107 sampling plan only.")
    add_plan_args(parser)
    parser.add_argument("--output_dir", type=str, default="./outputs/show107_plan")
    args = parser.parse_args()
    output_dir = resolve_project_path(args.output_dir)
    plan_path = (
        resolve_project_path(args.sampling_plan)
        if args.sampling_plan
        else output_dir / "sampling_plan.json"
    )
    ensure_plan(args, plan_path, rank=0)


if __name__ == "__main__":
    main()
