#!/usr/bin/env python3
"""Compare final filtered eval outputs from two runs.

The check is intentionally scoped to the user-facing artifacts:
  - seg_mask JSON content, following symlinks
  - seg_ignore_mask PNG pixel content, following symlinks

Usage:
  python -m tools.check_filtered_outputs_consistency \
    --before /path/to/old_iou_gt_0.9_symlink \
    --after  /path/to/new_iou_gt_0.9_symlink
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as f:
        return sha256_bytes(f.read())


def png_pixel_hash(path: Path) -> str:
    with Image.open(path) as img:
        arr = np.asarray(img)
        payload = b"|".join(
            [
                str(img.mode).encode("utf-8"),
                str(img.size).encode("utf-8"),
                str(arr.dtype).encode("utf-8"),
                arr.tobytes(),
            ]
        )
        return sha256_bytes(payload)


def collect_hashes(root: Path, subdir: str, suffix: str, hasher) -> dict[str, str]:
    base = root / subdir
    if not base.exists():
        return {}
    out = {}
    for path in sorted(base.rglob(f"*{suffix}")):
        if path.is_file():
            out[path.relative_to(base).as_posix()] = hasher(path)
    return out


def diff_maps(before: dict[str, str], after: dict[str, str]) -> dict[str, object]:
    before_keys = set(before)
    after_keys = set(after)
    common = before_keys & after_keys
    changed = sorted(key for key in common if before[key] != after[key])
    return {
        "before_count": len(before),
        "after_count": len(after),
        "missing": sorted(before_keys - after_keys),
        "extra": sorted(after_keys - before_keys),
        "changed": changed,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument("--max_examples", type=int, default=20)
    args = parser.parse_args()

    checks = {
        "seg_mask": diff_maps(
            collect_hashes(args.before, "seg_mask", ".json", file_hash),
            collect_hashes(args.after, "seg_mask", ".json", file_hash),
        ),
        "seg_ignore_mask": diff_maps(
            collect_hashes(args.before, "seg_ignore_mask", ".png", png_pixel_hash),
            collect_hashes(args.after, "seg_ignore_mask", ".png", png_pixel_hash),
        ),
    }

    ok = True
    for result in checks.values():
        ok = ok and not result["missing"] and not result["extra"] and not result["changed"]

    summary = {"ok": ok, "checks": checks}
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if not ok:
        for result in checks.values():
            for key in ("missing", "extra", "changed"):
                values = result[key]
                if len(values) > args.max_examples:
                    result[key] = values[: args.max_examples]
        print(json.dumps({"examples": checks}, ensure_ascii=False, indent=2))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
