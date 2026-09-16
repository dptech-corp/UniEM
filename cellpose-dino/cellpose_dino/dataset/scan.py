from __future__ import annotations

from pathlib import Path
from typing import Any

import tqdm


def read_sem_dataset(
    tdir: str | Path,
    images_folder: str = "img",
    mask_folder: str = "mask",
    json_folder: str = "json",
) -> list[dict[str, Any]]:
    tdir = Path(tdir)
    if not tdir.exists():
        return []

    image_dir = tdir / images_folder
    if not image_dir.exists():
        return []

    ret: list[dict[str, Any]] = []
    for im_path in sorted(image_dir.glob("*")):
        if not im_path.is_file():
            continue

        mask_name = None
        json_name = None

        mask_dir = tdir / mask_folder
        if mask_dir.exists():
            labels = list(mask_dir.glob(im_path.stem + ".*"))
            if len(labels) != 1:
                raise RuntimeError(f"Expected one mask for {im_path}, found {len(labels)}")
            mask_name = labels[0]

        json_dir = tdir / json_folder
        if json_dir.exists():
            labels = list(json_dir.glob(im_path.stem + ".json"))
            if len(labels) != 1:
                raise RuntimeError(f"Expected one json for {im_path}, found {len(labels)}")
            json_name = labels[0]

        if json_name is None and mask_name is None:
            raise RuntimeError(f"No json or mask found for {im_path}")

        ret.append(
            {
                "file_name": im_path,
                "mask_name": mask_name,
                "json_name": json_name,
            }
        )
    return ret


def collect_samples(
    root: str | Path,
    stage: str,
    mode: str = "ALL",
    white_list: list[str] | None = None,
    black_list: list[str] | None = None,
) -> list[dict[str, Any]]:
    if stage == "train":
        split_dir = "label"
    elif stage == "benchmark":
        split_dir = "benchmark"
    else:
        raise ValueError(f"Unsupported stage: {stage}")

    white_list = white_list or []
    black_list = black_list or []
    root = Path(root)
    samples: list[dict[str, Any]] = []
    scenes = sorted([scene for scene in root.glob("*") if scene.is_dir()])
    pbar = tqdm.tqdm(scenes, ncols=0)
    for scene in pbar:
        if mode == "WHITE_LIST" and scene.stem not in white_list:
            continue
        if mode == "BLACK_LIST" and scene.stem in black_list:
            continue
        pbar.set_description(f"Loading {scene.stem}/{split_dir}")
        samples.extend(read_sem_dataset(root / scene.stem / split_dir))
    return samples
