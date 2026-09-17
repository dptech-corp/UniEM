#!/usr/bin/env python3
"""Visualize generated-data distribution with DINO features and t-SNE.

Expected input layout:

    <data_dir>/<scene>/**/*.png

The first-level directory under ``data_dir`` is used as the scene/category label.

Supports single dataset (--data_dir) or multiple datasets (--dataset name=path).
Duplicate images across datasets are de-duplicated during feature extraction.

Visualization outputs per dataset:
  - {prefix}_tsne_by_scene.png          scatter plot, one unique color per scene
  - {prefix}_scene_color_legend.png       color swatch + scene name lookup table
  - {prefix}_scene_color_map.json       machine-readable color mapping
  - {prefix}_scene_color_map.csv        same mapping, easy to open in Excel
"""

from __future__ import annotations

import argparse
import colorsys
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_MODEL_PATH = "/internfs/yiming/huggingface_models/facebook/dino-vits16"


def tqdm_progress(*args: Any, **kwargs: Any) -> Any:
    from tqdm.auto import tqdm

    kwargs.setdefault("dynamic_ncols", True)
    return tqdm(*args, **kwargs)


def tqdm_write(message: str) -> None:
    from tqdm.auto import tqdm

    tqdm.write(message)


@dataclass(frozen=True)
class ImageItem:
    path: Path
    scene: str
    rel_path: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract DINO features from generated images and visualize their t-SNE distribution."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=None,
        help="Single generated data root. Mutually exclusive with --dataset.",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="Dataset spec for separate visualization, format: name=/path/to/data_dir.",
    )
    parser.add_argument("--output_dir", required=True, type=Path, help="Directory for caches and figures.")
    parser.add_argument(
        "--model_path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="Local or HuggingFace DINO ViT model path.",
    )
    parser.add_argument("--batch_size", type=int, default=128, help="DINO inference batch size.")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Parallel image loading/transform workers for torch DataLoader.",
    )
    parser.add_argument(
        "--prefetch_factor",
        type=int,
        default=2,
        help="Batches prefetched per DataLoader worker when --num_workers > 0.",
    )
    parser.add_argument(
        "--scan_workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Parallel workers for scanning scene directories before feature extraction.",
    )
    parser.add_argument(
        "--max_per_scene",
        type=int,
        default=0,
        help="Max images sampled per scene. 0 means use all images.",
    )
    parser.add_argument("--seed", type=int, default=20260527, help="Random seed for scene sampling.")
    parser.add_argument("--perplexity", type=float, default=50.0, help="t-SNE perplexity.")
    parser.add_argument("--learning_rate", type=float, default=200.0, help="t-SNE learning rate.")
    parser.add_argument("--n_iter", type=int, default=1000, help="t-SNE optimization iterations.")
    parser.add_argument(
        "--tsne_jobs",
        type=int,
        default=0,
        help="Parallel jobs for sklearn TSNE when supported. 0 keeps sklearn default; -1 uses all cores.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Feature extraction device. Defaults to cuda when available, otherwise cpu.",
    )
    parser.add_argument("--force_features", action="store_true", help="Recompute DINO feature cache.")
    parser.add_argument("--force_tsne", action="store_true", help="Recompute t-SNE cache.")
    parser.add_argument(
        "--dedupe_by",
        choices=("relative_path", "resolved_path", "path"),
        default="relative_path",
        help="How to identify duplicate images before DINO feature extraction.",
    )
    parser.add_argument(
        "--replot_only",
        action="store_true",
        help="Only redraw figures from existing *_sampled_paths.json and *_tsne_result.pth "
        "(skip feature extraction and t-SNE).",
    )
    return parser.parse_args()


def parse_dataset_specs(args: argparse.Namespace) -> list[tuple[str, Path]]:
    if args.data_dir is not None and args.dataset:
        raise ValueError("Use either --data_dir or --dataset, not both.")
    if args.data_dir is None and not args.dataset:
        raise ValueError("Please provide --data_dir or at least one --dataset name=path.")

    if args.data_dir is not None:
        return [("generated", args.data_dir.resolve())]

    specs = []
    seen_names = set()
    for raw in args.dataset:
        if "=" not in raw:
            raise ValueError(f"Invalid --dataset value {raw!r}; expected name=/path/to/data_dir")
        name, path = raw.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Invalid --dataset value {raw!r}; dataset name is empty")
        if name in seen_names:
            raise ValueError(f"Duplicate dataset name: {name}")
        seen_names.add(name)
        specs.append((name, Path(path).expanduser().resolve()))
    return specs


def safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name)


def output_prefix(dataset_name: str, is_single_dataset: bool) -> str:
    if is_single_dataset and dataset_name == "generated":
        return "generated"
    return safe_name(dataset_name)


def collect_scene_paths(scene_dir: Path) -> tuple[Path, list[Path]]:
    paths = sorted(
        p
        for p in scene_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    return scene_dir, paths


def collect_images(data_dir: Path, max_per_scene: int, seed: int, scan_workers: int) -> list[ImageItem]:
    rng = random.Random(seed)
    items: list[ImageItem] = []
    scene_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if scan_workers > 1:
        with ThreadPoolExecutor(max_workers=scan_workers) as executor:
            scene_paths = list(
                tqdm_progress(
                    executor.map(collect_scene_paths, scene_dirs),
                    desc=f"Scan scenes ({data_dir.name})",
                    total=len(scene_dirs),
                    unit="scene",
                )
            )
    else:
        scene_paths = [
            collect_scene_paths(scene_dir)
            for scene_dir in tqdm_progress(
                scene_dirs,
                desc=f"Scan scenes ({data_dir.name})",
                unit="scene",
            )
        ]

    for scene_dir, paths in tqdm_progress(
        scene_paths,
        desc=f"Build image list ({data_dir.name})",
        unit="scene",
    ):
        if max_per_scene > 0 and len(paths) > max_per_scene:
            paths = sorted(rng.sample(paths, max_per_scene))
        items.extend(
            ImageItem(path=p, scene=scene_dir.name, rel_path=p.relative_to(data_dir).as_posix())
            for p in paths
        )
    return items


def image_key(item: ImageItem, dedupe_by: str) -> str:
    if dedupe_by == "relative_path":
        return item.rel_path
    if dedupe_by == "resolved_path":
        return str(item.path.resolve())
    return str(item.path)


def build_unique_items(
    dataset_items: dict[str, list[ImageItem]], dedupe_by: str
) -> tuple[list[ImageItem], dict[str, list[int]], list[dict[str, str]]]:
    key_to_index: dict[str, int] = {}
    unique_items: list[ImageItem] = []
    dataset_indices: dict[str, list[int]] = {}
    unique_metadata: list[dict[str, str]] = []

    for dataset_name, items in tqdm_progress(
        dataset_items.items(),
        desc="Build unique image index",
        total=len(dataset_items),
        unit="dataset",
    ):
        indices = []
        for item in tqdm_progress(
            items,
            desc=f"Deduplicate {dataset_name}",
            unit="image",
            leave=False,
        ):
            key = image_key(item, dedupe_by)
            if key not in key_to_index:
                key_to_index[key] = len(unique_items)
                feature_path = Path(key) if dedupe_by == "resolved_path" else item.path
                unique_items.append(ImageItem(path=feature_path, scene=item.scene, rel_path=item.rel_path))
                unique_metadata.append(
                    {
                        "feature_path": str(feature_path),
                        "first_seen_path": str(item.path),
                        "relative_path": item.rel_path,
                        "scene": item.scene,
                        "key": key,
                    }
                )
            indices.append(key_to_index[key])
        dataset_indices[dataset_name] = indices

    return unique_items, dataset_indices, unique_metadata


def build_transform() -> Any:
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def load_vit_model(model_path: str, device: Any) -> Any:
    import torch
    from transformers import ViTConfig, ViTModel

    model_dir = Path(model_path)
    local_bin = model_dir / "pytorch_model.bin"
    local_safetensors = model_dir / "model.safetensors"
    if model_dir.is_dir() and local_bin.is_file() and not local_safetensors.is_file():
        config = ViTConfig.from_pretrained(str(model_dir))
        model = ViTModel(config, add_pooling_layer=False)
        try:
            state_dict = torch.load(local_bin, map_location="cpu", weights_only=True)
        except TypeError:
            state_dict = torch.load(local_bin, map_location="cpu")
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        if missing_keys or unexpected_keys:
            tqdm_write(
                "Loaded local DINO .bin with non-strict keys: "
                f"missing={len(missing_keys)}, unexpected={len(unexpected_keys)}"
            )
        return model.to(device)

    return ViTModel.from_pretrained(model_path).to(device)


class ImageTensorDataset:
    def __init__(self, items: list[ImageItem], transform: Any) -> None:
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Any:
        return self.transform(load_image(self.items[index].path))


def extract_dino_features(
    items: list[ImageItem],
    model_path: str,
    batch_size: int,
    num_workers: int,
    prefetch_factor: int,
    device: Any,
) -> Any:
    import torch
    from torch.utils.data import DataLoader
    from transformers import ViTModel

    transform = build_transform()
    dataset = ImageTensorDataset(items, transform)
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor
        loader_kwargs["persistent_workers"] = True
    loader = DataLoader(dataset, **loader_kwargs)

    model = load_vit_model(model_path, device)
    model.eval()

    features: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in tqdm_progress(
            loader,
            desc="Extract DINO features",
            total=len(loader),
            unit="batch",
        ):
            batch = batch.to(device, non_blocking=device.type == "cuda")
            output = model(batch).last_hidden_state[:, 0, :]
            features.append(output.cpu())
    return torch.cat(features, dim=0)


def build_scene_color_map(scenes: list[str]) -> dict[str, dict[str, Any]]:
    """Assign one distinct color per scene (stable sorted order)."""
    unique_scenes = sorted(set(scenes))
    color_map: dict[str, dict[str, Any]] = {}
    for index, scene in enumerate(unique_scenes):
        hue = (index * 0.618033988749895) % 1.0
        saturation = 0.62 + 0.18 * ((index % 5) / 4.0)
        value = 0.78 + 0.14 * ((index % 3) / 2.0)
        red, green, blue = colorsys.hsv_to_rgb(hue, saturation, value)
        color_map[scene] = {
            "index": index,
            "rgb": [round(red, 4), round(green, 4), round(blue, 4)],
            "hex": "#{:02x}{:02x}{:02x}".format(
                int(red * 255), int(green * 255), int(blue * 255)
            ),
        }
    return color_map


def scene_colors_array(scenes: list[str], color_map: dict[str, dict[str, Any]]) -> np.ndarray:
    return np.array([color_map[scene]["rgb"] for scene in scenes], dtype=np.float32)


def save_scene_color_map(color_map: dict[str, dict[str, Any]], output_path: Path) -> None:
    rows = [{"scene": scene, **color_map[scene]} for scene in sorted(color_map)]
    output_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_scene_color_csv(color_map: dict[str, dict[str, Any]], output_path: Path) -> None:
    lines = ["scene,color_index,color_hex,color_rgb"]
    for scene in sorted(color_map):
        info = color_map[scene]
        rgb = ",".join(str(v) for v in info["rgb"])
        lines.append(f"{scene},{info['index']},{info['hex']},\"{rgb}\"")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_legend_image(color_map: dict[str, dict[str, Any]], output_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    scenes = sorted(color_map)
    fig_height = max(4.0, 0.28 * len(scenes))
    fig, ax = plt.subplots(figsize=(9, fig_height))
    handles = [
        Patch(
            facecolor=color_map[scene]["rgb"],
            edgecolor="black",
            linewidth=0.4,
            label=f"[{color_map[scene]['index']:03d}] {scene}  {color_map[scene]['hex']}",
        )
        for scene in scenes
    ]
    ax.legend(
        handles=handles,
        labels=[handle.get_label() for handle in handles],
        loc="center left",
        frameon=False,
        fontsize=8,
    )
    ax.axis("off")
    ax.set_title(title, fontsize=11, pad=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_tsne_scatter(
    points: np.ndarray,
    scenes: list[str],
    color_map: dict[str, dict[str, Any]],
    output_path: Path,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    colors = scene_colors_array(scenes, color_map)
    plt.figure(figsize=(10, 8))
    plt.scatter(points[:, 0], points[:, 1], s=7, c=colors, alpha=0.75, linewidths=0)
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    plt.title(title)
    plt.text(
        0.01,
        0.01,
        "See *_scene_color_legend.png / *_scene_color_map.csv for color lookup",
        transform=plt.gca().transAxes,
        fontsize=8,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_scene_visualizations(
    points: np.ndarray,
    scenes: list[str],
    output_dir: Path,
    prefix: str,
    title: str,
) -> dict[str, str]:
    color_map = build_scene_color_map(scenes)
    plot_path = output_dir / f"{prefix}_tsne_by_scene.png"
    legend_path = output_dir / f"{prefix}_scene_color_legend.png"
    map_json_path = output_dir / f"{prefix}_scene_color_map.json"
    map_csv_path = output_dir / f"{prefix}_scene_color_map.csv"

    with tqdm_progress(total=4, desc=f"Save visualizations ({prefix})", unit="file") as progress:
        save_tsne_scatter(points, scenes, color_map, plot_path, title)
        progress.update(1)
        save_legend_image(color_map, legend_path, title=f"{title} — Scene Colors")
        progress.update(1)
        save_scene_color_map(color_map, map_json_path)
        progress.update(1)
        save_scene_color_csv(color_map, map_csv_path)
        progress.update(1)

    return {
        "plot": str(plot_path),
        "legend": str(legend_path),
        "color_map_json": str(map_json_path),
        "color_map_csv": str(map_csv_path),
        "num_scenes": len(color_map),
    }


def run_tsne(
    features: Any,
    perplexity: float,
    learning_rate: float,
    n_iter: int,
    tsne_jobs: int,
) -> np.ndarray:
    import inspect
    import torch
    from torch.nn import functional as F

    try:
        from sklearn.manifold import TSNE
    except ImportError as exc:
        raise ImportError("scikit-learn is required for t-SNE. Install sklearn or use an environment with it.") from exc

    x = F.normalize(features.float(), p=2, dim=1).numpy()
    effective_perplexity = min(perplexity, max(5.0, (len(x) - 1) / 3))
    tsne_kwargs = dict(
        n_components=2,
        perplexity=effective_perplexity,
        learning_rate=learning_rate,
        init="pca",
        random_state=0,
        verbose=1,
    )
    tsne_parameters = inspect.signature(TSNE).parameters
    tsne_kwargs["max_iter" if "max_iter" in tsne_parameters else "n_iter"] = n_iter
    if tsne_jobs != 0 and "n_jobs" in tsne_parameters:
        tsne_kwargs["n_jobs"] = tsne_jobs
    elif tsne_jobs != 0:
        print("Current sklearn TSNE does not support n_jobs; ignoring --tsne_jobs.")
    return TSNE(**tsne_kwargs).fit_transform(x)


def discover_replot_tasks(output_dir: Path) -> list[tuple[str, Path, Path]]:
    tasks: list[tuple[str, Path, Path]] = []
    single_sampled = output_dir / "sampled_paths.json"
    single_tsne = output_dir / "tsne_result_generated.pth"
    if single_sampled.exists() and single_tsne.exists():
        tasks.append(("generated", single_sampled, single_tsne))

    for sampled_path in sorted(output_dir.glob("*_sampled_paths.json")):
        prefix = sampled_path.name[: -len("_sampled_paths.json")]
        tsne_path = output_dir / f"{prefix}_tsne_result.pth"
        if tsne_path.exists():
            tasks.append((prefix, sampled_path, tsne_path))

    if not tasks:
        raise FileNotFoundError(
            f"No cached visualization inputs found under {output_dir}. "
            "Expected sampled_paths.json + tsne_result_generated.pth "
            "or <name>_sampled_paths.json + <name>_tsne_result.pth."
        )
    return tasks


def replot_from_cache(output_dir: Path) -> list[dict[str, Any]]:
    import torch

    summaries = []
    tasks = discover_replot_tasks(output_dir)
    for prefix, sampled_path, tsne_path in tqdm_progress(
        tasks,
        desc="Replot cached datasets",
        unit="dataset",
    ):
        metadata = json.loads(sampled_path.read_text(encoding="utf-8"))
        scenes = [row["scene"] for row in metadata]
        points = torch.load(tsne_path, map_location="cpu").numpy()
        vis = save_scene_visualizations(
            points=points,
            scenes=scenes,
            output_dir=output_dir,
            prefix=prefix,
            title=f"t-SNE by Scene ({prefix})",
        )
        summaries.append(
            {
                "name": prefix,
                "sampled_paths": str(sampled_path),
                "tsne_cache": str(tsne_path),
                **vis,
            }
        )
    return summaries


def main() -> None:
    import torch

    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.replot_only:
        overall = tqdm_progress(total=3, desc="Overall pipeline", unit="step")
        dataset_summaries = replot_from_cache(output_dir)
        overall.update(1)
        summary = {
            "output_dir": str(output_dir),
            "mode": "replot_only",
            "datasets": dataset_summaries,
        }
        overall.update(1)
        (output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        overall.update(1)
        overall.close()
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    dataset_specs = parse_dataset_specs(args)
    dataset_items: dict[str, list[ImageItem]] = {}
    overall = tqdm_progress(total=6, desc="Overall pipeline", unit="step")
    for dataset_name, data_dir in tqdm_progress(
        dataset_specs,
        desc="Collect datasets",
        unit="dataset",
    ):
        items = collect_images(data_dir, args.max_per_scene, args.seed, args.scan_workers)
        if not items:
            raise RuntimeError(f"No images found under {data_dir}/*")
        dataset_items[dataset_name] = items
        tqdm_write(f"{dataset_name}: collected {len(items)} images from {data_dir}")
    overall.update(1)

    unique_items, dataset_indices, unique_metadata = build_unique_items(dataset_items, args.dedupe_by)
    tqdm_write(f"Unique images for feature extraction: {len(unique_items)}")
    overall.update(1)
    is_single_dataset = len(dataset_specs) == 1 and dataset_specs[0][0] == "generated"

    metadata_path = output_dir / ("sampled_paths.json" if is_single_dataset else "unique_images.json")
    feature_path = output_dir / (
        "dino_features_generated.pth" if is_single_dataset else "shared_dino_features.pth"
    )
    metadata_path.write_text(
        json.dumps(unique_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    overall.update(1)

    if feature_path.exists() and not args.force_features:
        tqdm_write(f"Load feature cache: {feature_path}")
        features = torch.load(feature_path, map_location="cpu")
    else:
        tqdm_write(f"Extract features to cache: {feature_path}")
        features = extract_dino_features(
            items=unique_items,
            model_path=args.model_path,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
            device=torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu")),
        )
        torch.save(features, feature_path)
    overall.update(1)

    if features.shape[0] != len(unique_items):
        raise RuntimeError(
            f"Feature cache size ({features.shape[0]}) does not match unique image count "
            f"({len(unique_items)}). Re-run with --force_features."
        )

    dataset_summaries = []
    for dataset_name, data_dir in tqdm_progress(
        dataset_specs,
        desc="Run t-SNE and plot datasets",
        unit="dataset",
    ):
        prefix = output_prefix(dataset_name, is_single_dataset)
        items = dataset_items[dataset_name]
        indices = torch.tensor(dataset_indices[dataset_name], dtype=torch.long)
        subset_features = features.index_select(0, indices)

        sampled_path = output_dir / (
            f"{prefix}_sampled_paths.json" if not is_single_dataset else "sampled_paths.json"
        )
        tsne_path = output_dir / (
            f"{prefix}_tsne_result.pth" if not is_single_dataset else "tsne_result_generated.pth"
        )

        sampled_metadata = [
            {"path": str(item.path), "scene": item.scene}
            for item in tqdm_progress(
                items,
                desc=f"Write sampled metadata ({prefix})",
                unit="image",
                leave=False,
            )
        ]
        sampled_path.write_text(
            json.dumps(sampled_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        if tsne_path.exists() and not args.force_tsne:
            tqdm_write(f"Load t-SNE cache: {tsne_path}")
            points = torch.load(tsne_path, map_location="cpu").numpy()
        else:
            tqdm_write(f"Run t-SNE for {dataset_name}: {len(items)} points")
            points = run_tsne(
                subset_features,
                args.perplexity,
                args.learning_rate,
                args.n_iter,
                args.tsne_jobs,
            )
            torch.save(torch.from_numpy(points), tsne_path)

        vis = save_scene_visualizations(
            points=points,
            scenes=[item.scene for item in items],
            output_dir=output_dir,
            prefix=prefix,
            title=f"t-SNE by Scene ({dataset_name})",
        )
        dataset_summaries.append(
            {
                "name": dataset_name,
                "data_dir": str(data_dir),
                "num_images": len(items),
                "num_scenes": vis["num_scenes"],
                "sampled_paths": str(sampled_path),
                "tsne_cache": str(tsne_path),
                **vis,
            }
        )
    overall.update(1)

    summary = {
        "output_dir": str(output_dir),
        "dedupe_by": args.dedupe_by,
        "num_unique_images": len(unique_items),
        "feature_cache": str(feature_path),
        "unique_images": str(metadata_path),
        "datasets": dataset_summaries,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    overall.update(1)
    overall.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
