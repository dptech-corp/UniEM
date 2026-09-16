#!/usr/bin/env python3
"""Assign evaluation images to the clusters defined by yiming_tsne_test.ipynb."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm
from transformers import ViTModel


ImageFile.LOAD_TRUNCATED_IMAGES = True
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
METRIC_COLUMNS = ("ap50", "pq50", "ap70", "pq70", "ap90", "pq90")

# Pure scenes printed by yiming_tsne_test.ipynb and supplied by the user.
PURE_SCENES = {
    8: [
        "pubdt_UHCSDB_spheroidite_pure",
        "小颗粒附着",
        "pubdt_NFFA-EUROPE_particle_film",
        "磷酸铁锂_背散射",
        "磷酸铁锂_背散射_截面",
        "pubdt_NFFA-EUROPE_powder_zoomout",
    ],
    4: [
        "app_光斑",
        "s_细胞荧光染色",
        "TEM_分散低信噪比球形小颗粒",
        "s_om_铁硫化合物_分散",
        "app_分散水滴",
        "pubdt_NFFA-EUROPE_particles_dispersed",
        "pubdt_NFFA-EUROPE_particles_small_clusters",
        "s_om_铁硫化合物_密集模糊",
        "pubdt_goldnp_tem_分散低信噪比球形小颗粒",
    ],
    6: [
        "s_金刚石颗粒",
        "正极_一次颗粒_片状",
        "锥体",
        "负极_金属锂小球",
        "分子筛_立方体",
        "长方体",
        "正极_一次颗粒_条形",
    ],
    1: [
        "aigc_磁性材料",
        "硅藻壳",
        "TEM_团聚载体颗粒",
        "铺展_长方形",
        "s_磁性材料",
        "孔隙",
        "pubdt_goldnp_tem_严重团聚颗粒",
        "s_镍合金",
        "ebsd_晶粒",
        "s_ebsd_IPF_FCC多晶晶粒取向",
        "磷酸铁锂_二次电子_截面",
        "合金_硬质合金截面",
        "TEM_严重团聚颗粒",
        "aigc_ebsd",
    ],
    5: [
        "颗粒覆盖",
        "不均匀球形",
        "均匀球形",
        "正极_类球形",
        "pubdt_TiO2_sem",
        "s_sn球_super",
        "pubdt_LPBF",
        "s_sn球",
    ],
    7: [
        "交叉纤维管",
        "pubdt_NFFA-EUROPE_aligned_fibres",
        "交叉纳米线",
        "pubdt_NFFA-EUROPE_nanowires_few",
        "单根纳米管",
        "s_单个纳米碳管",
        "雄蕊细胞",
    ],
    0: ["正极_单晶_堆叠颗粒"],
    9: ["堆叠_孔洞"],
    2: ["pubdt_NFFA-EUROPE_powder_zoomin"],
    3: ["s_碳管"],
}
SCENE_TO_CLUSTER = {scene: cluster for cluster, scenes in PURE_SCENES.items() for scene in scenes}

DINO_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(232, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
)


class ImageDataset(Dataset):
    def __init__(self, paths: Sequence[Path]) -> None:
        self.paths = list(paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        path = self.paths[index]
        with Image.open(path) as image:
            tensor = DINO_TRANSFORM(image.convert("RGB"))
        return tensor, str(path)


class DinoCLSExtractor(nn.Module):
    def __init__(self, model_path: Path) -> None:
        super().__init__()
        self.backbone = ViTModel.from_pretrained(str(model_path), local_files_only=True)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.backbone(pixel_values=pixel_values).last_hidden_state[:, 0, :]


def scene_from_reference_path(path: str) -> str:
    parts = Path(path).parts
    try:
        return parts[parts.index("data_v1_all_remove_bar") + 1]
    except (ValueError, IndexError) as exc:
        raise ValueError(f"Cannot identify reference scene from path: {path}") from exc


def load_jsonl_clusters(path: Path) -> tuple[dict[str, int], dict[str, int]]:
    by_path: dict[str, int] = {}
    by_name_sets: dict[str, set[int]] = defaultdict(set)
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            full_path = record["file_name"]
            cluster = int(record["cluster"])
            if full_path in by_path and by_path[full_path] != cluster:
                raise ValueError(f"Conflicting cluster at JSONL line {line_number}: {full_path}")
            by_path[full_path] = cluster
            by_name_sets[Path(full_path).name].add(cluster)

    conflicts = {name: values for name, values in by_name_sets.items() if len(values) != 1}
    if conflicts:
        raise ValueError(f"Basename cluster conflicts in JSONL: {conflicts}")
    by_name = {name: next(iter(values)) for name, values in by_name_sets.items()}
    return by_path, by_name


def build_eval_image_index(dataset_root: Path, eval_names: set[str]) -> dict[str, tuple[str, Path]]:
    candidates: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    for scene_dir in sorted(dataset_root.iterdir()):
        image_dir = scene_dir / "benchmark" / "img"
        if not image_dir.is_dir():
            continue
        for image_path in image_dir.iterdir():
            if (
                image_path.is_file()
                and image_path.suffix.lower() in IMAGE_EXTENSIONS
                and image_path.name in eval_names
            ):
                candidates[image_path.name].append((scene_dir.name, image_path))

    missing = sorted(eval_names - candidates.keys())
    ambiguous = {name: values for name, values in candidates.items() if len(values) != 1}
    if missing or ambiguous:
        raise ValueError(
            f"Dataset lookup failed: missing={missing[:20]}, "
            f"ambiguous={{{', '.join(ambiguous)}}}"
        )
    return {name: values[0] for name, values in candidates.items()}


def build_reference_centroids(
    features_path: Path,
    paths_path: Path,
    labels_by_path: dict[str, int],
) -> tuple[dict[int, torch.Tensor], torch.Tensor, list[str]]:
    features = torch.load(features_path, map_location="cpu").float()
    with paths_path.open(encoding="utf-8") as handle:
        paths: list[str] = json.load(handle)
    if features.ndim != 2 or features.shape[0] != len(paths):
        raise ValueError(f"Reference feature/path mismatch: {tuple(features.shape)} vs {len(paths)}")

    normalized = F.normalize(features, p=2, dim=1)
    members: dict[int, list[torch.Tensor]] = defaultdict(list)
    pure_label_mismatches: list[str] = []
    for index, path in enumerate(paths):
        scene = scene_from_reference_path(path)
        if scene not in SCENE_TO_CLUSTER:
            continue
        cluster = SCENE_TO_CLUSTER[scene]
        members[cluster].append(normalized[index])
        if labels_by_path.get(path) != cluster:
            pure_label_mismatches.append(path)

    missing_centroids = sorted(set(range(10)) - members.keys())
    if missing_centroids:
        raise ValueError(f"No pure-scene reference features for clusters: {missing_centroids}")
    if pure_label_mismatches:
        raise ValueError(f"Pure-scene labels do not match JSONL: {pure_label_mismatches[:20]}")

    centroids = {cluster: torch.stack(items).mean(dim=0) for cluster, items in members.items()}
    return centroids, normalized, paths


def choose_centroid_ids(
    centroids: dict[int, torch.Tensor],
    normalized_features: torch.Tensor,
    reference_paths: Sequence[str],
    labels_by_path: dict[str, int],
) -> tuple[list[int], dict[str, tuple[int, int]]]:
    non_pure_indices = [
        index
        for index, path in enumerate(reference_paths)
        if scene_from_reference_path(path) not in SCENE_TO_CLUSTER
    ]
    query = normalized_features[non_pure_indices]
    truth = torch.tensor([labels_by_path[reference_paths[index]] for index in non_pure_indices])

    # The notebook used range(max(pure_embeds.keys())), which excludes cluster 9.
    candidates = {
        "notebook_exact_0_to_8": list(range(max(centroids))),
        "corrected_0_to_9": list(range(max(centroids) + 1)),
    }
    scores: dict[str, tuple[int, int]] = {}
    for name, cluster_ids in candidates.items():
        centers = F.normalize(torch.stack([centroids[c] for c in cluster_ids]), p=2, dim=1)
        prediction = torch.tensor(cluster_ids)[(query @ centers.T).argmax(dim=1)]
        scores[name] = (int((prediction == truth).sum()), len(truth))

    best_name = max(scores, key=lambda name: (scores[name][0], -len(candidates[name])))
    return candidates[best_name], scores


@torch.inference_mode()
def extract_features(
    paths: Sequence[Path],
    model_path: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    fp16: bool,
) -> tuple[torch.Tensor, list[str]]:
    if not paths:
        return torch.empty((0, 384)), []
    loader = DataLoader(
        ImageDataset(paths),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )
    model = DinoCLSExtractor(model_path).eval().to(device)
    tensors: list[torch.Tensor] = []
    output_paths: list[str] = []
    for images, batch_paths in tqdm(loader, desc="Extract DINO features", dynamic_ncols=True):
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=fp16 and device.type == "cuda"):
            tensors.append(model(images).float().cpu())
        output_paths.extend(batch_paths)
    return torch.cat(tensors), output_paths


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)


def atomic_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", newline="", encoding="utf-8", dir=path.parent, prefix=path.name, suffix=".tmp", delete=False
    ) as handle:
        temporary_path = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_path, path)


def atomic_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=path.name, suffix=".tmp", delete=False
    ) as handle:
        temporary_path = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary_path, path)


def add_assignments(
    rows: Sequence[dict[str, str]], assignments: dict[str, dict[str, object]]
) -> list[dict[str, object]]:
    output = []
    for row in rows:
        name = row["image_name"]
        assignment = assignments[name]
        output.append(
            {
                "image_name": name,
                "scene": assignment["scene"],
                "cluster": assignment["cluster"],
                "cluster_source": assignment["cluster_source"],
                "cluster_similarity": assignment["cluster_similarity"],
                **{key: value for key, value in row.items() if key != "image_name"},
            }
        )
    return output


def aggregate(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    output = []
    for cluster in range(10):
        subset = [row for row in rows if int(row["cluster"]) == cluster]
        source_counts = Counter(str(row["cluster_source"]) for row in subset)
        record: dict[str, object] = {
            "cluster": cluster,
            "image_count": len(subset),
            "jsonl_count": source_counts["jsonl"],
            "pure_scene_count": source_counts["pure_scene"],
            "dino_centroid_count": source_counts["dino_centroid"],
        }
        for metric in METRIC_COLUMNS:
            record[metric] = f"{sum(float(row[metric]) for row in subset) / len(subset):.6f}" if subset else ""
        output.append(record)
    return output


def write_eval_outputs(
    directory: Path,
    assignments: dict[str, dict[str, object]],
) -> tuple[Path, Path]:
    input_path = directory / "eval_per_image.csv"
    input_fields, input_rows = read_csv(input_path)
    clustered_rows = add_assignments(input_rows, assignments)
    per_image_path = directory / "eval_per_image_clustered.csv"
    per_cluster_path = directory / "eval_per_cluster.csv"
    output_fields = [
        "image_name",
        "scene",
        "cluster",
        "cluster_source",
        "cluster_similarity",
        *[field for field in input_fields if field != "image_name"],
    ]
    atomic_csv(per_image_path, output_fields, clustered_rows)
    atomic_csv(
        per_cluster_path,
        ["cluster", "image_count", "jsonl_count", "pure_scene_count", "dino_centroid_count", *METRIC_COLUMNS],
        aggregate(clustered_rows),
    )
    return per_image_path, per_cluster_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--cluster-jsonl", type=Path, required=True)
    parser.add_argument("--reference-features", type=Path, required=True)
    parser.add_argument("--reference-paths", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--fp16", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, eval_rows = read_csv(args.eval_dir / "eval_per_image.csv")
    eval_names = [row["image_name"] for row in eval_rows]
    if len(eval_names) != len(set(eval_names)):
        raise ValueError("Evaluation image_name values are not unique")

    labels_by_path, labels_by_name = load_jsonl_clusters(args.cluster_jsonl)
    image_index = build_eval_image_index(args.dataset_root, set(eval_names))
    centroids, reference_features, reference_paths = build_reference_centroids(
        args.reference_features, args.reference_paths, labels_by_path
    )
    centroid_ids, reproduction_scores = choose_centroid_ids(
        centroids, reference_features, reference_paths, labels_by_path
    )
    print(f"Reference reproduction scores: {reproduction_scores}")
    print(f"Selected centroid ids: {centroid_ids}")

    assignments: dict[str, dict[str, object]] = {}
    inference_names: list[str] = []
    for name in eval_names:
        scene, _ = image_index[name]
        if name in labels_by_name:
            cluster, source = labels_by_name[name], "jsonl"
        elif scene in SCENE_TO_CLUSTER:
            cluster, source = SCENE_TO_CLUSTER[scene], "pure_scene"
        else:
            inference_names.append(name)
            continue
        assignments[name] = {
            "image_name": name,
            "scene": scene,
            "cluster": cluster,
            "cluster_source": source,
            "cluster_similarity": "",
        }

    inference_paths = [image_index[name][1] for name in inference_names]
    new_features, output_paths = extract_features(
        inference_paths,
        args.model_path,
        torch.device(args.device),
        args.batch_size,
        args.num_workers,
        args.fp16,
    )
    if [str(path) for path in inference_paths] != output_paths:
        raise ValueError("DINO output path order changed")
    centers = F.normalize(torch.stack([centroids[c] for c in centroid_ids]), p=2, dim=1)
    similarities = F.normalize(new_features, p=2, dim=1) @ centers.T
    best_similarity, best_index = similarities.max(dim=1)
    for row_index, name in enumerate(inference_names):
        scene, _ = image_index[name]
        assignments[name] = {
            "image_name": name,
            "scene": scene,
            "cluster": centroid_ids[int(best_index[row_index])],
            "cluster_source": "dino_centroid",
            "cluster_similarity": f"{float(best_similarity[row_index]):.6f}",
        }

    if set(assignments) != set(eval_names):
        raise ValueError("Not all evaluation images received a cluster")

    assignment_path = args.eval_dir / "cluster_assignments.jsonl"
    atomic_jsonl(assignment_path, (assignments[name] for name in eval_names))
    output_paths_written = [write_eval_outputs(args.eval_dir, assignments)]
    for rank_dir in sorted(args.eval_dir.glob("rank_*")):
        if (rank_dir / "eval_per_image.csv").is_file():
            output_paths_written.append(write_eval_outputs(rank_dir, assignments))

    counts = Counter(int(record["cluster"]) for record in assignments.values())
    sources = Counter(str(record["cluster_source"]) for record in assignments.values())
    print(f"Assignments: {len(assignments)} | sources={dict(sorted(sources.items()))}")
    print(f"Cluster counts: {dict(sorted(counts.items()))}")
    print(f"Wrote: {assignment_path}")
    for per_image_path, per_cluster_path in output_paths_written:
        print(f"Wrote: {per_image_path}")
        print(f"Wrote: {per_cluster_path}")


if __name__ == "__main__":
    main()
