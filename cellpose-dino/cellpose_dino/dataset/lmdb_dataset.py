from __future__ import annotations

import os
import random
import zlib
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import Dataset, get_worker_info

from .lmdb_store import LMDBReader
from .spatial import LMDBSampleConfig, prepare_lmdb_sample


class LMDBSampleDataset(Dataset):
    """Read one LMDB and return training tensors."""

    def __init__(
        self,
        lmdb_path: str | Path,
        image_size: int = 1024,
        mode: str = "train",
        pad_value: float = 0.0,
        renormalize: bool = True,
        recompute_flow_after_crop: bool = True,
        seed: int | None = None,
    ):
        self.reader = LMDBReader(lmdb_path)
        self.sample_config = LMDBSampleConfig(
            image_size=image_size,
            mode=mode,  # type: ignore[arg-type]
            pad_value=pad_value,
            renormalize=renormalize,
            recompute_flow_after_crop=recompute_flow_after_crop,
        )
        self._base_seed = seed
        self.lmdb_path = str(lmdb_path)
        self._rng: random.Random | None = None
        self._rng_pid: int | None = None

    def __len__(self) -> int:
        return self.reader.length

    def _get_train_rng(self) -> random.Random:
        """Return a process-local RNG whose state advances across epochs.

        PyTorch assigns a deterministic seed to each DataLoader worker. We use
        it once to initialize a persistent RNG rather than reseeding from the
        sample index on every __getitem__ call. Consequently, revisiting the
        same sample produces a new crop while runs remain reproducible when the
        global and optional dataset seeds are fixed.
        """

        pid = os.getpid()
        if self._rng is None or self._rng_pid != pid:
            worker = get_worker_info()
            worker_seed = worker.seed if worker is not None else torch.initial_seed()
            dataset_offset = zlib.crc32(os.fsencode(self.lmdb_path))
            base_offset = 0 if self._base_seed is None else int(self._base_seed)
            seed = (int(worker_seed) + dataset_offset + base_offset) % (2**63 - 1)
            self._rng = random.Random(seed)
            self._rng_pid = pid
        return self._rng

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = self._get_train_rng() if self.sample_config.mode == "train" else None
        sample = self.reader.get_raw(idx)
        item = prepare_lmdb_sample(sample, self.sample_config, rng=rng)
        item["lmdb_path"] = self.lmdb_path
        item["lmdb_idx"] = idx
        return item


class MultiLMDBDataset(Dataset):
    """Concatenate multiple LMDBs for training."""

    def __init__(
        self,
        lmdb_paths: Sequence[str | Path],
        image_size: int = 1024,
        mode: str = "train",
        pad_value: float = 0.0,
        renormalize: bool = True,
        recompute_flow_after_crop: bool = True,
        seed: int | None = None,
    ):
        if len(lmdb_paths) == 0:
            raise ValueError("lmdb_paths must not be empty")
        self.datasets = [
            LMDBSampleDataset(
                lmdb_path=path,
                image_size=image_size,
                mode=mode,
                pad_value=pad_value,
                renormalize=renormalize,
                recompute_flow_after_crop=recompute_flow_after_crop,
                seed=seed,
            )
            for path in lmdb_paths
        ]
        self._cumulative_lengths = []
        total = 0
        for dataset in self.datasets:
            total += len(dataset)
            self._cumulative_lengths.append(total)

    def __len__(self) -> int:
        return self._cumulative_lengths[-1]

    def _resolve_index(self, index: int) -> tuple[int, int]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(f"Index {index} out of range")
        for dataset_idx, upper in enumerate(self._cumulative_lengths):
            prev = 0 if dataset_idx == 0 else self._cumulative_lengths[dataset_idx - 1]
            if index < upper:
                return dataset_idx, index - prev
        raise IndexError(f"Index {index} out of range")

    def __getitem__(self, index: int) -> dict[str, Any]:
        dataset_idx, local_idx = self._resolve_index(index)
        item = self.datasets[dataset_idx][local_idx]
        item["dataset_idx"] = dataset_idx
        return item

    @property
    def lmdb_paths(self) -> list[str]:
        return [dataset.lmdb_path for dataset in self.datasets]


def build_train_dataset(
    lmdb_paths: Sequence[str | Path],
    image_size: int = 1024,
    pad_value: float = 0.0,
    renormalize: bool = True,
    recompute_flow_after_crop: bool = True,
    seed: int | None = None,
) -> Dataset:
    if len(lmdb_paths) == 1:
        return LMDBSampleDataset(
            lmdb_path=lmdb_paths[0],
            image_size=image_size,
            mode="train",
            pad_value=pad_value,
            renormalize=renormalize,
            recompute_flow_after_crop=recompute_flow_after_crop,
            seed=seed,
        )
    return MultiLMDBDataset(
        lmdb_paths=lmdb_paths,
        image_size=image_size,
        mode="train",
        pad_value=pad_value,
        renormalize=renormalize,
        recompute_flow_after_crop=recompute_flow_after_crop,
        seed=seed,
    )


def collate_lmdb_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch], dim=0),
        "flow_gt": torch.stack([item["flow_gt"] for item in batch], dim=0),
        "mask_gt": torch.stack([item["mask_gt"] for item in batch], dim=0),
        "meta": [item["meta"] for item in batch],
        "file_name": [item.get("file_name") for item in batch],
        "lmdb_path": [item.get("lmdb_path") for item in batch],
        "lmdb_idx": [item.get("lmdb_idx") for item in batch],
    }
    if any(item.get("ignore_mask") is not None for item in batch):
        # A missing IgnoreMask means every pixel in that sample is valid.
        # Filling it with zeros allows LMDBs with and without ignore
        # annotations to coexist in the same shuffled batch.
        output["ignore_mask"] = torch.stack(
            [
                item["ignore_mask"]
                if item.get("ignore_mask") is not None
                else torch.zeros_like(item["mask_gt"])
                for item in batch
            ],
            dim=0,
        )
    if batch[0].get("instance_mask") is not None:
        output["instance_mask"] = torch.stack([item["instance_mask"] for item in batch], dim=0)
    return output
