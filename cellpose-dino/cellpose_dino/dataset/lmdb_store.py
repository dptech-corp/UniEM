from __future__ import annotations

import os
import pickle
import shutil
from pathlib import Path
from typing import Any, Iterable

import lmdb
import numpy as np
import tqdm

from ..postprocess.dynamics import labels_to_flows
from .image_io import read_image_bgr
from .labelme import json_load, labelme2multichannel_mask, labelmejson_to_mask_with_ignore
from .normalize99 import Normalize99Transform


def ensure_removed(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


class LMDBWriter:
    def __init__(
        self,
        lmdb_path: str | Path,
        stage: str = "train",
        do_norm: bool = True,
        use_gpu: bool = False,
        device: str | None = None,
        map_size_per_sample_mb: int = 200,
    ):
        self.lmdb_path = Path(lmdb_path)
        self.stage = stage
        self.do_norm = do_norm
        self.use_gpu = use_gpu
        self.device = device
        self.map_size_per_sample_mb = map_size_per_sample_mb
        self.norm_transform = Normalize99Transform()

    def create(self, source_data_list: Iterable[dict[str, Any]]) -> None:
        source_data = list(source_data_list)
        if len(source_data) == 0:
            raise RuntimeError("source_data_list is empty")

        self.lmdb_path.parent.mkdir(parents=True, exist_ok=True)
        map_size = len(source_data) * 1024 * 1024 * self.map_size_per_sample_mb
        env = lmdb.open(str(self.lmdb_path), map_size=map_size)
        txn = env.begin(write=True)
        txn.put(b"length", pickle.dumps(len(source_data)))

        pbar = tqdm.tqdm(source_data, desc="Creating LMDB", ncols=0)
        for idx, data in enumerate(pbar):
            pbar.set_description(f"Creating LMDB [{'/'.join(Path(data['file_name']).parts[-4:])}]")

            if "image" in data:
                image = data["image"]
            else:
                image = read_image_bgr(data["file_name"])

            if self.do_norm:
                image, _ = self.norm_transform.apply_image_mask_pair(image, None)

            ignore_mask = None
            multi_mask_gt = None
            if "mask_gt" in data:
                mask_gt = data["mask_gt"]
            else:
                json_name = data["json_name"]
                json_gt = json_load(json_name)
                multi_mask_gt = labelme2multichannel_mask(json_name) if self.stage == "benchmark" else None
                mask_gt, ignore_mask = labelmejson_to_mask_with_ignore(json_gt)

            flow_gt = labels_to_flows(
                mask_gt[None, ...],
                use_gpu=self.use_gpu,
                device=self.device,
            )[0]
            flow_gt = flow_gt[2:]

            image = image.astype(np.float16)
            flow_gt = flow_gt.astype(np.float16)

            sample_data: dict[str, Any] = {
                "image": image,
                "mask_gt": mask_gt,
                "multi_mask_gt": multi_mask_gt,
                "flow_gt": flow_gt,
                "file_name": str(data["file_name"]),
                "mask_name": str(data["mask_name"]) if data.get("mask_name") else None,
            }
            if ignore_mask is not None and ignore_mask.any():
                sample_data["ignore_mask"] = ignore_mask

            txn.put(f"{idx}".encode(), pickle.dumps(sample_data))
            if idx % 100 == 0:
                txn.commit()
                txn = env.begin(write=True)

        txn.commit()
        env.close()


class LMDBReader:
    """Read-only LMDB access safe for DataLoader multiprocessing.

    LMDB environments must not be shared across forked worker processes.
    Re-open the environment when the process id changes.
    """

    def __init__(self, lmdb_path: str | Path):
        self.lmdb_path = Path(lmdb_path)
        if not self.lmdb_path.exists():
            raise FileNotFoundError(f"LMDB not found: {self.lmdb_path}")
        self._env: lmdb.Environment | None = None
        self._pid: int | None = None
        self._length = self._read_length()

    def _open_env(self) -> lmdb.Environment:
        return lmdb.open(
            str(self.lmdb_path),
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )

    def _read_length(self) -> int:
        env = self._open_env()
        try:
            with env.begin() as txn:
                raw = txn.get(b"length")
                if raw is None:
                    raise KeyError(f"Missing length key in {self.lmdb_path}")
                return int(pickle.loads(raw))
        finally:
            env.close()

    def _get_env(self) -> lmdb.Environment:
        pid = os.getpid()
        if self._env is None or self._pid != pid:
            if self._env is not None:
                self._env.close()
            self._env = self._open_env()
            self._pid = pid
        return self._env

    @property
    def length(self) -> int:
        return self._length

    def get_raw(self, idx: int) -> dict[str, Any]:
        if idx < 0 or idx >= self.length:
            raise IndexError(f"Index {idx} out of range for {self.lmdb_path} (length={self.length})")
        with self._get_env().begin() as txn:
            raw = txn.get(f"{idx}".encode())
            if raw is None:
                raise KeyError(f"Missing sample {idx} in {self.lmdb_path}")
            return pickle.loads(raw)

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None
            self._pid = None
