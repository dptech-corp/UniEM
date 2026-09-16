from __future__ import annotations

import os
import pickle
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def setup_distributed() -> tuple[bool, int, int, int]:
    """Return (is_ddp, local_rank, world_size, rank)."""
    if "LOCAL_RANK" not in os.environ:
        return False, 0, 1, 0
    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    return True, local_rank, dist.get_world_size(), dist.get_rank()


def cleanup_distributed(is_ddp: bool) -> None:
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    if isinstance(model, (torch.nn.DataParallel, DDP)):
        return model.module
    return model


def reduce_dict(values: dict[str, float], device: torch.device) -> dict[str, float]:
    if not dist.is_initialized():
        return values
    keys = sorted(values.keys())
    tensor = torch.tensor([values[k] for k in keys], device=device, dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= dist.get_world_size()
    return {key: float(tensor[idx]) for idx, key in enumerate(keys)}


def gather_eval_records_via_files(
    local_records: list[dict[str, Any]],
    gather_dir: str | Path,
    rank: int,
    world_size: int,
) -> list[dict[str, Any]]:
    """Gather per-rank eval metric records without GPU collectives.

    NCCL-backed ``all_gather_object`` allocates gather buffers on GPU and can
    OOM or report bogus sizes when eval inference has already saturated memory.
    Writing small pickles to a shared directory is reliable for metric dicts.
    """
    if not dist.is_initialized() or world_size == 1:
        return local_records

    gather_dir = Path(gather_dir)
    if is_main_process(rank):
        gather_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    rank_path = gather_dir / f"rank_{rank:04d}.pkl"
    with open(rank_path, "wb") as f:
        pickle.dump(local_records, f)
    dist.barrier()

    records: list[dict[str, Any]] = []
    if is_main_process(rank):
        for worker_rank in range(world_size):
            with open(gather_dir / f"rank_{worker_rank:04d}.pkl", "rb") as f:
                records.extend(pickle.load(f))
        shutil.rmtree(gather_dir, ignore_errors=True)
    dist.barrier()
    return records


def broadcast_float_dict(values: dict[str, float], device: torch.device, src: int = 0) -> dict[str, float]:
    if not dist.is_initialized():
        return values
    keys = sorted(values.keys())
    if dist.get_rank() == src:
        tensor = torch.tensor([values[k] for k in keys], device=device, dtype=torch.float64)
    else:
        tensor = torch.zeros(len(keys), device=device, dtype=torch.float64)
    dist.broadcast(tensor, src=src)
    return {key: float(tensor[idx]) for idx, key in enumerate(keys)}
