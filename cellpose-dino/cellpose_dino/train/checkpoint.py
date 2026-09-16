from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors.torch import load_file, save_file

from .dist import unwrap_model


def _checkpoint_step(iteration: int) -> int:
    return int(iteration) + 1


def _trainer_state(iteration: int, config: dict[str, Any] | None) -> dict[str, Any]:
    config = config or {}
    solver = config.get("solver", {})
    train = config.get("train", {})
    return {
        "best_metric": None,
        "best_model_checkpoint": None,
        "epoch": 0.0,
        "eval_steps": 0,
        "global_step": _checkpoint_step(iteration),
        "iteration": int(iteration),
        "is_hyper_param_search": False,
        "is_local_process_zero": True,
        "is_world_process_zero": True,
        "log_history": [],
        "logging_steps": int(train.get("log_period", 0)),
        "max_steps": int(solver.get("max_iter", 0)),
        "num_input_tokens_seen": 0,
        "save_steps": int(train.get("checkpoint_period", 0)),
        "stateful_callbacks": {},
        "total_flos": 0.0,
        "train_batch_size": int(train.get("batch_size_total", 0)),
        "trial_name": None,
        "trial_params": None,
    }


def _cpu_contiguous_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().contiguous()
        for key, value in unwrap_model(model).state_dict().items()
    }


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    iteration: int,
    config: dict[str, Any] | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save a Trisol/Hugging Face-style checkpoint directory.

    Path must be a directory named checkpoint-<global_step>. Trisol discovers
    model.safetensors and trainer_state.json. Optimizer, scheduler, and scaler
    state are stored alongside them for complete training resume.
    """

    checkpoint_dir = Path(path)
    expected_name = f"checkpoint-{_checkpoint_step(iteration)}"
    if checkpoint_dir.name != expected_name:
        raise ValueError(
            f"Checkpoint directory must be named {expected_name!r}, got "
            f"{checkpoint_dir.name!r}"
        )
    if checkpoint_dir.exists():
        raise FileExistsError(f"Checkpoint already exists: {checkpoint_dir}")

    checkpoint_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary_dir = checkpoint_dir.parent / f".{checkpoint_dir.name}.tmp-{os.getpid()}"
    temporary_dir.mkdir(parents=False, exist_ok=False)
    try:
        save_file(
            _cpu_contiguous_state_dict(model),
            str(temporary_dir / "model.safetensors"),
            metadata={"format": "pt"},
        )
        torch.save(optimizer.state_dict(), temporary_dir / "optimizer.pt")
        torch.save(scheduler.state_dict(), temporary_dir / "scheduler.pt")
        if scaler is not None and scaler.is_enabled():
            torch.save(scaler.state_dict(), temporary_dir / "scaler.pt")

        trainer_state = _trainer_state(iteration, config)
        if extra:
            trainer_state.update(extra)
        with open(temporary_dir / "trainer_state.json", "w", encoding="utf-8") as f:
            json.dump(trainer_state, f, ensure_ascii=False, indent=2)
            f.write(chr(10))
        if config is not None:
            with open(temporary_dir / "config.yaml", "w", encoding="utf-8") as f:
                yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)

        temporary_dir.rename(checkpoint_dir)
    except BaseException:
        for child in temporary_dir.iterdir():
            child.unlink()
        temporary_dir.rmdir()
        raise
    return checkpoint_dir


def _resolve_checkpoint(path: str | Path) -> Path:
    checkpoint = Path(path)
    if checkpoint.is_file():
        return checkpoint
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    if (checkpoint / "model.safetensors").is_file():
        return checkpoint

    candidates = [
        item
        for item in checkpoint.glob("checkpoint-*")
        if item.is_dir() and (item / "model.safetensors").is_file()
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No model.safetensors or checkpoint-* directory found under {checkpoint}"
        )

    def step(item: Path) -> int:
        try:
            return int(item.name.removeprefix("checkpoint-"))
        except ValueError:
            return -1

    return max(candidates, key=step)


def load_model_state_dict(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    checkpoint = _resolve_checkpoint(path)
    if checkpoint.is_dir():
        return load_file(str(checkpoint / "model.safetensors"), device="cpu")
    payload = torch.load(checkpoint, map_location=map_location)
    return payload["model"] if isinstance(payload, dict) and "model" in payload else payload


def load_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint = _resolve_checkpoint(path)
    if checkpoint.is_file():
        payload = torch.load(checkpoint, map_location=map_location)
        unwrap_model(model).load_state_dict(payload["model"], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        if scheduler is not None and "scheduler" in payload:
            scheduler.load_state_dict(payload["scheduler"])
        if scaler is not None and "scaler" in payload:
            scaler.load_state_dict(payload["scaler"])
        return payload

    unwrap_model(model).load_state_dict(
        load_file(str(checkpoint / "model.safetensors"), device="cpu"),
        strict=True,
    )
    with open(checkpoint / "trainer_state.json", "r", encoding="utf-8") as f:
        trainer_state: dict[str, Any] = json.load(f)
    if "iteration" not in trainer_state:
        trainer_state["iteration"] = int(trainer_state.get("global_step", 1)) - 1
    if optimizer is not None and (checkpoint / "optimizer.pt").is_file():
        optimizer.load_state_dict(
            torch.load(checkpoint / "optimizer.pt", map_location=map_location)
        )
    if scheduler is not None and (checkpoint / "scheduler.pt").is_file():
        scheduler.load_state_dict(
            torch.load(checkpoint / "scheduler.pt", map_location=map_location)
        )
    if scaler is not None and (checkpoint / "scaler.pt").is_file():
        scaler.load_state_dict(
            torch.load(checkpoint / "scaler.pt", map_location=map_location)
        )
    return trainer_state
