from __future__ import annotations

import math
from typing import Any

import torch


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    max_iter: int,
    warmup_iters: int = 0,
    warmup_factor: float = 0.0,
    base_lr: float | None = None,
    base_lr_end: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Warmup + cosine decay scheduler with optional LR floor."""
    if base_lr is None:
        base_lr = optimizer.param_groups[0]["lr"]
    end_factor = base_lr_end / base_lr if base_lr > 0 else 0.0

    def lr_lambda(cur_iter: int) -> float:
        if warmup_iters > 0 and cur_iter < warmup_iters:
            alpha = float(cur_iter) / float(max(1, warmup_iters))
            return warmup_factor + (1.0 - warmup_factor) * alpha

        cosine_iters = max(1, max_iter - warmup_iters)
        cosine_iter = min(max(0, cur_iter - warmup_iters), cosine_iters)
        progress = float(cosine_iter) / float(cosine_iters)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return end_factor + (1.0 - end_factor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def build_scheduler_from_config(
    optimizer: torch.optim.Optimizer,
    solver_cfg: dict[str, Any],
) -> torch.optim.lr_scheduler.LambdaLR:
    scheduler_name = solver_cfg.get("lr_scheduler", "warmup_cosine")
    if scheduler_name not in {"warmup_cosine", "WarmupCosineLR"}:
        raise ValueError(f"Unsupported lr_scheduler: {scheduler_name}")

    return build_warmup_cosine_scheduler(
        optimizer=optimizer,
        max_iter=int(solver_cfg["max_iter"]),
        warmup_iters=int(solver_cfg.get("warmup_iters", 0)),
        warmup_factor=float(solver_cfg.get("warmup_factor", 0.0)),
        base_lr=float(solver_cfg.get("base_lr", optimizer.param_groups[0]["lr"])),
        base_lr_end=float(solver_cfg.get("base_lr_end", 0.0)),
    )
