"""Explicit dual-branch LoRA layers over one shared frozen Z-Image base.

PEFT's global ``set_adapter`` state is awkward for an interleaved A/B forward,
and is unsafe when gradient checkpointing later recomputes a layer under a
different active adapter.  This module instead selects A or B through a scoped
context that is re-entered inside every checkpointed layer call.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, Iterator, Optional, Sequence, Tuple

import torch
import torch.nn as nn

PAIR_LORA_BRANCH_A = "a"
PAIR_LORA_BRANCH_B = "b"
PAIR_LORA_BRANCHES = (PAIR_LORA_BRANCH_A, PAIR_LORA_BRANCH_B)

_ACTIVE_PAIR_BRANCH: ContextVar[Optional[str]] = ContextVar(
    "active_zimage_pair_lora_branch",
    default=None,
)


@contextmanager
def use_pair_lora_branch(branch: str):
    """Select one branch adapter for all dual-LoRA layers in this scope."""

    if branch not in PAIR_LORA_BRANCHES:
        raise ValueError(
            f"Unknown pair LoRA branch {branch!r}; expected 'a' or 'b'."
        )
    token = _ACTIVE_PAIR_BRANCH.set(branch)
    try:
        yield
    finally:
        _ACTIVE_PAIR_BRANCH.reset(token)


def get_active_pair_lora_branch() -> Optional[str]:
    """Return the current branch, or ``None`` for frozen-base-only execution."""

    return _ACTIVE_PAIR_BRANCH.get()


class DualBranchLoRALinear(nn.Module):
    """One frozen base Linear plus independent low-rank A and B deltas."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(
                f"base_layer must be nn.Linear, got {type(base_layer)!r}."
            )
        if rank <= 0:
            raise ValueError("rank must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        self.base_layer = base_layer
        self.base_layer.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout_p = float(dropout)
        self.dropout = nn.Dropout(dropout)

        self.lora_a_down = nn.Linear(
            base_layer.in_features,
            rank,
            bias=False,
        )
        self.lora_a_up = nn.Linear(
            rank,
            base_layer.out_features,
            bias=False,
        )
        self.lora_b_down = nn.Linear(
            base_layer.in_features,
            rank,
            bias=False,
        )
        self.lora_b_up = nn.Linear(
            rank,
            base_layer.out_features,
            bias=False,
        )
        self.reset_lora_parameters()

    @property
    def in_features(self) -> int:
        return self.base_layer.in_features

    @property
    def out_features(self) -> int:
        return self.base_layer.out_features

    def reset_lora_parameters(self) -> None:
        """PEFT-like initialization with an exactly zero initial delta."""

        nn.init.normal_(self.lora_a_down.weight, std=1.0 / self.rank)
        nn.init.zeros_(self.lora_a_up.weight)
        nn.init.normal_(self.lora_b_down.weight, std=1.0 / self.rank)
        nn.init.zeros_(self.lora_b_up.weight)

    def _branch_layers(
        self,
        branch: str,
    ) -> Tuple[nn.Linear, nn.Linear]:
        if branch == PAIR_LORA_BRANCH_A:
            return self.lora_a_down, self.lora_a_up
        if branch == PAIR_LORA_BRANCH_B:
            return self.lora_b_down, self.lora_b_up
        raise ValueError(f"Unsupported pair LoRA branch: {branch!r}.")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        base_output = self.base_layer(hidden_states)
        branch = get_active_pair_lora_branch()
        if branch is None:
            return base_output

        down, up = self._branch_layers(branch)
        # Trainable adapters may intentionally remain fp32 in mixed-precision
        # training. Cast only the adapter path and restore the base output dtype.
        adapter_input = self.dropout(hidden_states).to(down.weight.dtype)
        adapter_output = up(down(adapter_input))
        return base_output + adapter_output.to(base_output.dtype) * self.scaling

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, rank={self.rank}, "
            f"alpha={self.alpha:g}, dropout={self.dropout_p:g}"
        )


def _matches_target(module_name: str, target_names: Sequence[str]) -> bool:
    leaf_name = module_name.rsplit(".", 1)[-1]
    return any(
        module_name.endswith(target_name)
        if "." in target_name
        else leaf_name == target_name
        for target_name in target_names
    )


def _replace_child_module(
    parent: nn.Module,
    child_name: str,
    replacement: nn.Module,
) -> None:
    if isinstance(parent, (nn.ModuleList, nn.Sequential)):
        parent[int(child_name)] = replacement
    elif isinstance(parent, nn.ModuleDict):
        parent[child_name] = replacement
    else:
        setattr(parent, child_name, replacement)


def inject_pair_lora(
    transformer: nn.Module,
    rank: int = 64,
    alpha: Optional[float] = None,
    dropout: float = 0.0,
    target_modules: Sequence[str] = (
        "to_q",
        "to_k",
        "to_v",
        "to_out.0",
        "w1",
        "w2",
        "w3",
    ),
) -> nn.Module:
    """Replace target Linear modules with shared-base dual-LoRA wrappers."""

    if any(
        isinstance(module, DualBranchLoRALinear)
        for module in transformer.modules()
    ):
        raise ValueError("Pair LoRA has already been injected into this model.")

    transformer.requires_grad_(False)
    alpha = float(rank if alpha is None else alpha)
    candidates = [
        (name, module)
        for name, module in transformer.named_modules()
        if name
        and isinstance(module, nn.Linear)
        and _matches_target(name, target_modules)
    ]
    if not candidates:
        raise ValueError(
            f"No Linear modules matched pair LoRA targets {tuple(target_modules)}."
        )

    matched_names = []
    for module_name, base_layer in candidates:
        parent_name, child_name = module_name.rsplit(".", 1)
        parent = transformer.get_submodule(parent_name)
        _replace_child_module(
            parent,
            child_name,
            DualBranchLoRALinear(
                base_layer=base_layer,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
            ),
        )
        matched_names.append(module_name)

    transformer._pair_lora_config = {
        "rank": int(rank),
        "alpha": alpha,
        "dropout": float(dropout),
        "target_modules": list(target_modules),
        "matched_modules": matched_names,
    }
    return transformer


def iter_pair_lora_modules(
    transformer: nn.Module,
) -> Iterator[Tuple[str, DualBranchLoRALinear]]:
    for module_name, module in transformer.named_modules():
        if isinstance(module, DualBranchLoRALinear):
            yield module_name, module


def pair_lora_state_dict(
    transformer: nn.Module,
    branch: str,
) -> Dict[str, torch.Tensor]:
    """Extract one branch's compact LoRA tensors on CPU."""

    if branch not in PAIR_LORA_BRANCHES:
        raise ValueError(f"Unsupported pair LoRA branch: {branch!r}.")
    state_dict: Dict[str, torch.Tensor] = {}
    for module_name, module in iter_pair_lora_modules(transformer):
        down, up = module._branch_layers(branch)
        state_dict[f"{module_name}.down.weight"] = (
            down.weight.detach().cpu().clone()
        )
        state_dict[f"{module_name}.up.weight"] = (
            up.weight.detach().cpu().clone()
        )
    if not state_dict:
        raise RuntimeError("No DualBranchLoRALinear modules found.")
    return state_dict


def load_pair_lora_state_dict(
    transformer: nn.Module,
    branch: str,
    state_dict: Dict[str, torch.Tensor],
    strict: bool = True,
) -> None:
    """Load one branch's compact LoRA tensors."""

    expected = set()
    for module_name, module in iter_pair_lora_modules(transformer):
        down, up = module._branch_layers(branch)
        down_key = f"{module_name}.down.weight"
        up_key = f"{module_name}.up.weight"
        expected.update((down_key, up_key))
        if down_key in state_dict:
            down.weight.data.copy_(
                state_dict[down_key].to(
                    device=down.weight.device,
                    dtype=down.weight.dtype,
                )
            )
        if up_key in state_dict:
            up.weight.data.copy_(
                state_dict[up_key].to(
                    device=up.weight.device,
                    dtype=up.weight.dtype,
                )
            )

    if strict:
        supplied = set(state_dict)
        missing = sorted(expected - supplied)
        unexpected = sorted(supplied - expected)
        if missing or unexpected:
            raise RuntimeError(
                "Pair LoRA state mismatch: "
                f"missing={missing[:8]}, unexpected={unexpected[:8]}."
            )


def pair_lora_config(transformer: nn.Module) -> dict:
    config = getattr(transformer, "_pair_lora_config", None)
    if config is None:
        modules = list(iter_pair_lora_modules(transformer))
        if not modules:
            raise RuntimeError("Pair LoRA has not been injected.")
        _, first = modules[0]
        config = {
            "rank": first.rank,
            "alpha": first.alpha,
            "dropout": first.dropout_p,
            "target_modules": [],
            "matched_modules": [name for name, _ in modules],
        }
    return dict(config)


__all__ = [
    "DualBranchLoRALinear",
    "PAIR_LORA_BRANCH_A",
    "PAIR_LORA_BRANCH_B",
    "get_active_pair_lora_branch",
    "inject_pair_lora",
    "iter_pair_lora_modules",
    "load_pair_lora_state_dict",
    "pair_lora_config",
    "pair_lora_state_dict",
    "use_pair_lora_branch",
]
