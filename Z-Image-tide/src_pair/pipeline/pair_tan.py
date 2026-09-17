"""Symmetric spatial TAN modules for paired Z-Image generation.

The two branches are intentionally generic.  Applications may assign branch A
to ``truth`` and branch B to ``detection`` (or vice versa), but neither branch
is treated as a privileged image branch.

Z-Image represents an image as a padded sequence of visual tokens followed by
caption tokens.  ``SpatialTAN`` operates only on the real visual tokens:

1. reshape them back to ``(frames, channels, height, width)`` grids;
2. predict spatial FiLM ``gamma`` and ``beta`` from the opposite branch;
3. modulate the current branch and write the tokens back.

Only the final projections of the gamma/beta networks are zero-initialized.
This makes every TAN an exact identity at initialization while preserving
non-zero hidden activations, so the whole TAN can start learning immediately.
"""

from __future__ import annotations

import json
import os
from functools import partial
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

SpatialSize = Tuple[int, int, int]


class _ConvMLPBlock(nn.Module):
    """A small MLP block implemented with spatial convolutions."""

    def __init__(self, hidden_dim: int, num_layers: int, affine_func):
        super().__init__()
        self.layers = nn.ModuleList(
            affine_func(hidden_dim, hidden_dim) for _ in range(num_layers)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = torch.relu(layer(hidden_states))
        return hidden_states


class _ResidualConvMLP(nn.Module):
    """TIDE-style residual convolutional MLP."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        affine_func,
        num_mlp: int = 1,
        num_layers_per_mlp: int = 3,
    ):
        super().__init__()
        self.in_proj = affine_func(input_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            _ConvMLPBlock(hidden_dim, num_layers_per_mlp, affine_func)
            for _ in range(num_mlp)
        )
        self.out_proj = affine_func(hidden_dim, output_dim)

    def zero_init_output(self) -> None:
        nn.init.zeros_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.in_proj(hidden_states)
        for block in self.blocks:
            hidden_states = hidden_states + block(hidden_states)
        return self.out_proj(hidden_states)


class SpatialTAN(nn.Module):
    """Use one branch's visual features to modulate the other branch.

    Args:
        dim: Z-Image visual token dimension.
        hidden_dim: Hidden channels of the convolutional FiLM networks.
        adaln_dim: Dimension of the Z-Image timestep embedding.
        time_adaptive: Scale the interaction with a learned timestep gate.
        kernel_size: Spatial convolution kernel size.
        patch_size: Spatial patch size used by Z-Image.
        frame_patch_size: Temporal patch size used by Z-Image.
        identity_init: Make the initial transformation an exact identity.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int = 256,
        adaln_dim: int = 256,
        time_adaptive: bool = True,
        kernel_size: int = 1,
        patch_size: int = 2,
        frame_patch_size: int = 1,
        identity_init: bool = True,
    ):
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")

        self.dim = dim
        self.patch_size = patch_size
        self.frame_patch_size = frame_patch_size
        self.time_adaptive = time_adaptive

        affine_func = partial(
            nn.Conv2d,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.gamma_mlp = _ResidualConvMLP(
            input_dim=dim,
            hidden_dim=hidden_dim,
            output_dim=dim,
            affine_func=affine_func,
        )
        self.beta_mlp = _ResidualConvMLP(
            input_dim=dim,
            hidden_dim=hidden_dim,
            output_dim=dim,
            affine_func=affine_func,
        )
        if time_adaptive:
            self.time_scale = nn.Sequential(
                nn.Linear(adaln_dim, 1),
                nn.Sigmoid(),
            )

        if identity_init:
            self.zero_init_output()

    def zero_init_output(self) -> None:
        """Make this TAN an exact identity without zeroing its hidden network."""

        self.gamma_mlp.zero_init_output()
        self.beta_mlp.zero_init_output()

    def _grid_shape(self, size: SpatialSize) -> SpatialSize:
        frames, height, width = size
        if (
            frames % self.frame_patch_size != 0
            or height % self.patch_size != 0
            or width % self.patch_size != 0
        ):
            raise ValueError(
                "Latent size must be divisible by TAN patch sizes: "
                f"size={size}, patch_size={self.patch_size}, "
                f"frame_patch_size={self.frame_patch_size}."
            )
        return (
            frames // self.frame_patch_size,
            height // self.patch_size,
            width // self.patch_size,
        )

    def _tokens_to_grids(
        self,
        tokens: torch.Tensor,
        sizes: Sequence[SpatialSize],
    ) -> List[torch.Tensor]:
        if len(sizes) != tokens.shape[0]:
            raise ValueError(
                f"Expected {tokens.shape[0]} size entries, received {len(sizes)}."
            )

        grids = []
        for sample_index, size in enumerate(sizes):
            frames, height, width = self._grid_shape(size)
            real_length = frames * height * width
            if tokens.shape[1] < real_length:
                raise ValueError(
                    "Visual token sequence is shorter than its spatial grid: "
                    f"tokens={tokens.shape[1]}, required={real_length}, size={size}."
                )
            grid = (
                tokens[sample_index, :real_length]
                .reshape(frames, height, width, self.dim)
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            grids.append(grid)
        return grids

    @staticmethod
    def _check_aligned(
        target_grid: torch.Tensor,
        source_grid: torch.Tensor,
        target_size: SpatialSize,
        source_size: SpatialSize,
    ) -> None:
        if target_grid.shape != source_grid.shape:
            raise ValueError(
                "Pair TAN requires spatially aligned branches. "
                f"target_grid={tuple(target_grid.shape)} from {target_size}, "
                f"source_grid={tuple(source_grid.shape)} from {source_size}."
            )

    def _modulate_grid(
        self,
        target_grid: torch.Tensor,
        source_grid: torch.Tensor,
        timestep_embedding: torch.Tensor,
    ) -> torch.Tensor:
        parameter = next(self.parameters())
        compute_dtype = parameter.dtype
        output_dtype = target_grid.dtype

        target_grid = target_grid.to(dtype=compute_dtype)
        source_grid = source_grid.to(dtype=compute_dtype)
        timestep_embedding = timestep_embedding.to(dtype=compute_dtype)

        gamma = self.gamma_mlp(source_grid)
        beta = self.beta_mlp(source_grid)
        if self.time_adaptive:
            scale = self.time_scale(timestep_embedding).view(-1, 1, 1, 1)
            gamma = gamma * scale
            beta = beta * scale

        return (target_grid * (1.0 + gamma) + beta).to(dtype=output_dtype)

    def forward(
        self,
        target: torch.Tensor,
        timestep_embedding: torch.Tensor,
        source: torch.Tensor,
        target_sizes: Sequence[SpatialSize],
        source_sizes: Sequence[SpatialSize],
    ) -> torch.Tensor:
        """Modulate padded target visual tokens from padded source visual tokens."""

        target_grids = self._tokens_to_grids(target, target_sizes)
        source_grids = self._tokens_to_grids(source, source_sizes)

        output = target.clone()
        for sample_index, (target_grid, source_grid) in enumerate(
            zip(target_grids, source_grids)
        ):
            self._check_aligned(
                target_grid,
                source_grid,
                target_sizes[sample_index],
                source_sizes[sample_index],
            )
            modulated = self._modulate_grid(
                target_grid=target_grid,
                source_grid=source_grid,
                timestep_embedding=timestep_embedding[
                    sample_index : sample_index + 1
                ],
            )
            real_length = (
                modulated.shape[0] * modulated.shape[2] * modulated.shape[3]
            )
            output[sample_index, :real_length] = (
                modulated.permute(0, 2, 3, 1)
                .reshape(real_length, self.dim)
                .to(dtype=output.dtype)
            )
        return output


class PairTANs(nn.Module):
    """Direction-specific TAN stacks and I->T gates for symmetric interaction."""

    def __init__(
        self,
        num_tan_layers: int = 10,
        dim: int = 3840,
        hidden_dim: int = 256,
        adaln_dim: int = 256,
        time_adaptive: bool = True,
        kernel_size: int = 1,
        patch_size: int = 2,
        frame_patch_size: int = 1,
        identity_init: bool = True,
    ):
        super().__init__()
        if num_tan_layers <= 0:
            raise ValueError("num_tan_layers must be positive.")

        self.num_tan_layers = num_tan_layers
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.adaln_dim = adaln_dim
        self.time_adaptive = time_adaptive
        self.kernel_size = kernel_size
        self.patch_size = patch_size
        self.frame_patch_size = frame_patch_size
        self.identity_init = identity_init

        tan_kwargs = {
            "dim": dim,
            "hidden_dim": hidden_dim,
            "adaln_dim": adaln_dim,
            "time_adaptive": time_adaptive,
            "kernel_size": kernel_size,
            "patch_size": patch_size,
            "frame_patch_size": frame_patch_size,
            "identity_init": identity_init,
        }
        self.a_to_b_tans = nn.ModuleList(
            SpatialTAN(**tan_kwargs) for _ in range(num_tan_layers)
        )
        self.b_to_a_tans = nn.ModuleList(
            SpatialTAN(**tan_kwargs) for _ in range(num_tan_layers)
        )
        # Column 0 guides A with B's visual-query -> text-key logits (B -> A);
        # column 1 guides B with A's logits (A -> B). Both start at zero, so
        # attention sharing is an exact identity while each direction remains
        # independently learnable.
        self.i2t_score_guidance_gates = nn.Parameter(
            torch.zeros(num_tan_layers, 2)
        )

    def save_pretrained(self, save_directory: str) -> None:
        """Save only the compact pair-interaction weights and their config."""

        os.makedirs(save_directory, exist_ok=True)
        config = {
            "num_tan_layers": self.num_tan_layers,
            "dim": self.dim,
            "hidden_dim": self.hidden_dim,
            "adaln_dim": self.adaln_dim,
            "time_adaptive": self.time_adaptive,
            "kernel_size": self.kernel_size,
            "patch_size": self.patch_size,
            "frame_patch_size": self.frame_patch_size,
            "identity_init": self.identity_init,
        }
        with open(
            os.path.join(save_directory, "config.json"),
            "w",
            encoding="utf-8",
        ) as config_file:
            json.dump(config, config_file, ensure_ascii=False, indent=2)
        torch.save(
            self.state_dict(),
            os.path.join(save_directory, "pair_tans.pth"),
        )

    @classmethod
    def from_pretrained(cls, load_directory: str, **overrides) -> "PairTANs":
        with open(
            os.path.join(load_directory, "config.json"),
            "r",
            encoding="utf-8",
        ) as config_file:
            config = json.load(config_file)
        config.update(overrides)
        model = cls(**config)
        state_dict = torch.load(
            os.path.join(load_directory, "pair_tans.pth"),
            map_location="cpu",
            weights_only=True,
        )
        incompatible = model.load_state_dict(state_dict, strict=False)
        allowed_missing = {"i2t_score_guidance_gates"}
        unexpected_missing = set(incompatible.missing_keys) - allowed_missing
        if unexpected_missing or incompatible.unexpected_keys:
            raise RuntimeError(
                "Incompatible PairTAN checkpoint: "
                f"missing={sorted(unexpected_missing)}, "
                f"unexpected={sorted(incompatible.unexpected_keys)}."
            )
        return model


__all__ = ["PairTANs", "SpatialTAN", "SpatialSize"]
