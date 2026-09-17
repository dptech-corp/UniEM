"""Spatial TAN (Task Adaptive Network) modules for Z-Image TIDE.

This keeps TIDE's original Conv/FiLM-style feature interaction, while adapting
the tensor plumbing to Z-Image's padded visual token sequences.

Reference: TIDE/tide/pipeline/tide_transformer.py -> TAN, TIDE_TANs
"""

import json
import os
from functools import partial
from typing import List, Optional, Tuple

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Small residual block used inside the Conv-based TAN MLP."""

    def __init__(self, hidden_dim: int, num_layers: int, affine_func):
        super().__init__()
        self.layers = nn.ModuleList(
            affine_func(hidden_dim, hidden_dim) for _ in range(num_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = torch.relu(layer(x))
        return x


class ResidualMLP(nn.Module):
    """TIDE-style residual MLP with a pluggable affine op.

    The original TAN uses Conv2d as the affine op so gamma/beta are predicted
    independently at each spatial location.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_mlp: int = 1,
        num_layer_per_mlp: int = 3,
        affine_func=nn.Linear,
    ):
        super().__init__()
        self.in2hidden_dim = affine_func(input_dim, hidden_dim)
        self.hidden2out_dim = affine_func(hidden_dim, output_dim)
        self.mlp_list = nn.ModuleList(
            MLP(
                hidden_dim=hidden_dim,
                num_layers=num_layer_per_mlp,
                affine_func=affine_func,
            )
            for _ in range(num_mlp)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in2hidden_dim(x)
        for mlp in self.mlp_list:
            x = x + mlp(x)
        return self.hidden2out_dim(x)


class TAN(nn.Module):
    """TIDE-style spatial Task Adaptive Network.

    Z-Image stores image features as padded visual token sequences. This module
    strips padding, reshapes real visual tokens back to spatial grids, applies
    TIDE's Conv/FiLM modulation, then writes the modulated tokens back while
    preserving padded positions.

    Args:
        dim: Feature dimension of visual tokens.
        hidden_dim: Hidden channels in the Conv MLP. TIDE uses 256.
        adaln_dim: Dimension of the AdaLN timestep embedding.
        time_adaptive: Whether to scale modulation strength with timestep.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: Optional[int] = None,
        adaln_dim: int = 1536,
        time_adaptive: bool = True,
        ks: int = 1,
        patch_size: int = 2,
        f_patch_size: int = 1,
    ):
        super().__init__()
        hidden_dim = hidden_dim or 256

        self.dim = dim
        self.patch_size = patch_size
        self.f_patch_size = f_patch_size

        padding = ks // 2
        affine_func = partial(nn.Conv2d, kernel_size=ks, padding=padding)
        self.gamma_mlp = ResidualMLP(
            input_dim=dim,
            hidden_dim=hidden_dim,
            output_dim=dim,
            num_mlp=1,
            num_layer_per_mlp=3,
            affine_func=affine_func,
        )
        self.beta_mlp = ResidualMLP(
            input_dim=dim,
            hidden_dim=hidden_dim,
            output_dim=dim,
            num_mlp=1,
            num_layer_per_mlp=3,
            affine_func=affine_func,
        )

        self.time_adaptive = time_adaptive
        if time_adaptive:
            self.time_scale = nn.Sequential(
                nn.Linear(adaln_dim, 1),
                nn.Sigmoid(),
            )

        self._initialize_weights()

    def _initialize_weights(self):
        # Match the original TIDE TAN initialization: Conv weights start at
        # zero, while biases keep PyTorch's default initialization.
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.zeros_(module.weight)

    def _grid_shape(self, size: Tuple[int, int, int]) -> Tuple[int, int, int]:
        frames, height, width = size
        if frames % self.f_patch_size != 0 or height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                "Latent size must be divisible by TAN patch sizes: "
                f"size={size}, patch_size={self.patch_size}, f_patch_size={self.f_patch_size}."
            )
        return (
            frames // self.f_patch_size,
            height // self.patch_size,
            width // self.patch_size,
        )

    def _tokens_to_grids(
        self,
        tokens: torch.Tensor,
        sizes: List[Tuple[int, int, int]],
    ) -> List[torch.Tensor]:
        grids = []
        for idx, size in enumerate(sizes):
            frames, height, width = self._grid_shape(size)
            real_len = frames * height * width
            if tokens.shape[1] < real_len:
                raise ValueError(
                    f"Token sequence is shorter than spatial grid: "
                    f"tokens={tokens.shape[1]}, required={real_len}, size={size}."
                )
            grid = (
                tokens[idx, :real_len]
                .reshape(frames, height, width, self.dim)
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            grids.append(grid)
        return grids

    @staticmethod
    def _check_grid_compat(
        target_grid: torch.Tensor,
        source_grid: torch.Tensor,
        target_size: Tuple[int, int, int],
        source_size: Tuple[int, int, int],
    ):
        if target_grid.shape != source_grid.shape:
            raise ValueError(
                "Spatial TAN requires aligned target/source visual grids. "
                f"target_grid={tuple(target_grid.shape)} from {target_size}, "
                f"source_grid={tuple(source_grid.shape)} from {source_size}."
            )

    def _forward_single_source(
        self,
        source_grid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gamma = self.gamma_mlp(source_grid)
        beta = self.beta_mlp(source_grid)
        return gamma, beta

    def _apply_to_grids(
        self,
        target_grid: torch.Tensor,
        timestep_emb: torch.Tensor,
        source_grid: torch.Tensor,
        source2_grid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        gamma, beta = self._forward_single_source(source_grid)
        if source2_grid is not None:
            gamma2, beta2 = self._forward_single_source(source2_grid)
            gamma = (gamma + gamma2) * 0.5
            beta = (beta + beta2) * 0.5

        if self.time_adaptive:
            scale = self.time_scale(timestep_emb).view(-1, 1, 1, 1)
            gamma = gamma * scale
            beta = beta * scale

        return target_grid * (1.0 + gamma) + beta

    def forward(
        self,
        target: torch.Tensor,
        timestep_emb: torch.Tensor,
        source: torch.Tensor,
        target_size: List[Tuple[int, int, int]],
        source_size: List[Tuple[int, int, int]],
        source2: Optional[torch.Tensor] = None,
        source2_size: Optional[List[Tuple[int, int, int]]] = None,
        source_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            target: (B, L_t, D) features to be modulated.
            timestep_emb: (B, adaln_dim) AdaLN timestep embedding.
            source: (B, L_s, D) conditioning source features.
            target_size/source_size: per-sample latent sizes (F, H, W).
            source2/source2_size: optional second source for joint DM2I.
            source_mask: kept for call-site compatibility; spatial shape is
                derived from `source_size`, so this is intentionally unused.

        Returns:
            Modulated target: (B, L_t, D).
        """
        del source_mask
        if len(target_size) != target.shape[0] or len(source_size) != source.shape[0]:
            raise ValueError("Batch size and spatial size metadata length must match.")
        if source2 is not None and source2_size is None:
            raise ValueError("`source2_size` is required when `source2` is provided.")

        target_grids = self._tokens_to_grids(target, target_size)
        source_grids = self._tokens_to_grids(source, source_size)
        source2_grids = self._tokens_to_grids(source2, source2_size) if source2 is not None else None

        output = target.clone()
        for idx, (target_grid, source_grid) in enumerate(zip(target_grids, source_grids)):
            self._check_grid_compat(target_grid, source_grid, target_size[idx], source_size[idx])
            source2_grid = None
            if source2_grids is not None:
                source2_grid = source2_grids[idx]
                self._check_grid_compat(target_grid, source2_grid, target_size[idx], source2_size[idx])

            modulated = self._apply_to_grids(
                target_grid=target_grid,
                timestep_emb=timestep_emb[idx : idx + 1],
                source_grid=source_grid,
                source2_grid=source2_grid,
            )
            frames, height, width = modulated.shape[0], modulated.shape[2], modulated.shape[3]
            real_len = frames * height * width
            output[idx, :real_len] = (
                modulated
                .permute(0, 2, 3, 1)
                .reshape(real_len, self.dim)
                .to(output.dtype)
            )

        return output


class JointTAN(nn.Module):
    """Joint TAN wrapper used for DM2I."""

    def __init__(
        self,
        dim: int,
        hidden_dim: Optional[int] = None,
        adaln_dim: int = 1536,
        time_adaptive: bool = True,
        ks: int = 1,
        patch_size: int = 2,
        f_patch_size: int = 1,
    ):
        super().__init__()
        self.tan = TAN(
            dim=dim,
            hidden_dim=hidden_dim,
            adaln_dim=adaln_dim,
            time_adaptive=time_adaptive,
            ks=ks,
            patch_size=patch_size,
            f_patch_size=f_patch_size,
        )

    def zero_init_output(self):
        """Kept for compatibility; TAN Conv weights are zero-initialized."""

    def forward(
        self,
        target: torch.Tensor,
        timestep_emb: torch.Tensor,
        source1: torch.Tensor,
        source2: torch.Tensor,
        target_size: List[Tuple[int, int, int]],
        source1_size: List[Tuple[int, int, int]],
        source2_size: List[Tuple[int, int, int]],
        mask1: Optional[torch.Tensor] = None,
        mask2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            target: (B, L_t, D) image features to modulate.
            timestep_emb: (B, adaln_dim).
            source1: (B, L_s1, D) depth features.
            source2: (B, L_s2, D) mask features.
            target_size/source*_size: per-sample latent sizes (F, H, W).
            mask1/mask2: kept for call-site compatibility.

        Returns:
            Modulated target: (B, L_t, D).
        """
        del mask1, mask2
        return self.tan(
            target=target,
            timestep_emb=timestep_emb,
            source=source1,
            target_size=target_size,
            source_size=source1_size,
            source2=source2,
            source2_size=source2_size,
        )


class TIDE_TANs(nn.Module):
    """Container for all TAN modules in Z-Image TIDE.

    Three groups:
        - D2M_tan_blocks:       depth → mask modulation
        - M2D_tan_blocks:       mask → depth modulation
        - DM2I_joint_tan_blocks: (depth + mask) → image joint modulation

    Each group has `num_tan_layers` modules, one per cross-branch interaction point.
    All parameters are trainable (not frozen).
    """

    def __init__(
        self,
        num_tan_layers: int = 10,
        dim: int = 3840,
        hidden_dim: Optional[int] = None,
        adaln_dim: int = 1536,
        time_adaptive: bool = True,
        ks: int = 1,
        patch_size: int = 2,
        f_patch_size: int = 1,
    ):
        super().__init__()
        hidden_dim = hidden_dim or 256

        self.num_tan_layers = num_tan_layers
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.adaln_dim = adaln_dim
        self.time_adaptive = time_adaptive
        self.ks = ks
        self.patch_size = patch_size
        self.f_patch_size = f_patch_size

        self.D2M_tan_blocks = nn.ModuleList([
            TAN(dim, hidden_dim, adaln_dim, time_adaptive, ks, patch_size, f_patch_size)
            for _ in range(num_tan_layers)
        ])

        self.M2D_tan_blocks = nn.ModuleList([
            TAN(dim, hidden_dim, adaln_dim, time_adaptive, ks, patch_size, f_patch_size)
            for _ in range(num_tan_layers)
        ])

        self.DM2I_joint_tan_blocks = nn.ModuleList([
            JointTAN(dim, hidden_dim, adaln_dim, time_adaptive, ks, patch_size, f_patch_size)
            for _ in range(num_tan_layers)
        ])
        # Per interaction layer gates for sharing image-branch I->T attention
        # logits into depth/mask mini branches. They are zero-initialized so
        # mini transformer behavior exactly matches the pretrained path at
        # step 0.
        self.i2t_score_guidance_gates = nn.Parameter(torch.zeros(num_tan_layers, 2))
        self._zero_init_dm2i_blocks()

    def _zero_init_dm2i_blocks(self):
        # Keep the image branch identical to the pretrained T2I model at
        # initialization; DM2I learns to inject depth/mask cues gradually.
        for block in self.DM2I_joint_tan_blocks:
            block.zero_init_output()

    def save_pretrained(self, save_directory: str):
        os.makedirs(save_directory, exist_ok=True)
        config = {
            "num_tan_layers": self.num_tan_layers,
            "dim": self.dim,
            "hidden_dim": self.hidden_dim,
            "adaln_dim": self.adaln_dim,
            "time_adaptive": self.time_adaptive,
            "ks": self.ks,
            "patch_size": self.patch_size,
            "f_patch_size": self.f_patch_size,
        }
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
        torch.save(self.state_dict(), os.path.join(save_directory, "tan_modules.pth"))

    @classmethod
    def from_pretrained(cls, load_directory: str, **kwargs):
        with open(os.path.join(load_directory, "config.json")) as f:
            config = json.load(f)
        config.update(kwargs)
        model = cls(**config)
        state_dict = torch.load(
            os.path.join(load_directory, "tan_modules.pth"),
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        return model
