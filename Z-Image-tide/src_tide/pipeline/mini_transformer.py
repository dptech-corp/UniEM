"""MiniZImageTransformer: lightweight depth/mask branch for Z-Image TIDE.

Uses a fixed subset of transformer layers from the full ZImageTransformer2DModel,
serving as the depth and mask branches in the TIDE framework.

Reference: TIDE/tide/pipeline/tide_transformer.py -> MiniTransformerModel
"""

import os
import sys
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

# Allow importing from Z-Image's src directory
_ZIMAGE_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if _ZIMAGE_SRC not in sys.path:
    sys.path.insert(0, _ZIMAGE_SRC)

from config import ADALN_EMBED_DIM, ROPE_AXES_DIMS, ROPE_AXES_LENS, ROPE_THETA, SEQ_MULTI_OF
from zimage.transformer import (
    FinalLayer,
    RMSNorm,
    RopeEmbedder,
    TimestepEmbedder,
    ZImageTransformer2DModel,
    ZImageTransformerBlock,
)


class MiniZImageTransformer(nn.Module):
    """Lightweight transformer for depth or mask generation in TIDE.

    Architecture mirrors ZImageTransformer2DModel but uses only
    `num_mini_layers` main blocks.
    Each mini-layer is run once per TAN interaction point, corresponding
    to a specific layer in the full image transformer.

    Initialization:
        - Can be initialized randomly (for training from scratch).
        - Or cloned from selected layers of a pre-trained full model via
          `from_full_model()`.

    Forward interface:
        - `forward()` can run the mini transformer standalone on image latents
          plus text embeddings, mirroring ZImageTransformer2DModel.
        - `run_single_layer()` is used inside TIDETransformerModel's
          interleaved forward loop.
    """

    def __init__(
        self,
        num_mini_layers: int = 10,
        n_refiner_layers: int = 2,
        patch_size: int = 2,
        f_patch_size: int = 1,
        in_channels: int = 16,
        dim: int = 3840,
        n_heads: int = 30,
        n_kv_heads: int = 30,
        norm_eps: float = 1e-5,
        qk_norm: bool = True,
        cap_feat_dim: int = 2560,
        rope_theta: float = ROPE_THETA,
        t_scale: float = 1000.0,
        axes_dims: List[int] = ROPE_AXES_DIMS,
        axes_lens: List[int] = ROPE_AXES_LENS,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.dim = dim
        self.n_heads = n_heads
        self.num_mini_layers = num_mini_layers
        self.n_refiner_layers = n_refiner_layers
        self.t_scale = t_scale
        self.patch_size = patch_size
        self.f_patch_size = f_patch_size

        patch_tokens = f_patch_size * patch_size * patch_size * in_channels
        self.x_embedder = nn.Linear(patch_tokens, dim, bias=True)
        self.final_layer = FinalLayer(dim, patch_size * patch_size * f_patch_size * in_channels)

        self.t_embedder = TimestepEmbedder(min(dim, ADALN_EMBED_DIM), mid_size=1024)
        self.cap_embedder = nn.Sequential(
            RMSNorm(cap_feat_dim, eps=norm_eps),
            nn.Linear(cap_feat_dim, dim, bias=True),
        )

        self.x_pad_token = nn.Parameter(torch.empty((1, dim)))
        self.cap_pad_token = nn.Parameter(torch.empty((1, dim)))

        self.layers = nn.ModuleList([
            ZImageTransformerBlock(layer_id, dim, n_heads, n_kv_heads, norm_eps, qk_norm)
            for layer_id in range(num_mini_layers)
        ])

        self.noise_refiner = nn.ModuleList([
            ZImageTransformerBlock(1000 + layer_id, dim, n_heads, n_kv_heads, norm_eps, qk_norm, modulation=True)
            for layer_id in range(n_refiner_layers)
        ])

        self.context_refiner = nn.ModuleList([
            ZImageTransformerBlock(layer_id, dim, n_heads, n_kv_heads, norm_eps, qk_norm, modulation=False)
            for layer_id in range(n_refiner_layers)
        ])

        self.rope_embedder = RopeEmbedder(theta=rope_theta, axes_dims=axes_dims, axes_lens=axes_lens)

    @classmethod
    def from_full_model(
        cls,
        full_model: ZImageTransformer2DModel,
        target_layer_ids: List[int],
        **kwargs,
    ) -> "MiniZImageTransformer":
        """Create mini transformer by cloning selected layers from a full model.

        Copies embedding layers, final layer, and the requested transformer blocks.

        Args:
            full_model: Source ZImageTransformer2DModel (pre-trained).
            target_layer_ids: Which layers of `full_model.layers` to copy,
                              e.g. [0, 3, 6, 9, 12, 15, 18, 21, 24, 27].
        """
        num_mini = len(target_layer_ids)
        config = {
            "num_mini_layers": num_mini,
            "n_refiner_layers": len(full_model.noise_refiner),
            "in_channels": full_model.in_channels,
            "dim": full_model.dim,
            "n_heads": full_model.n_heads,
            "t_scale": full_model.t_scale,
            "axes_dims": full_model.axes_dims,
            "axes_lens": full_model.axes_lens,
        }
        config.update(kwargs)

        mini = cls(**config)

        # Copy patch embedder and final layer (patch_size=2, f_patch_size=1)
        mini.x_embedder.load_state_dict(full_model.all_x_embedder["2-1"].state_dict())
        mini.final_layer.load_state_dict(full_model.all_final_layer["2-1"].state_dict())
        mini.t_embedder.load_state_dict(full_model.t_embedder.state_dict())
        mini.cap_embedder.load_state_dict(full_model.cap_embedder.state_dict())
        mini.x_pad_token.data.copy_(full_model.x_pad_token.data)
        mini.cap_pad_token.data.copy_(full_model.cap_pad_token.data)
        for mini_idx, refiner in enumerate(full_model.noise_refiner):
            mini.noise_refiner[mini_idx].load_state_dict(refiner.state_dict())
        for mini_idx, refiner in enumerate(full_model.context_refiner):
            mini.context_refiner[mini_idx].load_state_dict(refiner.state_dict())

        # Copy selected transformer layers
        for mini_idx, full_idx in enumerate(target_layer_ids):
            mini.layers[mini_idx].load_state_dict(
                full_model.layers[full_idx].state_dict()
            )

        return mini

    # ------------------------------------------------------------------
    # Helper: patchify + embed a list of latents (image tokens only)
    # Replicates the relevant subset of ZImageTransformer2DModel.patchify_and_embed
    # ------------------------------------------------------------------

    def patchify_and_embed(
        self,
        all_image: List[torch.Tensor],
        all_cap_feats: List[torch.Tensor],
    ):
        """Patchify images and embed together with caption features.

        Identical to ZImageTransformer2DModel.patchify_and_embed but uses
        this model's embedders (shared architecture).

        Returns the same 7-tuple as the parent method.
        """
        pH = pW = self.patch_size
        pF = self.f_patch_size
        device = all_image[0].device

        all_image_out, all_image_size = [], []
        all_image_pos_ids, all_image_pad_mask = [], []
        all_cap_pos_ids, all_cap_pad_mask = [], []
        all_cap_feats_out = []

        from zimage.transformer import ZImageTransformer2DModel as _Full
        _create_grid = _Full.create_coordinate_grid

        for image, cap_feat in zip(all_image, all_cap_feats):
            cap_ori_len = len(cap_feat)
            cap_padding_len = (-cap_ori_len) % SEQ_MULTI_OF
            cap_padded_pos_ids = _create_grid(
                size=(cap_ori_len + cap_padding_len, 1, 1),
                start=(1, 0, 0),
                device=device,
            ).flatten(0, 2)
            all_cap_pos_ids.append(cap_padded_pos_ids)
            all_cap_pad_mask.append(
                torch.cat([
                    torch.zeros(cap_ori_len, dtype=torch.bool, device=device),
                    torch.ones(cap_padding_len, dtype=torch.bool, device=device),
                ]) if cap_padding_len > 0 else torch.zeros(cap_ori_len, dtype=torch.bool, device=device)
            )
            all_cap_feats_out.append(
                torch.cat([cap_feat, cap_feat[-1:].repeat(cap_padding_len, 1)])
                if cap_padding_len > 0 else cap_feat
            )

            C, F, H, W = image.size()
            all_image_size.append((F, H, W))
            F_t, H_t, W_t = F // pF, H // pH, W // pW

            img_patch = image.view(C, F_t, pF, H_t, pH, W_t, pW)
            img_patch = img_patch.permute(1, 3, 5, 2, 4, 6, 0).reshape(F_t * H_t * W_t, pF * pH * pW * C)

            img_ori_len = len(img_patch)
            img_pad_len = (-img_ori_len) % SEQ_MULTI_OF

            img_ori_pos_ids = _create_grid(
                size=(F_t, H_t, W_t),
                start=(cap_ori_len + cap_padding_len + 1, 0, 0),
                device=device,
            ).flatten(0, 2)
            img_padded_pos_ids = torch.cat([
                img_ori_pos_ids,
                _create_grid(size=(1, 1, 1), start=(0, 0, 0), device=device)
                .flatten(0, 2).repeat(img_pad_len, 1),
            ]) if img_pad_len > 0 else img_ori_pos_ids
            all_image_pos_ids.append(img_padded_pos_ids)

            all_image_pad_mask.append(
                torch.cat([
                    torch.zeros(img_ori_len, dtype=torch.bool, device=device),
                    torch.ones(img_pad_len, dtype=torch.bool, device=device),
                ]) if img_pad_len > 0 else torch.zeros(img_ori_len, dtype=torch.bool, device=device)
            )
            all_image_out.append(
                torch.cat([img_patch, img_patch[-1:].repeat(img_pad_len, 1)])
                if img_pad_len > 0 else img_patch
            )

        return (
            all_image_out, all_cap_feats_out, all_image_size,
            all_image_pos_ids, all_cap_pos_ids,
            all_image_pad_mask, all_cap_pad_mask,
        )

    def unpatchify(
        self,
        x: List[torch.Tensor],
        size: List[Tuple],
    ) -> List[torch.Tensor]:
        pH = pW = self.patch_size
        pF = self.f_patch_size
        for i, (F, H, W) in enumerate(size):
            ori_len = (F // pF) * (H // pH) * (W // pW)
            x[i] = (
                x[i][:ori_len]
                .view(F // pF, H // pH, W // pW, pF, pH, pW, self.out_channels)
                .permute(6, 0, 3, 1, 4, 2, 5)
                .reshape(self.out_channels, F, H, W)
            )
        return x

    def run_single_layer(
        self,
        layer_idx: int,
        unified: torch.Tensor,
        unified_attn_mask: torch.Tensor,
        unified_freqs_cis: torch.Tensor,
        adaln_input: torch.Tensor,
    ) -> torch.Tensor:
        """Run the `layer_idx`-th mini layer on the unified sequence.

        Called by TIDETransformerModel during the interleaved forward pass.
        """
        return self.layers[layer_idx](unified, unified_attn_mask, unified_freqs_cis, adaln_input)

    def forward(
        self,
        x: List[torch.Tensor],
        t: torch.Tensor,
        cap_feats: List[torch.Tensor],
    ):
        """Standalone forward matching ZImageTransformer2DModel's interface."""
        bsz = len(x)
        device = x[0].device
        t = self.t_embedder(t * self.t_scale)

        (
            x,
            cap_feats,
            x_size,
            x_pos_ids,
            cap_pos_ids,
            x_inner_pad_mask,
            cap_inner_pad_mask,
        ) = self.patchify_and_embed(x, cap_feats)

        x_item_seqlens = [len(item) for item in x]
        x_max_item_seqlen = max(x_item_seqlens)

        x = torch.cat(x, dim=0)
        x = self.x_embedder(x)

        adaln_input = t.type_as(x)
        x[torch.cat(x_inner_pad_mask)] = self.x_pad_token
        x = list(x.split(x_item_seqlens, dim=0))
        x_freqs_cis = list(
            self.rope_embedder(torch.cat(x_pos_ids, dim=0)).split(
                [len(item) for item in x_pos_ids], dim=0
            )
        )

        x = pad_sequence(x, batch_first=True, padding_value=0.0)
        x_freqs_cis = pad_sequence(x_freqs_cis, batch_first=True, padding_value=0.0)
        x_freqs_cis = x_freqs_cis[:, : x.shape[1]]

        x_attn_mask = torch.zeros((bsz, x_max_item_seqlen), dtype=torch.bool, device=device)
        for idx, seq_len in enumerate(x_item_seqlens):
            x_attn_mask[idx, :seq_len] = True

        for layer in self.noise_refiner:
            x = layer(x, x_attn_mask, x_freqs_cis, adaln_input)

        cap_item_seqlens = [len(item) for item in cap_feats]
        cap_max_item_seqlen = max(cap_item_seqlens)

        cap_feats = torch.cat(cap_feats, dim=0)
        cap_feats = self.cap_embedder(cap_feats)
        cap_feats[torch.cat(cap_inner_pad_mask)] = self.cap_pad_token
        cap_feats = list(cap_feats.split(cap_item_seqlens, dim=0))
        cap_freqs_cis = list(
            self.rope_embedder(torch.cat(cap_pos_ids, dim=0)).split(
                [len(item) for item in cap_pos_ids], dim=0
            )
        )

        cap_feats = pad_sequence(cap_feats, batch_first=True, padding_value=0.0)
        cap_freqs_cis = pad_sequence(cap_freqs_cis, batch_first=True, padding_value=0.0)
        cap_freqs_cis = cap_freqs_cis[:, : cap_feats.shape[1]]

        cap_attn_mask = torch.zeros((bsz, cap_max_item_seqlen), dtype=torch.bool, device=device)
        for idx, seq_len in enumerate(cap_item_seqlens):
            cap_attn_mask[idx, :seq_len] = True

        for layer in self.context_refiner:
            cap_feats = layer(cap_feats, cap_attn_mask, cap_freqs_cis)

        unified = []
        unified_freqs_cis = []
        for idx in range(bsz):
            x_len = x_item_seqlens[idx]
            cap_len = cap_item_seqlens[idx]
            unified.append(torch.cat([x[idx][:x_len], cap_feats[idx][:cap_len]]))
            unified_freqs_cis.append(
                torch.cat([x_freqs_cis[idx][:x_len], cap_freqs_cis[idx][:cap_len]])
            )

        unified_item_seqlens = [a + b for a, b in zip(x_item_seqlens, cap_item_seqlens)]
        unified_max_item_seqlen = max(unified_item_seqlens)

        unified = pad_sequence(unified, batch_first=True, padding_value=0.0)
        unified_freqs_cis = pad_sequence(unified_freqs_cis, batch_first=True, padding_value=0.0)
        unified_freqs_cis = unified_freqs_cis[:, : unified.shape[1]]

        unified_attn_mask = torch.zeros(
            (bsz, unified_max_item_seqlen), dtype=torch.bool, device=device
        )
        for idx, seq_len in enumerate(unified_item_seqlens):
            unified_attn_mask[idx, :seq_len] = True

        for layer in self.layers:
            unified = layer(unified, unified_attn_mask, unified_freqs_cis, adaln_input)

        unified = self.final_layer(unified, adaln_input)
        unified = list(unified.unbind(dim=0))
        x = self.unpatchify(unified, x_size)
        return x, {}
