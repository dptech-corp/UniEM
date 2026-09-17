"""TIDETransformerModel: three-branch joint generation for Z-Image.

Architecture:
  - Image branch  : full ZImageTransformer2DModel (30 layers) + LoRA
  - Depth branch  : MiniZImageTransformer (10 layers)           + LoRA
  - Mask branch   : MiniZImageTransformer (10 layers)           + LoRA
  - TAN modules   : TIDE_TANs – cross-branch feature interaction

Forward flow (per main transformer layer):
  1. Image layer runs normally.
  2. At every `target_id` layer:
       D2M  : depth features modulate mask features (via TAN)
       depth: mini-layer forward (shares cap text with image branch)
       mask : mini-layer forward
       M2D  : mask features modulate depth features (via TAN)
       DM2I : (depth + mask) jointly modulate image features (via TAN)

Reference: TIDE/tide/pipeline/tide_transformer.py -> TIDETransformerModel
"""

import os
import sys
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence


def _unwrap(model):
    """Unwrap PeftModel to get the underlying base model for isinstance checks and attribute access."""
    try:
        from peft import PeftModel
        if isinstance(model, PeftModel):
            return model.base_model.model
    except ImportError:
        pass
    return model

_ZIMAGE_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if _ZIMAGE_SRC not in sys.path:
    sys.path.insert(0, _ZIMAGE_SRC)

from zimage.transformer import ZImageTransformer2DModel, apply_rotary_emb

from .mini_transformer import MiniZImageTransformer
from .tan_modules import TIDE_TANs

# Default interaction layers: 10 points across the 30-layer image transformer
DEFAULT_TARGET_IDS: List[int] = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]


class TIDETransformerModel(nn.Module):
    """Three-branch joint transformer: image + depth + mask.

    Usage:
        model = TIDETransformerModel(
            transformer_image=full_zimage_transformer,
            transformer_depth=mini_depth,
            transformer_mask=mini_mask,
            tan_modules=tide_tans,
        )
        image_pred, depth_pred, mask_pred = model(
            x_image, x_depth, x_mask, t, cap_feats
        )

    Trainable components:
        - LoRA adapters on transformer_image / transformer_depth / transformer_mask
          (added via PEFT externally before passing to this class)
        - tan_modules (all parameters)

    Frozen components:
        - Base weights of transformer_image, transformer_depth, transformer_mask
    """

    def __init__(
        self,
        transformer_image: ZImageTransformer2DModel,
        transformer_depth: MiniZImageTransformer,
        transformer_mask: MiniZImageTransformer,
        tan_modules: TIDE_TANs,
        target_ids: List[int] = DEFAULT_TARGET_IDS,
    ):
        super().__init__()
        assert len(target_ids) == tan_modules.num_tan_layers, (
            f"target_ids length ({len(target_ids)}) must match "
            f"tan_modules.num_tan_layers ({tan_modules.num_tan_layers})"
        )

        self.transformer_image = transformer_image
        self.transformer_depth = transformer_depth
        self.transformer_mask = transformer_mask
        self.featctrl_modules = tan_modules
        self.target_ids = target_ids

        self.in_channels = transformer_image.in_channels
        self.t_scale = transformer_image.t_scale
        self._offload_depth_mask = False

    def enable_depth_mask_offload(self, compute_device: Optional[str] = None):
        """Move depth/mask branches to CPU for low-VRAM GPUs (e.g. 4090 24GB).

        During forward, their layers are moved to GPU one at a time when needed
        for TAN interaction, then moved back to CPU.
        """
        if compute_device is None:
            compute_device = str(next(self.transformer_image.parameters()).device)
        self._offload_depth_mask = True
        self._compute_device = compute_device
        self.transformer_depth.to("cpu")
        self.transformer_mask.to("cpu")
        import torch
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prepare_branch(
        self,
        transformer,
        x_list: List[torch.Tensor],
        cap_feats: List[torch.Tensor],
        t: torch.Tensor,
    ):
        """Patchify, embed, and build the unified [img | cap] sequence for one branch.

        Returns:
            adaln_input: (B, adaln_dim)
            unified: (B, L_unified, D)   – padded, ready for transformer layers
            unified_attn_mask: (B, L)    – bool, True = valid
            unified_freqs_cis: (B, L, H) – RoPE embeddings
            x_item_seqlens: List[int]    – per-sample image token counts
            cap_item_seqlens: List[int]  – per-sample caption token counts
            x_size: List[Tuple]          – (F, H, W) per sample
        """
        bsz = len(x_list)
        device = x_list[0].device
        base = _unwrap(transformer)
        is_full = isinstance(base, ZImageTransformer2DModel)

        t_scaled = t * base.t_scale
        adaln_input = base.t_embedder(t_scaled)  # (B, adaln_dim)

        if is_full:
            (
                x, cap_out, x_size,
                x_pos_ids, cap_pos_ids,
                x_inner_pad_mask, cap_inner_pad_mask,
            ) = base.patchify_and_embed(x_list, cap_feats, patch_size=2, f_patch_size=1)
            x_embedder = base.all_x_embedder["2-1"]
            cap_embedder = base.cap_embedder
            x_pad_token = base.x_pad_token
            cap_pad_token = base.cap_pad_token
            rope_embedder = base.rope_embedder
        else:
            # MiniZImageTransformer
            (
                x, cap_out, x_size,
                x_pos_ids, cap_pos_ids,
                x_inner_pad_mask, cap_inner_pad_mask,
            ) = base.patchify_and_embed(x_list, cap_feats)
            x_embedder = base.x_embedder
            cap_embedder = base.cap_embedder
            x_pad_token = base.x_pad_token
            cap_pad_token = base.cap_pad_token
            rope_embedder = base.rope_embedder

        # Embed image patches
        x_item_seqlens = [len(xi) for xi in x]
        x_cat = torch.cat(x, dim=0)
        x_cat = x_embedder(x_cat)
        x_cat[torch.cat(x_inner_pad_mask)] = x_pad_token
        x_split = list(x_cat.split(x_item_seqlens, dim=0))

        x_freqs = list(rope_embedder(torch.cat(x_pos_ids)).split([len(p) for p in x_pos_ids]))

        # Embed caption tokens
        cap_item_seqlens = [len(c) for c in cap_out]
        cap_cat = torch.cat(cap_out, dim=0)
        cap_cat = cap_embedder(cap_cat)
        cap_cat[torch.cat(cap_inner_pad_mask)] = cap_pad_token
        cap_split = list(cap_cat.split(cap_item_seqlens, dim=0))

        cap_freqs = list(rope_embedder(torch.cat(cap_pos_ids)).split([len(p) for p in cap_pos_ids]))

        noise_refiner = getattr(base, "noise_refiner", None)
        if noise_refiner is not None and len(noise_refiner) > 0:
            x_padded = pad_sequence(x_split, batch_first=True)
            x_freqs_padded = pad_sequence(x_freqs, batch_first=True)
            x_freqs_padded = x_freqs_padded[:, : x_padded.shape[1]]

            x_attn_mask = torch.zeros((bsz, x_padded.shape[1]), dtype=torch.bool, device=device)
            for i, sl in enumerate(x_item_seqlens):
                x_attn_mask[i, :sl] = True

            for layer in noise_refiner:
                x_padded = layer(x_padded, x_attn_mask, x_freqs_padded, adaln_input)
            x_split = [x_padded[i, :x_item_seqlens[i]] for i in range(bsz)]

        context_refiner = getattr(base, "context_refiner", None)
        if context_refiner is not None and len(context_refiner) > 0:
            cap_padded = pad_sequence(cap_split, batch_first=True)
            cap_freqs_padded = pad_sequence(cap_freqs, batch_first=True)
            cap_freqs_padded = cap_freqs_padded[:, : cap_padded.shape[1]]

            cap_attn_mask = torch.zeros((bsz, cap_padded.shape[1]), dtype=torch.bool, device=device)
            for i, sl in enumerate(cap_item_seqlens):
                cap_attn_mask[i, :sl] = True

            for layer in context_refiner:
                cap_padded = layer(cap_padded, cap_attn_mask, cap_freqs_padded)
            cap_split = [cap_padded[i, :cap_item_seqlens[i]] for i in range(bsz)]

        # Build unified sequence [img | cap]
        unified, unified_freqs = [], []
        for i in range(bsz):
            unified.append(torch.cat([x_split[i], cap_split[i]]))
            unified_freqs.append(torch.cat([x_freqs[i], cap_freqs[i]]))

        unified_seqlens = [a + b for a, b in zip(x_item_seqlens, cap_item_seqlens)]
        unified_max = max(unified_seqlens)

        unified_padded = pad_sequence(unified, batch_first=True)
        unified_freqs_padded = pad_sequence(unified_freqs, batch_first=True)
        unified_freqs_padded = unified_freqs_padded[:, : unified_padded.shape[1]]

        unified_attn_mask = torch.zeros((bsz, unified_max), dtype=torch.bool, device=device)
        for i, sl in enumerate(unified_seqlens):
            unified_attn_mask[i, :sl] = True

        return (
            adaln_input,
            unified_padded,
            unified_attn_mask,
            unified_freqs_padded,
            x_item_seqlens,
            cap_item_seqlens,
            x_size,
        )

    @staticmethod
    def _make_valid_mask(lengths: List[int], device: torch.device) -> torch.Tensor:
        max_len = max(lengths) if lengths else 0
        mask = torch.zeros((len(lengths), max_len), dtype=torch.bool, device=device)
        for i, seq_len in enumerate(lengths):
            mask[i, :seq_len] = True
        return mask

    @classmethod
    def _split_modal_sequence(
        cls,
        sequence: torch.Tensor,
        image_lengths: List[int],
        caption_lengths: List[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        image_chunks = []
        caption_chunks = []
        for idx, (img_len, cap_len) in enumerate(zip(image_lengths, caption_lengths)):
            image_chunks.append(sequence[idx, :img_len])
            caption_chunks.append(sequence[idx, img_len : img_len + cap_len])

        image_tokens = pad_sequence(image_chunks, batch_first=True)
        if max(caption_lengths) > 0:
            caption_tokens = pad_sequence(caption_chunks, batch_first=True)
        else:
            caption_tokens = sequence.new_zeros((sequence.shape[0], 0, *sequence.shape[2:]))

        return image_tokens, caption_tokens

    @classmethod
    def _split_modal_tokens(
        cls,
        unified: torch.Tensor,
        image_lengths: List[int],
        caption_lengths: List[int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        image_tokens, caption_tokens = cls._split_modal_sequence(
            unified, image_lengths, caption_lengths
        )

        image_mask = cls._make_valid_mask(image_lengths, unified.device)
        caption_mask = cls._make_valid_mask(caption_lengths, unified.device)
        return image_tokens, caption_tokens, image_mask, caption_mask

    @staticmethod
    def _merge_modal_tokens(
        image_tokens: torch.Tensor,
        image_lengths: List[int],
        caption_tokens: torch.Tensor,
        caption_lengths: List[int],
    ) -> torch.Tensor:
        merged = []
        for idx, (img_len, cap_len) in enumerate(zip(image_lengths, caption_lengths)):
            parts = [image_tokens[idx, :img_len]]
            if cap_len > 0:
                parts.append(caption_tokens[idx, :cap_len])
            merged.append(torch.cat(parts, dim=0))
        return pad_sequence(merged, batch_first=True)

    @staticmethod
    def _expand_kv_heads(x: torch.Tensor, target_heads: int) -> torch.Tensor:
        if x.shape[2] == target_heads:
            return x
        if target_heads % x.shape[2] != 0:
            raise ValueError(
                f"Cannot expand {x.shape[2]} kv heads to {target_heads} attention heads."
            )
        return x.repeat_interleave(target_heads // x.shape[2], dim=2)

    @staticmethod
    def _compute_attn_modulation(
        layer,
        unified: torch.Tensor,
        adaln_input: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if getattr(layer, "modulation", False):
            scale_msa, gate_msa, scale_mlp, gate_mlp = (
                layer.adaLN_modulation[0](adaln_input).unsqueeze(1).chunk(4, dim=2)
            )
            gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
            scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp
            attn_input = layer.attention_norm1(unified) * scale_msa
            return attn_input, gate_msa, scale_mlp, gate_mlp

        attn_input = layer.attention_norm1(unified)
        return attn_input, None, None, None

    def _project_attention_qkv(
        self,
        layer,
        attn_input: torch.Tensor,
        freqs_cis: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query = layer.attention.to_q(attn_input).unflatten(-1, (layer.attention.n_heads, -1))
        key = layer.attention.to_k(attn_input).unflatten(-1, (layer.attention.n_kv_heads, -1))
        value = layer.attention.to_v(attn_input).unflatten(-1, (layer.attention.n_kv_heads, -1))

        if layer.attention.norm_q is not None:
            query = layer.attention.norm_q(query)
        if layer.attention.norm_k is not None:
            key = layer.attention.norm_k(key)

        query = apply_rotary_emb(query, freqs_cis)
        key = apply_rotary_emb(key, freqs_cis)
        key = self._expand_kv_heads(key, layer.attention.n_heads)
        value = self._expand_kv_heads(value, layer.attention.n_heads)
        return query, key, value

    def _compute_visual_to_text_logits(
        self,
        layer,
        attn_input: torch.Tensor,
        freqs_cis: torch.Tensor,
        image_lengths: List[int],
        caption_lengths: List[int],
    ) -> torch.Tensor:
        """Return image-query to caption-key pre-softmax logits.

        Shape is [B, H, max_image_len, max_caption_len]. This is the upper-right
        I->T block of Z-Image's unified attention score matrix, before softmax.
        """
        visual_tokens, caption_tokens, _, _ = self._split_modal_tokens(
            attn_input, image_lengths, caption_lengths
        )
        if caption_tokens.shape[1] == 0:
            return attn_input.new_zeros(
                (attn_input.shape[0], layer.attention.n_heads, visual_tokens.shape[1], 0)
            )

        visual_freqs, caption_freqs = self._split_modal_sequence(
            freqs_cis, image_lengths, caption_lengths
        )

        query = layer.attention.to_q(visual_tokens).unflatten(-1, (layer.attention.n_heads, -1))
        key = layer.attention.to_k(caption_tokens).unflatten(-1, (layer.attention.n_kv_heads, -1))

        if layer.attention.norm_q is not None:
            query = layer.attention.norm_q(query)
        if layer.attention.norm_k is not None:
            key = layer.attention.norm_k(key)

        query = apply_rotary_emb(query, visual_freqs)
        key = apply_rotary_emb(key, caption_freqs)
        key = self._expand_kv_heads(key, layer.attention.n_heads)

        # [B, L_img, H, D] x [B, L_cap, H, D] -> [B, H, L_img, L_cap]
        logits = torch.einsum("blhd,bnhd->bhln", query.float(), key.float())
        return (logits * (layer.attention.head_dim ** -0.5)).to(query.dtype)

    @staticmethod
    def _match_i2t_score_stats(
        source_logits: torch.Tensor,
        target_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Match source I->T logit scale to target per query/head statistics."""
        source = source_logits.float()
        target = target_logits.float()
        source_mean = source.mean(dim=-1, keepdim=True)
        target_mean = target.mean(dim=-1, keepdim=True)
        source_std = source.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-6)
        target_std = target.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-6)
        aligned = (source - source_mean) * (target_std / source_std) + target_mean
        return aligned.to(target_logits.dtype)

    def _build_i2t_score_guidance_delta(
        self,
        layer,
        attn_input: torch.Tensor,
        attn_mask: torch.Tensor,
        freqs_cis: torch.Tensor,
        image_lengths: List[int],
        caption_lengths: List[int],
        image_i2t_logits: Optional[torch.Tensor],
        guidance_gate: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Attention-output delta from gated image I->T score sharing.

        The mini branch first keeps its pretrained self-attention path. This
        helper computes the *difference* between its own attention and the same
        attention with only the I->T logits interpolated toward the image branch.
        With the zero-initialized gate, the delta is exactly zero at step 0.
        """
        if image_i2t_logits is None or image_i2t_logits.shape[-1] == 0 or guidance_gate is None:
            return attn_input.new_zeros(attn_input.shape)

        alpha = torch.tanh(guidance_gate).to(dtype=torch.float32)

        query, key, value = self._project_attention_qkv(layer, attn_input, freqs_cis)
        scores = torch.einsum("blhd,bnhd->bhln", query.float(), key.float())
        scores = scores * (layer.attention.head_dim ** -0.5)
        guided_scores = scores.clone()

        max_img_len = image_i2t_logits.shape[2]
        max_cap_len = image_i2t_logits.shape[3]
        for batch_idx, (img_len, cap_len) in enumerate(zip(image_lengths, caption_lengths)):
            if cap_len == 0:
                continue
            if img_len > max_img_len or cap_len > max_cap_len:
                raise ValueError(
                    "Image I->T logits are smaller than the target mini attention block: "
                    f"logits={tuple(image_i2t_logits.shape)}, img_len={img_len}, cap_len={cap_len}."
                )
            cap_start = img_len
            cap_end = img_len + cap_len
            own_i2t = scores[batch_idx, :, :img_len, cap_start:cap_end]
            img_i2t = image_i2t_logits[batch_idx, :, :img_len, :cap_len].to(own_i2t.dtype)
            img_i2t = self._match_i2t_score_stats(img_i2t, own_i2t)
            guided_scores[batch_idx, :, :img_len, cap_start:cap_end] = (
                own_i2t + alpha * (img_i2t - own_i2t)
            )

        key_mask = attn_mask[:, None, None, :].to(torch.bool)
        scores = scores.masked_fill(~key_mask, float("-inf"))
        guided_scores = guided_scores.masked_fill(~key_mask, float("-inf"))

        own_attn = torch.softmax(scores, dim=-1)
        guided_attn = torch.softmax(guided_scores, dim=-1)
        delta_attn = (guided_attn - own_attn).to(value.dtype)
        delta = torch.einsum("bhln,bnhd->blhd", delta_attn, value)
        delta = delta.flatten(2, 3).to(attn_input.dtype)

        expected_hidden_dim = layer.attention.to_out[0].in_features
        if delta.shape[-1] != expected_hidden_dim:
            raise RuntimeError(
                "Guided attention delta dim mismatch before to_out: "
                f"got {tuple(delta.shape)}, expected last dim {expected_hidden_dim}."
            )
        return layer.attention.to_out[0](delta)

    def _run_layer_with_image_guidance(
        self,
        layer,
        unified: torch.Tensor,
        attn_mask: torch.Tensor,
        freqs_cis: torch.Tensor,
        adaln_input: torch.Tensor,
        image_lengths: List[int],
        caption_lengths: List[int],
        image_i2t_logits: Optional[torch.Tensor] = None,
        score_guidance_gate: Optional[torch.Tensor] = None,
        return_i2t_logits: bool = False,
    ):
        attn_input, gate_msa, scale_mlp, gate_mlp = self._compute_attn_modulation(
            layer, unified, adaln_input
        )

        visual_to_text_logits = None
        if return_i2t_logits:
            visual_to_text_logits = self._compute_visual_to_text_logits(
                layer, attn_input, freqs_cis, image_lengths, caption_lengths
            )

        attn_out = layer.attention(attn_input, attn_mask, freqs_cis)
        if image_i2t_logits is not None:
            attn_out = attn_out + self._build_i2t_score_guidance_delta(
                layer=layer,
                attn_input=attn_input,
                attn_mask=attn_mask,
                freqs_cis=freqs_cis,
                image_lengths=image_lengths,
                caption_lengths=caption_lengths,
                image_i2t_logits=image_i2t_logits,
                guidance_gate=score_guidance_gate,
            )

        if getattr(layer, "modulation", False):
            unified = unified + gate_msa * layer.attention_norm2(attn_out)
            unified = unified + gate_mlp * layer.ffn_norm2(
                layer.feed_forward(layer.ffn_norm1(unified) * scale_mlp)
            )
        else:
            unified = unified + layer.attention_norm2(attn_out)
            unified = unified + layer.ffn_norm2(layer.feed_forward(layer.ffn_norm1(unified)))

        if return_i2t_logits:
            return unified, visual_to_text_logits
        return unified

    def _apply_final_and_unpatchify(
        self,
        transformer,
        unified: torch.Tensor,
        adaln_input: torch.Tensor,
        x_item_seqlens: List[int],
        x_size: List[Tuple],
    ) -> List[torch.Tensor]:
        """Apply final layer and unpatchify to recover latent tensors."""
        bsz = unified.shape[0]
        base = _unwrap(transformer)

        if isinstance(base, ZImageTransformer2DModel):
            final_layer = base.all_final_layer["2-1"]
            unpatchify = lambda x, s: base.unpatchify(x, s, patch_size=2, f_patch_size=1)
        else:
            final_layer = base.final_layer
            unpatchify = lambda x, s: base.unpatchify(x, s)

        out = final_layer(unified, adaln_input)   # (B, L, patch_tokens)
        out_split = list(out.unbind(dim=0))
        return unpatchify(out_split, x_size)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x_image: List[torch.Tensor],
        x_depth: Optional[List[torch.Tensor]],
        x_mask: Optional[List[torch.Tensor]],
        t: torch.Tensor,
        cap_feats: List[torch.Tensor],
        use_depth_mask: bool = True,
        image_only: bool = False,
    ) -> Tuple[List[torch.Tensor], Optional[List[torch.Tensor]], Optional[List[torch.Tensor]]]:
        """Three-branch joint forward pass.

        Args:
            x_image: List[Tensor(C, F, H, W)] - image noisy latents.
            x_depth: List[Tensor(C, F, H, W)] or None - depth noisy latents.
            x_mask:  List[Tensor(C, F, H, W)] or None - mask noisy latents.
            t:       (B,) normalized timestep in [0, 1].
            cap_feats: List[Tensor(L_i, cap_dim)] - text features (shared across branches).
            use_depth_mask: enable cross-branch TAN interaction (ignored when image_only=True).
            image_only: if True, only run the image branch (Dataset B path).
                        Returns (image_pred, None, None).

        Returns:
            (image_noise_pred, depth_noise_pred, mask_noise_pred).
            depth/mask are None when image_only=True.
        """
        # ---- Unwrap PEFT models for attribute access ----
        base_img = _unwrap(self.transformer_image)
        base_dep = _unwrap(self.transformer_depth)
        base_msk = _unwrap(self.transformer_mask)

        # ---- image_only path (Dataset B): skip depth/mask branches entirely ----
        if image_only:
            (
                adaln_img, unified_img, mask_img, freqs_img, x_img_lens, _, img_size,
            ) = self._prepare_branch(self.transformer_image, x_image, cap_feats, t)

            for image_layer in base_img.layers:
                unified_img = image_layer(unified_img, mask_img, freqs_img, adaln_img)

            image_pred = self._apply_final_and_unpatchify(
                self.transformer_image, unified_img, adaln_img, x_img_lens, img_size
            )
            return image_pred, None, None

        # ---- Prepare all three branches ----
        (
            adaln_img, unified_img, mask_img, freqs_img, x_img_lens, cap_img_lens, img_size,
        ) = self._prepare_branch(self.transformer_image, x_image, cap_feats, t)

        gpu_dev = unified_img.device

        if self._offload_depth_mask:
            dep_dev = next(self.transformer_depth.parameters()).device
            msk_dev = next(self.transformer_mask.parameters()).device
            (
                adaln_dep, unified_dep, mask_dep, freqs_dep, x_dep_lens, cap_dep_lens, dep_size,
            ) = self._prepare_branch(
                self.transformer_depth,
                [xi.to(dep_dev) for xi in x_depth],
                [ci.to(dep_dev) for ci in cap_feats],
                t.to(dep_dev),
            )
            adaln_dep = adaln_dep.to(gpu_dev)
            unified_dep = unified_dep.to(gpu_dev)
            mask_dep = mask_dep.to(gpu_dev)
            freqs_dep = freqs_dep.to(gpu_dev)

            (
                adaln_msk, unified_msk, mask_msk, freqs_msk, x_msk_lens, cap_msk_lens, msk_size,
            ) = self._prepare_branch(
                self.transformer_mask,
                [xi.to(msk_dev) for xi in x_mask],
                [ci.to(msk_dev) for ci in cap_feats],
                t.to(msk_dev),
            )
            adaln_msk = adaln_msk.to(gpu_dev)
            unified_msk = unified_msk.to(gpu_dev)
            mask_msk = mask_msk.to(gpu_dev)
            freqs_msk = freqs_msk.to(gpu_dev)
        else:
            (
                adaln_dep, unified_dep, mask_dep, freqs_dep, x_dep_lens, cap_dep_lens, dep_size,
            ) = self._prepare_branch(self.transformer_depth, x_depth, cap_feats, t)

            (
                adaln_msk, unified_msk, mask_msk, freqs_msk, x_msk_lens, cap_msk_lens, msk_size,
            ) = self._prepare_branch(self.transformer_mask, x_mask, cap_feats, t)

        if cap_img_lens != cap_dep_lens or cap_img_lens != cap_msk_lens:
            raise ValueError("Caption token lengths must match across image/depth/mask branches.")

        # ---- Interleaved layer-by-layer forward ----
        for layer_idx, image_layer in enumerate(base_img.layers):
            if use_depth_mask and layer_idx in self.target_ids:
                tid = self.target_ids.index(layer_idx)
                unified_img, image_i2t_logits = self._run_layer_with_image_guidance(
                    image_layer,
                    unified_img,
                    mask_img,
                    freqs_img,
                    adaln_img,
                    x_img_lens,
                    cap_img_lens,
                    return_i2t_logits=True,
                )

                img_visual, img_caption, _, _ = self._split_modal_tokens(
                    unified_img, x_img_lens, cap_img_lens
                )
                dep_visual, dep_caption, dep_visual_mask, _ = self._split_modal_tokens(
                    unified_dep, x_dep_lens, cap_dep_lens
                )
                msk_visual, msk_caption, msk_visual_mask, _ = self._split_modal_tokens(
                    unified_msk, x_msk_lens, cap_msk_lens
                )

                # D2M: depth modulates mask (visual tokens only)
                msk_visual = self.featctrl_modules.D2M_tan_blocks[tid](
                    target=msk_visual,
                    timestep_emb=adaln_msk,
                    source=dep_visual,
                    target_size=msk_size,
                    source_size=dep_size,
                    source_mask=dep_visual_mask,
                )

                # Depth mini-layer with image-guided visual->text attention reuse.
                unified_dep = self._merge_modal_tokens(
                    dep_visual, x_dep_lens, dep_caption, cap_dep_lens
                )
                if self._offload_depth_mask:
                    base_dep.layers[tid].to(gpu_dev)
                unified_dep = self._run_layer_with_image_guidance(
                    base_dep.layers[tid],
                    unified_dep,
                    mask_dep,
                    freqs_dep,
                    adaln_dep,
                    x_dep_lens,
                    cap_dep_lens,
                    image_i2t_logits=image_i2t_logits,
                    score_guidance_gate=self.featctrl_modules.i2t_score_guidance_gates[tid, 0],
                )
                if self._offload_depth_mask:
                    base_dep.layers[tid].to("cpu")
                dep_visual, dep_caption, _, _ = self._split_modal_tokens(
                    unified_dep, x_dep_lens, cap_dep_lens
                )

                # Mask mini-layer with the same image-guided visual->text map.
                unified_msk = self._merge_modal_tokens(
                    msk_visual, x_msk_lens, msk_caption, cap_msk_lens
                )
                if self._offload_depth_mask:
                    base_msk.layers[tid].to(gpu_dev)
                unified_msk = self._run_layer_with_image_guidance(
                    base_msk.layers[tid],
                    unified_msk,
                    mask_msk,
                    freqs_msk,
                    adaln_msk,
                    x_msk_lens,
                    cap_msk_lens,
                    image_i2t_logits=image_i2t_logits,
                    score_guidance_gate=self.featctrl_modules.i2t_score_guidance_gates[tid, 1],
                )
                if self._offload_depth_mask:
                    base_msk.layers[tid].to("cpu")
                    torch.cuda.empty_cache()
                msk_visual, msk_caption, _, _ = self._split_modal_tokens(
                    unified_msk, x_msk_lens, cap_msk_lens
                )

                # M2D: mask modulates depth (visual tokens only)
                dep_visual = self.featctrl_modules.M2D_tan_blocks[tid](
                    target=dep_visual,
                    timestep_emb=adaln_dep,
                    source=msk_visual,
                    target_size=dep_size,
                    source_size=msk_size,
                    source_mask=msk_visual_mask,
                )
                unified_dep = self._merge_modal_tokens(
                    dep_visual, x_dep_lens, dep_caption, cap_dep_lens
                )

                # DM2I: depth + mask jointly modulate image (visual tokens only)
                img_visual = self.featctrl_modules.DM2I_joint_tan_blocks[tid](
                    target=img_visual,
                    timestep_emb=adaln_img,
                    source1=dep_visual,
                    source2=msk_visual,
                    target_size=img_size,
                    source1_size=dep_size,
                    source2_size=msk_size,
                    mask1=dep_visual_mask,
                    mask2=msk_visual_mask,
                )
                unified_img = self._merge_modal_tokens(
                    img_visual, x_img_lens, img_caption, cap_img_lens
                )
            else:
                # Image branch: one standard full layer.
                unified_img = image_layer(unified_img, mask_img, freqs_img, adaln_img)

        # ---- Final layer + unpatchify ----
        image_pred = self._apply_final_and_unpatchify(
            self.transformer_image, unified_img, adaln_img, x_img_lens, img_size
        )

        if self._offload_depth_mask:
            _unwrap(self.transformer_depth).final_layer.to(gpu_dev)
        depth_pred = self._apply_final_and_unpatchify(
            self.transformer_depth, unified_dep, adaln_dep, x_dep_lens, dep_size
        )
        if self._offload_depth_mask:
            _unwrap(self.transformer_depth).final_layer.to("cpu")
            _unwrap(self.transformer_mask).final_layer.to(gpu_dev)
        mask_pred = self._apply_final_and_unpatchify(
            self.transformer_mask, unified_msk, adaln_msk, x_msk_lens, msk_size
        )
        if self._offload_depth_mask:
            _unwrap(self.transformer_mask).final_layer.to("cpu")

        return image_pred, depth_pred, mask_pred

    def print_trainable_parameters(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Trainable params : {trainable:,}")
        print(f"Total params     : {total:,}")
        print(f"Trainable ratio  : {trainable / total * 100:.2f}%")
