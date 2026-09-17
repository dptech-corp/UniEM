"""Symmetric paired Z-Image wrapper with one shared transformer base."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

_ZIMAGE_SRC = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "src")
)
if _ZIMAGE_SRC not in sys.path:
    sys.path.insert(0, _ZIMAGE_SRC)

from zimage.transformer import (  # noqa: E402
    ZImageTransformer2DModel,
    apply_rotary_emb,
)

from .pair_lora import (  # noqa: E402
    PAIR_LORA_BRANCH_A as PAIR_BRANCH_A,
    PAIR_LORA_BRANCH_B as PAIR_BRANCH_B,
    use_pair_lora_branch,
)
from .pair_tan import PairTANs, SpatialSize  # noqa: E402

DEFAULT_PAIR_TARGET_IDS: Tuple[int, ...] = (
    0,
    3,
    6,
    9,
    12,
    15,
    18,
    21,
    24,
    27,
)


def _unwrap_transformer(model: nn.Module) -> ZImageTransformer2DModel:
    """Return the underlying Z-Image module when ``model`` is PEFT-wrapped."""

    try:
        from peft import PeftModel

        if isinstance(model, PeftModel):
            return model.base_model.model
    except ImportError:
        pass

    if not isinstance(model, ZImageTransformer2DModel):
        raise TypeError(
            "PairZImageTransformer expects one ZImageTransformer2DModel "
            f"(optionally PEFT-wrapped), got {type(model)!r}."
        )
    return model


@dataclass
class _BranchState:
    adaln: torch.Tensor
    unified: torch.Tensor
    attention_mask: torch.Tensor
    freqs: torch.Tensor
    visual_lengths: List[int]
    caption_lengths: List[int]
    spatial_sizes: List[SpatialSize]


class PairZImageTransformer(nn.Module):
    """Run two activation streams through one shared Z-Image transformer.

    The frozen base weights exist only once.  Each injected target linear owns
    two small LoRA deltas, selected explicitly for stream A or stream B.  Every
    shared transformer layer is therefore executed twice. At selected layers,
    the streams exchange pre-softmax visual-query -> text-key attention logits
    in both directions, then Pair-TAN exchanges their visual features.

    Text conditioning and normalized timestep are shared.  Caption tokens stay
    branch-local and never pass through Pair-TAN.
    """

    def __init__(
        self,
        transformer: nn.Module,
        pair_tans: PairTANs,
        target_ids: Sequence[int] = DEFAULT_PAIR_TARGET_IDS,
        patch_size: int = 2,
        frame_patch_size: int = 1,
    ):
        super().__init__()
        base = _unwrap_transformer(transformer)

        target_ids = tuple(int(index) for index in target_ids)
        if len(target_ids) != pair_tans.num_tan_layers:
            raise ValueError(
                f"target_ids has {len(target_ids)} entries but PairTANs has "
                f"{pair_tans.num_tan_layers} interaction layers."
            )
        if len(set(target_ids)) != len(target_ids):
            raise ValueError("target_ids must not contain duplicates.")
        if target_ids != tuple(sorted(target_ids)):
            raise ValueError("target_ids must be sorted in ascending order.")
        if not target_ids or target_ids[-1] >= len(base.layers):
            raise ValueError(
                f"target_ids={target_ids} are invalid for {len(base.layers)} layers."
            )
        if pair_tans.dim != base.dim:
            raise ValueError(
                f"PairTAN dim={pair_tans.dim} does not match transformer "
                f"dim={base.dim}."
            )
        adaln_dim = base.t_embedder.mlp[-1].out_features
        if pair_tans.adaln_dim != adaln_dim:
            raise ValueError(
                f"PairTAN adaln_dim={pair_tans.adaln_dim} does not match "
                f"transformer timestep dim={adaln_dim}."
            )

        self.transformer = transformer
        self.pair_tans = pair_tans
        self.target_ids = target_ids
        self._tan_index = {
            layer_index: tan_index
            for tan_index, layer_index in enumerate(target_ids)
        }
        self.patch_size = patch_size
        self.frame_patch_size = frame_patch_size
        self.gradient_checkpointing = False

        self.in_channels = base.in_channels
        self.out_channels = base.out_channels
        self.dim = base.dim
        self.t_scale = base.t_scale

    def _prepare_branch(
        self,
        latents: List[torch.Tensor],
        caption_features: List[torch.Tensor],
        timestep: torch.Tensor,
        branch: str,
    ) -> _BranchState:
        base = _unwrap_transformer(self.transformer)
        if len(latents) != len(caption_features):
            raise ValueError(
                "Each latent sample must have one caption feature tensor."
            )
        if not latents:
            raise ValueError("PairZImageTransformer received an empty batch.")

        batch_size = len(latents)
        device = latents[0].device
        with use_pair_lora_branch(branch):
            timestep_embedding = base.t_embedder(timestep * base.t_scale)
            (
                visual_patches,
                caption_patches,
                spatial_sizes,
                visual_position_ids,
                caption_position_ids,
                visual_inner_pad_mask,
                caption_inner_pad_mask,
            ) = base.patchify_and_embed(
                latents,
                caption_features,
                patch_size=self.patch_size,
                f_patch_size=self.frame_patch_size,
            )

            visual_lengths = [len(tokens) for tokens in visual_patches]
            visual_tokens = base.all_x_embedder[
                f"{self.patch_size}-{self.frame_patch_size}"
            ](torch.cat(visual_patches, dim=0))
            timestep_embedding = timestep_embedding.to(dtype=visual_tokens.dtype)
            visual_tokens[torch.cat(visual_inner_pad_mask)] = base.x_pad_token
            visual_split = list(visual_tokens.split(visual_lengths, dim=0))
            visual_freqs = list(
                base.rope_embedder(torch.cat(visual_position_ids, dim=0)).split(
                    [len(position_ids) for position_ids in visual_position_ids],
                    dim=0,
                )
            )

            visual_padded = pad_sequence(visual_split, batch_first=True)
            visual_freqs_padded = pad_sequence(visual_freqs, batch_first=True)
            visual_freqs_padded = visual_freqs_padded[:, : visual_padded.shape[1]]
            visual_attention_mask = torch.zeros(
                (batch_size, visual_padded.shape[1]),
                dtype=torch.bool,
                device=device,
            )
            for sample_index, sequence_length in enumerate(visual_lengths):
                visual_attention_mask[sample_index, :sequence_length] = True
            for layer in base.noise_refiner:
                visual_padded = layer(
                    visual_padded,
                    visual_attention_mask,
                    visual_freqs_padded,
                    timestep_embedding,
                )
            visual_split = [
                visual_padded[index, : visual_lengths[index]]
                for index in range(batch_size)
            ]

            caption_lengths = [len(tokens) for tokens in caption_patches]
            caption_tokens = base.cap_embedder(torch.cat(caption_patches, dim=0))
            caption_tokens[torch.cat(caption_inner_pad_mask)] = base.cap_pad_token
            caption_split = list(caption_tokens.split(caption_lengths, dim=0))
            caption_freqs = list(
                base.rope_embedder(torch.cat(caption_position_ids, dim=0)).split(
                    [len(position_ids) for position_ids in caption_position_ids],
                    dim=0,
                )
            )

            caption_padded = pad_sequence(caption_split, batch_first=True)
            caption_freqs_padded = pad_sequence(caption_freqs, batch_first=True)
            caption_freqs_padded = caption_freqs_padded[
                :, : caption_padded.shape[1]
            ]
            caption_attention_mask = torch.zeros(
                (batch_size, caption_padded.shape[1]),
                dtype=torch.bool,
                device=device,
            )
            for sample_index, sequence_length in enumerate(caption_lengths):
                caption_attention_mask[sample_index, :sequence_length] = True
            for layer in base.context_refiner:
                caption_padded = layer(
                    caption_padded,
                    caption_attention_mask,
                    caption_freqs_padded,
                )
            caption_split = [
                caption_padded[index, : caption_lengths[index]]
                for index in range(batch_size)
            ]

        unified = []
        unified_freqs = []
        for sample_index in range(batch_size):
            unified.append(
                torch.cat(
                    [visual_split[sample_index], caption_split[sample_index]],
                    dim=0,
                )
            )
            unified_freqs.append(
                torch.cat(
                    [visual_freqs[sample_index], caption_freqs[sample_index]],
                    dim=0,
                )
            )

        unified_lengths = [
            visual_length + caption_length
            for visual_length, caption_length in zip(
                visual_lengths, caption_lengths
            )
        ]
        unified_padded = pad_sequence(unified, batch_first=True)
        unified_freqs_padded = pad_sequence(unified_freqs, batch_first=True)
        unified_freqs_padded = unified_freqs_padded[:, : unified_padded.shape[1]]
        unified_attention_mask = torch.zeros(
            (batch_size, max(unified_lengths)),
            dtype=torch.bool,
            device=device,
        )
        for sample_index, sequence_length in enumerate(unified_lengths):
            unified_attention_mask[sample_index, :sequence_length] = True

        return _BranchState(
            adaln=timestep_embedding,
            unified=unified_padded,
            attention_mask=unified_attention_mask,
            freqs=unified_freqs_padded,
            visual_lengths=visual_lengths,
            caption_lengths=caption_lengths,
            spatial_sizes=list(spatial_sizes),
        )

    @staticmethod
    def _split_visual_caption(
        unified: torch.Tensor,
        visual_lengths: Sequence[int],
        caption_lengths: Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        visual_chunks = []
        caption_chunks = []
        for sample_index, (visual_length, caption_length) in enumerate(
            zip(visual_lengths, caption_lengths)
        ):
            visual_chunks.append(unified[sample_index, :visual_length])
            caption_chunks.append(
                unified[
                    sample_index,
                    visual_length : visual_length + caption_length,
                ]
            )
        return (
            pad_sequence(visual_chunks, batch_first=True),
            pad_sequence(caption_chunks, batch_first=True),
        )

    @staticmethod
    def _merge_visual_caption(
        visual_tokens: torch.Tensor,
        visual_lengths: Sequence[int],
        caption_tokens: torch.Tensor,
        caption_lengths: Sequence[int],
    ) -> torch.Tensor:
        merged = []
        for sample_index, (visual_length, caption_length) in enumerate(
            zip(visual_lengths, caption_lengths)
        ):
            merged.append(
                torch.cat(
                    [
                        visual_tokens[sample_index, :visual_length],
                        caption_tokens[sample_index, :caption_length],
                    ],
                    dim=0,
                )
            )
        return pad_sequence(merged, batch_first=True)

    @staticmethod
    def _split_modal_sequence(
        sequence: torch.Tensor,
        visual_lengths: Sequence[int],
        caption_lengths: Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        visual_chunks = []
        caption_chunks = []
        for sample_index, (visual_length, caption_length) in enumerate(
            zip(visual_lengths, caption_lengths)
        ):
            visual_chunks.append(sequence[sample_index, :visual_length])
            caption_chunks.append(
                sequence[
                    sample_index,
                    visual_length : visual_length + caption_length,
                ]
            )
        visual = pad_sequence(visual_chunks, batch_first=True)
        if max(caption_lengths, default=0) > 0:
            caption = pad_sequence(caption_chunks, batch_first=True)
        else:
            caption = sequence.new_zeros(
                (sequence.shape[0], 0, *sequence.shape[2:])
            )
        return visual, caption

    @staticmethod
    def _expand_kv_heads(
        tensor: torch.Tensor,
        target_heads: int,
    ) -> torch.Tensor:
        if tensor.shape[2] == target_heads:
            return tensor
        if target_heads % tensor.shape[2] != 0:
            raise ValueError(
                f"Cannot expand {tensor.shape[2]} KV heads to "
                f"{target_heads} attention heads."
            )
        return tensor.repeat_interleave(
            target_heads // tensor.shape[2],
            dim=2,
        )

    @staticmethod
    def _compute_attention_input(
        layer: nn.Module,
        unified: torch.Tensor,
        adaln: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        if getattr(layer, "modulation", False):
            scale_msa, gate_msa, scale_mlp, gate_mlp = (
                layer.adaLN_modulation[0](adaln)
                .unsqueeze(1)
                .chunk(4, dim=2)
            )
            gate_msa = gate_msa.tanh()
            gate_mlp = gate_mlp.tanh()
            scale_msa = 1.0 + scale_msa
            scale_mlp = 1.0 + scale_mlp
            return (
                layer.attention_norm1(unified) * scale_msa,
                gate_msa,
                scale_mlp,
                gate_mlp,
            )
        return layer.attention_norm1(unified), None, None, None

    def _project_attention_qkv(
        self,
        layer: nn.Module,
        attention_input: torch.Tensor,
        freqs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query = layer.attention.to_q(attention_input).unflatten(
            -1,
            (layer.attention.n_heads, -1),
        )
        key = layer.attention.to_k(attention_input).unflatten(
            -1,
            (layer.attention.n_kv_heads, -1),
        )
        value = layer.attention.to_v(attention_input).unflatten(
            -1,
            (layer.attention.n_kv_heads, -1),
        )
        if layer.attention.norm_q is not None:
            query = layer.attention.norm_q(query)
        if layer.attention.norm_k is not None:
            key = layer.attention.norm_k(key)
        query = apply_rotary_emb(query, freqs)
        key = apply_rotary_emb(key, freqs)
        key = self._expand_kv_heads(key, layer.attention.n_heads)
        value = self._expand_kv_heads(value, layer.attention.n_heads)
        return query, key, value

    def _compute_i2t_logits(
        self,
        layer: nn.Module,
        state: _BranchState,
        branch: str,
    ) -> torch.Tensor:
        """Extract this branch's pre-softmax visual-query -> text-key logits."""

        with use_pair_lora_branch(branch):
            attention_input, _, _, _ = self._compute_attention_input(
                layer,
                state.unified,
                state.adaln,
            )
            visual_tokens, caption_tokens = self._split_modal_sequence(
                attention_input,
                state.visual_lengths,
                state.caption_lengths,
            )
            if caption_tokens.shape[1] == 0:
                return attention_input.new_zeros(
                    (
                        attention_input.shape[0],
                        layer.attention.n_heads,
                        visual_tokens.shape[1],
                        0,
                    )
                )
            visual_freqs, caption_freqs = self._split_modal_sequence(
                state.freqs,
                state.visual_lengths,
                state.caption_lengths,
            )
            query = layer.attention.to_q(visual_tokens).unflatten(
                -1,
                (layer.attention.n_heads, -1),
            )
            key = layer.attention.to_k(caption_tokens).unflatten(
                -1,
                (layer.attention.n_kv_heads, -1),
            )
            if layer.attention.norm_q is not None:
                query = layer.attention.norm_q(query)
            if layer.attention.norm_k is not None:
                key = layer.attention.norm_k(key)
            query = apply_rotary_emb(query, visual_freqs)
            key = apply_rotary_emb(key, caption_freqs)
            key = self._expand_kv_heads(key, layer.attention.n_heads)
            logits = torch.einsum(
                "blhd,bnhd->bhln",
                query.float(),
                key.float(),
            )
            logits = logits * (layer.attention.head_dim ** -0.5)
            return logits.to(query.dtype)

    @staticmethod
    def _match_i2t_score_stats(
        source_logits: torch.Tensor,
        target_logits: torch.Tensor,
    ) -> torch.Tensor:
        source = source_logits.float()
        target = target_logits.float()
        source_mean = source.mean(dim=-1, keepdim=True)
        target_mean = target.mean(dim=-1, keepdim=True)
        source_std = source.std(
            dim=-1,
            keepdim=True,
            unbiased=False,
        ).clamp(min=1e-6)
        target_std = target.std(
            dim=-1,
            keepdim=True,
            unbiased=False,
        ).clamp(min=1e-6)
        aligned = (
            (source - source_mean) * (target_std / source_std)
            + target_mean
        )
        return aligned.to(target_logits.dtype)

    def _build_i2t_guidance_delta(
        self,
        layer: nn.Module,
        attention_input: torch.Tensor,
        attention_mask: torch.Tensor,
        freqs: torch.Tensor,
        visual_lengths: Sequence[int],
        caption_lengths: Sequence[int],
        source_i2t_logits: torch.Tensor,
        guidance_gate: torch.Tensor,
    ) -> torch.Tensor:
        if source_i2t_logits.shape[-1] == 0:
            return attention_input.new_zeros(attention_input.shape)

        alpha = torch.tanh(guidance_gate).float()
        query, key, value = self._project_attention_qkv(
            layer,
            attention_input,
            freqs,
        )
        scores = torch.einsum(
            "blhd,bnhd->bhln",
            query.float(),
            key.float(),
        )
        scores = scores * (layer.attention.head_dim ** -0.5)
        guided_scores = scores.clone()

        max_visual_length = source_i2t_logits.shape[2]
        max_caption_length = source_i2t_logits.shape[3]
        for sample_index, (visual_length, caption_length) in enumerate(
            zip(visual_lengths, caption_lengths)
        ):
            if caption_length == 0:
                continue
            if (
                visual_length > max_visual_length
                or caption_length > max_caption_length
            ):
                raise ValueError(
                    "Source I->T logits are smaller than the target block: "
                    f"logits={tuple(source_i2t_logits.shape)}, "
                    f"visual={visual_length}, caption={caption_length}."
                )
            caption_start = visual_length
            caption_end = visual_length + caption_length
            own_i2t = scores[
                sample_index,
                :,
                :visual_length,
                caption_start:caption_end,
            ]
            shared_i2t = source_i2t_logits[
                sample_index,
                :,
                :visual_length,
                :caption_length,
            ].to(own_i2t.dtype)
            shared_i2t = self._match_i2t_score_stats(
                shared_i2t,
                own_i2t,
            )
            guided_scores[
                sample_index,
                :,
                :visual_length,
                caption_start:caption_end,
            ] = own_i2t + alpha * (shared_i2t - own_i2t)

        key_mask = attention_mask[:, None, None, :].bool()
        scores = scores.masked_fill(~key_mask, float("-inf"))
        guided_scores = guided_scores.masked_fill(
            ~key_mask,
            float("-inf"),
        )
        own_attention = torch.softmax(scores, dim=-1)
        guided_attention = torch.softmax(guided_scores, dim=-1)
        attention_delta = (guided_attention - own_attention).to(value.dtype)
        output_delta = torch.einsum(
            "bhln,bnhd->blhd",
            attention_delta,
            value,
        )
        output_delta = output_delta.flatten(2, 3).to(attention_input.dtype)
        expected_dim = layer.attention.to_out[0].in_features
        if output_delta.shape[-1] != expected_dim:
            raise RuntimeError(
                "I->T guidance delta dimension mismatch: "
                f"got {tuple(output_delta.shape)}, expected {expected_dim}."
            )
        return layer.attention.to_out[0](output_delta)

    def _run_guided_main_layer(
        self,
        layer: nn.Module,
        state: _BranchState,
        branch: str,
        source_i2t_logits: torch.Tensor,
        guidance_gate: torch.Tensor,
        use_checkpoint: bool,
    ) -> torch.Tensor:
        def layer_forward(
            unified: torch.Tensor,
            attention_mask: torch.Tensor,
            freqs: torch.Tensor,
            adaln: torch.Tensor,
            shared_i2t: torch.Tensor,
            gate: torch.Tensor,
        ) -> torch.Tensor:
            # Checkpoint replay must select the same LoRA branch for both the
            # native attention and the extra I->T projection path.
            with use_pair_lora_branch(branch):
                attention_input, gate_msa, scale_mlp, gate_mlp = (
                    self._compute_attention_input(layer, unified, adaln)
                )
                attention_output = layer.attention(
                    attention_input,
                    attention_mask,
                    freqs,
                )
                attention_output = (
                    attention_output
                    + self._build_i2t_guidance_delta(
                        layer=layer,
                        attention_input=attention_input,
                        attention_mask=attention_mask,
                        freqs=freqs,
                        visual_lengths=state.visual_lengths,
                        caption_lengths=state.caption_lengths,
                        source_i2t_logits=shared_i2t,
                        guidance_gate=gate,
                    )
                )
                if getattr(layer, "modulation", False):
                    unified = unified + gate_msa * layer.attention_norm2(
                        attention_output
                    )
                    unified = unified + gate_mlp * layer.ffn_norm2(
                        layer.feed_forward(
                            layer.ffn_norm1(unified) * scale_mlp
                        )
                    )
                else:
                    unified = unified + layer.attention_norm2(
                        attention_output
                    )
                    unified = unified + layer.ffn_norm2(
                        layer.feed_forward(layer.ffn_norm1(unified))
                    )
                return unified

        inputs = (
            state.unified,
            state.attention_mask,
            state.freqs,
            state.adaln,
            source_i2t_logits,
            guidance_gate,
        )
        if use_checkpoint:
            return checkpoint(layer_forward, *inputs, use_reentrant=False)
        return layer_forward(*inputs)

    @staticmethod
    def _run_main_layer(
        layer: nn.Module,
        state: _BranchState,
        branch: str,
        use_checkpoint: bool,
    ) -> torch.Tensor:
        def layer_forward(
            unified: torch.Tensor,
            attention_mask: torch.Tensor,
            freqs: torch.Tensor,
            adaln: torch.Tensor,
        ) -> torch.Tensor:
            # Re-enter the branch context during checkpoint backward replay.
            with use_pair_lora_branch(branch):
                return layer(unified, attention_mask, freqs, adaln)

        if use_checkpoint:
            return checkpoint(
                layer_forward,
                state.unified,
                state.attention_mask,
                state.freqs,
                state.adaln,
                use_reentrant=False,
            )
        return layer_forward(
            state.unified,
            state.attention_mask,
            state.freqs,
            state.adaln,
        )

    def _finalize_branch(
        self,
        state: _BranchState,
        branch: str,
    ) -> List[torch.Tensor]:
        base = _unwrap_transformer(self.transformer)
        with use_pair_lora_branch(branch):
            output = base.all_final_layer[
                f"{self.patch_size}-{self.frame_patch_size}"
            ](state.unified, state.adaln)
            return base.unpatchify(
                list(output.unbind(dim=0)),
                state.spatial_sizes,
                patch_size=self.patch_size,
                f_patch_size=self.frame_patch_size,
            )

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Enable checkpointing for both executions of each shared main layer."""

        self.gradient_checkpointing = bool(enabled)

    def forward(
        self,
        x_a: List[torch.Tensor],
        x_b: List[torch.Tensor],
        t: torch.Tensor,
        cap_feats: List[torch.Tensor],
        use_tan: bool = True,
        use_i2t_attention_sharing: bool = True,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Joint flow-prediction forward for two aligned noisy latent batches."""

        if len(x_a) != len(x_b):
            raise ValueError(
                f"Branch batch sizes differ: A={len(x_a)}, B={len(x_b)}."
            )
        if t.ndim != 1 or t.shape[0] != len(x_a):
            raise ValueError(
                f"t must have shape ({len(x_a)},), got {tuple(t.shape)}."
            )

        state_a = self._prepare_branch(x_a, cap_feats, t, PAIR_BRANCH_A)
        state_b = self._prepare_branch(x_b, cap_feats, t, PAIR_BRANCH_B)
        if state_a.caption_lengths != state_b.caption_lengths:
            raise ValueError(
                "Caption token lengths must match across paired branches."
            )
        if state_a.visual_lengths != state_b.visual_lengths:
            raise ValueError(
                "Visual token lengths must match across paired branches."
            )

        base = _unwrap_transformer(self.transformer)
        should_checkpoint = self.gradient_checkpointing and self.training
        for layer_index, layer in enumerate(base.layers):
            tan_index = self._tan_index.get(layer_index)
            if use_i2t_attention_sharing and tan_index is not None:
                # Extract both pre-layer score maps before updating either
                # stream. This keeps B -> A and A -> B strictly simultaneous.
                i2t_a = self._compute_i2t_logits(
                    layer,
                    state_a,
                    PAIR_BRANCH_A,
                )
                i2t_b = self._compute_i2t_logits(
                    layer,
                    state_b,
                    PAIR_BRANCH_B,
                )
                gates = self.pair_tans.i2t_score_guidance_gates[tan_index]
                state_a.unified = self._run_guided_main_layer(
                    layer,
                    state_a,
                    PAIR_BRANCH_A,
                    source_i2t_logits=i2t_b,
                    guidance_gate=gates[0],  # B -> A
                    use_checkpoint=should_checkpoint,
                )
                state_b.unified = self._run_guided_main_layer(
                    layer,
                    state_b,
                    PAIR_BRANCH_B,
                    source_i2t_logits=i2t_a,
                    guidance_gate=gates[1],  # A -> B
                    use_checkpoint=should_checkpoint,
                )
            else:
                state_a.unified = self._run_main_layer(
                    layer, state_a, PAIR_BRANCH_A, should_checkpoint
                )
                state_b.unified = self._run_main_layer(
                    layer, state_b, PAIR_BRANCH_B, should_checkpoint
                )

            if use_tan and tan_index is not None:
                visual_a, caption_a = self._split_visual_caption(
                    state_a.unified,
                    state_a.visual_lengths,
                    state_a.caption_lengths,
                )
                visual_b, caption_b = self._split_visual_caption(
                    state_b.unified,
                    state_b.visual_lengths,
                    state_b.caption_lengths,
                )

                # Both directions read the same pre-interaction feature pair.
                visual_a_new = self.pair_tans.b_to_a_tans[tan_index](
                    target=visual_a,
                    timestep_embedding=state_a.adaln,
                    source=visual_b,
                    target_sizes=state_a.spatial_sizes,
                    source_sizes=state_b.spatial_sizes,
                )
                visual_b_new = self.pair_tans.a_to_b_tans[tan_index](
                    target=visual_b,
                    timestep_embedding=state_b.adaln,
                    source=visual_a,
                    target_sizes=state_b.spatial_sizes,
                    source_sizes=state_a.spatial_sizes,
                )
                state_a.unified = self._merge_visual_caption(
                    visual_a_new,
                    state_a.visual_lengths,
                    caption_a,
                    state_a.caption_lengths,
                )
                state_b.unified = self._merge_visual_caption(
                    visual_b_new,
                    state_b.visual_lengths,
                    caption_b,
                    state_b.caption_lengths,
                )

        return (
            self._finalize_branch(state_a, PAIR_BRANCH_A),
            self._finalize_branch(state_b, PAIR_BRANCH_B),
        )

    def print_trainable_parameters(self) -> None:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
        ratio = 100.0 * trainable / max(total, 1)
        print(f"Trainable params : {trainable:,}")
        print(f"Total params     : {total:,}")
        print(f"Trainable ratio  : {ratio:.2f}%")


__all__ = [
    "DEFAULT_PAIR_TARGET_IDS",
    "PairZImageTransformer",
]
