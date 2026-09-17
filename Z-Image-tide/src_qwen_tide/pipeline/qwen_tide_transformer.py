"""Qwen-Image TIDE transformer wrapper."""

from typing import Any, Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from diffusers.models.transformers.transformer_qwenimage import (
    QwenImageTransformer2DModel,
    apply_rotary_emb_qwen,
    compute_text_seq_len_from_mask,
)

from src_tide.pipeline.tan_modules import TIDE_TANs
from .qwen_mini_transformer import QwenMiniTransformer

QWEN_TIDE_TARGET_IDS = [0, 6, 12, 18, 24, 30, 36, 42, 48, 54]


def _unwrap(model):
    try:
        from peft import PeftModel

        if isinstance(model, PeftModel):
            return model.base_model.model
    except Exception:
        pass
    return model


class QwenTIDETransformerModel(nn.Module):
    """Three-branch Qwen-Image transformer: image + depth + mask."""

    def __init__(
        self,
        transformer_image: QwenImageTransformer2DModel,
        transformer_depth: QwenMiniTransformer,
        transformer_mask: QwenMiniTransformer,
        tan_modules: TIDE_TANs,
        target_ids: list[int] = QWEN_TIDE_TARGET_IDS,
    ) -> None:
        super().__init__()
        self.transformer_image = transformer_image
        self.transformer_depth = transformer_depth
        self.transformer_mask = transformer_mask
        self.featctrl_modules = tan_modules
        self.target_ids = target_ids
        self.in_channels = _unwrap(transformer_image).config.in_channels
        self.out_channels = _unwrap(transformer_image).out_channels

    @staticmethod
    def _joint_attention_mask(text_mask, image_len: int, device):
        if text_mask is None:
            return None
        bsz = text_mask.shape[0]
        image_mask = torch.ones((bsz, image_len), dtype=torch.bool, device=device)
        return torch.cat([text_mask.to(torch.bool), image_mask], dim=1)

    @staticmethod
    def _match_i2t_score_stats(source_logits: torch.Tensor, target_logits: torch.Tensor) -> torch.Tensor:
        source = source_logits.float()
        target = target_logits.float()
        source_mean = source.mean(dim=-1, keepdim=True)
        target_mean = target.mean(dim=-1, keepdim=True)
        source_std = source.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-6)
        target_std = target.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-6)
        return ((source - source_mean) * (target_std / source_std) + target_mean).to(target_logits.dtype)

    @staticmethod
    def _project_qkv(block, image_tokens, text_tokens, image_rotary_emb):
        attn = block.attn
        img_q = attn.to_q(image_tokens).unflatten(-1, (attn.heads, -1))
        img_k = attn.to_k(image_tokens).unflatten(-1, (attn.heads, -1))
        img_v = attn.to_v(image_tokens).unflatten(-1, (attn.heads, -1))
        txt_q = attn.add_q_proj(text_tokens).unflatten(-1, (attn.heads, -1))
        txt_k = attn.add_k_proj(text_tokens).unflatten(-1, (attn.heads, -1))
        txt_v = attn.add_v_proj(text_tokens).unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            img_q = attn.norm_q(img_q)
        if attn.norm_k is not None:
            img_k = attn.norm_k(img_k)
        if attn.norm_added_q is not None:
            txt_q = attn.norm_added_q(txt_q)
        if attn.norm_added_k is not None:
            txt_k = attn.norm_added_k(txt_k)

        if image_rotary_emb is not None:
            img_freqs, txt_freqs = image_rotary_emb
            img_q = apply_rotary_emb_qwen(img_q, img_freqs, use_real=False)
            img_k = apply_rotary_emb_qwen(img_k, img_freqs, use_real=False)
            txt_q = apply_rotary_emb_qwen(txt_q, txt_freqs, use_real=False)
            txt_k = apply_rotary_emb_qwen(txt_k, txt_freqs, use_real=False)

        return img_q, img_k, img_v, txt_q, txt_k, txt_v

    def _compute_i2t_logits(self, block, image_tokens, text_tokens, image_rotary_emb):
        img_q, _, _, _, txt_k, _ = self._project_qkv(block, image_tokens, text_tokens, image_rotary_emb)
        logits = torch.einsum("blhd,bnhd->bhln", img_q.float(), txt_k.float())
        return (logits * (block.attn.scale if block.attn.scale is not None else img_q.shape[-1] ** -0.5)).to(img_q.dtype)

    def _build_i2t_guidance_delta(
        self,
        block,
        image_tokens,
        text_tokens,
        image_rotary_emb,
        attention_mask: Optional[torch.Tensor],
        image_i2t_logits: Optional[torch.Tensor],
        guidance_gate: Optional[torch.Tensor],
    ):
        if image_i2t_logits is None or guidance_gate is None:
            return image_tokens.new_zeros(image_tokens.shape)

        img_q, img_k, img_v, _, txt_k, txt_v = self._project_qkv(
            block, image_tokens, text_tokens, image_rotary_emb
        )
        scale = block.attn.scale if block.attn.scale is not None else img_q.shape[-1] ** -0.5
        own_i2t = torch.einsum("blhd,bnhd->bhln", img_q.float(), txt_k.float()) * scale
        own_i2i = torch.einsum("blhd,bnhd->bhln", img_q.float(), img_k.float()) * scale

        img_i2t = image_i2t_logits[:, :, : own_i2t.shape[2], : own_i2t.shape[3]].to(own_i2t.dtype)
        img_i2t = self._match_i2t_score_stats(img_i2t, own_i2t)
        alpha = torch.tanh(guidance_gate).to(dtype=torch.float32)
        guided_i2t = own_i2t + alpha * (img_i2t - own_i2t)

        scores = torch.cat([own_i2t, own_i2i], dim=-1)
        guided_scores = torch.cat([guided_i2t, own_i2i], dim=-1)
        if attention_mask is not None:
            key_mask = attention_mask[:, None, None, :].to(torch.bool)
            scores = scores.masked_fill(~key_mask, float("-inf"))
            guided_scores = guided_scores.masked_fill(~key_mask, float("-inf"))

        own_attn = torch.softmax(scores, dim=-1)
        guided_attn = torch.softmax(guided_scores, dim=-1)
        delta_attn = (guided_attn - own_attn).to(img_v.dtype)
        joint_value = torch.cat([txt_v, img_v], dim=1)
        delta = torch.einsum("bhln,bnhd->blhd", delta_attn, joint_value)
        delta = delta.flatten(2, 3).to(image_tokens.dtype)
        return block.attn.to_out[0](delta.contiguous())

    def _run_block(
        self,
        block,
        image_tokens,
        text_tokens,
        text_mask,
        temb,
        image_rotary_emb,
        attention_mask,
        image_i2t_logits=None,
        score_guidance_gate=None,
        return_i2t_logits=False,
    ):
        img_mod = block.img_mod(temb)
        txt_mod = block.txt_mod(temb)
        img_mod1, img_mod2 = img_mod.chunk(2, dim=-1)
        txt_mod1, txt_mod2 = txt_mod.chunk(2, dim=-1)

        img_normed = block.img_norm1(image_tokens)
        img_attn_in, img_gate1 = block._modulate(img_normed, img_mod1)
        txt_normed = block.txt_norm1(text_tokens)
        txt_attn_in, txt_gate1 = block._modulate(txt_normed, txt_mod1)

        visual_to_text_logits = None
        if return_i2t_logits:
            visual_to_text_logits = self._compute_i2t_logits(block, img_attn_in, txt_attn_in, image_rotary_emb)

        attn_out = block.attn(
            hidden_states=img_attn_in,
            encoder_hidden_states=txt_attn_in,
            encoder_hidden_states_mask=text_mask,
            image_rotary_emb=image_rotary_emb,
            attention_mask=attention_mask,
        )
        img_attn_out, txt_attn_out = attn_out
        if image_i2t_logits is not None:
            img_attn_out = img_attn_out + self._build_i2t_guidance_delta(
                block, img_attn_in, txt_attn_in, image_rotary_emb,
                attention_mask, image_i2t_logits, score_guidance_gate,
            )

        image_tokens = image_tokens + img_gate1 * img_attn_out
        text_tokens = text_tokens + txt_gate1 * txt_attn_out

        img_normed2 = block.img_norm2(image_tokens)
        img_mlp_in, img_gate2 = block._modulate(img_normed2, img_mod2)
        image_tokens = image_tokens + img_gate2 * block.img_mlp(img_mlp_in)

        txt_normed2 = block.txt_norm2(text_tokens)
        txt_mlp_in, txt_gate2 = block._modulate(txt_normed2, txt_mod2)
        text_tokens = text_tokens + txt_gate2 * block.txt_mlp(txt_mlp_in)

        if return_i2t_logits:
            return text_tokens, image_tokens, visual_to_text_logits
        return text_tokens, image_tokens

    def _run_block_maybe_checkpoint(
        self,
        owner_model,
        block,
        image_tokens,
        text_tokens,
        text_mask,
        temb,
        image_rotary_emb,
        attention_mask,
        image_i2t_logits=None,
        score_guidance_gate=None,
        return_i2t_logits=False,
    ):
        base = _unwrap(owner_model)
        use_checkpoint = (
            torch.is_grad_enabled()
            and getattr(base, "gradient_checkpointing", False)
            and getattr(base, "training", True)
        )
        if not use_checkpoint:
            return self._run_block(
                block, image_tokens, text_tokens, text_mask, temb, image_rotary_emb, attention_mask,
                image_i2t_logits=image_i2t_logits,
                score_guidance_gate=score_guidance_gate,
                return_i2t_logits=return_i2t_logits,
            )

        def custom_forward(img, txt, timestep_emb):
            return self._run_block(
                block, img, txt, text_mask, timestep_emb, image_rotary_emb, attention_mask,
                image_i2t_logits=image_i2t_logits,
                score_guidance_gate=score_guidance_gate,
                return_i2t_logits=return_i2t_logits,
            )

        return checkpoint(custom_forward, image_tokens, text_tokens, temb, use_reentrant=False)

    def _prepare_branch(self, model, hidden_states, encoder_hidden_states, encoder_hidden_states_mask, timestep, img_shapes, guidance=None):
        base = _unwrap(model)
        image_tokens = base.img_in(hidden_states)
        timestep = timestep.to(image_tokens.dtype)
        text_tokens = base.txt_in(base.txt_norm(encoder_hidden_states))
        text_seq_len, _, text_mask = compute_text_seq_len_from_mask(text_tokens, encoder_hidden_states_mask)
        if guidance is not None:
            guidance = guidance.to(image_tokens.dtype) * 1000
        temb = (
            base.time_text_embed(timestep, image_tokens)
            if guidance is None
            else base.time_text_embed(timestep, guidance, image_tokens)
        )
        image_rotary_emb = base.pos_embed(img_shapes, max_txt_seq_len=text_seq_len, device=image_tokens.device)
        attention_mask = self._joint_attention_mask(text_mask, image_tokens.shape[1], image_tokens.device)
        return image_tokens, text_tokens, text_mask, temb, image_rotary_emb, attention_mask

    @staticmethod
    def _finalize_branch(model, image_tokens, temb):
        base = _unwrap(model)
        image_tokens = base.norm_out(image_tokens, temb)
        return base.proj_out(image_tokens)

    def forward(
        self,
        image_latents: torch.Tensor,
        depth_latents: torch.Tensor,
        mask_latents: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor | None,
        img_shapes: list[list[tuple[int, int, int]]],
        guidance: torch.Tensor | None = None,
        use_depth_mask: bool = True,
        image_only: bool = False,
    ):
        base_img = _unwrap(self.transformer_image)
        base_dep = _unwrap(self.transformer_depth)
        base_msk = _unwrap(self.transformer_mask)

        img, txt_img, txt_mask, temb_img, rope_img, attn_mask_img = self._prepare_branch(
            self.transformer_image, image_latents, encoder_hidden_states, encoder_hidden_states_mask,
            timestep, img_shapes, guidance,
        )

        if image_only:
            for block in base_img.transformer_blocks:
                txt_img, img = self._run_block_maybe_checkpoint(
                    self.transformer_image, block, img, txt_img, txt_mask, temb_img, rope_img, attn_mask_img
                )
            return self._finalize_branch(self.transformer_image, img, temb_img), None, None

        dep, txt_dep, txt_mask_dep, temb_dep, rope_dep, attn_mask_dep = self._prepare_branch(
            self.transformer_depth, depth_latents, encoder_hidden_states, encoder_hidden_states_mask,
            timestep, img_shapes, guidance,
        )
        msk, txt_msk, txt_mask_msk, temb_msk, rope_msk, attn_mask_msk = self._prepare_branch(
            self.transformer_mask, mask_latents, encoder_hidden_states, encoder_hidden_states_mask,
            timestep, img_shapes, guidance,
        )

        tan_sizes = [sample[0] for sample in img_shapes]
        for layer_idx, image_block in enumerate(base_img.transformer_blocks):
            if use_depth_mask and layer_idx in self.target_ids:
                tid = self.target_ids.index(layer_idx)
                txt_img, img, image_i2t_logits = self._run_block_maybe_checkpoint(
                    self.transformer_image, image_block, img, txt_img, txt_mask, temb_img, rope_img, attn_mask_img,
                    return_i2t_logits=True,
                )

                msk = self.featctrl_modules.D2M_tan_blocks[tid](
                    target=msk, timestep_emb=temb_msk, source=dep,
                    target_size=tan_sizes, source_size=tan_sizes,
                )
                txt_dep, dep = self._run_block_maybe_checkpoint(
                    self.transformer_depth, base_dep.transformer_blocks[tid], dep, txt_dep, txt_mask_dep, temb_dep, rope_dep, attn_mask_dep,
                    image_i2t_logits=image_i2t_logits,
                    score_guidance_gate=self.featctrl_modules.i2t_score_guidance_gates[tid, 0],
                )
                txt_msk, msk = self._run_block_maybe_checkpoint(
                    self.transformer_mask, base_msk.transformer_blocks[tid], msk, txt_msk, txt_mask_msk, temb_msk, rope_msk, attn_mask_msk,
                    image_i2t_logits=image_i2t_logits,
                    score_guidance_gate=self.featctrl_modules.i2t_score_guidance_gates[tid, 1],
                )
                dep = self.featctrl_modules.M2D_tan_blocks[tid](
                    target=dep, timestep_emb=temb_dep, source=msk,
                    target_size=tan_sizes, source_size=tan_sizes,
                )
                img = self.featctrl_modules.DM2I_joint_tan_blocks[tid](
                    target=img, timestep_emb=temb_img, source1=dep, source2=msk,
                    target_size=tan_sizes, source1_size=tan_sizes, source2_size=tan_sizes,
                )
            else:
                txt_img, img = self._run_block_maybe_checkpoint(
                    self.transformer_image, image_block, img, txt_img, txt_mask, temb_img, rope_img, attn_mask_img
                )

        return (
            self._finalize_branch(self.transformer_image, img, temb_img),
            self._finalize_branch(self.transformer_depth, dep, temb_dep),
            self._finalize_branch(self.transformer_mask, msk, temb_msk),
        )
