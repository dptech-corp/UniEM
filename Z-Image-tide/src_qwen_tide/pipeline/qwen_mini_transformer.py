"""Mini Qwen-Image transformer branch for Qwen-TIDE."""

import copy
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_qwenimage import (
    QwenImageTransformer2DModel,
    compute_text_seq_len_from_mask,
)


class QwenMiniTransformer(nn.Module):
    """A shallow Qwen-Image transformer initialized from selected full blocks."""

    def __init__(
        self,
        img_in: nn.Module,
        txt_norm: nn.Module,
        txt_in: nn.Module,
        time_text_embed: nn.Module,
        pos_embed: nn.Module,
        transformer_blocks: nn.ModuleList,
        norm_out: nn.Module,
        proj_out: nn.Module,
        inner_dim: int,
        in_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.img_in = img_in
        self.txt_norm = txt_norm
        self.txt_in = txt_in
        self.time_text_embed = time_text_embed
        self.pos_embed = pos_embed
        self.transformer_blocks = transformer_blocks
        self.norm_out = norm_out
        self.proj_out = proj_out
        self.inner_dim = inner_dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.gradient_checkpointing = False
        self.zero_cond_t = False

    @contextmanager
    def cache_context(self, name: str):
        """Match the diffusers transformer cache API without enabling caching."""
        yield

    @classmethod
    def from_full_model(cls, full_model: QwenImageTransformer2DModel, target_layer_ids: list[int]):
        return cls(
            img_in=copy.deepcopy(full_model.img_in),
            txt_norm=copy.deepcopy(full_model.txt_norm),
            txt_in=copy.deepcopy(full_model.txt_in),
            time_text_embed=copy.deepcopy(full_model.time_text_embed),
            pos_embed=copy.deepcopy(full_model.pos_embed),
            transformer_blocks=nn.ModuleList([
                copy.deepcopy(full_model.transformer_blocks[i]) for i in target_layer_ids
            ]),
            norm_out=copy.deepcopy(full_model.norm_out),
            proj_out=copy.deepcopy(full_model.proj_out),
            inner_dim=full_model.inner_dim,
            in_channels=full_model.config.in_channels,
            out_channels=full_model.out_channels,
        )

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
        img_shapes: list[tuple[int, int, int]] | None = None,
        guidance: torch.Tensor | None = None,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
    ):
        hidden_states = self.img_in(hidden_states)
        timestep = timestep.to(hidden_states.dtype)
        encoder_hidden_states = self.txt_norm(encoder_hidden_states)
        encoder_hidden_states = self.txt_in(encoder_hidden_states)
        text_seq_len, _, encoder_hidden_states_mask = compute_text_seq_len_from_mask(
            encoder_hidden_states, encoder_hidden_states_mask
        )

        if guidance is not None:
            guidance = guidance.to(hidden_states.dtype) * 1000
        temb = (
            self.time_text_embed(timestep, hidden_states)
            if guidance is None
            else self.time_text_embed(timestep, guidance, hidden_states)
        )
        image_rotary_emb = self.pos_embed(img_shapes, max_txt_seq_len=text_seq_len, device=hidden_states.device)

        block_attention_kwargs = attention_kwargs.copy() if attention_kwargs is not None else {}
        if encoder_hidden_states_mask is not None:
            batch_size, image_seq_len = hidden_states.shape[:2]
            image_mask = torch.ones((batch_size, image_seq_len), dtype=torch.bool, device=hidden_states.device)
            block_attention_kwargs["attention_mask"] = torch.cat([encoder_hidden_states_mask, image_mask], dim=1)

        for block in self.transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=None,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=block_attention_kwargs,
                modulate_index=None,
            )

        hidden_states = self.norm_out(hidden_states, temb)
        output = self.proj_out(hidden_states)
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)
