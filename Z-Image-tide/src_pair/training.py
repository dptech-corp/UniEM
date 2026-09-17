"""Training helpers for symmetric paired Z-Image flow matching."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pipeline.pair_transformer import PairZImageTransformer
from .pipeline.pair_lora import (
    inject_pair_lora,
    load_pair_lora_state_dict,
    pair_lora_config,
    pair_lora_state_dict,
)

DEFAULT_LORA_TARGET_MODULES: Tuple[str, ...] = (
    "to_q",
    "to_k",
    "to_v",
    "to_out.0",
    "w1",
    "w2",
    "w3",
)


def attach_pair_lora(
    transformer: nn.Module,
    rank: int = 64,
    alpha: Optional[float] = None,
    dropout: float = 0.0,
    target_modules: Sequence[str] = DEFAULT_LORA_TARGET_MODULES,
) -> nn.Module:
    """Attach explicit A/B LoRA deltas to one shared frozen transformer.

    Merge any pre-existing single-image fluorescence LoRA into ``transformer``
    before calling this function.  The returned object is the same transformer
    instance; only matched Linear children are replaced in place.
    """

    return inject_pair_lora(
        transformer,
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        target_modules=target_modules,
    )


def cast_trainable_parameters(
    modules: Sequence[nn.Module],
    dtype: torch.dtype = torch.float32,
) -> None:
    """Keep trainable LoRA/TAN parameters in fp32 for fp16 mixed precision."""

    for module in modules:
        for parameter in module.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.to(dtype=dtype)


def add_flow_noise(
    clean: torch.Tensor,
    noise: torch.Tensor,
    sigma: torch.Tensor,
) -> torch.Tensor:
    """Interpolate from clean latent at sigma=0 to noise at sigma=1."""

    sigma_view = sigma.view(-1, *([1] * (clean.ndim - 1)))
    return (1.0 - sigma_view) * clean + sigma_view * noise


def flow_velocity_target(
    clean: torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    """Z-Image's flow velocity sign convention used by existing training code."""

    return clean - noise


def pyramid_noise_like(
    tensor: torch.Tensor,
    discount: float = 0.9,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Multi-scale noise matching the existing Z-Image LoRA training option."""

    batch, channels, height, width = tensor.shape
    noise = torch.randn(
        tensor.shape,
        generator=generator,
        device=tensor.device,
        dtype=tensor.dtype,
    )
    for level in range(10):
        scale = 2.0 ** level
        level_height = max(1, int(height / scale))
        level_width = max(1, int(width / scale))
        level_noise = torch.randn(
            (batch, channels, level_height, level_width),
            generator=generator,
            device=tensor.device,
            dtype=tensor.dtype,
        )
        level_noise = F.interpolate(
            level_noise,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        noise = noise + level_noise * (discount**level)
        if level_height == 1 or level_width == 1:
            break
    return noise / noise.std().clamp(min=1e-6)


@torch.no_grad()
def vae_encode_batch(vae, pixels: torch.Tensor) -> torch.Tensor:
    """Encode normalized RGB pixels using the repository's Z-Image convention."""

    hidden_states = vae.encoder(pixels)
    if vae.quant_conv is not None:
        hidden_states = vae.quant_conv(hidden_states)
    mean, log_variance = torch.chunk(hidden_states, 2, dim=1)
    log_variance = torch.clamp(log_variance, -30.0, 20.0)
    latent = mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)
    scaling_factor = getattr(vae.config, "scaling_factor", 0.18215)
    shift_factor = getattr(vae.config, "shift_factor", None) or 0.0
    return (latent - shift_factor) * scaling_factor


@dataclass
class PairFlowMatchingOutput:
    """Outputs and losses from one paired flow-matching step."""

    loss: torch.Tensor
    loss_a: torch.Tensor
    loss_b: torch.Tensor
    prediction_a: torch.Tensor
    prediction_b: torch.Tensor
    target_a: torch.Tensor
    target_b: torch.Tensor
    sigma: torch.Tensor


def _sample_noise(
    latent: torch.Tensor,
    use_pyramid_noise: bool,
    generator: Optional[torch.Generator],
) -> torch.Tensor:
    if use_pyramid_noise:
        return pyramid_noise_like(latent, generator=generator)
    return torch.randn(
        latent.shape,
        generator=generator,
        device=latent.device,
        dtype=latent.dtype,
    )


def paired_flow_matching_loss(
    model: PairZImageTransformer,
    latents_a: torch.Tensor,
    latents_b: torch.Tensor,
    cap_feats: List[torch.Tensor],
    *,
    sigma: Optional[torch.Tensor] = None,
    noise_a: Optional[torch.Tensor] = None,
    noise_b: Optional[torch.Tensor] = None,
    loss_weights: Tuple[float, float] = (1.0, 1.0),
    noise_offset: float = 0.0,
    use_pyramid_noise: bool = False,
    generator: Optional[torch.Generator] = None,
    use_tan: bool = True,
    use_i2t_attention_sharing: bool = True,
) -> PairFlowMatchingOutput:
    """Compute the equal-status two-branch Z-Image training objective.

    A and B use the same ``sigma``/timestep and text condition, but sample
    independent noise by default.  No branch is detached: gradients flow in
    both directions through TAN.
    """

    if latents_a.shape != latents_b.shape:
        raise ValueError(
            "Paired latent tensors must have identical shape, got "
            f"A={tuple(latents_a.shape)}, B={tuple(latents_b.shape)}."
        )
    if latents_a.ndim != 4:
        raise ValueError(
            f"Expected [B,C,H,W] latents, got {tuple(latents_a.shape)}."
        )
    if len(cap_feats) != latents_a.shape[0]:
        raise ValueError("cap_feats must contain one tensor per pair.")

    batch_size = latents_a.shape[0]
    if sigma is None:
        sigma = torch.rand(
            batch_size,
            generator=generator,
            device=latents_a.device,
            dtype=torch.float32,
        )
    else:
        sigma = sigma.to(device=latents_a.device, dtype=torch.float32)
    if sigma.shape != (batch_size,):
        raise ValueError(
            f"sigma must have shape ({batch_size},), got {tuple(sigma.shape)}."
        )

    if noise_a is None:
        noise_a = _sample_noise(
            latents_a, use_pyramid_noise, generator
        )
    if noise_b is None:
        noise_b = _sample_noise(
            latents_b, use_pyramid_noise, generator
        )
    if noise_a.shape != latents_a.shape or noise_b.shape != latents_b.shape:
        raise ValueError("Supplied pair noise must match its latent shape.")

    if noise_offset:
        offset_shape = (batch_size, latents_a.shape[1], 1, 1)
        noise_a = noise_a + noise_offset * torch.randn(
            offset_shape,
            generator=generator,
            device=latents_a.device,
            dtype=latents_a.dtype,
        )
        noise_b = noise_b + noise_offset * torch.randn(
            offset_shape,
            generator=generator,
            device=latents_b.device,
            dtype=latents_b.dtype,
        )

    noisy_a = add_flow_noise(latents_a, noise_a, sigma)
    noisy_b = add_flow_noise(latents_b, noise_b, sigma)
    target_a = flow_velocity_target(latents_a, noise_a)
    target_b = flow_velocity_target(latents_b, noise_b)

    prediction_a_list, prediction_b_list = model(
        x_a=list(noisy_a.unsqueeze(2).unbind(0)),
        x_b=list(noisy_b.unsqueeze(2).unbind(0)),
        t=1.0 - sigma,
        cap_feats=cap_feats,
        use_tan=use_tan,
        use_i2t_attention_sharing=use_i2t_attention_sharing,
    )
    prediction_a = torch.stack(
        [prediction.squeeze(1) for prediction in prediction_a_list],
        dim=0,
    ).float()
    prediction_b = torch.stack(
        [prediction.squeeze(1) for prediction in prediction_b_list],
        dim=0,
    ).float()

    loss_a = F.mse_loss(prediction_a, target_a.float())
    loss_b = F.mse_loss(prediction_b, target_b.float())
    loss = loss_weights[0] * loss_a + loss_weights[1] * loss_b
    return PairFlowMatchingOutput(
        loss=loss,
        loss_a=loss_a,
        loss_b=loss_b,
        prediction_a=prediction_a,
        prediction_b=prediction_b,
        target_a=target_a,
        target_b=target_b,
        sigma=sigma,
    )


def save_pair_adapters(
    model: PairZImageTransformer,
    output_directory: str,
) -> None:
    """Save A/B LoRAs and pair TANs without duplicating frozen base weights."""

    os.makedirs(output_directory, exist_ok=True)
    for directory_name, branch in (
        ("transformer_a_lora", "a"),
        ("transformer_b_lora", "b"),
    ):
        adapter_directory = os.path.join(
            output_directory, directory_name
        )
        os.makedirs(adapter_directory, exist_ok=True)
        torch.save(
            pair_lora_state_dict(model.transformer, branch),
            os.path.join(adapter_directory, "lora_weights.pth"),
        )
    with open(
        os.path.join(output_directory, "pair_lora_config.json"),
        "w",
        encoding="utf-8",
    ) as config_file:
        json.dump(
            pair_lora_config(model.transformer),
            config_file,
            ensure_ascii=False,
            indent=2,
        )
    model.pair_tans.save_pretrained(
        os.path.join(output_directory, "pair_tans")
    )


def load_pair_adapters(
    model: PairZImageTransformer,
    input_directory: str,
) -> None:
    """Load A/B LoRAs and TANs into an already assembled pair model."""

    config_path = os.path.join(input_directory, "pair_lora_config.json")
    if os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as config_file:
            saved_config = json.load(config_file)
        current_config = pair_lora_config(model.transformer)
        for key in ("rank", "alpha", "target_modules", "matched_modules"):
            if saved_config.get(key) != current_config.get(key):
                raise ValueError(
                    f"Pair LoRA config mismatch for {key}: "
                    f"checkpoint={saved_config.get(key)!r}, "
                    f"model={current_config.get(key)!r}."
                )

    for directory_name, branch in (
        ("transformer_a_lora", "a"),
        ("transformer_b_lora", "b"),
    ):
        weight_path = os.path.join(
            input_directory,
            directory_name,
            "lora_weights.pth",
        )
        state_dict = torch.load(
            weight_path,
            map_location="cpu",
            weights_only=True,
        )
        load_pair_lora_state_dict(
            model.transformer,
            branch,
            state_dict,
        )

    tan_state_dict = torch.load(
        os.path.join(input_directory, "pair_tans", "pair_tans.pth"),
        map_location="cpu",
        weights_only=True,
    )
    incompatible = model.pair_tans.load_state_dict(
        tan_state_dict,
        strict=False,
    )
    allowed_missing = {"i2t_score_guidance_gates"}
    unexpected_missing = set(incompatible.missing_keys) - allowed_missing
    if unexpected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Incompatible PairTAN checkpoint: "
            f"missing={sorted(unexpected_missing)}, "
            f"unexpected={sorted(incompatible.unexpected_keys)}."
        )


def register_pair_save_load_hooks(accelerator, model) -> None:
    """Register compact Accelerate checkpoint hooks for a pair model."""

    def save_model_hook(models, weights, output_directory):
        if accelerator.is_main_process:
            unwrapped = accelerator.unwrap_model(model)
            save_pair_adapters(unwrapped, output_directory)
        weights.clear()

    def load_model_hook(models, input_directory):
        unwrapped = accelerator.unwrap_model(model)
        load_pair_adapters(unwrapped, input_directory)
        models.clear()

    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)


__all__ = [
    "DEFAULT_LORA_TARGET_MODULES",
    "PairFlowMatchingOutput",
    "add_flow_noise",
    "attach_pair_lora",
    "cast_trainable_parameters",
    "flow_velocity_target",
    "load_pair_adapters",
    "paired_flow_matching_loss",
    "pyramid_noise_like",
    "register_pair_save_load_hooks",
    "save_pair_adapters",
    "vae_encode_batch",
]
