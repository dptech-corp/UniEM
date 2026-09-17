"""Joint sampling for the symmetric two-branch Z-Image model."""

from __future__ import annotations

import copy
import os
import sys
from typing import List, Optional, Union

import torch

_ZIMAGE_SRC = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "src")
)
if _ZIMAGE_SRC not in sys.path:
    sys.path.insert(0, _ZIMAGE_SRC)

from config import (  # noqa: E402
    BASE_IMAGE_SEQ_LEN,
    BASE_SHIFT,
    DEFAULT_CFG_TRUNCATION,
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_HEIGHT,
    DEFAULT_INFERENCE_STEPS,
    DEFAULT_MAX_SEQUENCE_LENGTH,
    DEFAULT_WIDTH,
    MAX_IMAGE_SEQ_LEN,
    MAX_SHIFT,
)
from zimage.pipeline import calculate_shift  # noqa: E402

from .pair_transformer import PairZImageTransformer


def _encode_prompt(
    tokenizer,
    text_encoder,
    prompts: List[str],
    max_sequence_length: int,
    device: torch.device,
) -> List[torch.Tensor]:
    formatted_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        for prompt in prompts
    ]
    inputs = tokenizer(
        formatted_prompts,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = inputs.input_ids.to(device)
    attention_mask = inputs.attention_mask.to(device).bool()
    embeddings = text_encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
    ).hidden_states[-2]
    return [
        embeddings[index][attention_mask[index]]
        for index in range(len(embeddings))
    ]


def _decode_latents(latents: torch.Tensor, vae) -> List:
    from PIL import Image

    shift_factor = getattr(vae.config, "shift_factor", 0.0) or 0.0
    decoded = vae.decode(
        (latents.to(vae.dtype) / vae.config.scaling_factor) + shift_factor,
        return_dict=False,
    )[0]
    decoded = (decoded / 2 + 0.5).clamp(0, 1)
    decoded = (
        decoded.cpu().permute(0, 2, 3, 1).float().numpy() * 255
    ).round().astype("uint8")
    return [Image.fromarray(image) for image in decoded]


def _clone_scheduler(scheduler):
    """Reconstruct scheduler from config, falling back to deepcopy."""

    config = getattr(scheduler, "config", None)
    if config is not None:
        try:
            if hasattr(config, "to_dict"):
                return type(scheduler)(**dict(config.to_dict()))
            if hasattr(config, "__dict__"):
                return type(scheduler)(**dict(config.__dict__))
        except Exception:
            pass
    return copy.deepcopy(scheduler)


def _config_get(config, key: str, default):
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def _stack_predictions(
    predictions: List[torch.Tensor],
) -> torch.Tensor:
    return torch.stack(
        [prediction.squeeze(1) for prediction in predictions],
        dim=0,
    ).float()


@torch.no_grad()
def generate_pair(
    pair_transformer: PairZImageTransformer,
    vae,
    text_encoder,
    tokenizer,
    scheduler,
    prompt: Union[str, List[str]],
    height: int = DEFAULT_HEIGHT,
    width: int = DEFAULT_WIDTH,
    num_inference_steps: int = DEFAULT_INFERENCE_STEPS,
    guidance_scale: float = DEFAULT_GUIDANCE_SCALE,
    negative_prompt: Optional[Union[str, List[str]]] = None,
    num_images_per_prompt: int = 1,
    generator: Optional[torch.Generator] = None,
    cfg_truncation: float = DEFAULT_CFG_TRUNCATION,
    cfg_normalization: bool = False,
    max_sequence_length: int = DEFAULT_MAX_SEQUENCE_LENGTH,
    output_type: str = "pil",
    sequential_cfg: bool = True,
    use_tan: bool = True,
    use_i2t_attention_sharing: bool = True,
    share_initial_noise: bool = False,
    latents_a: Optional[torch.Tensor] = None,
    latents_b: Optional[torch.Tensor] = None,
    precomputed_cap_feats: Optional[List[torch.Tensor]] = None,
    precomputed_neg_cap_feats: Optional[List[torch.Tensor]] = None,
) -> dict:
    """Generate two paired RGB outputs through a joint denoising trajectory.

    Initial branch noise is independent by default, matching paired training.
    Set ``share_initial_noise=True`` for an ablation where both branches start
    from the same noise. Explicit ``latents_a`` and ``latents_b`` take
    precedence and allow fully controlled starts.
    """

    if output_type not in {"pil", "latent"}:
        raise ValueError("output_type must be 'pil' or 'latent'.")
    if (latents_a is None) != (latents_b is None):
        raise ValueError(
            "Provide both latents_a and latents_b, or provide neither."
        )

    device = next(pair_transformer.parameters()).device
    dtype = next(pair_transformer.parameters()).dtype
    if hasattr(vae, "config") and hasattr(vae.config, "block_out_channels"):
        vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
    else:
        vae_scale_factor = 8
    vae_scale = vae_scale_factor * 2
    if height % vae_scale != 0 or width % vae_scale != 0:
        raise ValueError(
            f"Height and width must be divisible by {vae_scale}."
        )

    prompts = [prompt] if isinstance(prompt, str) else list(prompt)
    batch_size = len(prompts)
    do_cfg = guidance_scale > 1.0

    if precomputed_cap_feats is None:
        cap_feats = _encode_prompt(
            tokenizer,
            text_encoder,
            prompts,
            max_sequence_length,
            device,
        )
    else:
        cap_feats = [
            embedding.to(device=device) for embedding in precomputed_cap_feats
        ]

    neg_cap_feats: List[torch.Tensor] = []
    if do_cfg:
        if precomputed_neg_cap_feats is not None:
            neg_cap_feats = [
                embedding.to(device=device)
                for embedding in precomputed_neg_cap_feats
            ]
        else:
            if negative_prompt is None:
                negative_prompts = [""] * batch_size
            elif isinstance(negative_prompt, str):
                negative_prompts = [negative_prompt] * batch_size
            else:
                negative_prompts = list(negative_prompt)
            if len(negative_prompts) != batch_size:
                raise ValueError(
                    "negative_prompt batch size must match prompt batch size."
                )
            neg_cap_feats = _encode_prompt(
                tokenizer,
                text_encoder,
                negative_prompts,
                max_sequence_length,
                device,
            )

    if len(cap_feats) != batch_size:
        raise ValueError(
            "precomputed_cap_feats batch size must match prompt batch size."
        )
    if do_cfg and len(neg_cap_feats) != batch_size:
        raise ValueError(
            "precomputed_neg_cap_feats batch size must match prompts."
        )
    if num_images_per_prompt > 1:
        cap_feats = [
            embedding
            for embedding in cap_feats
            for _ in range(num_images_per_prompt)
        ]
        if do_cfg:
            neg_cap_feats = [
                embedding
                for embedding in neg_cap_feats
                for _ in range(num_images_per_prompt)
            ]

    actual_batch_size = batch_size * num_images_per_prompt
    latent_height = 2 * (height // vae_scale)
    latent_width = 2 * (width // vae_scale)
    latent_shape = (
        actual_batch_size,
        pair_transformer.in_channels,
        latent_height,
        latent_width,
    )
    if latents_a is None:
        latents_a = torch.randn(
            latent_shape,
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        if share_initial_noise:
            latents_b = latents_a.clone()
        else:
            latents_b = torch.randn(
                latent_shape,
                generator=generator,
                device=device,
                dtype=torch.float32,
            )
    else:
        if tuple(latents_a.shape) != latent_shape:
            raise ValueError(
                f"latents_a has {tuple(latents_a.shape)}, expected {latent_shape}."
            )
        if tuple(latents_b.shape) != latent_shape:
            raise ValueError(
                f"latents_b has {tuple(latents_b.shape)}, expected {latent_shape}."
            )
        latents_a = latents_a.to(device=device, dtype=torch.float32)
        latents_b = latents_b.to(device=device, dtype=torch.float32)

    scheduler_a = _clone_scheduler(scheduler)
    scheduler_b = _clone_scheduler(scheduler)
    image_sequence_length = (latent_height // 2) * (latent_width // 2)
    mu = calculate_shift(
        image_sequence_length,
        _config_get(
            scheduler.config, "base_image_seq_len", BASE_IMAGE_SEQ_LEN
        ),
        _config_get(
            scheduler.config, "max_image_seq_len", MAX_IMAGE_SEQ_LEN
        ),
        _config_get(scheduler.config, "base_shift", BASE_SHIFT),
        _config_get(scheduler.config, "max_shift", MAX_SHIFT),
    )
    for branch_scheduler in (scheduler_a, scheduler_b):
        branch_scheduler.sigma_min = 0.0
        branch_scheduler.set_timesteps(
            num_inference_steps,
            device=device,
            mu=mu,
        )

    def to_list(latents: torch.Tensor) -> List[torch.Tensor]:
        return list(latents.to(dtype=dtype).unsqueeze(2).unbind(dim=0))

    def cfg_combine(
        positive: torch.Tensor,
        negative: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        guided = positive + scale * (positive - negative)
        if cfg_normalization:
            positive_norm = positive.norm(
                p=2,
                dim=tuple(range(1, positive.ndim)),
                keepdim=True,
            )
            guided_norm = guided.norm(
                p=2,
                dim=tuple(range(1, guided.ndim)),
                keepdim=True,
            )
            guided = guided * (
                positive_norm / guided_norm.clamp(min=1e-6)
            )
        return guided

    timesteps = scheduler_a.timesteps
    try:
        from tqdm import tqdm

        step_iterator = tqdm(timesteps, desc="Pair denoising")
    except ImportError:
        step_iterator = timesteps

    for step_index, timestep_value in enumerate(step_iterator):
        if (
            float(timestep_value) == 0.0
            and step_index == len(timesteps) - 1
        ):
            continue
        scheduler_timestep = timestep_value.expand(actual_batch_size)
        normalized_timestep = (1000 - scheduler_timestep) / 1000
        normalized_scalar = float(normalized_timestep[0])

        current_guidance = guidance_scale
        if (
            do_cfg
            and cfg_truncation is not None
            and float(cfg_truncation) <= 1.0
            and normalized_scalar > float(cfg_truncation)
        ):
            current_guidance = 0.0
        apply_cfg = do_cfg and current_guidance > 0.0

        if apply_cfg and sequential_cfg:
            positive_a, positive_b = pair_transformer(
                x_a=to_list(latents_a),
                x_b=to_list(latents_b),
                t=normalized_timestep,
                cap_feats=cap_feats,
                use_tan=use_tan,
                use_i2t_attention_sharing=use_i2t_attention_sharing,
            )
            negative_a, negative_b = pair_transformer(
                x_a=to_list(latents_a),
                x_b=to_list(latents_b),
                t=normalized_timestep,
                cap_feats=neg_cap_feats,
                use_tan=use_tan,
                use_i2t_attention_sharing=use_i2t_attention_sharing,
            )
            prediction_a = cfg_combine(
                _stack_predictions(positive_a),
                _stack_predictions(negative_a),
                current_guidance,
            )
            prediction_b = cfg_combine(
                _stack_predictions(positive_b),
                _stack_predictions(negative_b),
                current_guidance,
            )
        elif apply_cfg:
            pair_a = latents_a.repeat(2, 1, 1, 1)
            pair_b = latents_b.repeat(2, 1, 1, 1)
            predictions_a, predictions_b = pair_transformer(
                x_a=to_list(pair_a),
                x_b=to_list(pair_b),
                t=normalized_timestep.repeat(2),
                cap_feats=cap_feats + neg_cap_feats,
                use_tan=use_tan,
                use_i2t_attention_sharing=use_i2t_attention_sharing,
            )
            predictions_a = _stack_predictions(predictions_a)
            predictions_b = _stack_predictions(predictions_b)
            prediction_a = cfg_combine(
                predictions_a[:actual_batch_size],
                predictions_a[actual_batch_size:],
                current_guidance,
            )
            prediction_b = cfg_combine(
                predictions_b[:actual_batch_size],
                predictions_b[actual_batch_size:],
                current_guidance,
            )
        else:
            predictions_a, predictions_b = pair_transformer(
                x_a=to_list(latents_a),
                x_b=to_list(latents_b),
                t=normalized_timestep,
                cap_feats=cap_feats,
                use_tan=use_tan,
                use_i2t_attention_sharing=use_i2t_attention_sharing,
            )
            prediction_a = _stack_predictions(predictions_a)
            prediction_b = _stack_predictions(predictions_b)

        latents_a = scheduler_a.step(
            -prediction_a,
            timestep_value,
            latents_a,
            return_dict=False,
        )[0]
        latents_b = scheduler_b.step(
            -prediction_b,
            timestep_value,
            latents_b,
            return_dict=False,
        )[0]

    if output_type == "latent":
        return {"branch_a": latents_a, "branch_b": latents_b}
    return {
        "branch_a": _decode_latents(latents_a, vae),
        "branch_b": _decode_latents(latents_b, vae),
    }


__all__ = ["generate_pair"]
