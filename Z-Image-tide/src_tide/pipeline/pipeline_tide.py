"""TIDEPipeline for Z-Image: three-branch joint generation (image + depth + mask).

Adapted from Z-Image's generate() in src/zimage/pipeline.py.
Key changes:
  - Uses TIDETransformerModel instead of ZImageTransformer2DModel.
  - Maintains three independent sets of latents and schedulers.
  - Returns (image_pil, depth_pil, mask_pil) as output.

Reference:
  - Z-Image: src/zimage/pipeline.py
  - TIDE:    TIDE/tide/pipeline/pipeline_tide.py
"""

import copy
import inspect
import os
import sys
from typing import List, Optional, Union

import torch

_ZIMAGE_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if _ZIMAGE_SRC not in sys.path:
    sys.path.insert(0, _ZIMAGE_SRC)

from config import (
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
from zimage.pipeline import calculate_shift, retrieve_timesteps

from .tide_transformer import TIDETransformerModel


def _encode_prompt(
    tokenizer,
    text_encoder,
    prompts: List[str],
    max_sequence_length: int,
    device: torch.device,
) -> List[torch.Tensor]:
    """Encode prompts using Z-Image's chat_template convention.

    Returns a list of (L_i, cap_dim) tensors (valid tokens only, no padding).
    """
    formatted = []
    for p in prompts:
        messages = [{"role": "user", "content": p}]
        formatted.append(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        )

    inputs = tokenizer(
        formatted,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = inputs.input_ids.to(device)
    attn_mask = inputs.attention_mask.to(device).bool()

    embeds = text_encoder(
        input_ids=input_ids,
        attention_mask=attn_mask,
        output_hidden_states=True,
    ).hidden_states[-2]

    return [embeds[i][attn_mask[i]] for i in range(len(embeds))]


def _latents_to_pil(latents: torch.Tensor, vae) -> List:
    """Decode latents to PIL images.

    Matches zimage.pipeline.generate()'s decode convention:
      - cast latents to vae.dtype before the VAE forward,
      - apply `shift_factor` with an explicit None-guard (some diffusers VAEs
        carry `shift_factor=None` in config, in which case `latents + None`
        would throw a TypeError).

    Args:
        latents: (B, C, H_lat, W_lat) float tensor.
    """
    from PIL import Image

    sf = vae.config.scaling_factor if hasattr(vae, "config") else 0.18215
    shift = getattr(getattr(vae, "config", None), "shift_factor", 0.0) or 0.0

    vae_dtype = getattr(vae, "dtype", latents.dtype)
    latents = latents.to(vae_dtype)
    latents = (latents / sf) + shift
    images = vae.decode(latents).sample  # (B, 3, H, W) in [-1, 1]
    images = (images.clamp(-1, 1) + 1) / 2  # -> [0, 1]
    images = (images * 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(img) for img in images]


@torch.no_grad()
def generate_tide(
    tide_transformer: TIDETransformerModel,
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
    use_depth_mask: bool = True,
    output_type: str = "pil",
    sequential_cfg: bool = False,
    offload_text_encoder: bool = False,
    precomputed_cap_feats: Optional[List[torch.Tensor]] = None,
    precomputed_neg_cap_feats: Optional[List[torch.Tensor]] = None,
) -> dict:
    """Three-branch generation: image + depth + mask.

    Args:
        tide_transformer: TIDETransformerModel (all three branches).
        vae: VAE for encoding/decoding latents.
        text_encoder, tokenizer: Z-Image text encoding (Qwen / T5 family).
        scheduler: FlowMatchEulerDiscreteScheduler (will be deepcopied x3).
        prompt: text prompt(s).
        use_depth_mask: if False, only image branch runs (depth/mask ignored).
        output_type: "pil" or "latent".

    Returns:
        dict with keys "image", "depth", "mask" – each a List[PIL.Image]
        (or List[Tensor] if output_type="latent").
    """
    device = next(tide_transformer.parameters()).device
    dtype = next(tide_transformer.parameters()).dtype

    if hasattr(vae, "config") and hasattr(vae.config, "block_out_channels"):
        vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)
    else:
        vae_scale_factor = 8
    vae_scale = vae_scale_factor * 2

    if height % vae_scale != 0 or width % vae_scale != 0:
        raise ValueError(f"Height and width must be divisible by {vae_scale}.")

    if isinstance(prompt, str):
        prompt = [prompt]
    batch_size = len(prompt)

    do_cfg = guidance_scale > 1.0

    # ---- Encode text (or use pre-computed) ----
    if precomputed_cap_feats is not None:
        cap_feats = [c.to(device) for c in precomputed_cap_feats]
        neg_cap_feats = []
        if do_cfg and precomputed_neg_cap_feats is not None:
            neg_cap_feats = [c.to(device) for c in precomputed_neg_cap_feats]
        elif do_cfg:
            raise ValueError("precomputed_neg_cap_feats required when guidance_scale > 1")
    else:
        if offload_text_encoder:
            te_device = next(text_encoder.parameters()).device
            if str(te_device) == "cpu":
                text_encoder.to(device)

        cap_feats = _encode_prompt(tokenizer, text_encoder, prompt, max_sequence_length, device)

        neg_cap_feats = []
        if do_cfg:
            neg_prompt = negative_prompt or [""] * batch_size
            if isinstance(neg_prompt, str):
                neg_prompt = [neg_prompt] * batch_size
            neg_cap_feats = _encode_prompt(tokenizer, text_encoder, neg_prompt, max_sequence_length, device)

        if offload_text_encoder:
            text_encoder.to("cpu")
            torch.cuda.empty_cache()

    # Replicate for num_images_per_prompt
    if num_images_per_prompt > 1:
        cap_feats = [c for c in cap_feats for _ in range(num_images_per_prompt)]
        if do_cfg:
            neg_cap_feats = [c for c in neg_cap_feats for _ in range(num_images_per_prompt)]

    actual_batch = batch_size * num_images_per_prompt

    # ---- Initialize latents for all three branches ----
    height_latent = 2 * (height // vae_scale)
    width_latent = 2 * (width // vae_scale)
    latent_shape = (actual_batch, tide_transformer.in_channels, height_latent, width_latent)

    image_latents = torch.randn(latent_shape, generator=generator, device=device, dtype=torch.float32)
    depth_latents = torch.randn(latent_shape, generator=generator, device=device, dtype=torch.float32)
    mask_latents = torch.randn(latent_shape, generator=generator, device=device, dtype=torch.float32)

    # ---- Three independent schedulers ----
    # NOTE: avoid copy.deepcopy(scheduler). Some scheduler configs use objects
    # with custom __getattr__ that silently return None for dunder lookups
    # (e.g. __deepcopy__), which breaks copy.deepcopy. Reconstruct instead.
    def _clone_scheduler(sched):
        try:
            cfg = getattr(sched, "config", None)
            if cfg is not None:
                cfg_dict = getattr(cfg, "__dict__", None)
                if cfg_dict is None and hasattr(cfg, "to_dict"):
                    cfg_dict = dict(cfg.to_dict())
                if cfg_dict is not None:
                    return type(sched)(**cfg_dict)
        except Exception:
            pass
        return copy.deepcopy(sched)

    image_scheduler = _clone_scheduler(scheduler)
    depth_scheduler = _clone_scheduler(scheduler)
    mask_scheduler = _clone_scheduler(scheduler)

    image_seq_len = (height_latent // 2) * (width_latent // 2)
    mu = calculate_shift(
        image_seq_len,
        scheduler.config.get("base_image_seq_len", BASE_IMAGE_SEQ_LEN),
        scheduler.config.get("max_image_seq_len", MAX_IMAGE_SEQ_LEN),
        scheduler.config.get("base_shift", BASE_SHIFT),
        scheduler.config.get("max_shift", MAX_SHIFT),
    )

    for sched in (image_scheduler, depth_scheduler, mask_scheduler):
        sched.sigma_min = 0.0
        sched.set_timesteps(num_inference_steps, device=device, mu=mu)

    timesteps = image_scheduler.timesteps

    # ---- Denoising loop ----
    try:
        from tqdm import tqdm
        _iter = tqdm(enumerate(timesteps), total=len(timesteps), desc="TIDE Denoising")
    except ImportError:
        _iter = enumerate(timesteps)

    for i, t in _iter:
        if t == 0 and i == len(timesteps) - 1:
            continue

        timestep = t.expand(actual_batch)
        t_norm_scalar = ((1000 - timestep[0].item()) / 1000)
        t_norm = (1000 - timestep) / 1000  # normalized [0,1] for transformer

        current_guidance_scale = guidance_scale
        if do_cfg and cfg_truncation is not None and float(cfg_truncation) <= 1:
            if t_norm_scalar > cfg_truncation:
                current_guidance_scale = 0.0
        apply_cfg = do_cfg and current_guidance_scale > 0

        def _to_list(latent: torch.Tensor) -> List[torch.Tensor]:
            """(B, C, H, W) -> List[(C, 1, H, W)]"""
            return list(latent.to(dtype).unsqueeze(2).unbind(dim=0))

        def _stack(pred_list):
            return torch.stack([p.squeeze(1) for p in pred_list], dim=0)

        def _cfg_combine(pos, neg):
            if cfg_normalization:
                pos_norm = pos.norm(p=2, dim=list(range(1, pos.ndim)), keepdim=True)
                raw = pos + current_guidance_scale * (pos - neg)
                raw_norm = raw.norm(p=2, dim=list(range(1, raw.ndim)), keepdim=True)
                return raw * (pos_norm / raw_norm.clamp(min=1e-6))
            return pos + current_guidance_scale * (pos - neg)

        if apply_cfg and sequential_cfg:
            pos_img, pos_dep, pos_msk = tide_transformer(
                x_image=_to_list(image_latents),
                x_depth=_to_list(depth_latents),
                x_mask=_to_list(mask_latents),
                t=t_norm, cap_feats=cap_feats, use_depth_mask=use_depth_mask,
            )
            image_pos = _stack(pos_img).float()
            depth_pos = _stack(pos_dep).float()
            mask_pos  = _stack(pos_msk).float()
            del pos_img, pos_dep, pos_msk

            neg_img, neg_dep, neg_msk = tide_transformer(
                x_image=_to_list(image_latents),
                x_depth=_to_list(depth_latents),
                x_mask=_to_list(mask_latents),
                t=t_norm, cap_feats=neg_cap_feats, use_depth_mask=use_depth_mask,
            )
            image_neg = _stack(neg_img).float()
            depth_neg = _stack(neg_dep).float()
            mask_neg  = _stack(neg_msk).float()
            del neg_img, neg_dep, neg_msk

            image_pred = _cfg_combine(image_pos, image_neg)
            depth_pred = _cfg_combine(depth_pos, depth_neg)
            mask_pred  = _cfg_combine(mask_pos, mask_neg)
            del image_pos, image_neg, depth_pos, depth_neg, mask_pos, mask_neg

        elif apply_cfg:
            img_in  = _to_list(image_latents.repeat(2, 1, 1, 1))
            dep_in  = _to_list(depth_latents.repeat(2, 1, 1, 1))
            msk_in  = _to_list(mask_latents.repeat(2, 1, 1, 1))
            cap_in  = cap_feats + neg_cap_feats
            t_in    = t_norm.repeat(2)

            image_pred_list, depth_pred_list, mask_pred_list = tide_transformer(
                x_image=img_in, x_depth=dep_in, x_mask=msk_in,
                t=t_in, cap_feats=cap_in, use_depth_mask=use_depth_mask,
            )
            image_pred = _stack(image_pred_list).float()
            depth_pred = _stack(depth_pred_list).float()
            mask_pred  = _stack(mask_pred_list).float()

            image_pred = _cfg_combine(image_pred[:actual_batch], image_pred[actual_batch:])
            depth_pred = _cfg_combine(depth_pred[:actual_batch], depth_pred[actual_batch:])
            mask_pred  = _cfg_combine(mask_pred[:actual_batch], mask_pred[actual_batch:])

        else:
            image_pred_list, depth_pred_list, mask_pred_list = tide_transformer(
                x_image=_to_list(image_latents),
                x_depth=_to_list(depth_latents),
                x_mask=_to_list(mask_latents),
                t=t_norm, cap_feats=cap_feats, use_depth_mask=use_depth_mask,
            )
            image_pred = _stack(image_pred_list).float()
            depth_pred = _stack(depth_pred_list).float()
            mask_pred  = _stack(mask_pred_list).float()

        # Negate to match Z-Image's sign convention (pipeline negates before scheduler.step)
        image_latents = image_scheduler.step(-image_pred, t, image_latents, return_dict=False)[0]
        depth_latents = depth_scheduler.step(-depth_pred, t, depth_latents, return_dict=False)[0]
        mask_latents  = mask_scheduler.step(-mask_pred,  t, mask_latents,  return_dict=False)[0]

    # ---- Decode ----
    if output_type == "latent":
        return {"image": image_latents, "depth": depth_latents, "mask": mask_latents}

    image_pil = _latents_to_pil(image_latents, vae)
    depth_pil = _latents_to_pil(depth_latents, vae)
    mask_pil  = _latents_to_pil(mask_latents,  vae)

    return {"image": image_pil, "depth": depth_pil, "mask": mask_pil}
