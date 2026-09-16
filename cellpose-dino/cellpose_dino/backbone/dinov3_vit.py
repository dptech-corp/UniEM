from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from transformers import AutoModel


DINOV3_VARIANTS = {
    "vits": {
        "hidden_size": 384,
        "num_hidden_layers": 12,
        "num_attention_heads": 6,
        "default_pretrained": "facebook/dinov3-vits16-pretrain-lvd1689m",
    },
    "vitb": {
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "default_pretrained": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    },
    "vitl": {
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "default_pretrained": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    },
    "vith": {
        "hidden_size": 1280,
        "num_hidden_layers": 32,
        "num_attention_heads": 20,
        "default_pretrained": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
    },
}


@dataclass
class DINOv3BackboneConfig:
    variant: str = "vitb"
    pretrained_path: Optional[str] = None
    image_size: int = 1024
    # Output stride of the adapted DINO patch projection. DINOv3 checkpoints
    # use a 16x16 kernel; stride=8 keeps that kernel and makes patches overlap.
    patch_size: int = 16
    rdrop: float = 0.4
    freeze: bool = False
    model_kwargs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.variant not in DINOV3_VARIANTS:
            raise ValueError(
                f"Unknown variant '{self.variant}', expected one of {list(DINOV3_VARIANTS)}"
            )
        if self.patch_size not in (8, 16):
            raise ValueError("patch_size must be 8 or 16 for Cellpose-DINO")
        if self.image_size % self.patch_size != 0:
            raise ValueError(
                f"image_size={self.image_size} must be divisible by patch_size={self.patch_size}"
            )
        if not 0.0 <= self.rdrop <= 1.0:
            raise ValueError(f"rdrop must be in [0, 1], got {self.rdrop}")


class DINOv3Backbone(nn.Module):
    """DINOv3 ViT encoder adapted for a Cellpose-SAM-style readout.

    The pretrained 16x16 convolution kernel is preserved. patch_size is
    the output stride: 16 gives non-overlapping patches, while 8 uses stride 8
    and padding 4, matching the official CPDINO adaptation.
    """

    def __init__(self, config: DINOv3BackboneConfig):
        super().__init__()
        self.config = config
        variant_meta = DINOV3_VARIANTS[config.variant]
        source = config.pretrained_path or variant_meta["default_pretrained"]

        # Do not override patch_size while loading. Doing so would change the
        # pretrained convolution shape and make checkpoint loading fail.
        self.encoder = AutoModel.from_pretrained(source, **config.model_kwargs)
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.hidden_size = int(self.encoder.config.hidden_size)
        self.num_hidden_layers = int(self.encoder.config.num_hidden_layers)
        self.num_register_tokens = int(
            getattr(self.encoder.config, "num_register_tokens", 0)
        )

        # DINOv3's mask token is used only by masked-image pretraining. Our
        # dense Cellpose forward never passes bool_masked_pos, so leaving it
        # trainable produces a permanently unused parameter and makes DDP
        # fail on the second iteration when find_unused_parameters is false.
        embeddings = getattr(self.encoder, "embeddings", None)
        mask_token = getattr(embeddings, "mask_token", None)
        if isinstance(mask_token, nn.Parameter):
            mask_token.requires_grad_(False)

        expected_hidden_size = int(variant_meta["hidden_size"])
        if self.hidden_size != expected_hidden_size:
            raise ValueError(
                f"Checkpoint hidden_size={self.hidden_size} does not match "
                f"variant={config.variant} (expected {expected_hidden_size})"
            )

        self._adapt_patch_projection(config.patch_size)

        self.rdrop = float(config.rdrop)
        self._layer_drop_mask: Optional[torch.Tensor] = None
        blocks = self._find_transformer_blocks()
        self._rdrop_num_layers = len(blocks)
        self._rdrop_handles = [
            block.register_forward_hook(self._make_layer_drop_hook(index))
            for index, block in enumerate(blocks)
        ]

        if config.freeze:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

    def _adapt_patch_projection(self, output_stride: int) -> None:
        projection = self.encoder.get_input_embeddings()
        if not isinstance(projection, nn.Conv2d):
            raise TypeError(
                "Expected DINOv3 input embeddings to be nn.Conv2d, got "
                f"{type(projection).__name__}"
            )

        kernel_h, kernel_w = projection.kernel_size
        if (kernel_h, kernel_w) != (16, 16):
            raise ValueError(
                "Cellpose-DINO expects a DINOv3/16 checkpoint, but the patch "
                f"kernel is {projection.kernel_size}"
            )

        projection.stride = (output_stride, output_stride)
        padding = output_stride // 2 if output_stride < kernel_h else 0
        projection.padding = (padding, padding)

        # Hugging Face DINOv3 computes RoPE coordinates from config.patch_size.
        # It must describe the adapted stride so the number of positions equals
        # the number of patch tokens emitted by the convolution.
        self.encoder.config.patch_size = output_stride
        for module_name in ("embeddings", "rope_embeddings"):
            module = getattr(self.encoder, module_name, None)
            if module is not None and hasattr(module, "config"):
                module.config.patch_size = output_stride

    def _find_transformer_blocks(self) -> tuple[nn.Module, ...]:
        """Locate the Hugging Face DINOv3 transformer block sequence."""

        candidate_paths = (
            "layer",
            "model.layer",
            "encoder.layer",
            "encoder.layers",
            "model.layers",
            "layers",
            "blocks",
        )
        for path in candidate_paths:
            node: Any = self.encoder
            try:
                for part in path.split("."):
                    node = getattr(node, part)
            except AttributeError:
                continue
            if isinstance(node, (nn.ModuleList, list, tuple)):
                blocks = tuple(node)
                if len(blocks) == self.num_hidden_layers:
                    return blocks
        raise AttributeError(
            "Could not locate DINOv3 transformer blocks; checked "
            + ", ".join(candidate_paths)
        )

    def _make_layer_drop_hook(self, layer_index: int):
        def hook(
            module: nn.Module,
            inputs: tuple[Any, ...],
            output: Any,
        ) -> Any:
            del module
            if self._layer_drop_mask is None:
                return None
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                raise RuntimeError(
                    "DINOv3 rdrop expected the block hidden state as its first input"
                )

            residual = inputs[0]
            gate = self._layer_drop_mask[:, layer_index].to(residual.dtype)
            gate = gate.reshape((gate.shape[0],) + (1,) * (residual.ndim - 1))

            def blend(value: torch.Tensor) -> torch.Tensor:
                return residual * gate + value * (1 - gate)

            if isinstance(output, torch.Tensor):
                return blend(output)
            if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
                return (blend(output[0]), *output[1:])
            if isinstance(output, list) and output and isinstance(output[0], torch.Tensor):
                return [blend(output[0]), *output[1:]]
            raise TypeError(
                "Unsupported DINOv3 block output for rdrop: "
                f"{type(output).__name__}"
            )

        return hook

    def _sample_layer_drop_mask(
        self,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        # Match Cellpose-SAM/CPDINO: skip probability grows linearly from
        # zero in the first block to rdrop in the final block.
        probabilities = torch.linspace(
            0.0,
            self.rdrop,
            self._rdrop_num_layers,
            device=device,
        )
        return torch.rand(
            batch_size,
            self._rdrop_num_layers,
            device=device,
        ) < probabilities.unsqueeze(0)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def patch_grid_size(
        self, height: Optional[int] = None, width: Optional[int] = None
    ) -> tuple[int, int]:
        height = height or self.image_size
        width = width or self.image_size
        return height // self.patch_size, width // self.patch_size

    def forward(self, pixel_values: torch.Tensor) -> Dict[str, torch.Tensor | int]:
        batch_size, _, height, width = pixel_values.shape
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"Input size {(height, width)} must be divisible by "
                f"patch_size={self.patch_size}"
            )

        patch_h, patch_w = self.patch_grid_size(height, width)
        self._layer_drop_mask = (
            self._sample_layer_drop_mask(batch_size, pixel_values.device)
            if self.training and self.rdrop > 0
            else None
        )
        outputs = self.encoder(pixel_values=pixel_values)
        tokens = outputs.last_hidden_state
        token_count = patch_h * patch_w
        if tokens.shape[1] < token_count:
            raise RuntimeError(
                f"DINOv3 returned {tokens.shape[1]} tokens, fewer than the "
                f"expected {token_count} patch tokens"
            )

        # Patch tokens are after CLS/register tokens and occupy the tail.
        patch_tokens = tokens[:, -token_count:, :]
        patch_feature = patch_tokens.transpose(1, 2).reshape(
            batch_size, self.hidden_size, patch_h, patch_w
        )
        return {
            "last_hidden_state": tokens,
            "patch_feature": patch_feature.contiguous(),
            "patch_h": patch_h,
            "patch_w": patch_w,
            "batch_size": batch_size,
        }
