"""CPU tests for the paired Z-Image plumbing."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from src_pair.data.dataset import PairedImageDataset
from src_pair.pipeline.pair_lora import (
    DualBranchLoRALinear,
    iter_pair_lora_modules,
    pair_lora_state_dict,
    use_pair_lora_branch,
)
from src_pair.pipeline.pair_tan import PairTANs, SpatialTAN
from src_pair.pipeline.pair_transformer import PairZImageTransformer
from src_pair.training import (
    attach_pair_lora,
    load_pair_adapters,
    paired_flow_matching_loss,
    save_pair_adapters,
)


class SpatialTANTest(unittest.TestCase):
    def test_identity_initialization_and_output_gradient(self):
        tan = SpatialTAN(
            dim=8,
            hidden_dim=4,
            adaln_dim=6,
            patch_size=2,
            identity_init=True,
        )
        target = torch.randn(2, 7, 8, requires_grad=True)
        source = torch.randn(2, 7, 8, requires_grad=True)
        timestep = torch.randn(2, 6)
        sizes = [(1, 4, 4), (1, 4, 4)]

        output = tan(
            target=target,
            timestep_embedding=timestep,
            source=source,
            target_sizes=sizes,
            source_sizes=sizes,
        )
        torch.testing.assert_close(output, target)

        output.square().mean().backward()
        self.assertIsNotNone(tan.gamma_mlp.out_proj.weight.grad)
        self.assertGreater(
            tan.gamma_mlp.out_proj.weight.grad.abs().sum().item(),
            0.0,
        )


class PairTransformerTest(unittest.TestCase):
    @staticmethod
    def _build_transformer():
        from utils import set_attention_backend
        from zimage.transformer import ZImageTransformer2DModel

        set_attention_backend("_native_math")
        transformer = ZImageTransformer2DModel(
            all_patch_size=(2,),
            all_f_patch_size=(1,),
            in_channels=4,
            dim=64,
            n_layers=2,
            n_refiner_layers=1,
            n_heads=4,
            n_kv_heads=4,
            cap_feat_dim=32,
            axes_dims=[4, 4, 8],
            axes_lens=[64, 32, 32],
        )
        # These tensors are torch.empty() placeholders in the bare model and
        # are initialized only by a real pretrained checkpoint load.
        with torch.no_grad():
            transformer.x_pad_token.zero_()
            transformer.cap_pad_token.zero_()
        return transformer

    def test_zero_tan_matches_two_native_forwards(self):
        torch.manual_seed(7)
        shared_base = self._build_transformer().eval()

        pair_tans = PairTANs(
            num_tan_layers=2,
            dim=64,
            hidden_dim=16,
            adaln_dim=64,
            patch_size=2,
            identity_init=True,
        )
        pair_model = PairZImageTransformer(
            shared_base,
            pair_tans,
            target_ids=(0, 1),
        ).eval()
        self.assertIs(pair_model.transformer, shared_base)

        latent_a = [torch.randn(4, 1, 8, 8)]
        latent_b = [torch.randn(4, 1, 8, 8)]
        timestep = torch.tensor([0.4])
        caption = [torch.randn(5, 32)]

        with torch.no_grad():
            native_a = shared_base(latent_a, timestep, caption)[0]
            native_b = shared_base(latent_b, timestep, caption)[0]
            paired_a, paired_b = pair_model(
                x_a=latent_a,
                x_b=latent_b,
                t=timestep,
                cap_feats=caption,
            )

        torch.testing.assert_close(paired_a[0], native_a[0])
        torch.testing.assert_close(paired_b[0], native_b[0])

    def test_checkpoint_backward_routes_gradients_to_both_adapters(self):
        class SharedLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                base = torch.nn.Linear(3, 3, bias=False)
                self.projection = DualBranchLoRALinear(
                    base,
                    rank=1,
                    alpha=1,
                )
                with torch.no_grad():
                    base.weight.copy_(torch.eye(3))
                    self.projection.lora_a_down.weight.fill_(1.0)
                    self.projection.lora_b_down.weight.fill_(1.0)

            def forward(self, unified, attention_mask, freqs, adaln):
                del attention_mask, freqs, adaln
                return self.projection(unified)

        layer = SharedLayer()

        def state(value):
            return SimpleNamespace(
                unified=torch.full((1, 2, 3), value),
                attention_mask=torch.ones(1, 2, dtype=torch.bool),
                freqs=torch.zeros(1, 2, 1),
                adaln=torch.zeros(1, 3),
            )

        output_a = PairZImageTransformer._run_main_layer(
            layer,
            state(1.0),
            "a",
            use_checkpoint=True,
        )
        output_b = PairZImageTransformer._run_main_layer(
            layer,
            state(2.0),
            "b",
            use_checkpoint=True,
        )
        (output_a.square().mean() + output_b.square().mean()).backward()

        grad_a = layer.projection.lora_a_up.weight.grad
        grad_b = layer.projection.lora_b_up.weight.grad
        self.assertIsNotNone(grad_a)
        self.assertIsNotNone(grad_b)
        self.assertTrue(torch.isfinite(grad_a).all())
        self.assertTrue(torch.isfinite(grad_b).all())
        self.assertGreater(grad_a.abs().sum().item(), 0.0)
        self.assertGreater(grad_b.abs().sum().item(), 0.0)

    def test_bidirectional_i2t_gates_receive_gradients(self):
        torch.manual_seed(19)
        shared_base = self._build_transformer()
        shared_base.requires_grad_(False)
        pair_tans = PairTANs(
            num_tan_layers=2,
            dim=64,
            hidden_dim=16,
            adaln_dim=64,
            patch_size=2,
            identity_init=True,
        )
        pair_model = PairZImageTransformer(
            shared_base,
            pair_tans,
            target_ids=(0, 1),
        ).train()
        pair_model.enable_gradient_checkpointing()
        latent_a = [torch.randn(4, 1, 8, 8)]
        latent_b = [torch.randn(4, 1, 8, 8)]
        timestep = torch.tensor([0.35])
        caption = [torch.randn(5, 32)]

        output_a, output_b = pair_model(
            x_a=latent_a,
            x_b=latent_b,
            t=timestep,
            cap_feats=caption,
            use_tan=False,
        )
        (
            output_a[0].float().square().mean()
            + output_b[0].float().square().mean()
        ).backward()

        gradients = pair_tans.i2t_score_guidance_gates.grad
        self.assertIsNotNone(gradients)
        self.assertTrue(torch.isfinite(gradients).all())
        # Column 0 is B -> A and column 1 is A -> B.
        self.assertGreater(gradients[:, 0].abs().sum().item(), 0.0)
        self.assertGreater(gradients[:, 1].abs().sum().item(), 0.0)


class DualBranchLoRATest(unittest.TestCase):
    def test_one_base_linear_selects_independent_deltas(self):
        base = torch.nn.Linear(3, 2, bias=False)
        layer = DualBranchLoRALinear(base, rank=1, alpha=1)
        with torch.no_grad():
            layer.lora_a_down.weight.fill_(1.0)
            layer.lora_a_up.weight.fill_(2.0)
            layer.lora_b_down.weight.fill_(1.0)
            layer.lora_b_up.weight.fill_(-3.0)

        inputs = torch.ones(1, 3)
        base_output = base(inputs)
        with use_pair_lora_branch("a"):
            output_a = layer(inputs)
        with use_pair_lora_branch("b"):
            output_b = layer(inputs)

        self.assertIs(layer.base_layer, base)
        torch.testing.assert_close(output_a, base_output + 6.0)
        torch.testing.assert_close(output_b, base_output - 9.0)

    def test_compact_pair_adapter_round_trip(self):
        torch.manual_seed(23)
        base = PairTransformerTest._build_transformer()
        attach_pair_lora(
            base,
            rank=2,
            alpha=4,
            target_modules=("to_q",),
        )
        model = PairZImageTransformer(
            base,
            PairTANs(
                num_tan_layers=2,
                dim=64,
                hidden_dim=16,
                adaln_dim=64,
                patch_size=2,
            ),
            target_ids=(0, 1),
        )
        with torch.no_grad():
            for _, module in iter_pair_lora_modules(base):
                module.lora_a_up.weight.normal_()
                module.lora_b_up.weight.normal_()
            model.pair_tans.i2t_score_guidance_gates.copy_(
                torch.tensor([[0.1, -0.2], [0.3, -0.4]])
            )

        expected_a = pair_lora_state_dict(base, "a")
        expected_b = pair_lora_state_dict(base, "b")
        expected_gates = (
            model.pair_tans.i2t_score_guidance_gates.detach().clone()
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            save_pair_adapters(model, temporary_directory)

            restored_base = PairTransformerTest._build_transformer()
            attach_pair_lora(
                restored_base,
                rank=2,
                alpha=4,
                target_modules=("to_q",),
            )
            restored = PairZImageTransformer(
                restored_base,
                PairTANs(
                    num_tan_layers=2,
                    dim=64,
                    hidden_dim=16,
                    adaln_dim=64,
                    patch_size=2,
                ),
                target_ids=(0, 1),
            )
            load_pair_adapters(restored, temporary_directory)

        actual_a = pair_lora_state_dict(restored_base, "a")
        actual_b = pair_lora_state_dict(restored_base, "b")
        self.assertEqual(expected_a.keys(), actual_a.keys())
        self.assertEqual(expected_b.keys(), actual_b.keys())
        for key in expected_a:
            torch.testing.assert_close(actual_a[key], expected_a[key])
            torch.testing.assert_close(actual_b[key], expected_b[key])
        torch.testing.assert_close(
            restored.pair_tans.i2t_score_guidance_gates,
            expected_gates,
        )


class PairedDatasetTest(unittest.TestCase):
    def test_spatial_augmentation_is_synchronized(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
            Image.fromarray(image).save(root / "a.png")
            Image.fromarray(image).save(root / "b.png")
            metadata_path = root / "pairs.jsonl"
            metadata_path.write_text(
                json.dumps(
                    {
                        "image_a": "a.png",
                        "image_b": "b.png",
                        "class_tag": "paired fluorescence",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            dataset = PairedImageDataset(
                data_root=str(root),
                metadata_path=str(metadata_path),
                resolution=8,
                native_crop=True,
                random_horizontal_flip=True,
                random_vertical_flip=True,
            )
            random.seed(123)
            example = dataset[0]

        torch.testing.assert_close(
            example["pixel_values_a"],
            example["pixel_values_b"],
        )


class PairTrainingTest(unittest.TestCase):
    def test_flow_loss_uses_shared_sigma_and_equal_branch_weights(self):
        class IdentityPairModel(torch.nn.Module):
            def forward(
                self,
                x_a,
                x_b,
                t,
                cap_feats,
                use_tan=True,
                use_i2t_attention_sharing=True,
            ):
                del t, cap_feats, use_tan, use_i2t_attention_sharing
                return x_a, x_b

        latents_a = torch.zeros(1, 2, 4, 4)
        latents_b = torch.full((1, 2, 4, 4), 2.0)
        noise_a = torch.ones_like(latents_a)
        noise_b = torch.full_like(latents_b, 4.0)
        output = paired_flow_matching_loss(
            IdentityPairModel(),
            latents_a,
            latents_b,
            [torch.zeros(3, 5)],
            sigma=torch.tensor([0.25]),
            noise_a=noise_a,
            noise_b=noise_b,
        )

        self.assertEqual(output.sigma.item(), 0.25)
        torch.testing.assert_close(output.loss, output.loss_a + output.loss_b)


if __name__ == "__main__":
    unittest.main()
