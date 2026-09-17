"""Quick single-step TIDE forward test with random weights (no disk I/O)."""

import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from src_tide.pipeline.mini_transformer import MiniZImageTransformer
from src_tide.pipeline.tan_modules import TIDE_TANs
from src_tide.pipeline.tide_transformer import DEFAULT_TARGET_IDS, TIDETransformerModel
from utils import set_attention_backend
from zimage.transformer import ZImageTransformer2DModel


def fmt(gb):
    return f"{gb:.2f} GB"


def gpu_mem():
    return torch.cuda.memory_allocated() / 1024**3


def gpu_peak():
    return torch.cuda.max_memory_allocated() / 1024**3


def main():
    device = "cuda:0"
    dtype = torch.bfloat16
    resolution = 512
    dim = 3840
    n_layers = 30
    n_heads = 30
    cap_feat_dim = 2560

    set_attention_backend("_native_flash")
    torch.cuda.reset_peak_memory_stats()

    total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print("=" * 60)
    print("TIDE single-step forward test (random init, no weight loading)")
    print(f"  resolution : {resolution}")
    print(f"  dim        : {dim}, layers: {n_layers}, heads: {n_heads}")
    print(f"  GPU        : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM       : {total_vram:.1f} GB")
    print("=" * 60)

    # ---- Build full image transformer on meta device, then materialize ----
    print("\n[1/5] Creating ZImageTransformer2DModel (random) ...", flush=True)
    t0 = time.time()
    with torch.device("meta"):
        full_transformer = ZImageTransformer2DModel(
            in_channels=16, dim=dim, n_layers=n_layers,
            n_heads=n_heads, n_kv_heads=n_heads,
            cap_feat_dim=cap_feat_dim,
        ).to(dtype)

    # Materialize on CPU with random weights
    full_transformer = full_transformer.to_empty(device="cpu").to(dtype)
    for p in full_transformer.parameters():
        if p.requires_grad:
            nn.init.normal_(p, std=0.02)
    print(f"  Done ({time.time() - t0:.1f}s)")

    # ---- Create mini transformers ----
    print("[2/5] Creating depth/mask MiniTransformers ...", flush=True)
    depth_transformer = MiniZImageTransformer.from_full_model(
        full_transformer, DEFAULT_TARGET_IDS
    ).to(dtype)
    mask_transformer = MiniZImageTransformer(
        num_mini_layers=len(DEFAULT_TARGET_IDS), dim=dim,
        n_heads=n_heads, n_kv_heads=n_heads, cap_feat_dim=cap_feat_dim,
    ).to(dtype)

    # ---- TAN modules ----
    tan_modules = TIDE_TANs(dim=dim, adaln_dim=full_transformer.t_embedder.mlp[-1].out_features).to(dtype)

    # ---- Assemble TIDE model ----
    print("[3/5] Assembling TIDETransformerModel ...", flush=True)
    tide = TIDETransformerModel(
        transformer_image=full_transformer,
        transformer_depth=depth_transformer,
        transformer_mask=mask_transformer,
        tan_modules=tan_modules,
    )

    # ---- Move to GPU ----
    import os
    offload = os.environ.get("OFFLOAD", "1") == "1"

    if offload:
        print("[4/5] Moving image branch + TAN to GPU, depth/mask stay CPU ...", flush=True)
        tide.transformer_image.to(device=device, dtype=dtype)
        tide.featctrl_modules.to(device=device, dtype=dtype)
        tide.eval()
        torch.cuda.empty_cache()
        tide.enable_depth_mask_offload(compute_device=device)
        label = "image branch + TAN only"
    else:
        print("[4/5] Moving ALL branches to GPU (no offload) ...", flush=True)
        tide.to(device=device, dtype=dtype).eval()
        torch.cuda.empty_cache()
        label = "all 3 branches + TAN"

    mem_after_load = gpu_mem()
    print(f"  GPU after model load: {fmt(mem_after_load)}  ({label})")
    print(f"  Remaining for forward: {fmt(total_vram - mem_after_load)}")
    if mem_after_load > total_vram * 0.95:
        print(f"  WARNING: model alone nearly fills VRAM, forward will likely OOM")
        # still try

    # ---- Prepare dummy inputs ----
    print("\n[5/5] Running single forward step at {resolution}x{resolution} ...", flush=True)
    torch.cuda.reset_peak_memory_stats()

    vae_scale = 16
    h_lat = 2 * (resolution // vae_scale)
    w_lat = 2 * (resolution // vae_scale)
    batch = 1

    x_image = [torch.randn(16, 1, h_lat, w_lat, device=device, dtype=dtype)]
    x_depth = [torch.randn(16, 1, h_lat, w_lat, device=device, dtype=dtype)]
    x_mask  = [torch.randn(16, 1, h_lat, w_lat, device=device, dtype=dtype)]
    t = torch.tensor([0.5], device=device, dtype=dtype)
    cap_len = 64
    cap_feats = [torch.randn(cap_len, cap_feat_dim, device=device, dtype=dtype)]

    try:
        t1 = time.time()
        with torch.no_grad():
            img_pred, dep_pred, msk_pred = tide(
                x_image=x_image, x_depth=x_depth, x_mask=x_mask,
                t=t, cap_feats=cap_feats, use_depth_mask=True,
            )
        torch.cuda.synchronize()
        elapsed = time.time() - t1
        peak = gpu_peak()

        print(f"\n  SUCCESS!")
        print(f"  Forward time     : {elapsed:.1f}s")
        print(f"  Peak GPU memory  : {fmt(peak)}")
        print(f"  Headroom         : {fmt(total_vram - peak)}")
        print(f"  Image pred shape : {img_pred[0].shape}")
        print(f"  Depth pred shape : {dep_pred[0].shape}")
        print(f"  Mask  pred shape : {msk_pred[0].shape}")

        # Estimate with text encoder (~2GB) and VAE (~0.4GB) via offloading
        te_estimate = peak + 2.0
        print(f"\n  With text encoder offload (est.): {fmt(te_estimate)}")
        print(f"  {'FITS' if te_estimate < total_vram else 'DOES NOT FIT'} in {total_vram:.0f}GB")

    except torch.cuda.OutOfMemoryError as e:
        peak = gpu_peak()
        print(f"\n  FAILED: CUDA OOM")
        print(f"  Peak before OOM  : {fmt(peak)}")
        print(f"  Error: {e}")
        return 1

    print("\nTest PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
