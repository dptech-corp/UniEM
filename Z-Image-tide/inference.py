"""Z-Image PyTorch Native Inference with CPU offloading for low-VRAM GPUs."""

import os
import time
import warnings

import torch

warnings.filterwarnings("ignore")
from utils import AttentionBackend, ensure_model_weights, load_from_local_dir, set_attention_backend
from zimage.pipeline import generate_with_offload


def main():
    model_path = ensure_model_weights("/instrument/micro_img/users/wanghuihan/weights/z-image", verify=False)
    dtype = torch.bfloat16
    compile = False
    output_path = "example.png"
    height = 1024
    width = 1024
    num_inference_steps = 8
    guidance_scale = 0.0
    seed = 42
    cpu_offload = True  # Set to False if you have enough VRAM (>30GB)
    attn_backend = os.environ.get("ZIMAGE_ATTENTION", "_native_flash")
    prompt = (
        "Young Chinese woman in red Hanfu, intricate embroidery. Impeccable makeup, red floral forehead pattern. "
        "Elaborate high bun, golden phoenix headdress, red flowers, beads. Holds round folding fan with lady, trees, bird. "
        "Neon lightning-bolt lamp (⚡️), bright yellow glow, above extended left palm. Soft-lit outdoor night background, "
        "silhouetted tiered pagoda (西安大雁塔), blurred colorful distant lights."
    )

    if torch.cuda.is_available():
        device = "cuda"
        print("Chosen device: cuda")
    else:
        try:
            import torch_xla
            import torch_xla.core.xla_model as xm

            device = xm.xla_device()
            print("Chosen device: tpu")
        except (ImportError, RuntimeError):
            if torch.backends.mps.is_available():
                device = "mps"
                print("Chosen device: mps")
            else:
                device = "cpu"
                print("Chosen device: cpu")

    if cpu_offload:
        components = load_from_local_dir(model_path, device="cpu", dtype=dtype, compile=compile)
    else:
        components = load_from_local_dir(model_path, device=device, dtype=dtype, compile=compile)

    AttentionBackend.print_available_backends()
    set_attention_backend(attn_backend)
    print(f"Chosen attention backend: {attn_backend}")

    start_time = time.time()
    images = generate_with_offload(
        prompt=prompt,
        **components,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=torch.Generator(device).manual_seed(seed),
        device=device,
        cpu_offload=cpu_offload,
    )
    end_time = time.time()
    print(f"Time taken: {end_time - start_time:.2f} seconds")
    images[0].save(output_path)


if __name__ == "__main__":
    main()
