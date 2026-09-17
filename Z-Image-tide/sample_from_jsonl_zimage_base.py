"""每个子类采样 1 条 prompt，使用 Z-Image（非 Turbo）生成图像，保存带 prompt 标注的生成图+对比图。"""

import json
import os
import random
import sys
import textwrap
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent / "src"))

from utils import AttentionBackend, ensure_model_weights, load_from_local_dir, set_attention_backend
from zimage.pipeline import generate_with_offload

# ── Config ──
JSONL_PATH = "data/g3_combined_v4.jsonl"
MODEL_PATH = "/instrument/micro_img/users/wanghuihan/weights/z-image-base"
DATA_ROOT = Path(
    "/instrument/micro_img/users/wn/code/characterization/Uni-EM/"
    "cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"
)
METHOD_NAME = "Z-Image-Base"
OUTPUT_DIR = Path(os.environ.get("SAMPLE_OUTPUT_BASE", "samples")) / METHOD_NAME
SEED = 42

HEIGHT = 1024
WIDTH = 1024
NUM_INFERENCE_STEPS = 50
GUIDANCE_SCALE = 4.0
NEGATIVE_PROMPT = "low quality, blurry, distorted, watermark, text overlay"
CFG_NORMALIZATION = True
CPU_OFFLOAD = True


def load_one_per_subcategory(jsonl_path: str, seed: int) -> list[dict]:
    with open(jsonl_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        cat = r["file_name"].split("/")[0]
        groups[cat].append(r)
    rng = random.Random(seed)
    samples = []
    for cat in sorted(groups):
        samples.append(rng.choice(groups[cat]))
    return samples


def colorize_instance_mask(instance_mask: np.ndarray) -> Image.Image:
    h, w = instance_mask.shape[:2]
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    ids = np.unique(instance_mask)
    ids = ids[ids > 0]
    rng = np.random.RandomState(0)
    for inst_id in ids:
        color = rng.randint(50, 255, size=3)
        rgb[instance_mask == inst_id] = color
    return Image.fromarray(rgb)


def _get_font(size: int = 18):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except (IOError, OSError):
        return ImageFont.load_default()


def stitch_grid(images: list[Image.Image], labels: list[str], target_h: int = 512) -> Image.Image:
    resized = []
    for img in images:
        w_orig, h_orig = img.size
        scale = target_h / h_orig
        new_w = int(w_orig * scale)
        resized.append(img.resize((new_w, target_h), Image.LANCZOS))

    label_h = 32
    total_w = sum(im.width for im in resized)
    canvas = Image.new("RGB", (total_w, target_h + label_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = _get_font(18)

    x_offset = 0
    for img, label in zip(resized, labels):
        draw.text((x_offset + 8, 6), label, fill=(0, 0, 0), font=font)
        canvas.paste(img, (x_offset, label_h))
        x_offset += img.width

    return canvas


def add_prompt_header(img: Image.Image, prompt: str, wrap_width: int = 100) -> Image.Image:
    font = _get_font(16)
    lines = textwrap.wrap(prompt, width=wrap_width)
    line_h = 22
    padding = 10
    header_h = line_h * len(lines) + padding * 2

    canvas = Image.new("RGB", (img.width, img.height + header_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for idx, line in enumerate(lines):
        draw.text((10, padding + idx * line_h), line, fill=(0, 0, 0), font=font)
    canvas.paste(img, (0, header_h))
    return canvas


def compose_final(gen_img: Image.Image, grid_img: Image.Image, prompt: str) -> Image.Image:
    target_w = max(gen_img.width, grid_img.width)

    def _resize_w(im: Image.Image, tw: int) -> Image.Image:
        scale = tw / im.width
        return im.resize((tw, int(im.height * scale)), Image.LANCZOS)

    top = add_prompt_header(_resize_w(gen_img, target_w), prompt)
    bot = add_prompt_header(_resize_w(grid_img, target_w), prompt)

    canvas = Image.new("RGB", (target_w, top.height + bot.height), (255, 255, 255))
    canvas.paste(top, (0, 0))
    canvas.paste(bot, (0, top.height))
    return canvas


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    samples = load_one_per_subcategory(JSONL_PATH, SEED)
    num_samples = len(samples)
    print(f"共 {num_samples} 个子类，每类采样 1 条 prompt：")
    for i, s in enumerate(samples, 1):
        cat = s["file_name"].split("/")[0]
        print(f"  [{i}] [{cat}] {s['text'][:60]}...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n使用设备: {device}")

    print(f"加载模型: {MODEL_PATH}")
    load_device = "cpu" if CPU_OFFLOAD else device
    components = load_from_local_dir(MODEL_PATH, device=load_device, dtype=torch.bfloat16)
    set_attention_backend(os.environ.get("ZIMAGE_ATTENTION", "_native_flash"))

    for i, sample in enumerate(samples, 1):
        prompt = sample["text"]
        file_name = sample["file_name"]
        cat = file_name.split("/")[0]
        print(f"\n[{i}/{num_samples}] [{cat}] 生成中...")
        print(f"  Prompt: {prompt[:100]}...")
        print(f"  Source: {file_name}")

        # ── 加载原图 / instance mask / flow_map ──
        img_path = DATA_ROOT / file_name
        npy_path = DATA_ROOT / file_name.replace(".png", ".npy")
        flow_path = DATA_ROOT / file_name.replace(".png", "_flowmap.png")

        panels: list[Image.Image] = []
        panel_labels: list[str] = []

        if img_path.exists():
            panels.append(Image.open(img_path).convert("RGB"))
            panel_labels.append("Original")
        else:
            print(f"  [跳过] 原图不存在: {img_path}")

        if npy_path.exists():
            inst_mask = np.load(str(npy_path))
            if inst_mask.max() > 0:
                panels.append(colorize_instance_mask(inst_mask))
                panel_labels.append("Instance Mask")
        else:
            print(f"  [跳过] npy mask 不存在: {npy_path}")

        if flow_path.exists():
            panels.append(Image.open(flow_path).convert("RGB"))
            panel_labels.append("Flow Map")
        else:
            print(f"  [跳过] flow_map 不存在: {flow_path}")

        # ── 生成图像 ──
        t0 = time.time()
        gen_images = generate_with_offload(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            **components,
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=NUM_INFERENCE_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            cfg_normalization=CFG_NORMALIZATION,
            generator=torch.Generator(device).manual_seed(SEED + i),
            device=device,
            cpu_offload=CPU_OFFLOAD,
        )
        elapsed = time.time() - t0

        gen_img = gen_images[0]
        panels.append(gen_img)
        panel_labels.append("Generated")

        # ── 拼接保存 ──
        gen_img.save(str(OUTPUT_DIR / f"{cat}_gen.png"))
        grid = stitch_grid(panels, panel_labels, target_h=512)
        final = compose_final(gen_img, grid, prompt)
        output_path = OUTPUT_DIR / f"{cat}.png"
        final.save(str(output_path))
        print(f"  已保存: {output_path}  ({elapsed:.1f}s)")
        torch.cuda.empty_cache()

    print(f"\n全部完成，图像保存在 {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
