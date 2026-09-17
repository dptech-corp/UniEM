"""按子类生成跨方法对比图：Original | Z-Image | Z-Image-Base | PixArt | SDXL | FLUX，顶部标注 prompt。"""

import json
import os
import random
import textwrap
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# ── Config ──
JSONL_PATH = "data/g3_combined_v4.jsonl"
DATA_ROOT = Path(
    "/instrument/micro_img/users/wn/code/characterization/Uni-EM/"
    "cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"
)
SAMPLES_ROOT = Path(os.environ.get("SAMPLE_OUTPUT_BASE", "samples"))
OUTPUT_DIR = SAMPLES_ROOT / "comparison"
SEED = 42
TARGET_H = 512

METHODS = ["Z-Image", "Z-Image-Base", "PixArt", "SDXL", "FLUX"]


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


def _get_font(size: int = 18):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)
    except (IOError, OSError):
        return ImageFont.load_default()


def stitch_comparison(
    panels: list[Image.Image],
    labels: list[str],
    target_h: int = 512,
) -> Image.Image:
    resized = []
    for img in panels:
        w_orig, h_orig = img.size
        scale = target_h / h_orig
        new_w = int(w_orig * scale)
        resized.append(img.resize((new_w, target_h), Image.LANCZOS))

    label_h = 32
    gap = 6
    total_w = sum(im.width for im in resized) + gap * (len(resized) - 1)
    canvas = Image.new("RGB", (total_w, target_h + label_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = _get_font(16)

    x_offset = 0
    for idx, (img, label) in enumerate(zip(resized, labels)):
        draw.text((x_offset + 4, 6), label, fill=(0, 0, 0), font=font)
        canvas.paste(img, (x_offset, label_h))
        x_offset += img.width
        if idx < len(resized) - 1:
            draw.line(
                [(x_offset + gap // 2, 0), (x_offset + gap // 2, target_h + label_h)],
                fill=(200, 200, 200), width=1,
            )
            x_offset += gap

    return canvas


def add_prompt_header(img: Image.Image, prompt: str, wrap_width: int = 140) -> Image.Image:
    font = _get_font(14)
    lines = textwrap.wrap(prompt, width=wrap_width)
    line_h = 20
    padding = 8
    header_h = line_h * len(lines) + padding * 2

    canvas = Image.new("RGB", (img.width, img.height + header_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for idx, line in enumerate(lines):
        draw.text((10, padding + idx * line_h), line, fill=(0, 0, 0), font=font)
    canvas.paste(img, (0, header_h))
    return canvas


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    samples = load_one_per_subcategory(JSONL_PATH, SEED)
    num_samples = len(samples)
    print(f"共 {num_samples} 个子类，准备合并 {len(METHODS)} 个方法的结果\n")

    for i, sample in enumerate(samples, 1):
        file_name = sample["file_name"]
        prompt = sample["text"]
        cat = file_name.split("/")[0]
        print(f"[{i}/{num_samples}] [{cat}]")
        print(f"  Prompt: {prompt[:80]}...")

        panels: list[Image.Image] = []
        labels: list[str] = []

        img_path = DATA_ROOT / file_name
        if img_path.exists():
            panels.append(Image.open(img_path).convert("RGB"))
            labels.append("Original")
        else:
            print(f"  [跳过] 原图不存在: {img_path}")

        for method in METHODS:
            gen_path = SAMPLES_ROOT / method / f"{cat}_gen.png"
            if gen_path.exists():
                panels.append(Image.open(gen_path).convert("RGB"))
                labels.append(method)
            else:
                print(f"  [跳过] {method} 结果不存在: {gen_path}")

        if len(panels) < 2:
            print("  面板不足，跳过")
            continue

        grid = stitch_comparison(panels, labels, target_h=TARGET_H)
        final = add_prompt_header(grid, prompt)
        output_path = OUTPUT_DIR / f"{cat}.png"
        final.save(str(output_path))
        print(f"  已保存: {output_path}  ({final.size[0]}x{final.size[1]})")

    print(f"\n全部完成，对比图保存在 {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
