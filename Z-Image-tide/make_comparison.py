"""从各方法的 compare 图中提取生成结果，拼成跨方法对比图：Original | Method1 | Method2 | ..."""

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# ── Config ──
JSONL_PATH = "data/g3_combined_v4.jsonl"
DATA_ROOT = Path(
    "/instrument/micro_img/users/wn/code/characterization/Uni-EM/"
    "cleaning_data/1st_remove_watermark/data_v1_all_remove_bar"
)
SAMPLES_ROOT = Path("samples")
OUTPUT_DIR = SAMPLES_ROOT / "comparison"
NUM_SAMPLES = 10
SEED = 42
TARGET_H = 512

METHODS = ["Z-Image", "Z-Image-Base", "PixArt", "SDXL", "FLUX"]


def load_random_prompts(jsonl_path: str, n: int, seed: int) -> list[dict]:
    with open(jsonl_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    random.seed(seed)
    return random.sample(records, n)


def extract_generated_panel(compare_path: Path, panel_h: int = 512, label_h: int = 32) -> Image.Image:
    """从 compare 图中裁出最右边的 Generated panel（512x512）。"""
    img = Image.open(compare_path)
    w, h = img.size
    return img.crop((w - panel_h, label_h, w, label_h + panel_h))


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

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except (IOError, OSError):
        font = ImageFont.load_default()

    x_offset = 0
    for idx, (img, label) in enumerate(zip(resized, labels)):
        draw.text((x_offset + 4, 6), label, fill=(0, 0, 0), font=font)
        canvas.paste(img, (x_offset, label_h))
        x_offset += img.width
        if idx < len(resized) - 1:
            draw.line([(x_offset + gap // 2, 0), (x_offset + gap // 2, target_h + label_h)], fill=(200, 200, 200), width=1)
            x_offset += gap

    return canvas


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    samples = load_random_prompts(JSONL_PATH, NUM_SAMPLES, SEED)
    print(f"共 {len(samples)} 条样本，准备合并 {len(METHODS)} 个方法的结果\n")

    for i, sample in enumerate(samples, 1):
        file_name = sample["file_name"]
        prompt = sample["text"]
        print(f"[{i}/{NUM_SAMPLES}] {file_name}")
        print(f"  Prompt: {prompt[:80]}...")

        panels: list[Image.Image] = []
        labels: list[str] = []

        # 原图
        img_path = DATA_ROOT / file_name
        if img_path.exists():
            panels.append(Image.open(img_path).convert("RGB"))
            labels.append("Original")
        else:
            print(f"  [跳过] 原图不存在: {img_path}")

        # 各方法的生成图
        for method in METHODS:
            compare_path = SAMPLES_ROOT / method / f"sample_{i:02d}_compare.png"
            if compare_path.exists():
                gen_panel = extract_generated_panel(compare_path)
                panels.append(gen_panel)
                labels.append(method)
            else:
                print(f"  [跳过] {method} 结果不存在: {compare_path}")

        if len(panels) < 2:
            print("  面板不足，跳过")
            continue

        grid = stitch_comparison(panels, labels, target_h=TARGET_H)
        output_path = OUTPUT_DIR / f"compare_{i:02d}.png"
        grid.save(str(output_path))
        print(f"  已保存: {output_path}  ({grid.size[0]}x{grid.size[1]})")

    print(f"\n全部完成，对比图保存在 {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
