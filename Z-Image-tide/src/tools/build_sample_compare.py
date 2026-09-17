#!/usr/bin/env python
"""按 sampling_plan 把 (原图 / Z-Image-LoRA / SDXL-LoRA) 三联拼图，每张图配 prompt。

输出布局:
    outputs/sample_compare/
        <group>/
            <subcategory>/
                <NNNN>.jpg
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Latin 字体（西文有真实 glyph）+ CJK 回落字体（中日韩），按字符切换
FONT_LATIN = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_CJK = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"


def _is_cjk(ch: str) -> bool:
    """判断字符是否需要走 CJK 字体（中日韩 + 全/半角符号 + 一些扩展）。"""
    code = ord(ch)
    return (
        0x3000 <= code <= 0x303F      # CJK Symbols and Punctuation
        or 0x3040 <= code <= 0x30FF   # Hiragana / Katakana
        or 0x3400 <= code <= 0x4DBF   # CJK Ext A
        or 0x4E00 <= code <= 0x9FFF   # CJK Unified Ideographs
        or 0xF900 <= code <= 0xFAFF   # CJK Compatibility Ideographs
        or 0xFF00 <= code <= 0xFFEF   # Halfwidth/Fullwidth
    )


def _seg_font(ch: str, font_lat, font_cjk):
    return font_cjk if _is_cjk(ch) else font_lat


def measure_mixed(text: str, font_lat, font_cjk) -> float:
    return sum(_seg_font(ch, font_lat, font_cjk).getlength(ch) for ch in text)


def draw_mixed(draw: ImageDraw.ImageDraw, xy, text: str, fill, font_lat, font_cjk):
    x, y = xy
    for ch in text:
        f = _seg_font(ch, font_lat, font_cjk)
        draw.text((x, y), ch, fill=fill, font=f)
        x += f.getlength(ch)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--sampling_plan",
        default="outputs/eval_lora_loop/checkpoint-29952/sampling_plan.json",
    )
    p.add_argument(
        "--data_root",
        default="/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/1st_remove_watermark/data_v1_all_remove_bar",
        help="原图根目录；与 sample.file_name 拼接得到原图路径",
    )
    p.add_argument(
        "--zimage_dir",
        default="outputs/eval_lora_loop/checkpoint-29952/gen_lora",
    )
    p.add_argument(
        "--sdxl_dir",
        default="outputs/eval_sdxl/gen_sdxl_lora",
    )
    p.add_argument(
        "--output_dir",
        default="outputs/sample_compare",
    )
    p.add_argument("--img_height", type=int, default=512, help="单张图统一高度")
    p.add_argument("--prompt_font_size", type=int, default=22)
    p.add_argument("--label_font_size", type=int, default=22)
    p.add_argument("--spacing", type=int, default=16, help="三张图之间的水平间距")
    p.add_argument("--margin", type=int, default=24, help="画布外边距")
    p.add_argument("--jpeg_quality", type=int, default=92)
    p.add_argument(
        "--limit", type=int, default=0, help="只处理前 N 张（调试用），0=全部"
    )
    return p.parse_args()


def safe_dirname(name: str) -> str:
    """子类目录名兜底：去掉路径分隔符等不安全字符。"""
    return name.replace("/", "_").replace("\\", "_").strip()


def load_image_or_placeholder(path: str, target_h: int, label: str) -> Image.Image:
    """读图并按目标高度缩放；失败返回占位灰图。"""
    try:
        img = Image.open(path).convert("RGB")
    except Exception as e:
        print(f"  [WARN] missing/bad: {path} ({e})", file=sys.stderr)
        ph = Image.new("RGB", (target_h, target_h), color=(80, 80, 80))
        d = ImageDraw.Draw(ph)
        try:
            f = ImageFont.truetype(FONT_LATIN, 28)
        except Exception:
            f = ImageFont.load_default()
        d.text((10, 10), f"MISSING\n{label}", fill=(255, 80, 80), font=f)
        return ph
    w, h = img.size
    new_w = max(1, int(round(w * target_h / h)))
    return img.resize((new_w, target_h), Image.LANCZOS)


def wrap_text(text: str, font_lat, font_cjk, max_width: int) -> list[str]:
    """逐字符贪心换行，支持中英文混排（按字符宽度真实测量）。"""
    text = text.strip().replace("\r", "")
    if not text:
        return [""]
    lines: list[str] = []
    for paragraph in text.split("\n"):
        if not paragraph:
            lines.append("")
            continue
        # 切 token：英文按词（含尾随空格），中文/标点按字
        tokens: list[str] = []
        buf = ""
        for ch in paragraph:
            if ch == " ":
                if buf:
                    tokens.append(buf)
                    buf = ""
                tokens.append(" ")
            elif _is_cjk(ch):
                if buf:
                    tokens.append(buf)
                    buf = ""
                tokens.append(ch)
            else:
                buf += ch
        if buf:
            tokens.append(buf)

        cur = ""
        for tok in tokens:
            trial = cur + tok
            if measure_mixed(trial, font_lat, font_cjk) <= max_width:
                cur = trial
            else:
                if cur:
                    lines.append(cur.rstrip())
                # 单 token 也超宽 -> 强切（极少见）
                if measure_mixed(tok, font_lat, font_cjk) > max_width:
                    chunk = ""
                    for ch in tok:
                        if measure_mixed(chunk + ch, font_lat, font_cjk) > max_width:
                            lines.append(chunk)
                            chunk = ch
                        else:
                            chunk += ch
                    cur = chunk
                else:
                    cur = tok if tok != " " else ""
        if cur:
            lines.append(cur.rstrip())
    return lines or [""]


def compose_one(
    sample: dict,
    args: argparse.Namespace,
    fonts: dict,
) -> tuple[Image.Image, str]:
    idx = sample["index"]
    text = sample.get("text", "")
    subcat = sample.get("subcategory", "unknown")
    group = sample.get("group", "unknown")
    fname = sample["file_name"]

    src_path = os.path.join(args.data_root, fname)
    z_path = os.path.join(args.zimage_dir, f"{idx:04d}.png")
    s_path = os.path.join(args.sdxl_dir, f"{idx:04d}.png")

    h = args.img_height
    img_gt = load_image_or_placeholder(src_path, h, "GT")
    img_z = load_image_or_placeholder(z_path, h, "Z-Image")
    img_s = load_image_or_placeholder(s_path, h, "SDXL")

    p_lat, p_cjk = fonts["prompt_lat"], fonts["prompt_cjk"]
    l_lat, l_cjk = fonts["label_lat"], fonts["label_cjk"]

    panel_w = img_gt.width + img_z.width + img_s.width + 2 * args.spacing
    canvas_w = panel_w + 2 * args.margin

    label_h = args.label_font_size + 12
    available_text_w = canvas_w - 2 * args.margin
    header = f"[{idx:04d}]  group={group}  subcat={subcat}"
    prompt_lines = [header, ""] + wrap_text(text, p_lat, p_cjk, available_text_w)
    line_h = args.prompt_font_size + 6
    prompt_h = line_h * len(prompt_lines) + 2 * args.margin

    canvas_h = prompt_h + h + label_h + args.margin
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(245, 245, 245))
    draw = ImageDraw.Draw(canvas)

    y = args.margin
    for li, line in enumerate(prompt_lines):
        color = (40, 40, 120) if li == 0 else (0, 0, 0)
        draw_mixed(draw, (args.margin, y), line, color, p_lat, p_cjk)
        y += line_h

    x = args.margin
    img_y = prompt_h
    for img, label in [
        (img_gt, "GT (original)"),
        (img_z, "Z-Image LoRA"),
        (img_s, "SDXL LoRA"),
    ]:
        canvas.paste(img, (x, img_y))
        lw = measure_mixed(label, l_lat, l_cjk)
        lx = x + (img.width - lw) / 2
        draw_mixed(draw, (lx, img_y + h + 6), label, (0, 0, 0), l_lat, l_cjk)
        x += img.width + args.spacing

    rel_dir = os.path.join(safe_dirname(group), safe_dirname(subcat))
    return canvas, rel_dir


def main() -> int:
    args = parse_args()

    plan_path = Path(args.sampling_plan)
    if not plan_path.is_file():
        print(f"[ERR] sampling_plan not found: {plan_path}", file=sys.stderr)
        return 2
    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)
    samples = plan["samples"]
    if args.limit > 0:
        samples = samples[: args.limit]

    for fp in (FONT_LATIN, FONT_CJK):
        if not Path(fp).is_file():
            print(f"[ERR] font not found: {fp}", file=sys.stderr)
            return 3
    fonts = {
        "prompt_lat": ImageFont.truetype(FONT_LATIN, args.prompt_font_size),
        "prompt_cjk": ImageFont.truetype(FONT_CJK, args.prompt_font_size),
        "label_lat": ImageFont.truetype(FONT_LATIN, args.label_font_size),
        "label_cjk": ImageFont.truetype(FONT_CJK, args.label_font_size),
    }

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    total = len(samples)
    print(f"[start] total={total}  out={out_root}")
    t0 = time.time()
    ok = 0
    for i, sample in enumerate(samples):
        try:
            canvas, rel_dir = compose_one(sample, args, fonts)
        except Exception as e:
            print(f"  [WARN] compose failed for index={sample.get('index')}: {e}",
                  file=sys.stderr)
            continue
        out_dir = out_root / rel_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{sample['index']:04d}.jpg"
        canvas.save(out_path, "JPEG", quality=args.jpeg_quality, optimize=True)
        ok += 1
        if (i + 1) % 25 == 0 or (i + 1) == total:
            dt = time.time() - t0
            rate = (i + 1) / max(dt, 1e-6)
            eta = (total - (i + 1)) / max(rate, 1e-6)
            print(f"  [{i + 1}/{total}] ok={ok} rate={rate:.2f}/s eta={eta:.0f}s",
                  flush=True)

    print(f"[done] saved={ok}/{total} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
