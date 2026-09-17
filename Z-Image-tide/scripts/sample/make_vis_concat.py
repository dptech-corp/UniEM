#!/usr/bin/env python
"""Build side-by-side comparison figures for a show107 sampling run.

Layout per figure:

    +--------------------------------------------------+
    |            prompt, wrapped and centered           |
    |                                                   |
    |   +---------------+     +---------------+         |
    |   |   original    |     |   generated   |         |
    |   +---------------+     +---------------+         |
    |      Original              Generated              |
    +--------------------------------------------------+

Reads ``<output_dir>/sampling_plan.json``, pairs each generated image under
``<output_dir>/images/`` with its source image under ``--data_root``, and
writes the figure to ``<output_dir>/vis_concat/`` mirroring the same relative
path. Samples whose generated image does not exist yet are skipped, so this can
be run against a partially-finished sampling run and re-run later.

Font: Times New Roman is not installed on this box, so this falls back through
metric-compatible substitutes, preferring the repo's own ``fonts/Tinos-*.ttf``
(Tinos is the Chrome OS core font designed as a Times New Roman replacement).

Usage:
    python scripts/sample/make_vis_concat.py --output_dir ./outputs/show107_zimage_lora
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

DEFAULT_DATA_ROOT = (
    "/instrument/micro_img/users/wn/code/characterization/Uni-EM/cleaning_data/"
    "1st_remove_watermark/data_v1_all_remove_bar"
)

# Times New Roman first (in case msttcorefonts ever lands), then metric-compatible
# substitutes, then anything with serifs.
_FONT_CANDIDATES = [
    "fonts/Tinos-Regular.ttf",
    "fonts/extracted/usr/share/fonts/truetype/croscore/Tinos-Regular.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
]
_FONT_CANDIDATES_BOLD = [
    "fonts/Tinos-Bold.ttf",
    "fonts/extracted/usr/share/fonts/truetype/croscore/Tinos-Bold.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Make prompt + original/generated concat figures.")
    p.add_argument("--output_dir", type=str, required=True, help="A sampling run dir (holds sampling_plan.json and images/).")
    p.add_argument("--data_root", type=str, default=DEFAULT_DATA_ROOT)
    p.add_argument("--vis_subdir", type=str, default="vis_concat")
    p.add_argument("--panel_height", type=int, default=512, help="Both panels are scaled to this height.")
    p.add_argument("--font_size", type=int, default=22)
    p.add_argument("--caption_font_size", type=int, default=24)
    p.add_argument("--pad", type=int, default=24)
    p.add_argument("--gap", type=int, default=24, help="Horizontal gap between the two panels.")
    p.add_argument("--left_label", type=str, default="Original")
    p.add_argument("--right_label", type=str, default="Generated")
    p.add_argument("--background", type=str, default="white", choices=["white", "black"])
    p.add_argument("--overwrite", action="store_true", help="Rebuild figures that already exist.")
    p.add_argument("--limit", type=int, default=0, help="Only build the first N (0 = all).")
    return p.parse_args()


def resolve(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (Path.cwd() / p).resolve()


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for candidate in (_FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES):
        path = resolve(candidate) if not candidate.startswith("/") else Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def wrap_to_width(text: str, font: ImageFont.FreeTypeFont, max_width: int, draw: ImageDraw.ImageDraw) -> list[str]:
    """Greedy wrap on whitespace, measured in pixels rather than characters."""
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        if draw.textlength(trial, font=font) <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def source_image_path(sample: dict[str, Any], data_root: Path) -> Path:
    raw = Path(str(sample.get("file_name", "")))
    if raw.is_absolute():
        return raw
    return data_root / raw


def build_figure(
    args: argparse.Namespace,
    prompt: str,
    left: Image.Image,
    right: Image.Image,
    font: ImageFont.FreeTypeFont,
    caption_font: ImageFont.FreeTypeFont,
) -> Image.Image:
    bg = (255, 255, 255) if args.background == "white" else (0, 0, 0)
    fg = (0, 0, 0) if args.background == "white" else (240, 240, 240)

    def scaled(im: Image.Image) -> Image.Image:
        h = args.panel_height
        w = max(1, round(im.width * h / im.height))
        return im.convert("RGB").resize((w, h), Image.LANCZOS)

    lp, rp = scaled(left), scaled(right)
    body_w = lp.width + args.gap + rp.width
    total_w = body_w + args.pad * 2

    # Measure the wrapped prompt against the final canvas width.
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines = wrap_to_width(prompt, font, body_w, probe)
    line_h = round(font.size * 1.35)
    prompt_h = line_h * len(lines)

    cap_h = round(caption_font.size * 1.6)
    total_h = args.pad + prompt_h + args.pad + args.panel_height + cap_h + args.pad

    canvas = Image.new("RGB", (total_w, total_h), bg)
    draw = ImageDraw.Draw(canvas)

    y = args.pad
    for line in lines:
        w = draw.textlength(line, font=font)
        draw.text(((total_w - w) / 2, y), line, fill=fg, font=font)
        y += line_h

    y += args.pad
    canvas.paste(lp, (args.pad, y))
    canvas.paste(rp, (args.pad + lp.width + args.gap, y))

    cap_y = y + args.panel_height + round(cap_h * 0.18)
    for label, x0, w0 in (
        (args.left_label, args.pad, lp.width),
        (args.right_label, args.pad + lp.width + args.gap, rp.width),
    ):
        tw = draw.textlength(label, font=caption_font)
        draw.text((x0 + (w0 - tw) / 2, cap_y), label, fill=fg, font=caption_font)

    return canvas


def main() -> None:
    args = parse_args()
    output_dir = resolve(args.output_dir)
    data_root = resolve(args.data_root)
    plan_path = output_dir / "sampling_plan.json"
    if not plan_path.exists():
        raise FileNotFoundError(f"sampling_plan.json not found: {plan_path}")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    image_dir = output_dir / "images"
    vis_dir = output_dir / args.vis_subdir
    vis_dir.mkdir(parents=True, exist_ok=True)

    font = load_font(args.font_size)
    caption_font = load_font(args.caption_font_size, bold=True)
    print(f"font: {getattr(font, 'path', '<default>')}", flush=True)

    made = skipped_exist = missing_gen = missing_src = 0
    for sample in plan["samples"]:
        rel = Path(sample["output_relpath"])
        gen_path = image_dir / rel
        vis_path = vis_dir / rel
        if not gen_path.exists():
            missing_gen += 1
            continue
        if vis_path.exists() and not args.overwrite:
            skipped_exist += 1
            continue
        src_path = source_image_path(sample, data_root)
        if not src_path.exists():
            print(f"  [warn] source image missing, skipped: {src_path}", flush=True)
            missing_src += 1
            continue

        with Image.open(src_path) as src, Image.open(gen_path) as gen:
            fig = build_figure(args, sample["text"], src, gen, font, caption_font)
        vis_path.parent.mkdir(parents=True, exist_ok=True)
        fig.save(vis_path)
        made += 1
        if args.limit and made >= args.limit:
            break

    print(
        f"vis_concat: made={made} already_present={skipped_exist} "
        f"generated_missing={missing_gen} source_missing={missing_src}",
        flush=True,
    )
    print(f"-> {vis_dir}", flush=True)


if __name__ == "__main__":
    main()
