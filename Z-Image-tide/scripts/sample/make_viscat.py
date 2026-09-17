#!/usr/bin/env python
"""Build side-by-side real-vs-generated comparison panels for one sampling round.

Layout per panel:
    prompt (class_tag), Times New Roman
    ---------------------------------
    [ real image ]   [ generated image ]

The real image is center-cropped to 512 at NATIVE resolution rather than
downscaled, because the LoRA was trained on native 512 random crops
(NATIVE_CROP=true). Downscaling the full 2448x2048 field would put the two
panels at different scales and make the comparison misleading.

Font: Tinos, which is metrically compatible with Times New Roman (identical
glyph widths). Times New Roman itself is proprietary and not on the box.

Usage:
    python scripts/sample/make_viscat.py \
        --round_dir outputs/lora_fluorescence_sample_loop/checkpoint-85000
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

_PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_JSONL = (
    "/instrument/micro_img/users/chenjiatian/code/TIDE_cjt/data_info/0727fluorescence.jsonl"
)
DEFAULT_DATA_ROOT = "/instrument/micro_img/users/chenjiatian/data"
FONT_REGULAR = _PROJECT_DIR / "fonts" / "Tinos-Regular.ttf"
FONT_BOLD = _PROJECT_DIR / "fonts" / "Tinos-Bold.ttf"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real vs generated comparison panels.")
    p.add_argument("--round_dir", type=str, required=True,
                   help="A sampling round dir containing prompts.json and images/.")
    p.add_argument("--jsonl_path", type=str, default=DEFAULT_JSONL)
    p.add_argument("--data_root", type=str, default=DEFAULT_DATA_ROOT)
    p.add_argument("--caption_field", type=str, default="class_tag")
    p.add_argument("--panel", type=int, default=512, help="Edge of each image panel.")
    p.add_argument("--out_name", type=str, default="viscat")
    return p.parse_args()


def load_real_index(jsonl_path: str, caption_field: str) -> dict[str, list[str]]:
    """caption -> sorted list of relative image paths (deterministic pairing)."""
    by_caption: dict[str, list[str]] = defaultdict(list)
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            cap = item.get(caption_field, "")
            if cap:
                by_caption[cap].append(item["images"])
    return {k: sorted(v) for k, v in by_caption.items()}


def center_crop(img: Image.Image, size: int) -> Image.Image:
    """Center crop at native resolution; upscale only if the source is smaller."""
    w, h = img.size
    if w < size or h < size:
        scale = max(size / w, size / h)
        img = img.resize((max(size, int(w * scale)), max(size, int(h * scale))),
                         Image.BICUBIC)
        w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def wrap(text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    """Word-wrap by measured width, preferring breaks at '; ' field boundaries."""
    chunks, cur = [], ""
    for field in [c.strip() for c in text.split(";") if c.strip()]:
        cand = f"{cur}; {field}" if cur else field
        if font.getlength(cand) <= max_w:
            cur = cand
        else:
            if cur:
                chunks.append(cur)
            cur = field
    if cur:
        chunks.append(cur)

    # Any single field still too wide -> fall back to word wrapping.
    lines: list[str] = []
    for chunk in chunks:
        if font.getlength(chunk) <= max_w:
            lines.append(chunk)
            continue
        cur = ""
        for word in chunk.split():
            cand = f"{cur} {word}".strip()
            if font.getlength(cand) <= max_w:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
    return lines


def build_pair_viscat(
    round_dir: Path,
    panel: int = 512,
    out_name: str = "viscat",
) -> tuple[int, list[str]]:
    """Build 2x2 original/generated Truth/Detection pair panels."""

    round_dir = Path(round_dir).resolve()
    plan_path = round_dir / "sampling_plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(f"Pair sampling plan not found: {plan_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    samples = plan.get("samples", [])
    if not samples:
        raise ValueError(f"Pair sampling plan contains no samples: {plan_path}")
    prompts_by_index = {
        int(prompt["prompt_index"]): prompt for prompt in plan.get("prompts", [])
    }
    if not prompts_by_index:
        raise ValueError(f"Pair sampling plan contains no prompts: {plan_path}")

    image_dir = round_dir / "images"
    out_dir = round_dir / out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    margin, gap, label_h, row_gap = 22, 14, 26, 18
    title_size, label_size = 25, 19
    font_title = ImageFont.truetype(str(FONT_REGULAR), title_size)
    font_label = ImageFont.truetype(str(FONT_BOLD), label_size)
    sheet_w = margin * 2 + panel * 2 + gap
    text_w = sheet_w - margin * 2
    step_label = round_dir.name
    branch_a = str(plan.get("branch_a_label", "branch A")).replace("_", " ").title()
    branch_b = str(plan.get("branch_b_label", "branch B")).replace("_", " ").title()

    made = 0
    missing: list[str] = []
    for sample in samples:
        prompt_index = int(sample["prompt_index"])
        prompt = prompts_by_index.get(prompt_index)
        if prompt is None:
            missing.append(f"<missing prompt_index {prompt_index} in {plan_path}>")
            continue

        generated_a = image_dir / sample["output_a"]
        generated_b = image_dir / sample["output_b"]
        original_a = Path(prompt["reference_a"])
        original_b = Path(prompt["reference_b"])
        if not original_a.is_absolute():
            original_a = _PROJECT_DIR / original_a
        if not original_b.is_absolute():
            original_b = _PROJECT_DIR / original_b
        paths = (original_a, original_b, generated_a, generated_b)
        absent = [str(path) for path in paths if not path.is_file()]
        if absent:
            missing.extend(absent)
            continue

        lines = wrap(str(sample["text"]), font_title, text_w)
        title_h = len(lines) * (title_size + 6)
        sheet_h = (
            margin
            + title_h
            + 10
            + label_h
            + panel
            + row_gap
            + label_h
            + panel
            + margin
        )
        sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
        draw = ImageDraw.Draw(sheet)

        y = margin
        for line in lines:
            x = margin + (text_w - font_title.getlength(line)) / 2
            draw.text((x, y), line, fill="black", font=font_title)
            y += title_size + 6

        y += 10
        draw.text(
            (margin, y),
            f"Original {branch_a}  —  {original_a.name}",
            fill="black",
            font=font_label,
        )
        draw.text(
            (margin + panel + gap, y),
            f"Original {branch_b}  —  {original_b.name}",
            fill="black",
            font=font_label,
        )
        y += label_h

        with Image.open(original_a) as image_a:
            sheet.paste(center_crop(image_a.convert("RGB"), panel), (margin, y))
        with Image.open(original_b) as image_b:
            sheet.paste(
                center_crop(image_b.convert("RGB"), panel),
                (margin + panel + gap, y),
            )
        for x in (margin, margin + panel + gap):
            draw.rectangle(
                [x, y, x + panel - 1, y + panel - 1],
                outline="#c8c8c8",
            )

        y += panel + row_gap
        draw.text(
            (margin, y),
            f"Generated {branch_a}  —  {step_label}",
            fill="black",
            font=font_label,
        )
        draw.text(
            (margin + panel + gap, y),
            f"Generated {branch_b}  —  {step_label}",
            fill="black",
            font=font_label,
        )
        y += label_h

        with Image.open(generated_a) as image_a:
            generated = image_a.convert("RGB").resize((panel, panel), Image.LANCZOS)
            sheet.paste(generated, (margin, y))
        with Image.open(generated_b) as image_b:
            generated = image_b.convert("RGB").resize((panel, panel), Image.LANCZOS)
            sheet.paste(generated, (margin + panel + gap, y))
        for x in (margin, margin + panel + gap):
            draw.rectangle(
                [x, y, x + panel - 1, y + panel - 1],
                outline="#c8c8c8",
            )

        slug = Path(sample["output_a"]).parent.name or f"prompt-{sample['prompt_index']:03d}"
        out_path = out_dir / f"{slug}_{int(sample['sample_index']):02d}.png"
        sheet.save(out_path)
        made += 1

    return made, missing


def main() -> None:
    args = parse_args()
    round_dir = Path(args.round_dir)
    if not round_dir.is_absolute():
        round_dir = _PROJECT_DIR / round_dir

    pair_plan_path = round_dir / "sampling_plan.json"
    if pair_plan_path.is_file():
        made, missing = build_pair_viscat(round_dir, args.panel, args.out_name)
        print(f"viscat: 生成 {made} 张 -> {round_dir / args.out_name}")
        if missing:
            print(f"跳过 {len(missing)} 个缺失分支文件:")
            for path in missing[:10]:
                print(f"  {path}")
        return

    plan_path = round_dir / "prompts.json"
    if not plan_path.exists():
        raise SystemExit(f"找不到 {plan_path} 或 {pair_plan_path}；--round_dir 应指向采样轮次目录")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    real_index = load_real_index(args.jsonl_path, args.caption_field)
    image_dir = round_dir / "images"
    out_dir = round_dir / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = args.panel
    margin, gap, label_h = 22, 14, 26
    title_size, label_size = 25, 19
    font_title = ImageFont.truetype(str(FONT_REGULAR), title_size)
    font_label = ImageFont.truetype(str(FONT_BOLD), label_size)

    sheet_w = margin * 2 + panel * 2 + gap
    text_w = sheet_w - margin * 2
    step_label = round_dir.name

    made, missing = 0, []
    for sample in plan:
        gen_path = image_dir / sample["output_relpath"]
        if not gen_path.exists():
            missing.append(str(gen_path))
            continue

        reals = real_index.get(sample["text"], [])
        if not reals:
            missing.append(f"<no real image for> {sample['slug']}")
            continue
        # Pair sample 00 with the first real image, 01 with the second, ...
        real_rel = reals[sample["sample_index"] % len(reals)]
        real_path = Path(args.data_root) / real_rel
        if not real_path.exists():
            missing.append(str(real_path))
            continue

        lines = wrap(sample["text"], font_title, text_w)
        title_h = len(lines) * (title_size + 6)
        sheet_h = margin + title_h + 10 + label_h + panel + margin

        sheet = Image.new("RGB", (sheet_w, sheet_h), "white")
        draw = ImageDraw.Draw(sheet)

        y = margin
        for line in lines:
            lx = margin + (text_w - font_title.getlength(line)) / 2
            draw.text((lx, y), line, fill="black", font=font_title)
            y += title_size + 6

        y += 10
        left_lbl = f"Real  —  {Path(real_rel).name}  (center crop {panel})"
        right_lbl = f"Generated  —  {step_label}"
        draw.text((margin, y), left_lbl, fill="black", font=font_label)
        draw.text((margin + panel + gap, y), right_lbl, fill="black", font=font_label)
        y += label_h

        real_img = center_crop(Image.open(real_path).convert("RGB"), panel)
        gen_img = Image.open(gen_path).convert("RGB").resize((panel, panel))
        sheet.paste(real_img, (margin, y))
        sheet.paste(gen_img, (margin + panel + gap, y))
        draw.rectangle([margin, y, margin + panel, y + panel], outline="#c8c8c8")
        draw.rectangle([margin + panel + gap, y, margin + panel * 2 + gap, y + panel],
                       outline="#c8c8c8")

        out_path = out_dir / f"{sample['slug']}_{sample['sample_index']:02d}.png"
        sheet.save(out_path)
        made += 1

    print(f"viscat: 生成 {made} 张 -> {out_dir}")
    if missing:
        print(f"跳过 {len(missing)} 项:")
        for m in missing[:10]:
            print(f"  {m}")


if __name__ == "__main__":
    main()
