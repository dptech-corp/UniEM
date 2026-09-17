#!/usr/bin/env python3
"""Build presentation-ready, read-only-derived attribute-cross showcase pages.

The script never changes source images.  It reads the existing checkpoint-30000
evaluation artifacts and writes annotated 16:9 comparison pages, a contact
sheet, and a reproducibility manifest into a separate output directory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_ROOT = PROJECT_ROOT / "outputs/structural_prompt_eval_v1/checkpoint-30000"
OUTPUT_ROOT = PROJECT_ROOT / "outputs/attribute_cross_showcase_selected_v1"
FONT_PATH = Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")

CANVAS_SIZE = (2560, 1440)
FIELD_ORDER = [
    "imaging_style",
    "visual_style",
    "subject",
    "morphology",
    "size_distribution",
    "spatial_layout",
    "surface_texture",
    "boundary_cues",
    "image_quality",
]
FIELD_ZH = {
    "imaging_style": "成像方式",
    "visual_style": "视觉风格",
    "subject": "主体",
    "morphology": "形貌",
    "size_distribution": "尺寸分布",
    "spatial_layout": "空间布局",
    "surface_texture": "表面纹理",
    "boundary_cues": "边界线索",
    "image_quality": "图像质量",
}

COLORS = {
    "bg": "#F3F6FA",
    "ink": "#132238",
    "muted": "#5D6B7A",
    "line": "#D8E0EA",
    "card": "#FFFFFF",
    "before": "#C66A11",
    "before_soft": "#FFF3E6",
    "after": "#2457D6",
    "after_soft": "#EAF0FF",
    "depth": "#A448A9",
    "mask": "#238B67",
    "banner": "#E7EDF5",
}


@dataclass(frozen=True)
class CaseSpec:
    slug: str
    title: str
    group: str
    after_index: int
    before_group: str
    before_index: int
    short_change: str
    rationale: str
    seed: int


CASES = [
    CaseSpec(
        slug="01_rod_cluster",
        title="形貌 × 尺寸 × 布局｜球形随机颗粒 → 交叉棒状聚簇",
        group="combo_generalization",
        after_index=3,
        before_group="combo_generalization_base_before",
        before_index=3,
        short_change="球形 → 棒状/针状；宽粒径 → 宽长度；随机分布 → 交叉束状聚簇",
        rationale="轮廓变化最强，棒状与交叉聚簇一眼可辨；Image、Depth、Mask 三路方向一致。",
        seed=45,
    ),
    CaseSpec(
        slug="02_dense_cubic",
        title="形貌 × 密度 × 接触关系｜球形中密度 → 密集立方重叠",
        group="combo_generalization",
        after_index=0,
        before_group="combo_generalization_base_before",
        before_index=0,
        short_change="球形 → 立方/近立方；中密度 → 满画幅密排；偶尔接触 → 频繁接触与部分重叠",
        rationale="多个结构属性同时命中，立方颗粒质感清楚，密度与接触关系变化显著。",
        seed=42,
    ),
    CaseSpec(
        slug="03_sparse_faceted_dark",
        title="风格 × 形貌 × 布局｜球形随机颗粒 → 暗背景稀疏多面体",
        group="combo_generalization",
        after_index=12,
        before_group="combo_generalization_base_before",
        before_index=12,
        short_change="普通高对比 → 暗背景；球形 → 棱角多面体；中密度 → 稀疏随机",
        rationale="背景、形貌和疏密三重变化均清晰，画面干净，几何边界辨识度高。",
        seed=54,
    ),
    CaseSpec(
        slug="04_ordered_monodisperse",
        title="尺寸 × 布局｜宽粒径随机 → 单分散规则密排",
        group="combo_generalization",
        after_index=7,
        before_group="combo_generalization_base_before",
        before_index=7,
        short_change="宽粒径 → 近单分散；随机分布 → 均匀密排与规则间距",
        rationale="六组中画面最整洁，粒径一致性和规则排列最容易用于正式汇报。",
        seed=49,
    ),
    CaseSpec(
        slug="05_void_rich_clusters",
        title="形貌 × 布局｜随机颗粒 → 富空隙聚簇",
        group="combo_generalization",
        after_index=16,
        before_group="combo_generalization_base_before",
        before_index=16,
        short_change="近球形 → 圆形/多边形混合；随机分布 → 聚簇并由明亮空隙分隔",
        rationale="开放空隙形成明确的空间布局信号，三路输出都保留了主要孔隙结构。",
        seed=58,
    ),
    CaseSpec(
        slug="06_rgb_pseudocolor",
        title="颜色风格 × 图像质量｜灰度电镜 → RGB 伪彩",
        group="color_multi_structure",
        after_index=42,
        before_group="color_multi_structure_base_before",
        before_index=3,
        short_change="灰度中对比 → RGB 伪彩暗背景；中对比 → 清晰高对比",
        rationale="视觉冲击最强，同时颗粒结构基本保持；现有分析中 Mask IoU≈0.991、结构漂移较低。",
        seed=45,
    ),
]


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_PATH), size=size)


def load_plan(group: str) -> dict[int, dict]:
    plan_path = EVAL_ROOT / group / "sampling_plan.json"
    with plan_path.open(encoding="utf-8") as handle:
        plan = json.load(handle)
    return {int(item["index"]): item for item in plan["samples"]}


def parse_prompt(text: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for part in text.split(";"):
        if ":" not in part:
            continue
        key, value = part.split(":", 1)
        fields[key.strip()] = value.strip()
    return fields


def changed_fields(before: dict[str, str], after: dict[str, str]) -> list[str]:
    keys = list(dict.fromkeys(FIELD_ORDER + list(before) + list(after)))
    return [key for key in keys if before.get(key) != after.get(key)]


def fit_image(path: Path, size: tuple[int, int]) -> Image.Image:
    image = Image.open(path).convert("RGB")
    target_w, target_h = size
    scale = min(target_w / image.width, target_h / image.height)
    resized = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGB", size, "#FFFFFF")
    canvas.paste(resized, ((target_w - resized.width) // 2, (target_h - resized.height) // 2))
    return canvas


def wrap_pixels(draw: ImageDraw.ImageDraw, text: str, text_font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        if draw.textlength(trial, font=text_font) <= width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def prompt_layout(
    draw: ImageDraw.ImageDraw,
    fields: dict[str, str],
    changed: set[str],
    width: int,
    max_height: int,
) -> tuple[ImageFont.FreeTypeFont, ImageFont.FreeTypeFont, list[tuple[str, list[str], bool]], int, int]:
    for size in range(22, 15, -1):
        key_font = font(size)
        value_font = font(size)
        key_width = round(
            max(
                draw.textlength(f"{FIELD_ZH.get(key, key)} / {key}", font=key_font)
                for key in FIELD_ORDER
                if key in fields
            )
            + 28
        )
        line_height = size + 8
        rows: list[tuple[str, list[str], bool]] = []
        total = 0
        for key in FIELD_ORDER:
            if key not in fields:
                continue
            lines = wrap_pixels(draw, fields[key], value_font, width - key_width - 34)
            rows.append((key, lines, key in changed))
            total += max(1, len(lines)) * line_height + 5
        if total <= max_height:
            return key_font, value_font, rows, line_height, key_width
    raise RuntimeError("Prompt text could not be fitted into the card")


def draw_prompt_card(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    heading: str,
    fields: dict[str, str],
    changed: set[str],
    accent: str,
    changed_bg: str,
) -> None:
    draw = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=22, fill=COLORS["card"], outline=COLORS["line"], width=2)
    draw.rounded_rectangle((x0, y0, x1, y0 + 58), radius=22, fill=accent)
    draw.rectangle((x0, y0 + 30, x1, y0 + 58), fill=accent)
    draw.text((x0 + 24, y0 + 13), heading, font=font(28), fill="#FFFFFF")

    inner_x = x0 + 22
    inner_y = y0 + 72
    inner_w = x1 - x0 - 44
    inner_h = y1 - inner_y - 16
    key_font, value_font, rows, line_height, key_width = prompt_layout(draw, fields, changed, inner_w, inner_h)
    y = inner_y
    for key, lines, is_changed in rows:
        row_h = max(1, len(lines)) * line_height + 3
        if is_changed:
            draw.rounded_rectangle(
                (inner_x - 8, y - 2, inner_x + inner_w + 8, y + row_h),
                radius=9,
                fill=changed_bg,
            )
        key_label = f"{FIELD_ZH.get(key, key)} / {key}"
        draw.text((inner_x, y), key_label, font=key_font, fill=accent if is_changed else COLORS["muted"])
        for line_index, line in enumerate(lines):
            draw.text(
                (inner_x + key_width, y + line_index * line_height),
                line,
                font=value_font,
                fill=COLORS["ink"],
            )
        y += row_h + 2


def draw_image_panel(
    canvas: Image.Image,
    path: Path,
    box: tuple[int, int, int, int],
    label: str,
    accent: str,
) -> None:
    draw = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = box
    draw.text((x0, y0 - 37), label, font=font(24), fill=accent)
    panel = fit_image(path, (x1 - x0, y1 - y0))
    canvas.paste(panel, (x0, y0))
    draw.rounded_rectangle(box, radius=13, outline=accent, width=4)


def render_case(spec: CaseSpec, case_number: int) -> tuple[Path, dict]:
    after_item = load_plan(spec.group)[spec.after_index]
    before_item = load_plan(spec.before_group)[spec.before_index]
    before_fields = parse_prompt(before_item["text"])
    after_fields = parse_prompt(after_item["text"])
    changed = changed_fields(before_fields, after_fields)

    canvas = Image.new("RGB", CANVAS_SIZE, COLORS["bg"])
    draw = ImageDraw.Draw(canvas)
    draw.text((80, 38), f"Case {case_number:02d}  {spec.title}", font=font(44), fill=COLORS["ink"])
    draw.text(
        (82, 103),
        f"模型输入：改后 Prompt    模型输出：Image + Depth + Mask    对照条件：checkpoint-30000 / seed {spec.seed}",
        font=font(23),
        fill=COLORS["muted"],
    )

    draw.rounded_rectangle((80, 145, 2480, 245), radius=18, fill=COLORS["banner"])
    changed_names = " · ".join(f"{FIELD_ZH.get(key, key)} ({key})" for key in changed)
    draw.text((108, 160), f"变更字段：{changed_names}", font=font(25), fill=COLORS["ink"])
    draw.text((108, 202), spec.short_change, font=font(23), fill=COLORS["after"])

    draw_prompt_card(
        canvas,
        (80, 270, 1248, 690),
        "改动前 Prompt / Before",
        before_fields,
        set(changed),
        COLORS["before"],
        COLORS["before_soft"],
    )
    draw_prompt_card(
        canvas,
        (1312, 270, 2480, 690),
        "改动后 Prompt / After",
        after_fields,
        set(changed),
        COLORS["after"],
        COLORS["after_soft"],
    )

    after_dir = EVAL_ROOT / spec.group
    before_dir = EVAL_ROOT / spec.before_group
    image_specs = [
        (before_dir / "gen_tide_image" / f"{spec.before_index:04d}.png", "改前基准图（同 seed）", COLORS["before"]),
        (after_dir / "gen_tide_image" / f"{spec.after_index:04d}.png", "改后生成图 / Image", COLORS["after"]),
        (after_dir / "gen_tide_depth" / f"{spec.after_index:04d}.png", "改后输出 / Depth", COLORS["depth"]),
        (after_dir / "gen_tide_mask" / f"{spec.after_index:04d}.png", "改后输出 / Mask", COLORS["mask"]),
    ]
    panel_size = 570
    panel_y = 760
    for panel_index, (path, label, accent) in enumerate(image_specs):
        panel_x = 80 + panel_index * 610
        if not path.exists():
            raise FileNotFoundError(path)
        draw_image_panel(
            canvas,
            path,
            (panel_x, panel_y, panel_x + panel_size, panel_y + panel_size),
            label,
            accent,
        )

    draw.text(
        (80, 1380),
        "说明：左一为改前 Prompt 在同 checkpoint、对应同 seed 下生成的基准图；它是对照图，不是图像条件输入。",
        font=font(19),
        fill=COLORS["muted"],
    )

    output_path = OUTPUT_ROOT / f"case_{spec.slug}.png"
    canvas.save(output_path, optimize=True)
    record = {
        "case": case_number,
        "slug": spec.slug,
        "title": spec.title,
        "group": spec.group,
        "after_index": spec.after_index,
        "before_group": spec.before_group,
        "before_index": spec.before_index,
        "seed": spec.seed,
        "changed_fields": changed,
        "short_change": spec.short_change,
        "rationale": spec.rationale,
        "before_prompt": before_item["text"],
        "after_prompt": after_item["text"],
        "output_file": output_path.name,
        "source_files": {
            "base_before": str(image_specs[0][0].relative_to(PROJECT_ROOT)),
            "image_after": str(image_specs[1][0].relative_to(PROJECT_ROOT)),
            "depth_after": str(image_specs[2][0].relative_to(PROJECT_ROOT)),
            "mask_after": str(image_specs[3][0].relative_to(PROJECT_ROOT)),
        },
    }
    return output_path, record


def render_overview(case_paths: list[Path]) -> Path:
    canvas = Image.new("RGB", (1920, 1080), COLORS["bg"])
    draw = ImageDraw.Draw(canvas)
    draw.text((55, 24), "属性交叉结果｜视觉精选 6 Cases", font=font(38), fill=COLORS["ink"])
    draw.text((57, 76), "点击/打开单页可查看完整 Prompt、变更字段与三路输出", font=font(21), fill=COLORS["muted"])
    thumb_w, thumb_h = 580, 326
    for idx, path in enumerate(case_paths):
        image = Image.open(path).convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        col, row = idx % 3, idx // 3
        x = 55 + col * 625
        y = 130 + row * 435
        canvas.paste(image, (x, y))
        draw.rounded_rectangle((x, y, x + thumb_w, y + thumb_h), radius=10, outline=COLORS["line"], width=3)
        draw.text((x, y + thumb_h + 12), f"Case {idx + 1:02d}  {CASES[idx].slug[3:].replace('_', ' ')}", font=font(22), fill=COLORS["ink"])
    output_path = OUTPUT_ROOT / "overview_6_cases.jpg"
    canvas.save(output_path, quality=92, optimize=True)
    return output_path


def write_manifest(records: list[dict]) -> None:
    payload = {
        "title": "Attribute Cross Showcase Selected V1",
        "checkpoint": "checkpoint-30000",
        "canvas": "2560x1440",
        "selection_count": len(records),
        "selection_policy": [
            "before/after difference is immediately visible",
            "modified prompt fields match the visual direction",
            "generated image has presentation-quality texture and composition",
            "image/depth/mask preserve the same coarse structure",
            "the six cases cover complementary attributes rather than repeating one effect",
        ],
        "cases": records,
    }
    (OUTPUT_ROOT / "selection_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_readme(records: list[dict]) -> None:
    lines = [
        "# 属性交叉结果：视觉精选 6 Cases",
        "",
        "本目录只重排和标注已有 `checkpoint-30000` 结果，没有重新推理，也没有修改任何源图。",
        "",
        "每页结构：完整改前 Prompt｜完整改后 Prompt｜同 seed 改前基准图｜改后 Image｜改后 Depth｜改后 Mask。",
        "",
        "## 文件",
        "",
        "- `overview_6_cases.jpg`：六组总览。",
        "- `case_*.png`：2560×1440 单案例展示页。",
        "- `selection_manifest.json`：完整 Prompt、源文件、索引、seed 和选择依据。",
        "",
        "## 选择顺序与依据",
        "",
    ]
    for record in records:
        lines.extend(
            [
                f"{record['case']}. **{record['title']}**",
                f"   - 变化：{record['short_change']}",
                f"   - 依据：{record['rationale']}",
                f"   - 文件：`{record['output_file']}`",
                "",
            ]
        )
    lines.extend(
        [
            "## 推荐缩减方案",
            "",
            "如果最终只需要 4 组，优先保留 Case 01、02、03、06；它们分别覆盖棒状聚簇、立方密排、稀疏多面体和颜色控制。",
            "",
        ]
    )
    (OUTPUT_ROOT / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    case_paths: list[Path] = []
    records: list[dict] = []
    for case_number, spec in enumerate(CASES, start=1):
        path, record = render_case(spec, case_number)
        case_paths.append(path)
        records.append(record)
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")
    overview_path = render_overview(case_paths)
    print(f"wrote {overview_path.relative_to(PROJECT_ROOT)}")
    write_manifest(records)
    write_readme(records)
    print(f"wrote {OUTPUT_ROOT.relative_to(PROJECT_ROOT) / 'selection_manifest.json'}")
    print(f"wrote {OUTPUT_ROOT.relative_to(PROJECT_ROOT) / 'README.md'}")


if __name__ == "__main__":
    main()
