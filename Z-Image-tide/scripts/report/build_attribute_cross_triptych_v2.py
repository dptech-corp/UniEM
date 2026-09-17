#!/usr/bin/env python3
"""Build six real-source attribute-cross triptychs from existing project outputs.

Each page uses the same comparison order requested for review:

    real source image | original-prompt generation | modified-prompt generation

The script is deterministic and read-only with respect to source artifacts.  It
only writes presentation pages, an overview, and provenance notes to a new v2
output directory.
"""

from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_PLAN = PROJECT_ROOT / "data_samples_zimage/_plans/20260518_071155/post_full.json"
COMBO_PLAN_GLOB = str(PROJECT_ROOT / "data_samples_zimage_prompt_combo/_plans/sampling_plan_shard*of4.json")
METRICS_PATH = PROJECT_ROOT / "data_samples_zimage_prompt_combo/eval/metrics/metrics.jsonl"
BASE_IMAGE_ROOT = PROJECT_ROOT / "data_samples_zimage/gen_tide_image"
NEW_IMAGE_ROOT = PROJECT_ROOT / "data_samples_zimage_prompt_combo/gen_tide_image"
OUTPUT_ROOT = PROJECT_ROOT / "outputs/attribute_cross_showcase_real_triptych_v2"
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
    "source": "#21856C",
    "source_soft": "#E9F6F2",
    "before": "#B76513",
    "before_soft": "#FFF2E3",
    "after": "#2457D6",
    "after_soft": "#EAF0FF",
    "banner": "#E7EDF5",
}


@dataclass(frozen=True)
class CaseSpec:
    slug: str
    title: str
    output_relpath: str
    short_change: str
    rationale: str


CASES = [
    CaseSpec(
        slug="01_sphere_to_rod",
        title="形貌控制｜类球形颗粒 → 棒状颗粒",
        output_relpath="正极_类球形/label/img/333339703369_368728272963_2.png",
        short_change="形貌：近球形 → 细长棒状；尺寸分布：宽分布 → 窄分布",
        rationale="原图与原 Prompt 生成图均为类球形颗粒，新图稳定转成短棒；形貌变化强，背景与材质语汇仍一致。",
    ),
    CaseSpec(
        slug="02_rounded_to_faceted",
        title="形貌控制｜圆形/椭圆颗粒 → 多面体颗粒",
        output_relpath="正极_钴酸锂_截面/label/img/834326282876_605499672293_1.png",
        short_change="形貌：圆形/椭圆 → 棱角多面体；布局：随机分散 → 半定向局部交叉",
        rationale="前两列都呈圆形或椭圆颗粒，第三列转为棱角分明的多面体，是六组中最直观的几何形貌对比之一。",
    ),
    CaseSpec(
        slug="03_sparse_to_clustered",
        title="空间布局｜稀疏分散 → 密集簇集",
        output_relpath="app_分散水滴/label/img/app_lVtIEZY8OQok_MOyphqy46Ozz_2.png",
        short_change="布局：稀疏/中等分散 → 紧密簇集；边界：少接触 → 偶尔接触",
        rationale="原图与原 Prompt 生成图都有大面积空隙，新图变为满画幅密集颗粒；疏密变化无需放大即可辨认。",
    ),
    CaseSpec(
        slug="04_dense_to_sparse",
        title="空间布局｜中高密度分散 → 大空隙稀疏分布",
        output_relpath="不均匀球形/label/img/app_921187827835_374937794080_1.png",
        short_change="布局：中高密度分散 → 大空隙稀疏随机；边界：少量接触 → 偶尔接触",
        rationale="三列都保持光滑球形，新图颗粒数量显著减少、黑色空隙明显扩大；在总览缩略图尺度也能直接辨认。",
    ),
    CaseSpec(
        slug="05_grayscale_to_sepia",
        title="视觉风格｜灰度电镜 → 暖棕色调",
        output_relpath="分子筛_立方体/label/img/860626038297_431145718929_2.png",
        short_change="视觉风格：高对比灰度 → 暖棕色调；质量：轻微模糊 → 清晰高对比",
        rationale="立方/方块形貌在三列中一致，主要差异集中在灰度到暖棕色调，结构干扰较小，适合展示风格属性。",
    ),
    CaseSpec(
        slug="06_smooth_to_rough",
        title="表面与边界｜平滑弱纹理 → 粗糙颗粒纹理",
        output_relpath="s_磁性材料/label/img/c_gjxtyc_magnetic_bse_176647609760_357203218094_0.png",
        short_change="表面：平滑弱纹理 → 粗糙颗粒纹理；边界：局部模糊 → 清晰可分",
        rationale="三列都保持紧密多边形颗粒，新图表面颗粒感和边界同时增强；变化集中、结构对应关系清楚。",
    ),
]


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_PATH), size=size)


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


def load_records() -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    with BASE_PLAN.open(encoding="utf-8") as handle:
        base_samples = json.load(handle)["samples"]
    base_by_source = {
        item["file_name"]: item
        for item in base_samples
        if item.get("variable_value") == "structural"
    }

    combo_by_relpath: dict[str, dict] = {}
    for plan_path in sorted(glob.glob(COMBO_PLAN_GLOB)):
        with Path(plan_path).open(encoding="utf-8") as handle:
            for item in json.load(handle)["samples"]:
                combo_by_relpath[item["output_relpath"]] = item

    metrics_by_stem: dict[str, dict] = {}
    with METRICS_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            metrics_by_stem[str(Path(item["file_name"]).with_suffix(""))] = item
    return base_by_source, combo_by_relpath, metrics_by_stem


def wrap_pixels(
    draw: ImageDraw.ImageDraw,
    text: str,
    text_font: ImageFont.FreeTypeFont,
    width: int,
) -> list[str]:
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


def wrap_chars(
    draw: ImageDraw.ImageDraw,
    text: str,
    text_font: ImageFont.FreeTypeFont,
    width: int,
) -> list[str]:
    lines: list[str] = []
    current = ""
    for char in text:
        trial = current + char
        if current and draw.textlength(trial, font=text_font) > width:
            lines.append(current)
            current = char
        else:
            current = trial
    if current:
        lines.append(current)
    return lines or [""]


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


def prompt_layout(
    draw: ImageDraw.ImageDraw,
    fields: dict[str, str],
    changed: set[str],
    width: int,
    max_height: int,
) -> tuple[ImageFont.FreeTypeFont, list[tuple[str, list[str], bool]], int, int]:
    for size in range(21, 14, -1):
        text_font = font(size)
        key_width = round(
            max(
                draw.textlength(f"{FIELD_ZH.get(key, key)} / {key}", font=text_font)
                for key in FIELD_ORDER
                if key in fields
            )
            + 25
        )
        line_height = size + 7
        rows: list[tuple[str, list[str], bool]] = []
        total = 0
        for key in FIELD_ORDER:
            if key not in fields:
                continue
            lines = wrap_pixels(draw, fields[key], text_font, width - key_width - 28)
            rows.append((key, lines, key in changed))
            total += max(1, len(lines)) * line_height + 4
        if total <= max_height:
            return text_font, rows, line_height, key_width
    raise RuntimeError("Prompt text could not be fitted")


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
    draw.rounded_rectangle(box, radius=20, fill=COLORS["card"], outline=COLORS["line"], width=2)
    draw.rounded_rectangle((x0, y0, x1, y0 + 55), radius=20, fill=accent)
    draw.rectangle((x0, y0 + 28, x1, y0 + 55), fill=accent)
    draw.text((x0 + 24, y0 + 11), heading, font=font(27), fill="#FFFFFF")

    inner_x = x0 + 20
    inner_y = y0 + 68
    inner_w = x1 - x0 - 40
    inner_h = y1 - inner_y - 14
    text_font, rows, line_height, key_width = prompt_layout(
        draw, fields, changed, inner_w, inner_h
    )
    y = inner_y
    for key, lines, is_changed in rows:
        row_h = max(1, len(lines)) * line_height + 2
        if is_changed:
            draw.rounded_rectangle(
                (inner_x - 7, y - 2, inner_x + inner_w + 7, y + row_h),
                radius=8,
                fill=changed_bg,
            )
        key_label = f"{FIELD_ZH.get(key, key)} / {key}"
        draw.text((inner_x, y), key_label, font=text_font, fill=accent if is_changed else COLORS["muted"])
        for line_index, line in enumerate(lines):
            draw.text(
                (inner_x + key_width, y + line_index * line_height),
                line,
                font=text_font,
                fill=COLORS["ink"],
            )
        y += row_h + 2


def draw_image_panel(
    canvas: Image.Image,
    path: Path,
    box: tuple[int, int, int, int],
    label: str,
    note: str,
    accent: str,
) -> None:
    draw = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = box
    draw.text((x0, y0 - 52), label, font=font(29), fill=accent)
    note_width = draw.textlength(note, font=font(19))
    draw.text((x1 - note_width, y0 - 43), note, font=font(19), fill=COLORS["muted"])
    panel = fit_image(path, (x1 - x0, y1 - y0))
    canvas.paste(panel, (x0, y0))
    draw.rounded_rectangle(box, radius=14, outline=accent, width=4)


def category_from_source(path: Path) -> str:
    parts = list(path.parts)
    if "data_v1_all_remove_bar" in parts:
        index = parts.index("data_v1_all_remove_bar")
        if index + 1 < len(parts):
            return parts[index + 1]
    return path.parent.parent.parent.name


def project_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def render_case(
    spec: CaseSpec,
    case_number: int,
    base_by_source: dict[str, dict],
    combo_by_relpath: dict[str, dict],
    metrics_by_stem: dict[str, dict],
) -> tuple[Path, dict]:
    combo = combo_by_relpath[spec.output_relpath]
    base = base_by_source[combo["file_name"]]
    original_path = Path(combo["file_name"])
    base_path = BASE_IMAGE_ROOT / base["output_relpath"]
    new_path = NEW_IMAGE_ROOT / combo["output_relpath"]
    for path in (original_path, base_path, new_path):
        if not path.exists():
            raise FileNotFoundError(path)

    before_fields = parse_prompt(base["text"])
    after_fields = parse_prompt(combo["text"])
    changed = changed_fields(before_fields, after_fields)
    metric_key = str(Path(combo["output_relpath"]).with_suffix(""))
    metrics = metrics_by_stem.get(metric_key, {})
    category = category_from_source(original_path)

    canvas = Image.new("RGB", CANVAS_SIZE, COLORS["bg"])
    draw = ImageDraw.Draw(canvas)
    draw.text((80, 32), f"Case {case_number:02d}  {spec.title}", font=font(43), fill=COLORS["ink"])
    draw.text(
        (82, 91),
        "真实原图仅作参照；中、右两列分别由原 Prompt 与新 Prompt 生成",
        font=font(23),
        fill=COLORS["muted"],
    )

    draw.rounded_rectangle((80, 130, 2480, 222), radius=18, fill=COLORS["banner"])
    changed_names = " · ".join(f"{FIELD_ZH.get(key, key)} ({key})" for key in changed)
    draw.text((106, 142), f"变更字段：{changed_names}", font=font(24), fill=COLORS["ink"])
    draw.text((106, 181), spec.short_change, font=font(22), fill=COLORS["after"])
    metric_text = f"新图 IoU {metrics['iou']:.3f}" if "iou" in metrics else ""
    if metric_text:
        metric_width = draw.textlength(metric_text, font=font(20))
        draw.text((2450 - metric_width, 145), metric_text, font=font(20), fill=COLORS["muted"])

    draw_prompt_card(
        canvas,
        (80, 245, 1248, 625),
        "原 Prompt / Original",
        before_fields,
        set(changed),
        COLORS["before"],
        COLORS["before_soft"],
    )
    draw_prompt_card(
        canvas,
        (1312, 245, 2480, 625),
        "新 Prompt / Modified",
        after_fields,
        set(changed),
        COLORS["after"],
        COLORS["after_soft"],
    )

    image_specs = [
        (original_path, "真实原图", "reference", COLORS["source"]),
        (base_path, "原 Prompt 生成图", "baseline", COLORS["before"]),
        (new_path, "新 Prompt 生成图", "modified", COLORS["after"]),
    ]
    panel_y = 692
    panel_size = 700
    panel_xs = [80, 930, 1780]
    for panel_x, (path, label, note, accent) in zip(panel_xs, image_specs):
        draw_image_panel(
            canvas,
            path,
            (panel_x, panel_y, panel_x + panel_size, panel_y + panel_size),
            label,
            note,
            accent,
        )

    draw.text(
        (82, 1411),
        f"来源类别：{category}  ·  三列均直接读取现有项目文件，未重新推理",
        font=font(18),
        fill=COLORS["muted"],
    )

    output_path = OUTPUT_ROOT / f"case_{spec.slug}.png"
    canvas.save(output_path, optimize=True)
    record = {
        "case": case_number,
        "slug": spec.slug,
        "title": spec.title,
        "category": category,
        "changed_fields": changed,
        "short_change": spec.short_change,
        "selection_rationale": spec.rationale,
        "original_prompt": base["text"],
        "new_prompt": combo["text"],
        "replacement_values": combo.get("replacement_values", {}),
        "metrics": {key: metrics[key] for key in ("ap", "iou", "dice", "bg") if key in metrics},
        "output_page": output_path.name,
        "source_files": {
            "real_original": project_path(original_path),
            "original_prompt_generation": project_path(base_path),
            "new_prompt_generation": project_path(new_path),
        },
        "plan_records": {
            "base_output_relpath": base["output_relpath"],
            "new_output_relpath": combo["output_relpath"],
            "source_line": combo.get("source_line"),
            "combo_idx": combo.get("combo_idx"),
        },
    }
    return output_path, record


def render_overview(records: list[dict], resolved_paths: list[tuple[Path, Path, Path]]) -> Path:
    width, height = 2400, 1600
    canvas = Image.new("RGB", (width, height), COLORS["bg"])
    draw = ImageDraw.Draw(canvas)
    draw.text((48, 26), "属性交叉结果｜真实原图 × 原 Prompt × 新 Prompt", font=font(46), fill=COLORS["ink"])
    draw.text((50, 87), "视觉精选 6 组｜完整 Prompt 与变更字段见各单页", font=font(24), fill=COLORS["muted"])

    tile_w, tile_h = 756, 690
    image_size = 220
    gap = 20
    for index, (record, paths) in enumerate(zip(records, resolved_paths)):
        col, row = index % 3, index // 3
        x = 46 + col * 784
        y = 142 + row * 718
        draw.rounded_rectangle((x, y, x + tile_w, y + tile_h), radius=20, fill=COLORS["card"], outline=COLORS["line"], width=2)
        draw.text((x + 22, y + 18), f"Case {index + 1:02d}  {record['title']}", font=font(27), fill=COLORS["ink"])

        image_y = y + 100
        labels = [("真实原图", COLORS["source"]), ("原 Prompt", COLORS["before"]), ("新 Prompt", COLORS["after"])]
        for image_index, (path, (label, accent)) in enumerate(zip(paths, labels)):
            image_x = x + 22 + image_index * (image_size + gap)
            draw.text((image_x, image_y - 29), label, font=font(19), fill=accent)
            panel = fit_image(path, (image_size, image_size))
            canvas.paste(panel, (image_x, image_y))
            draw.rounded_rectangle((image_x, image_y, image_x + image_size, image_y + image_size), radius=8, outline=accent, width=3)

        field_text = "变更：" + "、".join(FIELD_ZH.get(key, key) for key in record["changed_fields"])
        draw.text((x + 22, y + 348), field_text, font=font(21), fill=COLORS["after"])
        change_font = font(20)
        change_lines = wrap_chars(draw, record["short_change"], change_font, tile_w - 44)
        line_y = y + 390
        for line in change_lines[:3]:
            draw.text((x + 22, line_y), line, font=change_font, fill=COLORS["ink"])
            line_y += 29

        rationale_font = font(19)
        rationale_lines = wrap_chars(draw, "入选依据：" + record["selection_rationale"], rationale_font, tile_w - 44)
        line_y = max(line_y + 12, y + 495)
        for line in rationale_lines[:5]:
            draw.text((x + 22, line_y), line, font=rationale_font, fill=COLORS["muted"])
            line_y += 27

    output_path = OUTPUT_ROOT / "overview_6_cases.jpg"
    canvas.save(output_path, quality=94, optimize=True)
    return output_path


def write_manifest(records: list[dict]) -> Path:
    payload = {
        "title": "Attribute Cross Showcase — Real / Original Prompt / New Prompt",
        "version": "v2",
        "canvas": "2560x1440",
        "selection_count": len(records),
        "generation_note": "No new inference. All three image columns are existing project artifacts; source files are unchanged.",
        "column_order": [
            "real_original",
            "original_prompt_generation",
            "new_prompt_generation",
        ],
        "selection_policy": [
            "real source and both generations are visually legible",
            "the original-prompt generation reflects the source's main structure",
            "the new-prompt generation visibly follows the changed attributes",
            "the before/after contrast is obvious without relying on metrics",
            "the six cases cover complementary attribute families",
        ],
        "cases": records,
    }
    path = OUTPUT_ROOT / "selection_manifest.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def write_readme(records: list[dict]) -> Path:
    lines = [
        "# 属性交叉结果：三列真实对照版",
        "",
        "本目录按 `真实原图｜原 Prompt 生成图｜新 Prompt 生成图` 统一排版。",
        "",
        "所有图片均来自项目中的现有文件；没有重新推理、没有修改源图。真实原图只作参照，中、右两列是文本生成结果。",
        "",
        "## 文件",
        "",
        "- `overview_6_cases.jpg`：六组总览。",
        "- `case_*.png`：2560×1440 单案例页，包含完整原/新 Prompt 和变更字段高亮。",
        "- `selection_manifest.json`：Prompt、三列源路径、替换值、指标和选择依据。",
        "",
        "## 入选案例与依据",
        "",
    ]
    for record in records:
        lines.extend(
            [
                f"{record['case']}. **{record['title']}**",
                f"   - 变化：{record['short_change']}",
                f"   - 依据：{record['selection_rationale']}",
                f"   - 页面：`{record['output_page']}`",
                "",
            ]
        )
    lines.extend(
        [
            "## 若只保留 4 组",
            "",
            "建议优先 Case 01、02、03、05：分别覆盖棒状形貌、多面体形貌、空间密度和色调风格，视觉对比最直接。",
            "",
        ]
    )
    path = OUTPUT_ROOT / "README.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    base_by_source, combo_by_relpath, metrics_by_stem = load_records()
    records: list[dict] = []
    resolved_paths: list[tuple[Path, Path, Path]] = []

    for case_number, spec in enumerate(CASES, start=1):
        output_path, record = render_case(
            spec,
            case_number,
            base_by_source,
            combo_by_relpath,
            metrics_by_stem,
        )
        records.append(record)
        source_files = record["source_files"]
        original_path = Path(source_files["real_original"])
        if not original_path.is_absolute():
            original_path = PROJECT_ROOT / original_path
        resolved_paths.append(
            (
                original_path,
                PROJECT_ROOT / source_files["original_prompt_generation"],
                PROJECT_ROOT / source_files["new_prompt_generation"],
            )
        )
        print(f"wrote {output_path.relative_to(PROJECT_ROOT)}")

    overview_path = render_overview(records, resolved_paths)
    manifest_path = write_manifest(records)
    readme_path = write_readme(records)
    print(f"wrote {overview_path.relative_to(PROJECT_ROOT)}")
    print(f"wrote {manifest_path.relative_to(PROJECT_ROOT)}")
    print(f"wrote {readme_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
