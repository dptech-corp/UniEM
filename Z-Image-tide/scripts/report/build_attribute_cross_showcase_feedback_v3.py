#!/usr/bin/env python3
"""Build the feedback-driven 16-case attribute comparison booklet.

The booklet is assembled from artifacts that already exist in the project:

    real source image | original-prompt generation | new-prompt generation

Four attribute families are shown, with four deliberately different source
examples in each family. The color family uses the dedicated color-style
experiment and its neutral-grayscale member as a controlled baseline. No
model inference is performed by this script and no source artifact is edited.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[2]
V2_SCRIPT = PROJECT_ROOT / "scripts/report/build_attribute_cross_triptych_v2.py"
OUTPUT_ROOT = PROJECT_ROOT / "outputs/attribute_cross_showcase_feedback_v3"

COLOR_PLAN = PROJECT_ROOT / "data_samples_zimage_color_style_combo_all_random/sampling_plan.json"
COLOR_METRICS = PROJECT_ROOT / "data_samples_zimage_color_style_combo_all_random/eval/metrics/metrics.jsonl"
COLOR_IMAGE_ROOT = PROJECT_ROOT / "data_samples_zimage_color_style_combo_all_random/gen_tide_image"


def load_v2_helpers() -> Any:
    """Load the tested drawing helpers without making scripts a package."""
    spec = importlib.util.spec_from_file_location("triptych_v2_helpers", V2_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load helper script: {V2_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolves the module namespace through sys.modules while the
    # imported helper is being executed.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


V2 = load_v2_helpers()

# The existing helper handles compact Chinese/English prompt cards. Add the
# color-only field to the same ordering so it is highlighted consistently.
V2.FIELD_ORDER[:] = [
    "imaging_style",
    "visual_style",
    "subject",
    "morphology",
    "size_distribution",
    "spatial_layout",
    "surface_texture",
    "boundary_cues",
    "image_quality",
    "color_style",
]
V2.FIELD_ZH["color_style"] = "颜色风格"

COLORS = V2.COLORS

CATEGORY_INFO = {
    "morphology": {
        "name": "形貌 / 结构",
        "accent": "#6D4C41",
        "soft": "#F2EAE7",
        "description": "改变颗粒或结构的几何形态；同类案例刻意使用不同源类别。",
    },
    "layout": {
        "name": "空间布局 / 密度",
        "accent": "#00796B",
        "soft": "#E6F5F1",
        "description": "改变疏密、聚集和空隙分布；重点看颗粒在画面中的组织方式。",
    },
    "texture_boundary": {
        "name": "表面纹理 / 边界",
        "accent": "#7B4FA3",
        "soft": "#F1EAF8",
        "description": "保持主体轮廓，突出表面颗粒感、边缘清晰度和接触关系。",
    },
    "color_style": {
        "name": "颜色风格",
        "accent": "#C62828",
        "soft": "#FCEBEC",
        "description": "使用专门的颜色风格实验，优先选择暗红、深绯红、深蓝和青色强变化。",
    },
}


@dataclass(frozen=True)
class CaseSpec:
    category: str
    slug: str
    title: str
    kind: str
    new_relpath: str
    short_change: str
    rationale: str
    neutral_relpath: str | None = None


# The first two morphology and first two layout cases, plus the first texture
# case, preserve the visually accepted v2 examples. The remaining examples
# expand coverage while changing the source category and visual vocabulary.
CASES = [
    # 形貌 / 结构
    CaseSpec(
        "morphology",
        "01_sphere_to_rod",
        "形貌控制｜类球形颗粒 → 棒状颗粒",
        "structural",
        "正极_类球形/label/img/333339703369_368728272963_2.png",
        "形貌：近球形 → 细长棒状；尺寸：宽分布 → 窄分布",
        "三列的主体类别对应清楚，新图把圆润颗粒稳定改成短棒，轮廓变化无需放大即可辨认。",
    ),
    CaseSpec(
        "morphology",
        "02_rounded_to_faceted",
        "形貌控制｜圆形/椭圆颗粒 → 多面体颗粒",
        "structural",
        "正极_钴酸锂_截面/label/img/834326282876_605499672293_1.png",
        "形貌：圆形/椭圆 → 棱角多面体；布局：随机分散 → 半定向局部交叉",
        "前两列是圆形或椭圆颗粒，第三列转为棱角分明的多面体，与上一组的棒状变化明显不同。",
    ),
    CaseSpec(
        "morphology",
        "03_pillars_to_granular",
        "形貌控制｜柱状结构 → 不规则颗粒团聚",
        "structural",
        "pubdt_NFFA-EUROPE_nanowires_few/label/img/p_839363052258_354671763174_2.png",
        "形貌：柱状/细长结构 → 不规则颗粒团聚；布局：分散 → 分区簇集",
        "源图是少量细长柱状结构，新图变成颗粒团聚斑块，和球形、棱角形案例的几何语汇完全不同。",
    ),
    CaseSpec(
        "morphology",
        "04_particles_to_fibrous",
        "形貌控制｜分散颗粒 → 纤维网络",
        "structural",
        "app_分散水滴/label/img/app_FmrYrZNelqzM_H4yxILWgR2iX_2.png",
        "形貌：离散颗粒 → 细纤维网络；布局：分散 → 高密度簇集",
        "新图呈现连续的纤维/网状结构，视觉上与前三组的离散颗粒、柱状结构都不重复。",
    ),
    # 空间布局 / 密度
    CaseSpec(
        "layout",
        "01_sparse_to_clustered",
        "空间布局｜稀疏分散 → 密集簇集",
        "structural",
        "app_分散水滴/label/img/app_lVtIEZY8OQok_MOyphqy46Ozz_2.png",
        "布局：稀疏/中等分散 → 紧密簇集；边界：少接触 → 偶尔接触",
        "原图和原 Prompt 图都留有大面积空隙，新图变为满画幅密集颗粒，疏密差异非常直接。",
    ),
    CaseSpec(
        "layout",
        "02_dense_to_sparse",
        "空间布局｜中高密度分散 → 大空隙稀疏分布",
        "structural",
        "不均匀球形/label/img/app_921187827835_374937794080_1.png",
        "布局：中高密度分散 → 大空隙稀疏随机；边界：少量接触 → 偶尔接触",
        "三列保持光滑球形作为参照，新图颗粒数量减少、黑色空隙扩大，布局变化不依赖形貌变化来解释。",
    ),
    CaseSpec(
        "layout",
        "03_uniform_dense_to_sparse",
        "空间布局｜均匀密集 → 大空隙稀疏",
        "structural",
        "均匀球形/label/img/app_690065301398_167536640724_1.png",
        "布局：均匀密集排列 → 稀疏随机分布；视觉风格：暗底 → 亮底",
        "这是规则球形阵列的另一种源图，第三列明显只剩少量大颗粒；与不均匀球形案例的源结构不同。",
    ),
    CaseSpec(
        "layout",
        "04_sparse_clusters_to_dense_field",
        "空间布局｜稀疏簇状 → 高密度填充",
        "structural",
        "s_细胞荧光染色/label/img/c_nyy_ct_268501537028_469628904326_3.png",
        "布局：稀疏簇状分布 → 高密度填充场；风格：暗背景 → 亮背景",
        "源图只有几处小簇，第三列形成连续的高密度颗粒场，作为布局类中与前三组不同的稀疏→密集方向。",
    ),
    # 表面纹理 / 边界
    CaseSpec(
        "texture_boundary",
        "01_smooth_to_rough_cells",
        "表面与边界｜平滑弱纹理 → 粗糙颗粒纹理",
        "structural",
        "s_磁性材料/label/img/c_gjxtyc_magnetic_bse_176647609760_357203218094_0.png",
        "表面：平滑弱纹理 → 粗糙颗粒纹理；边界：局部模糊 → 清晰可分",
        "三列都保持紧密多边形颗粒，新图的表面颗粒感和边界分离度同时增强，属性定位集中。",
    ),
    CaseSpec(
        "texture_boundary",
        "02_nanotube_interior_texture",
        "表面与边界｜纳米管平滑内壁 → 弥散低细节内壁",
        "structural",
        "单根纳米管/benchmark/img/852194945143_433452798144_1.png",
        "表面：平滑内壁 → 弥散低细节；边界：清晰分离 → 多处接触",
        "主体是单根斜向纳米管，轮廓和构图保持稳定，纹理/边界变化可独立观察，和多边形颗粒不相似。",
    ),
    CaseSpec(
        "texture_boundary",
        "03_faceted_to_grainy",
        "表面与边界｜多面体平滑面 → 粗糙噪声面",
        "structural",
        "s_金刚石颗粒/label/img/c_zxx_375545252170_615874869726_3.png",
        "表面：平滑面 → 粒状噪声纹理；边界：分离 → 多处接触",
        "保留大型多面体的几何轮廓，只把面内质感变粗糙，和纳米管、孔隙网络的主体形状有明显区分。",
    ),
    CaseSpec(
        "texture_boundary",
        "04_porous_network_grain",
        "表面与边界｜孔隙网络清晰边缘 → 粗糙柔边",
        "structural",
        "孔隙/label/img/684873196257_084143080772_0.png",
        "表面：平滑 → 粒状噪声；边界：清晰 → 柔和但可分",
        "主体仍是互联多孔网络，变化集中在孔壁纹理和边缘过渡，作为纹理类的第四种独立结构。",
    ),
    # 颜色风格（neutral baseline + strong color output）
    CaseSpec(
        "color_style",
        "01_dark_red_angular",
        "颜色风格｜中性灰度 → 暗红",
        "color",
        "合金_硬质合金截面/benchmark/img/aigc_poly_395269014383_423704887353_prompt00_color_style_dark_red_tint.png",
        "颜色：中性灰度 → 强暗红；角状颗粒结构保持同一提示条件",
        "红色变化饱和且覆盖整幅图，角状颗粒仍可追踪；作为颜色组的第一组，色差最醒目。",
        "合金_硬质合金截面/benchmark/img/aigc_poly_395269014383_423704887353_prompt00_color_style_neutral_grayscale.png",
    ),
    CaseSpec(
        "color_style",
        "02_deep_crimson_aggregate",
        "颜色风格｜中性灰度 → 深绯红",
        "color",
        "正极_团聚_类球形颗粒/label/img/161298049905_512209116745_prompt02_color_style_deep_crimson_tint.png",
        "颜色：中性灰度 → 深绯红；团聚颗粒形貌保持",
        "深绯红覆盖团聚颗粒但仍保留颗粒层次，源结构是粗糙团聚体，与第一组的角状平面颗粒不同。",
        "正极_团聚_类球形颗粒/label/img/161298049905_512209116745_prompt02_color_style_neutral_grayscale.png",
    ),
    CaseSpec(
        "color_style",
        "03_dark_blue_cubes",
        "颜色风格｜中性灰度 → 深蓝",
        "color",
        "分子筛_立方体/benchmark/img/384196571580_978640288905_prompt01_color_style_dark_blue_tint.png",
        "颜色：中性灰度 → 强深蓝；立方/菱形颗粒结构保持",
        "深蓝色调与前两组红色形成清楚的色相对照，立方/菱形颗粒提供不同的几何结构。",
        "分子筛_立方体/benchmark/img/384196571580_978640288905_prompt01_color_style_neutral_grayscale.png",
    ),
    CaseSpec(
        "color_style",
        "04_cyan_grains",
        "颜色风格｜中性灰度 → 青色",
        "color",
        "s_qzl_sem_wo3_颗粒/label/img/c_qzl_wo3_461335799236_391797184903_prompt02_color_style_cyan_tint.png",
        "颜色：中性灰度 → 高饱和青色；细颗粒装配结构保持",
        "青色变化非常强，同时使用细颗粒密集装配这一不同源类别，避免四组都像同一种大颗粒换色。",
        "s_qzl_sem_wo3_颗粒/label/img/c_qzl_wo3_461335799236_391797184903_prompt02_color_style_neutral_grayscale.png",
    ),
]


def load_color_records() -> tuple[dict[str, dict], dict[str, dict]]:
    payload = json.loads(COLOR_PLAN.read_text(encoding="utf-8"))
    samples = payload["samples"] if isinstance(payload, dict) else payload
    by_relpath = {item["output_relpath"]: item for item in samples}
    metrics: dict[str, dict] = {}
    with COLOR_METRICS.open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            metrics[str(Path(item["file_name"]).with_suffix(""))] = item
    return by_relpath, metrics


def project_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def metric_for(relpath: str, metrics: dict[str, dict]) -> dict:
    return metrics.get(str(Path(relpath).with_suffix("")), {})


def resolve_case(
    spec: CaseSpec,
    base_by_source: dict[str, dict],
    combo_by_relpath: dict[str, dict],
    structural_metrics: dict[str, dict],
    color_by_relpath: dict[str, dict],
    color_metrics: dict[str, dict],
) -> dict:
    if spec.kind == "structural":
        combo = combo_by_relpath[spec.new_relpath]
        base = base_by_source[combo["file_name"]]
        original_path = Path(combo["file_name"])
        baseline_path = V2.BASE_IMAGE_ROOT / base["output_relpath"]
        new_path = V2.NEW_IMAGE_ROOT / combo["output_relpath"]
        before_prompt = base["text"]
        after_prompt = combo["text"]
        replacement_values = combo.get("replacement_values", {})
        metrics = metric_for(combo["output_relpath"], structural_metrics)
        baseline_mode = "structural baseline from original variable plan"
        plan_records = {
            "base_output_relpath": base["output_relpath"],
            "new_output_relpath": combo["output_relpath"],
            "source_line": combo.get("source_line"),
            "combo_idx": combo.get("combo_idx"),
        }
    else:
        item = color_by_relpath[spec.new_relpath]
        neutral = color_by_relpath[spec.neutral_relpath or ""]
        if item["file_name"] != neutral["file_name"]:
            raise ValueError(f"color baseline is not same source: {spec.slug}")
        original_path = Path(item["file_name"])
        baseline_path = COLOR_IMAGE_ROOT / neutral["output_relpath"]
        new_path = COLOR_IMAGE_ROOT / item["output_relpath"]
        before_prompt = neutral["text"]
        after_prompt = item["text"]
        replacement_values = {"color_style": item.get("color_style", "unknown")}
        metrics = metric_for(item["output_relpath"], color_metrics)
        baseline_mode = "same-source neutral grayscale member of color-style experiment"
        plan_records = {
            "neutral_output_relpath": neutral["output_relpath"],
            "new_output_relpath": item["output_relpath"],
            "source_line": item.get("source_line"),
            "leaf_prompt_idx": item.get("leaf_prompt_idx"),
            "neutral_color_style": neutral.get("color_style"),
            "new_color_style": item.get("color_style"),
        }

    paths = (original_path, baseline_path, new_path)
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"{spec.slug}: {path}")
    before_fields = V2.parse_prompt(before_prompt)
    after_fields = V2.parse_prompt(after_prompt)
    changed = V2.changed_fields(before_fields, after_fields)
    category_source = V2.category_from_source(original_path)
    return {
        "paths": paths,
        "before_prompt": before_prompt,
        "after_prompt": after_prompt,
        "before_fields": before_fields,
        "after_fields": after_fields,
        "changed": changed,
        "metrics": metrics,
        "replacement_values": replacement_values,
        "category_source": category_source,
        "baseline_mode": baseline_mode,
        "plan_records": plan_records,
    }


def render_page(spec: CaseSpec, case_number: int, resolved: dict) -> tuple[Path, dict]:
    info = CATEGORY_INFO[spec.category]
    original_path, baseline_path, new_path = resolved["paths"]
    changed = resolved["changed"]
    changed_set = set(changed)
    metrics = resolved["metrics"]

    page_dir = OUTPUT_ROOT / spec.category
    page_dir.mkdir(parents=True, exist_ok=True)
    page_path = page_dir / f"case_{spec.slug}.png"

    canvas = Image.new("RGB", V2.CANVAS_SIZE, COLORS["bg"])
    draw = ImageDraw.Draw(canvas)
    draw.text((80, 32), f"Case {case_number:02d}  {spec.title}", font=V2.font(43), fill=COLORS["ink"])
    subtitle = "三列顺序：真实原图｜原 Prompt 生成图｜新 Prompt 生成图"
    if spec.kind == "color":
        subtitle += "；颜色组中列为同源 neutral grayscale 控制基线"
    draw.text((82, 91), subtitle, font=V2.font(23), fill=COLORS["muted"])

    draw.rounded_rectangle((80, 130, 2480, 222), radius=18, fill=info["soft"])
    changed_names = " · ".join(f"{V2.FIELD_ZH.get(key, key)} ({key})" for key in changed)
    draw.text((106, 142), f"变更字段：{changed_names}", font=V2.font(24), fill=COLORS["ink"])
    draw.text((106, 181), spec.short_change, font=V2.font(22), fill=info["accent"])
    if "iou" in metrics:
        metric_text = f"新图 IoU {metrics['iou']:.3f}"
        metric_width = draw.textlength(metric_text, font=V2.font(20))
        draw.text((2450 - metric_width, 145), metric_text, font=V2.font(20), fill=COLORS["muted"])

    V2.draw_prompt_card(
        canvas,
        (80, 245, 1248, 625),
        "原 Prompt / Original",
        resolved["before_fields"],
        changed_set,
        COLORS["before"],
        COLORS["before_soft"],
    )
    V2.draw_prompt_card(
        canvas,
        (1312, 245, 2480, 625),
        "新 Prompt / Modified",
        resolved["after_fields"],
        changed_set,
        COLORS["after"],
        COLORS["after_soft"],
    )

    image_specs = [
        (original_path, "真实原图", "reference", COLORS["source"]),
        (
            baseline_path,
            "原 Prompt 生成图",
            "neutral baseline" if spec.kind == "color" else "baseline",
            COLORS["before"],
        ),
        (new_path, "新 Prompt 生成图", "modified", COLORS["after"]),
    ]
    panel_y = 692
    panel_size = 700
    panel_font = V2.font(19)
    for panel_x, (path, label, note, panel_accent) in zip((80, 930, 1780), image_specs):
        x0, y0, x1, y1 = panel_x, panel_y, panel_x + panel_size, panel_y + panel_size
        panel = V2.fit_image(path, (panel_size, panel_size))
        canvas.paste(panel, (x0, y0))
        draw.rounded_rectangle((x0, y0, x1, y1), radius=14, outline=panel_accent, width=4)
        draw.text((x0, y0 - 52), label, font=V2.font(29), fill=panel_accent)
        note_width = draw.textlength(note, font=panel_font)
        draw.text((x1 - note_width, y0 - 43), note, font=panel_font, fill=COLORS["muted"])

    footer = f"来源类别：{resolved['category_source']}  ·  三列均直接读取现有项目文件，未重新推理"
    draw.text((82, 1411), footer, font=V2.font(18), fill=COLORS["muted"])
    canvas.save(page_path, optimize=True)

    record = {
        "case": case_number,
        "category": spec.category,
        "category_name": info["name"],
        "slug": spec.slug,
        "title": spec.title,
        "kind": spec.kind,
        "changed_fields": changed,
        "short_change": spec.short_change,
        "selection_rationale": spec.rationale,
        "baseline_mode": resolved["baseline_mode"],
        "original_prompt": resolved["before_prompt"],
        "new_prompt": resolved["after_prompt"],
        "replacement_values": resolved["replacement_values"],
        "metrics": {
            key: resolved["metrics"][key]
            for key in ("ap", "iou", "dice", "bg")
            if key in resolved["metrics"]
        },
        "output_page": str(page_path.relative_to(OUTPUT_ROOT)),
        "source_files": {
            "real_original": project_path(original_path),
            "original_prompt_generation": project_path(baseline_path),
            "new_prompt_generation": project_path(new_path),
        },
        "plan_records": resolved["plan_records"],
    }
    return page_path, record


def draw_mini_triptych(
    canvas: Image.Image,
    paths: tuple[Path, Path, Path],
    x: int,
    y: int,
    size: int,
) -> None:
    draw = ImageDraw.Draw(canvas)
    labels = (("真实原图", COLORS["source"]), ("原 Prompt", COLORS["before"]), ("新 Prompt", COLORS["after"]))
    gap = 14
    for index, (path, (label, accent)) in enumerate(zip(paths, labels)):
        xx = x + index * (size + gap)
        draw.text((xx, y - 29), label, font=V2.font(18), fill=accent)
        canvas.paste(V2.fit_image(path, (size, size)), (xx, y))
        draw.rounded_rectangle((xx, y, xx + size, y + size), radius=8, outline=accent, width=3)


def render_category_overview(
    category: str,
    records: list[dict],
    resolved_by_slug: dict[str, dict],
) -> Path:
    info = CATEGORY_INFO[category]
    width, height = 2400, 1500
    canvas = Image.new("RGB", (width, height), COLORS["bg"])
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (48, 26),
        f"{info['name']}｜真实原图 × 原 Prompt × 新 Prompt",
        font=V2.font(45),
        fill=COLORS["ink"],
    )
    draw.text((50, 87), info["description"], font=V2.font(23), fill=COLORS["muted"])
    tile_w, tile_h = 1120, 625
    for index, record in enumerate(records):
        col, row = index % 2, index // 2
        x, y = 48 + col * 1178, 142 + row * 665
        draw.rounded_rectangle(
            (x, y, x + tile_w, y + tile_h),
            radius=20,
            fill=COLORS["card"],
            outline=COLORS["line"],
            width=2,
        )
        draw.text((x + 22, y + 18), f"Case {record['case']:02d}  {record['title']}", font=V2.font(26), fill=COLORS["ink"])
        draw_mini_triptych(canvas, resolved_by_slug[record["slug"]]["paths"], x + 22, y + 102, 290)
        draw.text(
            (x + 22, y + 440),
            "变更：" + "、".join(V2.FIELD_ZH.get(key, key) for key in record["changed_fields"]),
            font=V2.font(20),
            fill=info["accent"],
        )
        change_lines = V2.wrap_chars(draw, record["short_change"], V2.font(19), tile_w - 44)
        for line_index, line in enumerate(change_lines[:2]):
            draw.text((x + 22, y + 473 + line_index * 26), line, font=V2.font(19), fill=COLORS["ink"])
        rationale = "入选依据：" + record["selection_rationale"]
        rationale_lines = V2.wrap_chars(draw, rationale, V2.font(17), tile_w - 44)
        for line_index, line in enumerate(rationale_lines[:2]):
            draw.text((x + 22, y + 535 + line_index * 24), line, font=V2.font(17), fill=COLORS["muted"])
    path = OUTPUT_ROOT / f"overview_{category}.jpg"
    canvas.save(path, quality=94, optimize=True)
    return path


def render_master_overview(category_overviews: dict[str, Path]) -> Path:
    width, height = 3000, 2050
    canvas = Image.new("RGB", (width, height), COLORS["bg"])
    draw = ImageDraw.Draw(canvas)
    draw.text((52, 28), "属性交叉结果｜反馈扩充版 16 组", font=V2.font(48), fill=COLORS["ink"])
    draw.text(
        (54, 91),
        "四类 × 四组；每组均为真实原图｜原 Prompt 生成图｜新 Prompt 生成图",
        font=V2.font(25),
        fill=COLORS["muted"],
    )
    tile_w, tile_h = 1420, 900
    for index, category in enumerate(("morphology", "layout", "texture_boundary", "color_style")):
        col, row = index % 2, index // 2
        x, y = 52 + col * 1475, 145 + row * 950
        info = CATEGORY_INFO[category]
        draw.rounded_rectangle(
            (x, y, x + tile_w, y + tile_h),
            radius=20,
            fill=COLORS["card"],
            outline=info["accent"],
            width=4,
        )
        draw.text((x + 24, y + 18), info["name"], font=V2.font(31), fill=info["accent"])
        panel = V2.fit_image(category_overviews[category], (tile_w - 36, tile_h - 82))
        canvas.paste(panel, (x + 18, y + 68))
    path = OUTPUT_ROOT / "overview_all_16_cases.jpg"
    canvas.save(path, quality=94, optimize=True)
    return path


def write_manifest(records: list[dict]) -> Path:
    categories = []
    for category in ("morphology", "layout", "texture_boundary", "color_style"):
        categories.append(
            {
                "key": category,
                "name": CATEGORY_INFO[category]["name"],
                "count": sum(record["category"] == category for record in records),
                "description": CATEGORY_INFO[category]["description"],
            }
        )
    payload = {
        "title": "Attribute Cross Showcase — Feedback Expansion v3",
        "version": "v3_feedback",
        "canvas": "2560x1440 per case",
        "selection_count": len(records),
        "feedback_interpretation": {
            "category_count": 4,
            "examples_per_category": 4,
            "same_category_examples_should_be_visually_dissimilar": True,
            "strong_color_requirement": "Use high-saturation dark red, deep crimson, dark blue, and cyan outputs.",
        },
        "generation_note": "No new inference. All image columns are existing project artifacts; source files are unchanged.",
        "column_order": [
            "real_original",
            "original_prompt_generation",
            "new_prompt_generation",
        ],
        "color_baseline_note": "For color_style cases, the middle column is the same-source neutral grayscale member of the dedicated color-style experiment; the right column is the selected strong-color member.",
        "categories": categories,
        "cases": records,
    }
    path = OUTPUT_ROOT / "selection_manifest.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def write_readme(records: list[dict]) -> Path:
    lines = [
        "# 属性交叉结果：反馈扩充版",
        "",
        "这版按反馈整理为 4 类 × 4 组，共 16 个对照案例。每个单页固定为：",
        "",
        "真实原图｜原 Prompt 生成图｜新 Prompt 生成图",
        "",
        "所有图片都读取项目中已经存在的文件；没有重新推理，也没有改动源图。",
        "",
        "## 这版对应的反馈",
        "",
        "- 形貌/结构、空间布局/密度、表面纹理/边界、颜色风格各 4 组。",
        "- 同一类别尽量更换源类别和主体形状，避免 3–4 组看起来只是同一张图的重复。",
        "- 颜色类改用专门的颜色风格实验，选了暗红、深绯红、深蓝、青色四种强变化；中列是同源的 neutral grayscale 控制基线。",
        "- 之前已认可的结构案例保留在新版中；原先较弱的暖棕色案例不放入颜色主选集，改为更强的红/蓝/青对照。",
        "",
        "## 文件导航",
        "",
        "- overview_all_16_cases.jpg：四类总览。",
        "- overview_morphology.jpg、overview_layout.jpg、overview_texture_boundary.jpg、overview_color_style.jpg：按类别查看，每张含 4 个小三联图。",
        "- morphology/、layout/、texture_boundary/、color_style/：16 张 2560×1440 单案例页，含完整原/新 Prompt、变更字段高亮和选择依据。",
        "- selection_manifest.json：每组的 Prompt、三列源路径、替换值、IoU 和选图理由。",
        "",
        "## 选图原则",
        "",
        "1. 三列都能正常读取且主体在缩略图尺度可辨。",
        "2. 原 Prompt 生成图作为基线，新 Prompt 生成图能直接体现目标属性。",
        "3. 优先保留结构对应关系清楚、变化不需要依赖指标解释的案例。",
        "4. 同类案例尽量使用不同源类别、不同轮廓或不同密度方向。",
        "",
        "## 如果需要进一步压缩",
        "",
        "若最终版面每类只能放 3 组，建议保留各类别的前 3 组；颜色类四组都很强，可按版面优先保留暗红、深蓝、青色。",
        "",
        "## 案例索引",
        "",
    ]
    for category in ("morphology", "layout", "texture_boundary", "color_style"):
        lines.append(f"### {CATEGORY_INFO[category]['name']}")
        lines.append("")
        for record in records:
            if record["category"] != category:
                continue
            lines.extend(
                [
                    f"- Case {record['case']:02d} {record['title']}：{record['selection_rationale']}",
                    f"  - 页面：{record['output_page']}",
                ]
            )
        lines.append("")
    path = OUTPUT_ROOT / "README.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    base_by_source, combo_by_relpath, structural_metrics = V2.load_records()
    color_by_relpath, color_metrics = load_color_records()

    records: list[dict] = []
    resolved_by_slug: dict[str, dict] = {}
    category_overviews: dict[str, Path] = {}
    for case_number, spec in enumerate(CASES, start=1):
        resolved = resolve_case(
            spec,
            base_by_source,
            combo_by_relpath,
            structural_metrics,
            color_by_relpath,
            color_metrics,
        )
        page_path, record = render_page(spec, case_number, resolved)
        records.append(record)
        resolved_by_slug[spec.slug] = resolved
        print(f"wrote {page_path.relative_to(PROJECT_ROOT)}")

    for category in ("morphology", "layout", "texture_boundary", "color_style"):
        category_records = [record for record in records if record["category"] == category]
        category_overviews[category] = render_category_overview(
            category, category_records, resolved_by_slug
        )
        print(f"wrote {category_overviews[category].relative_to(PROJECT_ROOT)}")

    master = render_master_overview(category_overviews)
    manifest = write_manifest(records)
    readme = write_readme(records)
    print(f"wrote {master.relative_to(PROJECT_ROOT)}")
    print(f"wrote {manifest.relative_to(PROJECT_ROOT)}")
    print(f"wrote {readme.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
