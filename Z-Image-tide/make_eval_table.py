"""
读取 eval_lora 和 eval_sdxl 的 results.json，生成评估对比表格图片。
四列模型：Z-Image Base / Z-Image LoRA / SDXL Base / SDXL LoRA
指标：gFID (↓) 和 CLIPScore (↑)
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GROUP_EN = {
    "TEM": "TEM", "aigc": "AIGC", "app": "APP", "ebsd": "EBSD",
    "pubdt": "PubDT", "s": "S", "其他": "Other", "分子筛": "Zeolite",
    "合金": "Alloy", "正极": "Cathode", "磷酸铁锂": "LFP",
    "负极": "Anode", "铺展": "Spreading",
}


def load_results(path):
    with open(path) as f:
        return json.load(f)


def build_rows(zimage, sdxl):
    group_names = sorted(zimage["groups"].keys())
    rows = []
    for g in group_names:
        z = zimage["groups"][g]
        s = sdxl["groups"][g]
        rows.append({
            "name": GROUP_EN.get(g, g),
            "fid": [z["fid_base"], z["fid_lora"], s["fid_base"], s["fid_lora"]],
            "clip": [z["clip_base"], z["clip_lora"], s["clip_base"], s["clip_lora"]],
        })
    zo, so = zimage["overall"], sdxl["overall"]
    rows.append({
        "name": "Overall",
        "fid": [zo["fid_base"], zo["fid_lora"], so["fid_base"], so["fid_lora"]],
        "clip": [zo["clip_base"], zo["clip_lora"], so["clip_base"], so["clip_lora"]],
    })
    return rows


def make_cell_colors_and_text(rows, key, lower_is_better):
    cell_text = []
    cell_colors = []
    best_green = "#27ae60"
    normal = "#2c3e50"
    for row in rows:
        vals = row[key]
        best = min(vals) if lower_is_better else max(vals)
        texts = [f"{v:.2f}" for v in vals]
        colors = [best_green if abs(v - best) < 0.005 else normal for v in vals]
        cell_text.append(texts)
        cell_colors.append(colors)
    return cell_text, cell_colors


def main():
    zimage = load_results("outputs/eval_lora/results.json")
    sdxl = load_results("outputs/eval_sdxl/results.json")
    rows = build_rows(zimage, sdxl)

    model_cols = ["Z-Image\nBase", "Z-Image\nLoRA", "SDXL\nBase", "SDXL\nLoRA"]

    fid_text, fid_colors = make_cell_colors_and_text(rows, "fid", True)
    clip_text, clip_colors = make_cell_colors_and_text(rows, "clip", False)

    header_bg = "#2c3e50"
    header_fg = "white"
    overall_bg = "#dce8f4"
    row_bgs = ["#f7f8fa", "#ffffff"]

    n_rows = len(rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * n_rows + 2.0))
    fig.suptitle("Evaluation Results: Z-Image vs SDXL  (Base → LoRA)",
                 fontsize=14, fontweight="bold", y=0.97)

    for ax_idx, (ax, title, cell_text, cell_colors) in enumerate(zip(
        axes,
        ["gFID  (↓ lower is better)", "CLIPScore  (↑ higher is better)"],
        [fid_text, clip_text],
        [fid_colors, clip_colors],
    )):
        full_text = [[rows[i]["name"]] + cell_text[i] for i in range(n_rows)]
        col_labels = ["Group"] + model_cols

        table = ax.table(
            cellText=full_text,
            colLabels=col_labels,
            cellLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.0, 1.55)

        for (r, c), cell in table.get_celld().items():
            cell.set_edgecolor("#d5d8dc")
            cell.set_linewidth(0.6)
            if r == 0:
                cell.set_facecolor(header_bg)
                cell.set_text_props(color=header_fg, fontweight="bold", fontsize=8.5)
                cell.set_height(0.09)
            else:
                i = r - 1
                is_overall = (i == n_rows - 1)
                bg = overall_bg if is_overall else row_bgs[i % 2]
                cell.set_facecolor(bg)
                if c == 0:
                    fw = "bold" if is_overall else "normal"
                    cell.set_text_props(fontweight=fw, color="#2c3e50")
                else:
                    color = cell_colors[i][c - 1]
                    fw = "bold" if (color == "#27ae60" or is_overall) else "normal"
                    cell.set_text_props(color=color, fontweight=fw)

        ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
        ax.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.93])

    os.makedirs("outputs/eval_summary", exist_ok=True)
    out = "outputs/eval_summary/eval_comparison.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
