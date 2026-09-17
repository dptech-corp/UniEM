#!/bin/bash
# 依次运行各方法的采样脚本，结果保存到 samples_label/，最后生成跨方法对比图。
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$SCRIPT_DIR"

export SAMPLE_OUTPUT_BASE="samples_label"
CONDA_ENV="/instrument/micro_img/users/wanghuihan/envs/zimage"

echo "========================================"
echo " 输出目录: ${SAMPLE_OUTPUT_BASE}"
echo " Conda 环境: ${CONDA_ENV}"
echo "========================================"

# ── 1. Z-Image ──
echo ""
echo "======== [1/5] Z-Image ========"
conda run --no-capture-output -p "$CONDA_ENV" python sample_from_jsonl_zimage.py

# ── 2. Z-Image-Base ──
echo ""
echo "======== [2/5] Z-Image-Base ========"
conda run --no-capture-output -p "$CONDA_ENV" python sample_from_jsonl_zimage_base.py

# ── 3. PixArt ──
echo ""
echo "======== [3/5] PixArt ========"
conda run --no-capture-output -p "$CONDA_ENV" python sample_from_jsonl_pixart.py

# ── 4. SDXL ──
echo ""
echo "======== [4/5] SDXL ========"
conda run --no-capture-output -p "$CONDA_ENV" python sample_from_jsonl_sdxl.py

# ── 5. FLUX ──
echo ""
echo "======== [5/5] FLUX ========"
conda run --no-capture-output -p "$CONDA_ENV" python sample_from_jsonl_flux.py

# ── 6. 生成对比图 ──
echo ""
echo "======== 生成跨方法对比图 ========"
conda run --no-capture-output -p "$CONDA_ENV" python make_comparison_label.py

echo ""
echo "========================================"
echo " 全部完成！结果保存在 ${SAMPLE_OUTPUT_BASE}/"
echo "========================================"
