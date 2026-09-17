"""
Fiber diameter measurement from SEM + (postprocessed) edge/centerline predictions.

Core idea (plain words):
- Treat each connected centerline as one fiber path (ordered).
- Sample points along the centerline (skip twisty/branchy spots).
- At each good sample point, drop a short ruler perpendicular to the centerline
  and "touch" the first edge peak on both sides -> initial diameter.
- Do a tiny local refine (coarse-to-fine grid) so that endpoints sit on strong edge
  AND the measured segment is nearly perpendicular to the centerline.
- Aggregate per-fiber stats and visualize on SEM.

Inputs can be single files or a dataset directory:
- Single mode: --sem /path/a.png --edge /path/a_edge.png --centerline /path/a_centerline.png
- Dir mode:    --input_dir /root/data  (expects subfolders: sem/, edge/, centerline/ with matching names)

Outputs:
- Overlays (PNG), per-fiber JSON, merged CSV, global stats JSON.

Author: you+assistant
"""

from __future__ import annotations
import os
import json
import math
import csv
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import cv2
import networkx as nx

# ---- Optional smoothing (fallback if SciPy not present) ----
try:
    from scipy.ndimage import gaussian_filter1d
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


# ============================ Small utilities ============================
def idx_to_color(fidx: int) -> Tuple[int, int, int]:
    """给第 fidx 根 fiber 生成稳定的 BGR 颜色（HSV 轮盘）。"""
    h = (fidx * 37) % 180  # 180个色相步
    hsv = np.uint8([[[h, 200, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def imread_gray(path: str) -> np.ndarray:
    """Read grayscale image -> float32 [0,1]."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return (img.astype(np.float32) / 255.0)


def to_uint8(img01: np.ndarray) -> np.ndarray:
    """[0,1] -> uint8"""
    return np.clip(img01 * 255.0 + 0.5, 0, 255).astype(np.uint8)


def bilinear_sample(img: np.ndarray, yx: Tuple[float, float]) -> float:
    """Bilinear sample at (y, x) in float coordinates, return 0 outside."""
    y, x = yx
    h, w = img.shape[:2]
    if x < 0 or y < 0 or x > w - 1 or y > h - 1:
        return 0.0
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    dx = x - x0
    dy = y - y0
    v00 = float(img[y0, x0])
    v01 = float(img[y1, x0])
    v10 = float(img[y0, x1])
    v11 = float(img[y1, x1])
    v0 = v00 * (1 - dy) + v01 * dy
    v1 = v10 * (1 - dy) + v11 * dy
    return v0 * (1 - dx) + v1 * dx


def normalize_vec(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < eps:
        return v * 0
    return v / n


def angle_from_cos(c: float) -> float:
    """Return angle in radians from cosine value (clamped)."""
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


# ============================ Graph & path on centerline ============================
def centerline_to_ordered_path(cl_mask: np.ndarray) -> List[Tuple[int, int]]:
    """
    Convert a 1-pixel centerline (binary) to an ordered path of (y, x).
    Handles open paths (two endpoints) and closed loops (no endpoints).
    """
    ys, xs = np.where(cl_mask > 0)
    if len(ys) == 0:
        return []

    g = nx.Graph()
    h, w = cl_mask.shape
    for y, x in zip(ys, xs):
        g.add_node((int(y), int(x)))
    for y, x in zip(ys, xs):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx_ = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx_ < w and cl_mask[ny, nx_] > 0:
                    g.add_edge((int(y), int(x)), (int(ny), int(nx_)), weight=1.0)

    if g.number_of_nodes() == 0:
        return []

    endpoints = [n for n, d in g.degree() if d == 1]
    if len(endpoints) >= 2:
        # Use farthest pair among endpoints (robust to small spurs)
        best_len = -1
        best_pair = (endpoints[0], endpoints[1])
        for i in range(len(endpoints)):
            for j in range(i + 1, len(endpoints)):
                try:
                    path = nx.shortest_path(g, endpoints[i], endpoints[j], weight="weight")
                    if len(path) > best_len:
                        best_len = len(path)
                        best_pair = (endpoints[i], endpoints[j])
                except nx.NetworkXNoPath:
                    continue
        path = nx.shortest_path(g, best_pair[0], best_pair[1], weight="weight")
        return [(int(y), int(x)) for (y, x) in path]

    # Closed loop: 2x BFS heuristic to approximate diameter path
    start = list(g.nodes)[0]
    # BFS1
    lengths = nx.single_source_dijkstra_path_length(g, start, weight="weight")
    b = max(lengths, key=lengths.get)
    # BFS2
    lengths2 = nx.single_source_dijkstra_path_length(g, b, weight="weight")
    c = max(lengths2, key=lengths2.get)
    path = nx.shortest_path(g, b, c, weight="weight")
    return [(int(y), int(x)) for (y, x) in path]


def resample_path(points: List[Tuple[int, int]], step: float) -> List[Tuple[float, float]]:
    """Evenly resample pixel path by arclength (linear interpolation)."""
    if len(points) < 2:
        return []
    pts = np.array([(float(x), float(y)) for (y, x) in points], dtype=np.float32)  # (x,y)
    segs = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    total = float(segs.sum())
    if total < 1e-6:
        return []
    # new sample positions
    n_samples = max(2, int(total // step))
    targets = np.linspace(0.0, total, n_samples, dtype=np.float32)
    out = []
    acc = 0.0
    j = 0
    for t in targets:
        while j < len(segs) and acc + segs[j] < t:
            acc += segs[j]
            j += 1
        if j >= len(segs):
            out.append(tuple(pts[-1]))
            continue
        ratio = (t - acc) / (segs[j] + 1e-8)
        p = pts[j] * (1 - ratio) + pts[j + 1] * ratio
        out.append((float(p[0]), float(p[1])))
    return out


def tangent_and_curvature(samples_xy: List[Tuple[float, float]], k: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute tangent (unit) and simple curvature magnitude (angle change) along resampled path.
    k: neighbor half-window for tangent estimation.
    """
    n = len(samples_xy)
    if n < 2:
        return np.zeros((n, 2), np.float32), np.zeros((n,), np.float32)
    arr = np.array(samples_xy, dtype=np.float32)  # [N,2], (x,y)
    tan = np.zeros((n, 2), dtype=np.float32)
    curv = np.zeros((n,), dtype=np.float32)

    for i in range(n):
        i0 = max(0, i - k)
        i1 = min(n - 1, i + k)
        if i1 == i0:
            v = np.array([1.0, 0.0], dtype=np.float32)
        else:
            v = arr[i1] - arr[i0]
        t = normalize_vec(v)
        tan[i] = t
        # curvature ~ angle change with next segment
        if 0 < i < n - 1:
            v_prev = normalize_vec(arr[i] - arr[i - 1])
            v_next = normalize_vec(arr[i + 1] - arr[i])
            c = float(np.clip(np.dot(v_prev, v_next), -1.0, 1.0))
            curv[i] = angle_from_cos(c)  # radians
        else:
            curv[i] = 0.0
    return tan, curv


# ============================ 1D search along normal ============================
def sample_along_normal(edge_prob: np.ndarray,
                        p_xy: Tuple[float, float],
                        n_xy: Tuple[float, float],
                        r_max: float,
                        step: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample 1D profile of edge_prob along +n and -n directions.
    Return (r_values, values_both_sides) where values is concatenated [neg -> 0 -> pos]
    Mainly used for visualization; for peaks, we search each side separately.
    """
    px, py = p_xy
    nx, ny = n_xy
    # positive side
    rs_pos = np.arange(0.0, r_max + 1e-6, step, dtype=np.float32)
    vals_pos = np.array([bilinear_sample(edge_prob, (py + r * ny, px + r * nx)) for r in rs_pos], dtype=np.float32)
    # negative side
    rs_neg = np.arange(0.0, r_max + 1e-6, step, dtype=np.float32)
    vals_neg = np.array([bilinear_sample(edge_prob, (py - r * ny, px - r * nx)) for r in rs_neg], dtype=np.float32)
    # merged for reference (not essential)
    rs = np.concatenate([-rs_neg[::-1], rs_pos], axis=0)
    vs = np.concatenate([vals_neg[::-1], vals_pos], axis=0)
    return rs, vs


def _smooth_1d(x: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    if sigma <= 0:
        return x
    if _HAS_SCIPY:
        return gaussian_filter1d(x, sigma=sigma, mode="nearest")
    # simple fallback: three-point kernel
    k = int(max(1, round(2 * sigma)))
    if k % 2 == 0:
        k += 1
    ker = np.ones((k,), dtype=np.float32)
    ker /= ker.sum()
    return np.convolve(x, ker, mode="same")


def find_first_peak(values: np.ndarray,
                    thr: float,
                    min_prom: float = 0.05) -> Optional[int]:
    """
    Find first pronounced local maximum above thr.
    Heuristic: rising edge -> local max -> prominence vs neighbors.
    Return index or None (if not found).
    """
    v = _smooth_1d(values, sigma=1.0)
    # derivative
    dv = np.diff(v)
    for i in range(1, len(v) - 1):
        if v[i] < thr:
            continue
        # local max
        if dv[i - 1] > 0 and dv[i] <= 0:
            # crude prominence check
            left = max(0, i - 3)
            right = min(len(v) - 1, i + 3)
            base = 0.5 * (float(v[left]) + float(v[right]))
            if (float(v[i]) - base) >= min_prom:
                return i
            # if not, still accept if quite high
            if v[i] >= (thr + 0.15):
                return i
    return None


# ============================ Scoring & refinement ============================

@dataclass
class MeasureParams:
    s_step: int = 10                 # sampling stride along centerline (px)
    min_gap_to_end: int = 5          # avoid ends (samples)
    max_curv_deg: float = 35.0       # skip if curvature > this (deg)
    r_min: float = 2.0               # min radius to consider (px)
    r_max: float = 80.0              # max radius to consider (px)
    line_step: float = 1.0           # step along normal (px)
    edge_thr: float = 0.35           # edge peak threshold (0..1)
    refine_win: int = 2              # +/- window for grid search (px)
    refine_rounds: int = 2           # rounds of coarse->fine refine
    viz_stride: int = 8              # draw every N measured segments
    w_edge: float = 1.0              # weight: high edge prob
    w_perp: float = 2.0              # weight: perpendicularity
    w_symm: float = 0.25             # weight: r1 ~ r2 (optional)
    w_smooth: float = 0.25           # weight: close to previous diameter (optional)
    # 后处理一致性筛选参数
    hist_bins: int = 25              # 直方图分箱
    mad_k: float = 3.0               # |d - median| <= k*MAD 保留
    rel_jump: float = 0.35           # 与上一个“通过点”的相对跳变阈值
    expand_main_bin: float = 0.5     # 主峰箱的半个箱宽扩张系数（0.5≈扩一倍箱宽）


@dataclass
class MeasureRecord:
    x: float
    y: float
    e1x: float
    e1y: float
    e2x: float
    e2y: float
    diameter_px: float
    conf: float
    angle_err_deg: float
    used: bool


def filter_records_consistency(records: List[MeasureRecord], params: MeasureParams) -> None:
    """
    就地更新 records[i].used 标记。
    规则：主峰直方图过滤 + MAD 去极值 + 相邻跳变过滤。
    """
    if len(records) < 5:
        return

    ds = np.array([r.diameter_px for r in records], dtype=np.float32)

    # 1) 直方图主峰
    bins = max(10, min(60, int(params.hist_bins)))
    cnts, edges = np.histogram(ds, bins=bins)
    main_bin = int(np.argmax(cnts))
    left, right = float(edges[main_bin]), float(edges[main_bin + 1])
    bw = right - left
    keep1 = (ds >= left - params.expand_main_bin * bw) & (ds <= right + params.expand_main_bin * bw)

    # 2) Median + MAD
    med = float(np.median(ds[keep1])) if np.any(keep1) else float(np.median(ds))
    mad = float(np.median(np.abs(ds - med))) + 1e-6
    keep2 = np.abs(ds - med) <= (params.mad_k * mad)

    keep = keep1 & keep2

    # 3) 相邻跳变（顺序以当前 records 顺序为准）
    used = keep.copy()
    last = None
    for i in range(len(records)):
        if not used[i]:
            continue
        if last is None:
            last = ds[i]
            continue
        rel = abs(ds[i] - last) / max(last, 1e-6)
        if rel > params.rel_jump:
            used[i] = False
        else:
            last = ds[i]

    # 写回
    for i, r in enumerate(records):
        r.used = bool(used[i])


def measure_one_fiber(sem: np.ndarray,
                      edge_prob: np.ndarray,
                      cl_mask: np.ndarray,
                      params: MeasureParams) -> Dict:
    """
    Measure diameters along a single centerline mask.
    Returns dict with 'records' and 'stats'.
    """
    path = centerline_to_ordered_path(cl_mask)
    if len(path) < 8:
        return {"records": [], "stats": {}}

    # Resample and compute tangent/curvature
    samples_xy = resample_path(path, step=float(params.s_step))
    if len(samples_xy) < 5:
        return {"records": [], "stats": {}}
    tangent, curvature = tangent_and_curvature(samples_xy, k=2)
    curvature_deg = curvature * 180.0 / math.pi

    records: List[MeasureRecord] = []
    prev_d: Optional[float] = None

    for i, (xy, tvec, curv_deg) in enumerate(zip(samples_xy, tangent, curvature_deg)):
        # skip near ends & high-curvature segments
        if i < params.min_gap_to_end or i >= len(samples_xy) - params.min_gap_to_end:
            continue
        if curv_deg > params.max_curv_deg:
            continue

        px, py = xy
        # normal vector (rotate tangent by +90°)
        nvec = np.array([-tvec[1], tvec[0]], dtype=np.float32)
        nvec = normalize_vec(nvec)

        # 1D sample along +n / -n
        rs = np.arange(0.0, params.r_max + 1e-6, params.line_step, dtype=np.float32)
        vals_pos = np.array([bilinear_sample(edge_prob, (py + r * nvec[1], px + r * nvec[0])) for r in rs], dtype=np.float32)
        vals_neg = np.array([bilinear_sample(edge_prob, (py - r * nvec[1], px - r * nvec[0])) for r in rs], dtype=np.float32)

        # first peaks
        idx_pos = find_first_peak(vals_pos, thr=params.edge_thr)
        idx_neg = find_first_peak(vals_neg, thr=params.edge_thr)
        if idx_pos is None or idx_neg is None:
            # not reliable → skip
            continue

        r1 = float(rs[idx_pos])
        r2 = float(rs[idx_neg])
        if r1 < params.r_min or r2 < params.r_min:
            continue

        # initial endpoints
        e1 = (px + r1 * nvec[0], py + r1 * nvec[1])
        e2 = (px - r2 * nvec[0], py - r2 * nvec[1])

        # ---- local refine (grid search) ----
        best = (e1, e2, r1 + r2)
        best_score = 1e9

        win = params.refine_win
        rounds = max(1, int(params.refine_rounds))
        for rd in range(rounds):
            step = max(1.0, float(win))  # use pixel step
            for d1 in np.arange(-win, win + 1e-6, step):
                for d2 in np.arange(-win, win + 1e-6, step):
                    rr1 = max(params.r_min, r1 + d1)
                    rr2 = max(params.r_min, r2 + d2)
                    cand_e1 = (px + rr1 * nvec[0], py + rr1 * nvec[1])
                    cand_e2 = (px - rr2 * nvec[0], py - rr2 * nvec[1])

                    # scores
                    e_val = bilinear_sample(edge_prob, (cand_e1[1], cand_e1[0])) + \
                            bilinear_sample(edge_prob, (cand_e2[1], cand_e2[0]))
                    seg = np.array([cand_e2[0] - cand_e1[0], cand_e2[1] - cand_e1[1]], dtype=np.float32)
                    seg = normalize_vec(seg)
                    cosang = abs(float(np.dot(seg, nvec)))  # want ≈1
                    perp_err = angle_from_cos(cosang)  # radians, want small
                    symm = abs(rr1 - rr2)
                    smooth = 0.0 if prev_d is None else abs((rr1 + rr2) - prev_d)

                    score = (-params.w_edge * e_val) + \
                            (params.w_perp * perp_err) + \
                            (params.w_symm * symm * 0.02) + \
                            (params.w_smooth * smooth * 0.01)

                    if score < best_score:
                        best_score = score
                        best = (cand_e1, cand_e2, rr1 + rr2)

            # shrink window
            win = max(1, int(round(win / 2)))

        be1, be2, dpx = best
        # angle error in degrees (how perpendicular we are)
        seg_vec = np.array([be2[0] - be1[0], be2[1] - be1[1]], dtype=np.float32)
        seg_vec = normalize_vec(seg_vec)
        ang_err = angle_from_cos(abs(float(np.dot(seg_vec, nvec)))) * 180.0 / math.pi
        conf = bilinear_sample(edge_prob, (be1[1], be1[0])) + bilinear_sample(edge_prob, (be2[1], be2[0]))

        records.append(MeasureRecord(
            x=px, y=py,
            e1x=be1[0], e1y=be1[1],
            e2x=be2[0], e2y=be2[1],
            diameter_px=float(dpx),
            conf=float(conf),
            angle_err_deg=float(ang_err),
            used=True
        ))
        prev_d = float(dpx)

    # ---- stats ----
    # 后处理：一致性筛选
    filter_records_consistency(records, params)
    ds = np.array([r.diameter_px for r in records if r.used], dtype=np.float32)
    stats = {}
    if len(ds) > 0:
        stats = {
            "count": int(len(ds)),
            "mean_px": float(np.mean(ds)),
            "median_px": float(np.median(ds)),
            "p10_px": float(np.percentile(ds, 10)),
            "p90_px": float(np.percentile(ds, 90)),
        }

    return {"records": records, "stats": stats}


# ============================ Visualization ============================
def draw_overlay(centerline_mask: np.ndarray,
                 records: List[MeasureRecord],
                 viz_stride: int = 8,
                 color_bgr: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """
    在透明画布上画：中心线 + 直径线。
    不再固定绿色，支持每根fiber自定义颜色。
    """
    h, w = centerline_mask.shape[:2]
    layer = np.zeros((h, w, 3), dtype=np.uint8)

    # 画中心线：用同色的“淡色”（降低亮度）
    cl_bgr = (int(color_bgr[0] * 0.6), int(color_bgr[1] * 0.6), int(color_bgr[2] * 0.6))
    ys, xs = np.where(centerline_mask > 0)
    for y, x in zip(ys, xs):
        layer[y, x] = cl_bgr

    # 画直径线：用该fiber的主色
    for idx, rec in enumerate(records):
        if not rec.used or (idx % max(1, viz_stride) != 0):
            continue
        p1 = (int(round(rec.e1x)), int(round(rec.e1y)))
        p2 = (int(round(rec.e2x)), int(round(rec.e2y)))
        cv2.line(layer, p1, p2, color_bgr, 2, lineType=cv2.LINE_AA)

    return layer


# ============================ I/O & pipeline ============================
def connected_components(mask: np.ndarray) -> List[np.ndarray]:
    """Split binary mask into list of component masks."""
    mask_u8 = (mask > 0).astype(np.uint8)
    n, labels = cv2.connectedComponents(mask_u8)
    out = []
    for i in range(1, n):
        cm = (labels == i).astype(np.uint8)
        if cm.sum() >= 8:
            out.append(cm)
    return out


def run_on_one(sem_path: Path,
               edge_path: Path,
               centerline_path: Path,
               out_dir: Path,
               params: MeasureParams,
               px_per_um: Optional[float] = None) -> Dict:
    """Run measurement on one triplet, write outputs, and return summary dict."""
    sem = imread_gray(str(sem_path))
    edge = imread_gray(str(edge_path))
    centerline = imread_gray(str(centerline_path))

    # binarize centerline if probabilities were given (we assume postprocessed; keep light)
    if np.max(centerline) > 1.5 / 255.0:
        cl_mask = (centerline > 0.5).astype(np.uint8)
    else:
        cl_mask = (centerline > 0.5).astype(np.uint8)

    # per-fiber
    components = connected_components(cl_mask)
    all_records: List[Dict] = []
    fiber_summaries: List[Dict] = []

    # vis = to_uint8(sem).copy()
    # vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    # merged_overlay = vis.copy()
    # 1) 底图（只做一次）
    base_bgr = cv2.cvtColor(to_uint8(sem), cv2.COLOR_GRAY2BGR)
    # 2) 累积“线条层”（透明画布相加，不含底图）
    acc_layer = np.zeros_like(base_bgr)

    for fidx, comp in enumerate(components, start=1):
        res = measure_one_fiber(sem, edge, comp, params)
        records: List[MeasureRecord] = res["records"]
        stats = res["stats"]

        if len(records) == 0:
            continue

        # overlay
        # 为每根 fiber 生成稳定颜色
        color = idx_to_color(fidx)                          # NEW
        layer = draw_overlay(comp, records, viz_stride=params.viz_stride, color_bgr=color)               # CHANGED
        # layer = draw_overlay(comp, records, viz_stride=params.viz_stride)
        # 直接相加（线条都是稀疏的，不会溢出到白）
        acc_layer = cv2.add(acc_layer, layer)

        # export per-fiber JSON
        fib_dir = out_dir / "per_fiber_json"
        fib_dir.mkdir(parents=True, exist_ok=True)
        fib_json = fib_dir / f"fiber_{fidx:03d}.json"
        with open(fib_json, "w") as f:
            json.dump({
                "fiber_index": fidx,
                "stats_px": stats,
                "records": [asdict(r) for r in records]
            }, f, indent=2)

        # stats in microns if scale provided
        summary = {"fiber_index": fidx, **stats}
        if px_per_um and "mean_px" in stats:
            summary.update({
                "mean_um": float(stats["mean_px"] / px_per_um),
                "median_um": float(stats["median_px"] / px_per_um),
                "p10_um": float(stats["p10_px"] / px_per_um),
                "p90_um": float(stats["p90_px"] / px_per_um),
            })
        fiber_summaries.append(summary)

        # collect records for CSV
        for r in records:
            row = asdict(r)
            row["fiber_index"] = fidx
            if px_per_um:
                row["diameter_um"] = float(r.diameter_px / px_per_um)
            all_records.append(row)

    # write overlays
    final_overlay = cv2.addWeighted(base_bgr, 1.0, acc_layer, 0.9, 0)
    ov_path = out_dir / "overlay.png"
    cv2.imwrite(str(ov_path), final_overlay)

    # write CSV
    csv_path = out_dir / "measurements.csv"
    if len(all_records) > 0:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
            w.writeheader()
            for row in all_records:
                w.writerow(row)

    # global stats
    ds = [r["diameter_px"] for r in all_records]
    gstats = {}
    if len(ds) > 0:
        ds = np.array(ds, dtype=np.float32)
        gstats = {
            "count": int(len(ds)),
            "mean_px": float(np.mean(ds)),
            "median_px": float(np.median(ds)),
            "p10_px": float(np.percentile(ds, 10)),
            "p90_px": float(np.percentile(ds, 90)),
        }
        if px_per_um:
            gstats.update({
                "mean_um": float(gstats["mean_px"] / px_per_um),
                "median_um": float(gstats["median_px"] / px_per_um),
                "p10_um": float(gstats["p10_px"] / px_per_um),
                "p90_um": float(gstats["p90_px"] / px_per_um),
            })

    with open(out_dir / "global_stats.json", "w") as f:
        json.dump(gstats, f, indent=2)

    return {
        "overlay_path": str(ov_path),
        "csv_path": str(csv_path),
        "global_stats": gstats,
        "fiber_summaries": fiber_summaries,
    }


# ============================ CLI ============================
def main():
    import argparse
    p = argparse.ArgumentParser(description="Fiber diameter measurement from SEM + centerline + edge.")
    # single
    p.add_argument("--sem", type=str, default=None, help="Path to SEM image (single mode).")
    p.add_argument("--edge", type=str, default=None, help="Path to edge prediction image (single mode).")
    p.add_argument("--centerline", type=str, default=None, help="Path to centerline image (single mode).")
    # directory
    p.add_argument("--input_dir", type=str, default='/instrument/micro_img/users/xiazhiyi/sem/SEMsimu/repo_refactor/_output/fiber500_silicon/model_outputs/pred_test_real_交叉纤维管/fiber_input',
                   help="Dataset directory with subfolders sem/, edge/, centerline/ and matching filenames.")
    p.add_argument("--output_dir", type=str, default='/root/code/Depth-Anything-V2/depth_finetune/fiber_edge_centerline_prediction/outputs/fiber_meansure_real/all_纤维管', help="Output directory.")
    # scale
    p.add_argument("--px_per_um", type=float, default=None, help="Pixels per micron. If given, will export in microns.")
    # params
    p.add_argument("--s_step", type=int, default=5)
    p.add_argument("--min_gap_to_end", type=int, default=3)
    p.add_argument("--max_curv_deg", type=float, default=35.0)
    p.add_argument("--r_min", type=float, default=2.0)
    p.add_argument("--r_max", type=float, default=200.0)
    p.add_argument("--edge_thr", type=float, default=0.10)
    p.add_argument("--viz_stride", type=int, default=6)
    # filter
    p.add_argument("--hist_bins", type=int, default=15)
    p.add_argument("--mad_k", type=float, default=6.0)
    p.add_argument("--rel_jump", type=float, default=0.8)
    p.add_argument("--expand_main_bin", type=float, default=1.2)

    # -s_step 7 --max_curv_deg 28 --refine_win 2
    '''
    调参思路：
    阈值往“更小/更宽/更大容忍”方向调：edge_thr↓、r_max↑、r_min↓、max_curv_deg↑、min_gap_to_end↓、s_step↓、
    MAD/主峰/跳变筛选更宽（mad_k↑、expand_main_bin↑、rel_jump↑）；
    同时把 w_perp/ w_symm/ w_smooth 降一点、refine_win/rounds 稍增，就能在“难场景”下保留更多有效直径线段。
    '''
    args = p.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    params = MeasureParams(
        s_step=args.s_step,
        min_gap_to_end=args.min_gap_to_end,
        max_curv_deg=args.max_curv_deg,
        r_min=args.r_min,
        r_max=args.r_max,
        edge_thr=args.edge_thr,
        viz_stride=args.viz_stride,
        hist_bins=getattr(args, "hist_bins", 25),
        mad_k=getattr(args, "mad_k", 3.0),
        rel_jump=getattr(args, "rel_jump", 0.35),
        expand_main_bin=getattr(args, "expand_main_bin", 0.5),
    )

    jobs: List[Tuple[Path, Path, Path, Path]] = []

    if args.input_dir:
        base = Path(args.input_dir)
        sem_dir = base / "sem"
        edge_dir = base / "edge"
        cl_dir = base / "centerline"
        assert sem_dir.is_dir() and edge_dir.is_dir() and cl_dir.is_dir(), \
            "input_dir must contain sem/, edge/, centerline/"

        # match by filename stem
        sem_files = sorted(list(sem_dir.glob("*.*")))
        for sp in sem_files:
            stem = sp.stem
            ep = edge_dir / f"{stem}.png"
            if not ep.exists():
                # try jpg
                cand = list(edge_dir.glob(stem + ".*"))
                if len(cand) == 0:
                    print(f"[WARN] Missing edge for {sp.name}, skip.")
                    continue
                ep = cand[0]
            cp = cl_dir / f"{stem}.png"
            if not cp.exists():
                cand = list(cl_dir.glob(stem + ".*"))
                if len(cand) == 0:
                    print(f"[WARN] Missing centerline for {sp.name}, skip.")
                    continue
                cp = cand[0]
            out_dir = out_root / stem
            jobs.append((sp, ep, cp, out_dir))
    else:
        assert args.sem and args.edge and args.centerline, \
            "Provide --sem/--edge/--centerline for single image mode, or --input_dir."
        jobs.append((Path(args.sem), Path(args.edge), Path(args.centerline), out_root))

    # run
    all_reports = []
    for (sem_p, edge_p, cl_p, odir) in jobs:
        print(f"[INFO] Processing: {sem_p.name}")
        report = run_on_one(sem_p, edge_p, cl_p, odir, params, px_per_um=args.px_per_um)
        all_reports.append({
            "name": sem_p.stem,
            **report
        })

    with open(out_root / "summary.json", "w") as f:
        json.dump(all_reports, f, indent=2)

    print(f"[OK] Done. Results at: {out_root}")


if __name__ == "__main__":
    main()
