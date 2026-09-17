import numpy as np
import cv2
from skimage.morphology import skeletonize
import networkx as nx
from typing import Dict, List, Tuple, Optional
import json
import os
from .registry import register_postprocessor
from dataclasses import dataclass

@register_postprocessor
def get_fiber2diameter_postprocessor(config):
    return Fiber2Diameter_Postprocessor(config)

# Define MeasureParams dataclass
@dataclass
class MeasureParams:
    s_step: int = 10
    min_gap_to_end: int = 5
    max_curv_deg: float = 35.0
    r_min: float = 2.0
    r_max: float = 80.0
    line_step: float = 1.0
    edge_thr: float = 0.35
    refine_win: int = 2
    refine_rounds: int = 2
    viz_stride: int = 8
    w_edge: float = 1.0
    w_perp: float = 2.0
    w_symm: float = 0.25
    w_smooth: float = 0.25
    hist_bins: int = 25
    mad_k: float = 3.0
    rel_jump: float = 0.35
    expand_main_bin: float = 0.5

class Fiber2Diameter_Postprocessor:
    def __init__(self, config, **kwargs):
        self.config = config
        self.kwargs = kwargs
        # Parameters from _fiber_postprocessor.py
        self.edge_threshold = self.config.get('EDGE_THRESHOLD', 0.5)
        self.centerline_threshold = self.config.get('CENTERLINE_THRESHOLD', 0.3)
        self.min_fiber_length = self.config.get('MIN_FIBER_LENGTH', 20)
        # Parameters from _fiber_measurement.py
        self.measure_params = MeasureParams(
            s_step=self.config.get('S_STEP', 10),
            min_gap_to_end=self.config.get('MIN_GAP_TO_END', 5),
            max_curv_deg=self.config.get('MAX_CURV_DEG', 35.0),
            r_min=self.config.get('R_MIN', 2.0),
            r_max=self.config.get('R_MAX', 80.0),
            line_step=self.config.get('LINE_STEP', 1.0),
            edge_thr=self.config.get('EDGE_THR', 0.35),
            refine_win=self.config.get('REFINE_WIN', 2),
            refine_rounds=self.config.get('REFINE_ROUNDS', 2),
            viz_stride=self.config.get('VIZ_STRIDE', 8),
            w_edge=self.config.get('W_EDGE', 1.0),
            w_perp=self.config.get('W_PERP', 2.0),
            w_symm=self.config.get('W_SYMM', 0.25),
            w_smooth=self.config.get('W_SMOOTH', 0.25),
            hist_bins=self.config.get('HIST_BINS', 25),
            mad_k=self.config.get('MAD_K', 3.0),
            rel_jump=self.config.get('REL_JUMP', 0.35),
            expand_main_bin=self.config.get('EXPAND_MAIN_BIN', 0.5)
        )

    def __call__(self, input_dict, results_dict, device):
        filtered_dict = {}
        for key, value in results_dict.items():
            if key in self.config['PRECURSOR']:
                filtered_dict.update(value)
        edge_pred = filtered_dict.get('edge_pred')
        centerline_pred = filtered_dict.get('centerline_pred')
        if edge_pred is None or centerline_pred is None:
            raise ValueError("Missing edge_pred or centerline_pred in results_dict")
        
        # Process using integrated logic
        results = self.process(edge_pred, centerline_pred)
        diameters = self.measure_diameters(results['edge_mask'], results['centerline_mask'], results['fiber_centerlines'])
        
        return {'fiber2diameter': diameters}

    # Integrated from _fiber_postprocessor.py
    def process(self, edge_pred: np.ndarray, centerline_pred: np.ndarray) -> Dict:
        edge_mask = self._threshold_and_clean(edge_pred, self.edge_threshold)
        centerline_mask = self._threshold_and_clean(centerline_pred, self.centerline_threshold)
        edge_mask = self._edge_nms(edge_mask, edge_pred)
        centerline_mask = self._refine_centerline(centerline_mask)
        instance_labels = self._instance_segmentation(centerline_mask, None)  # No depth
        fiber_centerlines = self._extract_fiber_centerlines(instance_labels, centerline_mask)
        midlines = self._generate_midlines(fiber_centerlines)
        return {
            "edge_mask": edge_mask,
            "centerline_mask": centerline_mask,
            "instance_labels": instance_labels,
            "fiber_centerlines": fiber_centerlines,
            "midlines": midlines,
        }

    # Helper methods from _fiber_postprocessor.py (copy relevant ones)
    @staticmethod
    def _threshold_and_clean(pred: np.ndarray, threshold: float) -> np.ndarray:
        mask = (pred > threshold).astype(np.uint8)
        num_labels, labels = cv2.connectedComponents(mask)
        for i in range(1, num_labels):
            area = np.sum(labels == i)
            if area < 10:
                mask[labels == i] = 0
        return mask

    @staticmethod
    def _edge_nms(edge_mask: np.ndarray, prob_map: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(prob_map.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(prob_map.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        angles = np.arctan2(gy, gx)
        angles = np.nan_to_num(angles, nan=0.0)
        refined = np.zeros_like(edge_mask, dtype=np.uint8)
        ys, xs = np.where(edge_mask > 0)
        H, W = edge_mask.shape
        for y, x in zip(ys, xs):
            if y <= 0 or y >= H - 1 or x <= 0 or x >= W - 1:
                refined[y, x] = edge_mask[y, x]
                continue
            a = angles[y, x]
            cos_a, sin_a = np.cos(a), np.sin(a)
            y1, x1 = int(y + sin_a), int(x + cos_a)
            y2, x2 = int(y - sin_a), int(x - cos_a)
            if 0 <= y1 < H and 0 <= x1 < W and 0 <= y2 < H and 0 <= x2 < W:
                v = edge_mask[y, x]
                if v >= edge_mask[y1, x1] and v >= edge_mask[y2, x2]:
                    refined[y, x] = v
        return refined

    @staticmethod
    def _refine_centerline(centerline_mask: np.ndarray) -> np.ndarray:
        skel = skeletonize(centerline_mask > 0).astype(np.uint8)
        return skel

    @staticmethod
    def _instance_segmentation(centerline_mask: np.ndarray, depth: Optional[np.ndarray]) -> np.ndarray:
        num_labels, labels = cv2.connectedComponents(centerline_mask.astype(np.uint8))
        return labels.astype(np.int32)

    def _extract_fiber_centerlines(self, instance_labels: np.ndarray, centerline_mask: np.ndarray) -> Dict[int, np.ndarray]:
        fiber_centerlines: Dict[int, np.ndarray] = {}
        ids = np.unique(instance_labels)
        ids = ids[ids > 0]
        for inst_id in ids:
            inst_mask = (instance_labels == inst_id).astype(np.uint8)
            inst_center = (inst_mask & (centerline_mask > 0)).astype(np.uint8)
            if inst_center.sum() < self.min_fiber_length:
                continue
            fiber_centerlines[int(inst_id)] = inst_center
        return fiber_centerlines

    def _generate_midlines(self, fiber_centerlines: Dict[int, np.ndarray]) -> List[Dict]:
        midlines: List[Dict] = []
        for inst_id, cl in fiber_centerlines.items():
            g = self._build_centerline_graph(cl)
            if g.number_of_nodes() == 0:
                continue
            endpoints = [n for n, deg in g.degree() if deg == 1]
            if len(endpoints) == 0:
                path = self._find_longest_cycle(g)
            else:
                path = self._find_longest_path(g, endpoints)
            if not path or len(path) < 2:
                continue
            polyline = self._path_to_polyline(path)
            if len(polyline) < 2:
                continue
            midlines.append({
                "instance_id": int(inst_id),
                "polyline": polyline,
                "length": float(self._polyline_length(polyline)),
                "num_points": int(len(polyline)),
            })
        return midlines

    def _build_centerline_graph(self, centerline_mask: np.ndarray) -> nx.Graph:
        g = nx.Graph()
        ys, xs = np.where(centerline_mask > 0)
        for y, x in zip(ys, xs):
            g.add_node((int(y), int(x)))
        H, W = centerline_mask.shape
        for y, x in zip(ys, xs):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx_ = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx_ < W and centerline_mask[ny, nx_] > 0:
                        w = 1.0 if (abs(dy) + abs(dx) == 1) else np.sqrt(2.0)
                        g.add_edge((int(y), int(x)), (int(ny), int(nx_)), weight=w)
        return g

    def _find_longest_cycle(self, g: nx.Graph) -> Optional[List[Tuple[int, int]]]:
        try:
            cycles = list(nx.simple_cycles(g.to_directed()))
            if not cycles:
                return None
            return max(cycles, key=len)
        except Exception:
            return None

    def _find_longest_path(self, g: nx.Graph, endpoints: List[Tuple[int, int]]) -> Optional[List[Tuple[int, int]]]:
        if len(endpoints) < 2:
            return None
        best_path: List[Tuple[int, int]] = []
        best_len = 0.0
        for i in range(len(endpoints)):
            for j in range(i + 1, len(endpoints)):
                s, t = endpoints[i], endpoints[j]
                try:
                    path = nx.shortest_path(g, s, t, weight="weight")
                    if len(path) > best_len:
                        best_len = len(path)
                        best_path = path
                except nx.NetworkXNoPath:
                    continue
        return best_path if best_path else None

    @staticmethod
    def _path_to_polyline(path: List[Tuple[int, int]]) -> List[Tuple[float, float]]:
        if len(path) < 2:
            return []
        poly: List[Tuple[float, float]] = []
        poly.append((float(path[0][1]), float(path[0][0])))
        for i in range(1, len(path) - 1):
            y0, x0 = path[i - 1]
            y1, x1 = path[i]
            y2, x2 = path[i + 1]
            v1 = np.array([x1 - x0, y1 - y0], dtype=np.float32)
            v2 = np.array([x2 - x1, y2 - y1], dtype=np.float32)
            n1 = np.linalg.norm(v1) + 1e-8
            n2 = np.linalg.norm(v2) + 1e-8
            v1 /= n1
            v2 /= n2
            cosang = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
            ang = float(np.arccos(cosang))
            if ang > np.pi * 5.0 / 6.0:
                poly.append((float(x1), float(y1)))
        poly.append((float(path[-1][1]), float(path[-1][0])))
        return poly

    @staticmethod
    def _polyline_length(poly: List[Tuple[float, float]]) -> float:
        if len(poly) < 2:
            return 0.0
        s = 0.0
        for i in range(1, len(poly)):
            x1, y1 = poly[i - 1]
            x2, y2 = poly[i]
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            s += float(np.hypot(dx, dy))
        return s

    # Integrated from _fiber_measurement.py (simplified, no SEM needed for calculation)
    def measure_diameters(self, edge_prob: np.ndarray, centerline_mask: np.ndarray, fiber_centerlines: Dict[int, np.ndarray]) -> Dict:
        all_stats = []
        all_records = []
        for inst_id, cl_mask in fiber_centerlines.items():
            res = self.measure_one_fiber(edge_prob, cl_mask)
            all_records.extend(res['records'])
            all_stats.append(res['stats'])
        # Aggregate global stats
        ds = [r['diameter_px'] for r in all_records if r['used']]
        global_stats = {}
        if ds:
            ds = np.array(ds)
            global_stats = {
                'count': len(ds),
                'mean_px': float(np.mean(ds)),
                'median_px': float(np.median(ds)),
                'std_px': float(np.std(ds))
            }
        return {'records': all_records, 'fiber_stats': all_stats, 'global_stats': global_stats}

    # From _fiber_measurement.py: measure_one_fiber (removed sem)
    def measure_one_fiber(self, edge_prob: np.ndarray, cl_mask: np.ndarray) -> Dict:
        path = self.centerline_to_ordered_path(cl_mask)
        if len(path) < 8:
            return {"records": [], "stats": {}}
        samples_xy = self.resample_path(path, step=float(self.measure_params.s_step))
        if len(samples_xy) < 5:
            return {"records": [], "stats": {}}
        tangent, curvature = self.tangent_and_curvature(samples_xy, k=2)
        curvature_deg = curvature * 180.0 / np.pi
        records = []
        prev_d = None
        for i, (xy, tvec, curv_deg) in enumerate(zip(samples_xy, tangent, curvature_deg)):
            if i < self.measure_params.min_gap_to_end or i >= len(samples_xy) - self.measure_params.min_gap_to_end:
                continue
            if curv_deg > self.measure_params.max_curv_deg:
                continue
            px, py = xy
            nvec = np.array([-tvec[1], tvec[0]], dtype=np.float32)
            nvec = self.normalize_vec(nvec)
            rs = np.arange(0.0, self.measure_params.r_max + 1e-6, self.measure_params.line_step, dtype=np.float32)
            vals_pos = np.array([self.bilinear_sample(edge_prob, (py + r * nvec[1], px + r * nvec[0])) for r in rs], dtype=np.float32)
            vals_neg = np.array([self.bilinear_sample(edge_prob, (py - r * nvec[1], px - r * nvec[0])) for r in rs], dtype=np.float32)
            idx_pos = self.find_first_peak(vals_pos, thr=self.measure_params.edge_thr)
            idx_neg = self.find_first_peak(vals_neg, thr=self.measure_params.edge_thr)
            if idx_pos is None or idx_neg is None:
                continue
            r1 = float(rs[idx_pos])
            r2 = float(rs[idx_neg])
            if r1 < self.measure_params.r_min or r2 < self.measure_params.r_min:
                continue
            e1 = (px + r1 * nvec[0], py + r1 * nvec[1])
            e2 = (px - r2 * nvec[0], py - r2 * nvec[1])
            best = (e1, e2, r1 + r2)
            best_score = 1e9
            win = self.measure_params.refine_win
            rounds = max(1, int(self.measure_params.refine_rounds))
            for rd in range(rounds):
                step = max(1.0, float(win))
                for d1 in np.arange(-win, win + 1e-6, step):
                    for d2 in np.arange(-win, win + 1e-6, step):
                        rr1 = max(self.measure_params.r_min, r1 + d1)
                        rr2 = max(self.measure_params.r_min, r2 + d2)
                        cand_e1 = (px + rr1 * nvec[0], py + rr1 * nvec[1])
                        cand_e2 = (px - rr2 * nvec[0], py - rr2 * nvec[1])
                        e_val = self.bilinear_sample(edge_prob, (cand_e1[1], cand_e1[0])) + \
                                self.bilinear_sample(edge_prob, (cand_e2[1], cand_e2[0]))
                        seg = np.array([cand_e2[0] - cand_e1[0], cand_e2[1] - cand_e1[1]], dtype=np.float32)
                        seg = self.normalize_vec(seg)
                        cosang = abs(float(np.dot(seg, nvec)))
                        perp_err = self.angle_from_cos(cosang)
                        symm = abs(rr1 - rr2)
                        smooth = 0.0 if prev_d is None else abs((rr1 + rr2) - prev_d)
                        score = (-self.measure_params.w_edge * e_val) + \
                                (self.measure_params.w_perp * perp_err) + \
                                (self.measure_params.w_symm * symm * 0.02) + \
                                (self.measure_params.w_smooth * smooth * 0.01)
                        if score < best_score:
                            best_score = score
                            best = (cand_e1, cand_e2, rr1 + rr2)
                win = max(1, int(round(win / 2)))
            be1, be2, dpx = best
            seg_vec = np.array([be2[0] - be1[0], be2[1] - be1[1]], dtype=np.float32)
            seg_vec = self.normalize_vec(seg_vec)
            ang_err = self.angle_from_cos(abs(float(np.dot(seg_vec, nvec)))) * 180.0 / np.pi
            conf = self.bilinear_sample(edge_prob, (be1[1], be1[0])) + self.bilinear_sample(edge_prob, (be2[1], be2[0]))
            records.append({
                'x': px, 'y': py,
                'e1x': be1[0], 'e1y': be1[1],
                'e2x': be2[0], 'e2y': be2[1],
                'diameter_px': float(dpx),
                'conf': float(conf),
                'angle_err_deg': float(ang_err),
                'used': True
            })
            prev_d = float(dpx)
        self.filter_records_consistency(records, self.measure_params)
        ds = np.array([r['diameter_px'] for r in records if r['used']], dtype=np.float32)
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

    # Add necessary helpers from _fiber_measurement.py
    @staticmethod
    def centerline_to_ordered_path(cl_mask: np.ndarray) -> List[Tuple[int, int]]:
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
        start = list(g.nodes)[0]
        lengths = nx.single_source_dijkstra_path_length(g, start, weight="weight")
        b = max(lengths, key=lengths.get)
        lengths2 = nx.single_source_dijkstra_path_length(g, b, weight="weight")
        c = max(lengths2, key=lengths2.get)
        path = nx.shortest_path(g, b, c, weight="weight")
        return [(int(y), int(x)) for (y, x) in path]

    @staticmethod
    def resample_path(points: List[Tuple[int, int]], step: float) -> List[Tuple[float, float]]:
        if len(points) < 2:
            return []
        pts = np.array([(float(x), float(y)) for (y, x) in points], dtype=np.float32)
        segs = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
        total = float(segs.sum())
        if total < 1e-6:
            return []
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

    def tangent_and_curvature(self, samples_xy: List[Tuple[float, float]], k: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        n = len(samples_xy)
        if n < 2:
            return np.zeros((n, 2), np.float32), np.zeros((n,), np.float32)
        arr = np.array(samples_xy, dtype=np.float32)
        tan = np.zeros((n, 2), dtype=np.float32)
        curv = np.zeros((n,), dtype=np.float32)
        for i in range(n):
            i0 = max(0, i - k)
            i1 = min(n - 1, i + k)
            if i1 == i0:
                v = np.array([1.0, 0.0], dtype=np.float32)
            else:
                v = arr[i1] - arr[i0]
            t = self.normalize_vec(v)
            tan[i] = t
            if 0 < i < n - 1:
                v_prev = self.normalize_vec(arr[i] - arr[i - 1])
                v_next = self.normalize_vec(arr[i + 1] - arr[i])
                c = float(np.clip(np.dot(v_prev, v_next), -1.0, 1.0))
                curv[i] = self.angle_from_cos(c)
            else:
                curv[i] = 0.0
        return tan, curv

    @staticmethod
    def bilinear_sample(img: np.ndarray, yx: Tuple[float, float]) -> float:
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

    @staticmethod
    def normalize_vec(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        n = float(np.linalg.norm(v))
        if n < eps:
            return v * 0
        return v / n

    @staticmethod
    def angle_from_cos(c: float) -> float:
        return float(np.arccos(np.clip(c, -1.0, 1.0)))

    @staticmethod
    def find_first_peak(values: np.ndarray, thr: float, min_prom: float = 0.05) -> Optional[int]:
        v = values  # Simplified, add smoothing if needed
        dv = np.diff(v)
        for i in range(1, len(v) - 1):
            if v[i] < thr:
                continue
            if dv[i - 1] > 0 and dv[i] <= 0:
                left = max(0, i - 3)
                right = min(len(v) - 1, i + 3)
                base = 0.5 * (float(v[left]) + float(v[right]))
                if (float(v[i]) - base) >= min_prom:
                    return i
                if v[i] >= (thr + 0.15):
                    return i
        return None

    def filter_records_consistency(self, records: List[Dict], params: MeasureParams) -> None:
        if len(records) < 5:
            return
        ds = np.array([r['diameter_px'] for r in records], dtype=np.float32)
        bins = max(10, min(60, int(params.hist_bins)))
        cnts, edges = np.histogram(ds, bins=bins)
        main_bin = int(np.argmax(cnts))
        left, right = float(edges[main_bin]), float(edges[main_bin + 1])
        bw = right - left
        keep1 = (ds >= left - params.expand_main_bin * bw) & (ds <= right + params.expand_main_bin * bw)
        med = float(np.median(ds[keep1])) if np.any(keep1) else float(np.median(ds))
        mad = float(np.median(np.abs(ds - med))) + 1e-6
        keep2 = np.abs(ds - med) <= (params.mad_k * mad)
        keep = keep1 & keep2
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
        for i, r in enumerate(records):
            r['used'] = bool(used[i])
