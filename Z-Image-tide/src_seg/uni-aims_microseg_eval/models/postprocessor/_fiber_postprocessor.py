"""
Post-processing module for fiber edge and centerline prediction
(Only requires edge_pred, centerline_pred, and optional depth)
"""

import numpy as np
import cv2
from skimage.morphology import skeletonize
import networkx as nx
from typing import Dict, List, Tuple, Optional
import json
import os


class FiberPostProcessor:
    """Post-processor for fiber edge and centerline prediction (no normal input)"""

    def __init__(
        self,
        edge_threshold: float = 0.5,
        centerline_threshold: float = 0.3,
        depth_threshold: float = 0.15,
        min_fiber_length: int = 20,
        embed_dim: int = 8,  # 保留参数但不使用，仅为向后兼容
    ):
        """
        Args:
            edge_threshold: Threshold for edge detection
            centerline_threshold: Threshold for centerline detection
            depth_threshold: Threshold for depth-based instance splitting (std > threshold → split)
            min_fiber_length: Minimum fiber length in pixels
            embed_dim: (unused now) kept for compatibility
        """
        self.edge_threshold = edge_threshold
        self.centerline_threshold = centerline_threshold
        self.depth_threshold = depth_threshold
        self.min_fiber_length = min_fiber_length
        self.embed_dim = embed_dim

    # ---------------------- Public API ---------------------- #
    def process(
        self,
        edge_pred: np.ndarray,
        centerline_pred: np.ndarray,
        depth: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Pipeline:
        1) 阈值化 & 清噪
        2) 边缘 NMS（方向由 edge_pred 的梯度估计）
        3) 中线骨架细化
        4) 实例分割（连通域 + 可选 depth 分裂）
        5) 按实例提取中心线并建图，生成 midlines
        """
        # 1) 阈值化 & 清噪
        edge_mask = self._threshold_and_clean(edge_pred, self.edge_threshold)
        centerline_mask = self._threshold_and_clean(centerline_pred, self.centerline_threshold)

        # 2) 边缘 NMS：用 edge_pred 的梯度方向近似
        edge_mask = self._edge_nms(edge_mask, edge_pred)

        # 3) 中线骨架化
        centerline_mask = self._refine_centerline(centerline_mask)

        # 4) 实例分割：连通域；如有 depth 且方差大，则按中位数二分
        instance_labels = self._instance_segmentation(centerline_mask, depth)

        # 5) 每实例中心线 & midlines
        fiber_centerlines = self._extract_fiber_centerlines(instance_labels, centerline_mask)
        midlines = self._generate_midlines(fiber_centerlines)

        return {
            "edge_mask": edge_mask,
            "centerline_mask": centerline_mask,
            "instance_labels": instance_labels,
            "fiber_centerlines": fiber_centerlines,
            "midlines": midlines,
        }

    # ---------------------- Helpers ---------------------- #
    def _threshold_and_clean(self, pred: np.ndarray, threshold: float) -> np.ndarray:
        """概率图阈值化 + 移除小连通域"""
        mask = (pred > threshold).astype(np.uint8)
        num_labels, labels = cv2.connectedComponents(mask)
        for i in range(1, num_labels):
            area = np.sum(labels == i)
            if area < 10:
                mask[labels == i] = 0
        return mask

    def _edge_nms(self, edge_mask: np.ndarray, prob_map: np.ndarray) -> np.ndarray:
        """
        沿梯度方向做“一维非极大值抑制”，prob_map 用于估计方向（Sobel）。
        - 输入 edge_mask 是二值；NMS 将在概率图的方向上保留局部极大。
        """
        # 估计梯度方向（使用概率图）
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

    def _refine_centerline(self, centerline_mask: np.ndarray) -> np.ndarray:
        """骨架化；保守处理，避免过度细化导致断裂"""
        skel = skeletonize(centerline_mask > 0).astype(np.uint8)
        return skel

    def _instance_segmentation(
        self,
        centerline_mask: np.ndarray,
        depth: Optional[np.ndarray],
    ) -> np.ndarray:
        """
        实例分割（无 embeddings）：
        1) 对 centerline 做连通域标注 → 实例
        2) 若提供 depth：逐实例检查深度方差，若 > 阈值 → 按中位数二分并重新连通标注
        """
        H, W = centerline_mask.shape
        num_labels, labels = cv2.connectedComponents(centerline_mask.astype(np.uint8))
        instance_map = labels.astype(np.int32)  # 0..num_labels-1

        # if depth is not None and self.depth_threshold is not None and self.depth_threshold > 0:
        #     next_id = int(instance_map.max()) + 1
        #     for inst_id in range(1, num_labels):
        #         ys, xs = np.where(instance_map == inst_id)
        #         npx = len(ys)
        #         if npx < max(5, self.min_fiber_length // 2):  # 太小的跳过
        #             continue

        #         dvals = depth[ys, xs].astype(np.float32)
        #         if dvals.size == 0:
        #             continue

        #         if np.std(dvals) > self.depth_threshold:
        #             med = np.median(dvals)
        #             above = (dvals > med)

        #             # A 组（> median）
        #             maskA = np.zeros((H, W), dtype=np.uint8)
        #             maskA[ys[above], xs[above]] = 1
        #             nA, labA = cv2.connectedComponents(maskA)
        #             for a in range(1, nA):
        #                 ay, ax = np.where(labA == a)
        #                 if len(ay) < 3:
        #                     continue
        #                 instance_map[ay, ax] = next_id
        #                 next_id += 1

        #             # B 组（<= median）
        #             maskB = np.zeros((H, W), dtype=np.uint8)
        #             maskB[ys[~above], xs[~above]] = 1
        #             nB, labB = cv2.connectedComponents(maskB)
        #             for b in range(1, nB):
        #                 by, bx = np.where(labB == b)
        #                 if len(by) < 3:
        #                     continue
        #                 instance_map[by, bx] = next_id
        #                 next_id += 1

        #             # 原 inst_id 覆盖后剩余零星像素（若有）将保持原值
        return instance_map

    def _extract_fiber_centerlines(
        self,
        instance_labels: np.ndarray,
        centerline_mask: np.ndarray,
    ) -> Dict[int, np.ndarray]:
        """按实例提取中心线像素，过滤过短实例"""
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

    def _build_centerline_graph(self, centerline_mask: np.ndarray) -> nx.Graph:
        """由像素中心线构建 8 邻接图；这里采用统一权重（1.0）"""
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
                        # 统一权重 1.0；也可用欧氏距离（1 或 sqrt(2)）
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

    def _find_longest_path(
        self,
        g: nx.Graph,
        endpoints: List[Tuple[int, int]],
    ) -> Optional[List[Tuple[int, int]]]:
        if len(endpoints) < 2:
            return None
        best_path: List[Tuple[int, int]] = []
        best_len = 0.0
        for i in range(len(endpoints)):
            for j in range(i + 1, len(endpoints)):
                s, t = endpoints[i], endpoints[j]
                try:
                    path = nx.shortest_path(g, s, t, weight="weight")
                    # 比较 path 的总步数或总权重长度；这里用节点数
                    if len(path) > best_len:
                        best_len = len(path)
                        best_path = path
                except nx.NetworkXNoPath:
                    continue
        return best_path if best_path else None

    def _generate_midlines(
        self,
        fiber_centerlines: Dict[int, np.ndarray],
    ) -> List[Dict]:
        """每实例生成一条 midline 折线"""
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

            midlines.append(
                {
                    "instance_id": int(inst_id),
                    "polyline": polyline,
                    "length": float(self._polyline_length(polyline)),
                    "num_points": int(len(polyline)),
                }
            )
        return midlines

    def _path_to_polyline(self, path: List[Tuple[int, int]]) -> List[Tuple[float, float]]:
        """像素路径 → 折线（保留端点与“明显转角”）"""
        if len(path) < 2:
            return []
        poly: List[Tuple[float, float]] = []
        poly.append((float(path[0][1]), float(path[0][0])))  # (x,y)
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
            # >150° 认为转角，保留
            if ang > np.pi * 5.0 / 6.0:
                poly.append((float(x1), float(y1)))
        poly.append((float(path[-1][1]), float(path[-1][0])))
        return poly

    def _polyline_length(self, poly: List[Tuple[float, float]]) -> float:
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

    # ---------------------- I/O ---------------------- #
    def save_results(self, results: Dict, output_dir: str, filename: str) -> None:
        """Save masks / labels / midlines json"""
        os.makedirs(output_dir, exist_ok=True)

        edge_path = os.path.join(output_dir, f"{filename}_edge.png")
        cv2.imwrite(edge_path, (results["edge_mask"].astype(np.uint8) * 255))

        center_path = os.path.join(output_dir, f"{filename}_centerline.png")
        cv2.imwrite(center_path, (results["centerline_mask"].astype(np.uint8) * 255))

        inst_path = os.path.join(output_dir, f"{filename}_instances.png")
        # 注意：若实例数>255，这里会截断。需要更高动态范围可改写成 .npy 保存。
        cv2.imwrite(inst_path, results["instance_labels"].astype(np.uint8))

        mid_json = os.path.join(output_dir, f"{filename}_midlines.json")
        out_list = []
        for m in results["midlines"]:
            out_list.append(
                {
                    "instance_id": int(m["instance_id"]),
                    "polyline": [(float(x), float(y)) for (x, y) in m["polyline"]],
                    "length": float(m["length"]),
                    "num_points": int(m["num_points"]),
                }
            )
        with open(mid_json, "w") as f:
            json.dump(out_list, f, indent=2)
        print(f"[OK] Results saved to: {output_dir}")


if __name__ == "__main__":
    # Test the post-processor
    processor = FiberPostProcessor()

    # Create dummy predictions
    H, W = 256, 256
    edge_pred = np.random.rand(H, W)
    centerline_pred = np.random.rand(H, W)
    depth = np.random.rand(H, W)

    # Process
    results = processor.process(edge_pred, centerline_pred, depth)

    print("Processing results:")
    for key, value in results.items():
        if isinstance(value, dict):
            print(f"  {key}: {len(value)} items")
        elif isinstance(value, list):
            print(f"  {key}: {len(value)} items")
        else:
            print(f"  {key}: {value.shape if hasattr(value, 'shape') else type(value)}")
