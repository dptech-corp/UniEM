import cv2
import math
import numpy as np
from shapely.geometry import Polygon
from shapely.geometry import Polygon
from skimage import draw
from shapely.geometry import Polygon
from skimage import morphology, draw
from scipy.ndimage import distance_transform_edt
import numpy as np
import networkx as nx

PARTICLE_AVAILABLE_METRICS = {
    'area': 2,
    'perimeter': 1,
    'diameter': 1,
    'major_axis': 1,
    'minor_axis': 1,
    'sphericity': 0,
    'form_factor_AR': 0,
    'aspect_ratio': 0,
    'smoothness': 0
}

FIBRE_AVAILABLE_METRICS = {
    'length': 1,
    'avg_diameter': 1,
    'max_diameter': 1,
    'min_diameter': 1,
    'orientation_angle': 0
}


class BaseMetrics(object):
    def __init__(self, points, pixel_size) -> None:
        super(BaseMetrics, self).__init__()
        self.pixel_size = pixel_size if pixel_size is not None and pixel_size != 0 else 1
        self.contour = points.reshape(-1, 1, 2).astype(np.float32)
        self.poly = Polygon(points)

    def get_metrics(self):
        raise NotImplementedError("Subclasses must implement this method")


class FibreMetrics(BaseMetrics):
    def __init__(self, points, pixel_size) -> None:
        super().__init__(points, pixel_size)
        self._extract_skeleton()

    def _extract_skeleton(self):
        _, _, x_max, y_max = self.poly.bounds
        img_size = (int(y_max) + 2, int(x_max) + 2)
        binary_image = np.zeros(img_size, dtype=np.uint8)
        exterior_coords = np.array(self.poly.exterior.coords, dtype=np.int32)
        rr, cc = draw.polygon(exterior_coords[:, 1], exterior_coords[:, 0], shape=img_size)
        binary_image[rr, cc] = 1

        self.skeleton = morphology.skeletonize(binary_image)

        dist_map = distance_transform_edt(binary_image)
        skeleton_points = np.argwhere(self.skeleton)
        self.dist_values = dist_map[skeleton_points[:, 0], skeleton_points[:, 1]]

    def get_length(self):

        points = np.argwhere(self.skeleton)
        skeleton_length = len(points)
        return skeleton_length
        skeleton_graph = nx.Graph()
        for point in points:
            skeleton_graph.add_node(tuple(point))
        for point in points:
            for neighbor in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)]:
                neighbor_point = point + neighbor
                if self.skeleton[tuple(neighbor_point)]:
                    skeleton_graph.add_edge(tuple(point), tuple(neighbor_point))
        longest_path = []
        for source in skeleton_graph.nodes:
            for target in skeleton_graph.nodes:
                if source != target:
                    for path in nx.all_simple_paths(skeleton_graph, source, target):
                        if len(path) > len(longest_path):
                            longest_path = path
        skeleton_length = len(longest_path)
        return skeleton_length

    def get_avg_diameter(self):
        return 2 * np.mean(self.dist_values)

    def get_max_diameter(self):
        return 2 * np.max(self.dist_values)

    def get_min_diameter(self):
        return 2 * np.min(self.dist_values)

    def get_orientation_angle(self):
        """
        angle range: [0, 180)
        """
        min_rotated_rect = self.poly.minimum_rotated_rectangle
        # rect points
        rect_coords = np.array(min_rotated_rect.exterior.coords[:-1])

        # lengths
        segments = [(rect_coords[i], rect_coords[(i + 1) % 4]) for i in range(4)]
        lengths = [np.linalg.norm(p2 - p1) for p1, p2 in segments]

        # the longest length
        longest_side_index = np.argmax(lengths)
        p1, p2 = segments[longest_side_index]

        # the angle of the longest length
        angle = np.arctan2(p2[1] - p1[1], p2[0] - p1[0]) * (180 / np.pi)
        if angle < 0:
            angle += 180  # 调整角度范围为 [0, 180)

        return angle

    def get_metrics(self):
        metrics = {}
        for k in FIBRE_AVAILABLE_METRICS.keys():
            metrics[k] = self.__getattribute__(f"get_{k}")() * (self.pixel_size ** FIBRE_AVAILABLE_METRICS[k])
        return metrics


class ParticleMetrics(BaseMetrics):
    def __init__(self, points, pixel_size) -> None:
        super().__init__(points, pixel_size)
        self.rotRect = cv2.minAreaRect(self.contour)
        self.fitEllipse = cv2.fitEllipse(self.contour)

    @staticmethod
    def _round_res(res):
        return {k: round(v, 2) for k, v in res.items()}

    def get_metrics(self):
        metrics = {}
        for k in PARTICLE_AVAILABLE_METRICS.keys():
            metrics[k] = self.__getattribute__(f"get_{k}")() * (self.pixel_size ** PARTICLE_AVAILABLE_METRICS[k])
        return metrics

    def get_area(self):
        return self.poly.area

    def get_perimeter(self):
        return self.poly.length

    def get_sphericity(self):
        return 4 * math.pi * self.poly.area / (self.poly.length * self.poly.length)

    def get_form_factor_AR(self):
        sphericity = self.get_sphericity()
        return (1 / sphericity) if sphericity else 0.

    def get_diameter(self):
        return 2 * math.sqrt(self.get_area() / math.pi)

    def get_aspect_ratio(self):
        return max(self.rotRect[1][0], self.rotRect[1][1]) / min(self.rotRect[1][0], self.rotRect[1][1])

    def get_major_axis(self):
        return max(self.rotRect[1][0], self.rotRect[1][1])

    def get_minor_axis(self):
        return min(self.rotRect[1][0], self.rotRect[1][1])

    def get_circumference(self):
        a = self.fitEllipse[1][0]
        b = self.fitEllipse[1][1]
        return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))

    def get_smoothness(self):
        return self.get_perimeter() / self.get_circumference()
