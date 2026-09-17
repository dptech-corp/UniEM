import json
import os
import cv2
import numpy as np
from shapely import LineString, Point
from shapely.geometry import Polygon, box
from pycocotools import mask as coco_mask

from uniaims.config.constants import Polygon_key
from uniaims.analysis.metrics import ParticleMetrics, FibreMetrics
from uniaims.utils import datautils, fileutils

DEBUG_FLAG = False


class Scalebar:
    def __init__(
        self, value=None, unit=None, text_rect=None, width=None, bar_rect=None, overlays=None, textplain=None, background=None, orin_restext=None
    ):
        """Main data object in which scalebar data is stored."""
        self.value = value
        self.unit = unit
        self.text_rect = text_rect
        self.width = width
        self.bar_rect = bar_rect
        self.overlays = overlays if overlays is not None else []
        self.textplain = textplain if textplain is not None else [] # add by fzx
        self.background = background if background is not None else [] # add by fzx for filter function
        self.orin_restext = orin_restext # 用于计算标尺值和单位的mAP
        self.orin_overlays = [] # 用于计算原始识别到的overlay的关系
        self.orin_scalebar = bar_rect
        self.orin_scalebarwidth = width


    @property
    def pixel_size(self):
        if (self.width is not None) and (self.value is not None):
            return self.value / self.width
        else:
            return None

    def __repr__(self):
        if self.pixel_size is not None:
            return f"Scalebar: {self.value} {self.unit}  {self.width} pixels  {self.pixel_size} {self.unit} per pixel."
        elif self.width is not None:
            return f"Scalebar: Detected {self.width} pixels at {self.bar_rect}. Error in text OCR!"
        elif self.value is not None:
            return f"Text: Detected {self.value} {self.unit} at {self.text_rect}. Error in Scalebar!"
        else:
            return "Scalebar: Not detected."

    def to_dict(self):
        # 将对象的属性转换为字典
        return {
            "value": self.value,
            "unit": self.unit,
            "text_rect": self.text_rect,
            "width": self.width,
            "bar_rect": self.bar_rect,
            "overlays": self.overlays,
            "text_plain": self.textplain
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            data["value"],
            data["unit"],
            data["text_rect"],
            data["width"],
            data["bar_rect"],
            data["overlays"]
        )


class SegData(object):
    def __init__(self, polygon, category_id, score=0.0, is_edge=False,
                 is_overlay_occluded=False, is_scalebar_occluded=False, is_invalid=False):
        super(SegData, self).__init__()
        self.polygon = polygon
        self.category_id = category_id
        self.score = score
        self.is_edge = is_edge
        self.is_overlay_occluded = is_overlay_occluded
        self.is_scalebar_occluded = is_scalebar_occluded
        self.is_invalid = is_invalid

    def to_dict(self):
        return {
            "category_id": self.category_id,
            "polygon": self.polygon,
            "score": self.score,
            "is_edge": self.is_edge,
            "is_overlay_occluded": self.is_overlay_occluded,
            "is_scalebar_occluded": self.is_scalebar_occluded,
            "is_invalid": self.is_invalid
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            np.array(data["polygon"]).astype(np.int32),
            data["category_id"],
            data["score"],
            data["is_edge"],
            data["is_overlay_occluded"],
            data["is_scalebar_occluded"],
            data["is_invalid"]
        )
    def is_occluded(self):
        return self.is_edge or self.is_overlay_occluded or self.is_scalebar_occluded



class ImageInfo(object):
    def __init__(self, file_name, width, height,
                 id=None, overlays=None, scalebar=None):
        super(ImageInfo, self).__init__()
        self.file_name = file_name
        self.img_id = id
        self.width = width
        self.height = height
        self.overlays = overlays if overlays is not None else []  # list of rect
        self.scalebar = scalebar

    def __repr__(self):
        return f'"file_name": {self.file_name}, "id": {self.img_id}, "width": {self.width}, "height": {self.height}, "overlays": {self.overlays}, "scalebar": {self.scalebar}'

    def to_dict(self):
        return {
            "file_name": self.file_name,
            "id": self.img_id,
            "width": self.width,
            "height": self.height,
            "overlays": self.overlays,
            "scalebar": self.scalebar.to_dict(),
        }


def coco_ann_info(
    area, bbox, category_id, score, ann_id, img_id, iscrowd, segmentation, metrics
):
    return {
        "area": area,
        "bbox": bbox,
        "category_id": category_id,
        "score": score,
        "id": ann_id,
        "image_id": img_id,
        "iscrowd": iscrowd,
        # "score": result.probs[i],
        # mask, 矩形是从左上角点按顺时针的四个顶点
        "segmentation": segmentation,
        "metrics": metrics,
    }


class EMData(object):
    def __init__(
        self,
        file_name,
        width,
        height,
        img_id,
        img,
        scalebar: Scalebar,
        data: list[SegData],
    ):
        super(EMData, self).__init__()
        self.file_name = file_name
        self.width = width
        self.height = height
        self.img_id = img_id
        self.img = img if img is not None else datautils.read_file(self.file_name)
        self.scalebar = scalebar
        self.data = data
        self._check_data()

    def to_dict(self):
        return {
            "file_name": self.file_name,
            "width": self.width,
            "height": self.height,
            "img_id": self.img_id,
            "scalebar": self.scalebar.to_dict(),
            "data": [obj.to_dict() for obj in self.data],
        }

    def metrics(self, filter_data, metrics_type="particle"):
        metrics = []
        for segdata in filter_data:
            points = np.asarray(segdata.polygon, dtype=np.float32).reshape(-1, 2)
            item_metrics = {}
            if metrics_type == "particle":
                item_metrics = ParticleMetrics(points, self.scalebar.pixel_size).get_metrics()
            elif metrics_type == "fibre":
                item_metrics = FibreMetrics(points, self.scalebar.pixel_size).get_metrics()
            else:
                raise NotImplementedError(f"unsupported metrics type: {metrics_type}")
            metrics.append(item_metrics)
        return metrics

    @classmethod
    def from_dict(cls, data):
        if (
            "file_name" in data
            and "width" in data
            and "height" in data
            and "img_id" in data
            and "scalebar" in data
            and "data" in data
        ):
            scalebar = Scalebar.from_dict(data["scalebar"])
            segdata = [SegData.from_dict(item) for item in data["data"]]
            return cls(
                data["file_name"],
                data["width"],
                data["height"],
                int(data["img_id"]),
                None,
                scalebar,
                segdata
            )
        else:
            raise ValueError("Invalid data format for Result")

    def get_result(self):
        return {
            "scalebar": self.scalebar.to_dict(),
            "data": [
                {**obj.to_dict(), Polygon_key: obj.polygon.tolist()}
                for obj in self.data
            ]
        }

    @staticmethod
    def _check_valid(is_required, value):
        return not (is_required and value)

    def filter_data(self, ignore_edge=False, ignore_invalid=False):
        return [segdata for segdata in self.data if
                self._check_valid(ignore_edge, segdata.is_edge) and
                self._check_valid(ignore_edge, segdata.is_overlay_occluded) and
                self._check_valid(ignore_edge, segdata.is_scalebar_occluded) and
                self._check_valid(ignore_invalid, segdata.is_invalid)]

    @staticmethod
    def _is_occluded(rect_horizontal_lines, rect_vertical_lines, polygon, intersection_thres=5, dist_tolerance=2):

        if all(polygon.distance(line) > dist_tolerance for line in rect_horizontal_lines + rect_vertical_lines):
            return False
        exterior_coords = polygon.exterior.coords
        for i in range(len(exterior_coords) - 1):
            x1, y1 = exterior_coords[i]
            x2, y2 = exterior_coords[i + 1]
            line = LineString([(x1, y1), (x2, y2)])

            if abs(y1 - y2) < dist_tolerance:
                for rect_horizontal_line in rect_horizontal_lines:
                    if line.distance(rect_horizontal_line) <= dist_tolerance:
                        overlap_start = max(line.bounds[0], rect_horizontal_line.bounds[0])
                        overlap_end = min(line.bounds[2], rect_horizontal_line.bounds[2])
                        if overlap_end - overlap_start >= intersection_thres:
                            return True

            if abs(x1 - x2) < dist_tolerance:
                for rect_vertical_line in rect_vertical_lines:
                    if line.distance(rect_vertical_line) <= dist_tolerance:
                        overlap_start = max(line.bounds[1], rect_vertical_line.bounds[1])
                        overlap_end = min(line.bounds[3], rect_vertical_line.bounds[3])
                        if overlap_end - overlap_start >= intersection_thres:
                            return True
        return False

    @staticmethod
    def _get_lines(rects):
        rect_horizontal_lines = []
        rect_vertical_lines = []
        if rects is not None:
            for rect in rects:
                if rect is not None:
                    rect_horizontal_lines.extend([LineString([(rect[0], rect[1]), (rect[2], rect[1])]),
                                                  LineString([(rect[0], rect[3]), (rect[2], rect[3])])])
                    rect_vertical_lines.extend([LineString([(rect[0], rect[1]), (rect[0], rect[3])]),
                                                LineString([(rect[2], rect[1]), (rect[2], rect[3])])])
        return rect_horizontal_lines, rect_vertical_lines

    def _check_data(self):
        dist_tolerance = 2

        overlay_rects = [
            box(
                overlay[0] - dist_tolerance,
                overlay[1] - dist_tolerance,
                overlay[2] + dist_tolerance,
                overlay[3] + dist_tolerance,
            ) for overlay in self.scalebar.overlays]
            
        print("===================")
        print(f'participate overlay is {self.scalebar.overlays}')
        print("===================")

        img_horizontal_lines, img_vertical_lines = self._get_lines([[0, 0, self.width, self.height]])
        overlay_horizontal_lines, overlay_vertical_lines = self._get_lines(self.scalebar.overlays)
        scalebar_horizontal_lines, scalebar_vertical_lines = self._get_lines(
            [self.scalebar.bar_rect, self.scalebar.text_rect])

        for segdata in self.data:
            polygon = Polygon(segdata.polygon)

            segdata.is_edge = self._is_occluded(img_horizontal_lines, img_vertical_lines, polygon)
            segdata.is_overlay_occluded = self._is_occluded(overlay_horizontal_lines, overlay_vertical_lines, polygon)

            if not segdata.is_overlay_occluded:
                segdata.is_scalebar_occluded = self._is_occluded(
                    scalebar_horizontal_lines, scalebar_vertical_lines, polygon)

            # if cv2.contourArea(segdata.polygon) < 20:
            #     segdata.is_invalid = True
            #     continue
            # rotRect = cv2.minAreaRect(segdata.polygon)
            # if rotRect[1][0] < 5 or rotRect[1][1] < 5:
            #     segdata.is_invalid = True
            #     continue

            polygon_area = polygon.area
            # ignore particles in overlay
            for overlay_rect in overlay_rects:
                if overlay_rect.contains(polygon) or polygon.intersection(
                        overlay_rect).area / polygon_area >= 0.6:
                    segdata.is_invalid = True
                    break
            if segdata.is_invalid:
                continue

        # self._check_valid_by_contour_normal_vector()

    def _check_valid_by_contour_normal_vector(self):
        thres = 5
        self.data = sorted(
            self.data,
            key=lambda x: Polygon(
                x.polygon).convex_hull.area,
            reverse=True)
        # get image
        if self.img is not None:
            gray_img = datautils.to_gray(self.img)
        else:
            return

        # is dark or light bkg
        bkg_mask = np.zeros_like(gray_img, dtype=np.uint8)
        for segdata in self.data:
            cv2.fillPoly(
                bkg_mask, [
                    np.array(
                        segdata.polygon, dtype=np.int32)], 255)
        for rect in self.scalebar.overlays + [self.scalebar.bar_rect, self.scalebar.text_rect]:
            if rect is not None:
                bkg_mask[rect[1]:rect[3], rect[0]:rect[2]] = 128
        bkg_ratio = np.count_nonzero(
            bkg_mask == 0) / (self.width * self.height)
        if bkg_ratio < 0.05:
            return
        bkg_mean = gray_img[bkg_mask == 0].mean()
        object_mean = gray_img[bkg_mask == 255].mean()
        is_dark_bkg = object_mean > bkg_mean

        for seg_i, segdata in enumerate(self.data):
            if segdata.is_invalid:
                continue
            polygon = Polygon(segdata.polygon)
            exterior_coords = list(polygon.exterior.coords)

            ptps = []
            deltas = []
            for i in range(len(exterior_coords)):
                p1 = exterior_coords[i]
                p2 = exterior_coords[(i + 1) % len(exterior_coords)]
                tangent = (p2[0] - p1[0], p2[1] - p1[1])
                normal = (-tangent[1], tangent[0])

                norm_length = np.sqrt(normal[0]**2 + normal[1]**2)
                if norm_length == 0:
                    continue
                normal = (normal[0] / norm_length, normal[1] / norm_length)
                line_points = self.bresenham_line(p1, p2)
                # 遍历边上的每个点
                for point in line_points:
                    # 沿法向方向在polygon内外的点
                    point_outside = (
                        int(point[0] + 2 * normal[0]), int(point[1] + 2 * normal[1]))
                    if self._is_point_outside_img(point_outside) or Point(
                            point_outside).within(polygon) or bkg_mask[point_outside[1], point_outside[0]] == 128:
                        continue
                    points_inside = [(int(point[0] - dist * normal[0]), int(point[1] - dist * normal[1]))
                                     for dist in [16, 8, 2]]
                    points_inside = [p_item for p_item in points_inside if (
                        not self._is_point_outside_img(p_item)) and (Point(p_item).within(polygon))]

                    if len(points_inside) == 0:
                        continue
                    point_inside = points_inside[0]
                    for p_item in points_inside:
                        if is_dark_bkg and gray_img[point_inside[1],
                                                    point_inside[0]] < gray_img[p_item[1], p_item[0]]:
                            point_inside = p_item
                        if (not is_dark_bkg) and gray_img[point_inside[1],
                                                          point_inside[0]] > gray_img[p_item[1], p_item[0]]:
                            point_inside = p_item

                    inside_brightness = gray_img[point_inside[1],
                                                 point_inside[0]]
                    outside_brightness = gray_img[point_outside[1],
                                                  point_outside[0]]
                    # 内外两个点的亮度差值
                    delta_brightness = int(
                        inside_brightness) - int(outside_brightness)
                    if bkg_mask[point_outside[1], point_outside[0]] == 0:
                        deltas.append(delta_brightness)
                    else:
                        points_array = np.array(
                            self.bresenham_line(
                                point_inside, point_outside))
                        if (is_dark_bkg and inside_brightness - bkg_mean < thres) or (
                                not is_dark_bkg and inside_brightness - bkg_mean > thres):
                            ptps.append(0)
                        else:
                            x_indices = points_array[:, 0]
                            y_indices = points_array[:, 1]
                            valid_indices = (x_indices >= 0) & (x_indices < self.width) & (
                                y_indices >= 0) & (y_indices < self.height)

                            values_under_mask = gray_img[y_indices[valid_indices],
                                                         x_indices[valid_indices]]

                            ptps.append(np.ptp(values_under_mask))
            ptps_valid_count = sum(1 for x in ptps if x > thres)

            deltas_valid_count = sum(1 for x in deltas if (
                is_dark_bkg and x > thres) or ((not is_dark_bkg) and x < -thres))
            deltas_ratio = deltas_valid_count / \
                len(deltas) if len(deltas) > 0 else 1
            ptps_ratio = ptps_valid_count / len(ptps) if len(ptps) > 0 else 1
            if len(ptps) < min(10, len(deltas) / 10):
                ptps_ratio = 1
            if len(deltas) < min(10, len(ptps) / 10):
                deltas_ratio = 1

            if deltas_ratio < 0.5 or ptps_ratio < 0.5:
                segdata.is_invalid = False
                if DEBUG_FLAG:
                    cv2.fillPoly(
                        bkg_mask, [
                            np.array(
                                segdata.polygon, dtype=np.int32)], 0)
                    image = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
                    cv2.polylines(image, [np.array(segdata.polygon, dtype=np.int32)],
                                  isClosed=True, color=(0, 255, 0), thickness=1)
                    printinfo = ' '.join(str(s) for s in [ptps_valid_count, len(
                        ptps), deltas_valid_count, len(deltas), f'{ptps_ratio:.2f}', f'{deltas_ratio: .2f}'])
                    cv2.putText(
                        image,
                        printinfo,
                        (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (255, 255, 0),
                        2,
                    )
                    debug_dir = 'out/debug/vis'
                    os.makedirs(debug_dir, exist_ok=True)
                    cv2.imwrite(
                        f'{debug_dir}/{fileutils.get_filename_without_extension(self.file_name)}_{seg_i}.png',
                        image)
                    print(seg_i, 'filter by edge change', printinfo)

    @staticmethod
    def bresenham_line(p1, p2):
        points = []
        x1, y1 = p1
        x2, y2 = p2
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy

        while True:
            points.append((x1, y1))
            if x1 == x2 and y1 == y2:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy
        return points

    def _is_point_outside_img(self, point):
        return point[0] < 0 or point[0] >= self.width or point[1] < 0 or point[1] >= self.height


class Result(object):
    def __init__(self, emdatas=None, categories=None):
        super(Result, self).__init__()
        self.categories = categories if categories is not None else []
        self.load_categories()
        self.emdatas = emdatas if emdatas is not None else []

    def load_categories(self, category_file=""):
        if category_file == "":
            self.categories = [
                {"id": 0, "name": "object", "supercategory": "mark"}]

    def to_dict(self):
        return {
            "categories": self.categories,
            "emdatas": [obj.to_dict() for obj in self.emdatas],
        }

    @classmethod
    def from_dict(cls, data):
        if "categories" in data and "emdatas" in data:
            emdatas = [EMData.from_dict(emdata) for emdata in data["emdatas"]]
            return cls(
                emdatas,
                data["categories"],
            )
        else:
            raise ValueError("Invalid data format for Result")

    def _generate_ann(self, img_id, polygon, category_id, score, scalebar):
        metrics = ParticleMetrics(polygon, scalebar.pixel_size).get_metrics()
        bbox = list(cv2.boundingRect(polygon))
        area = cv2.contourArea(polygon.reshape(-1, 1, 2).astype(np.float32))

        iscrowd = 0
        segmentation = [polygon.ravel().tolist()]
        ann = coco_ann_info(
            area,
            bbox,
            category_id,
            score,
            self.next_ann_id,
            img_id,
            iscrowd,
            segmentation,
            metrics,
        )
        self.next_ann_id += 1
        return ann

    # Currently not in use.
    def to_coco_anno(self, ignore_edge=False, ignore_invalid=False):
        images = []
        annotations = []
        self.next_ann_id = 0
        for img_id, emdata in enumerate(self.emdatas):
            images.append(
                ImageInfo(
                    emdata.file_name,
                    emdata.width,
                    emdata.height,
                    img_id,
                    emdata.overlays,
                    emdata.scalebar,
                )
            )
            data = emdata.filter_data(ignore_edge, ignore_invalid)
            for item in data:
                ann = self._generate_ann(
                    img_id, item.polygon, item.category_id, item.score, emdata.scalebar
                )
                annotations.append(ann)

        return {
            "categories": self.categories,
            "images": images,
            "annotations": annotations,
        }

    def to_coco(self, image_ids=None, ignore_edge=False, ignore_invalid=False):
        annotations = []
        self.next_ann_id = 0
        for i, emdata in enumerate(self.emdatas):
            # coco pred format
            data = emdata.filter_data(ignore_edge, ignore_invalid)
            img_id = image_ids[i] if image_ids is not None else emdata.img_id
            for item in data:
                rle = coco_mask.frPyObjects(
                    [item.polygon.ravel().tolist()], emdata.height, emdata.width)[0]
                rle["counts"] = rle["counts"].decode('utf-8')  # for json.dump
                annotations.append(
                    self._generate_pred(
                        img_id,
                        rle,
                        item.category_id,
                        item.score))
        return annotations

    def to_mask(self, ignore_edge=False, ignore_invalid=False,
                return_score=False):
        masks = []
        scores = []

        for emdata in self.emdatas:
            mask = np.zeros((emdata.height, emdata.width), dtype=np.uint16)
            data = emdata.filter_data(ignore_edge, ignore_invalid)
            score = {}
            for i, item in enumerate(data):
                cv2.fillPoly(
                    mask, [np.array(item.polygon, dtype=np.int32)], color=i + 1
                )
                score[i + 1] = item.score
            masks.append(mask)
            scores.append(score)
        if return_score:
            # for visualization
            return masks, scores
        return masks

    def _generate_pred(self, img_id: int, rle: dict, cat_id: int, score: float):
        return {
            "image_id": img_id, "category_id": cat_id, "segmentation": rle, "score": score,
        }

    def save2labelme(self, out_folder, ignore_edge=False, ignore_invalid=True, save_edge_tag=True):
        for emdata in self.emdatas:
            labelme_json = {
                "version": "4.5.0",
                "flags": {},
                "shapes": [],
                "imagePath": emdata.file_name,
                "imageData": None,
                "imageHeight": emdata.height,
                "imageWidth": emdata.width,
            }

            # Create the shape entry for the object
            filter_data = emdata.filter_data(ignore_edge=ignore_edge, ignore_invalid=ignore_invalid)
            for seg in filter_data:
                tags = {"source":"model"}
                if ignore_edge==False and save_edge_tag and seg.is_occluded():
                    tags["属性"] = "obscured"
                shape = {
                    "label": "Object",  # Get the class name, default to "unknown" if not found
                    "points": seg.polygon.tolist(),
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {},
                    "tags": tags
                }
                labelme_json["shapes"].append(shape)
            json_string = json.dumps(labelme_json, indent=4)
            out_filename = os.path.join(
                out_folder, fileutils.get_filename_without_extension(emdata.file_name) + ".json")
            os.makedirs(os.path.dirname(out_filename), exist_ok=True)
            with open(out_filename, "w") as outfile:
                outfile.write(json_string)