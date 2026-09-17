import math
import os
import csv
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import convolve2d, find_peaks
from shapely.geometry import Polygon, box
from ultralytics import YOLO
from ultralytics.engine.results import Boxes

from uniaims.engine.results import Scalebar
from uniaims.utils import datautils, fileutils
from typing import List
from .scalebartext import (ScalebarTextDetector, ScalebarTextRecognizer,
                           scalarbarText)
from loguru import logger

import torch
import torch.nn.functional as F
from torchvision.ops import box_iou


def horizontal_scale_img(img, ratio=1.0, same_shape=False, gs=32):
    """Scales and pads an image tensor, optionally maintaining aspect ratio and padding to gs multiple."""
    if ratio == 1.0:
        return img
    h, w = img.shape[2:]
    s = (h, int(w * ratio))  # new size
    img = F.interpolate(img, size=s, mode="bilinear", align_corners=False)  # resize
    if not same_shape:  # pad/crop img
        h, w = (math.ceil(x * ratio / gs) * gs for x in (h, w))
    return F.pad(img, [0, w - s[1], 0, h - s[0]], value=0.447)  # value = imagenet mean


def _descale_pred(p, flips, scale, img_size, dim=1):
    """De-scale predictions following augmented inference (inverse operation)."""
    p[:, 0::2] /= scale  # de-scale
    x, y, wh, cls = p.split((1, 1, 2, p.shape[dim] - 4), dim)
    if flips == 2:
        y = img_size[0] - y  # de-flip ud
    elif flips == 3:
        x = img_size[1] - x  # de-flip lr
    return torch.cat((x, y, wh, cls), dim)


def _predict_augment(self, x):
    """Perform augmentations on input image x and return augmented inference and train outputs."""
    img_size = x.shape[-2:]  # height, width
    s = [1, 1.5 / 1.25, 1.5 / 1.75]  # scales 
    f = [None, None, None]  # flips (2-ud, 3-lr)
    y = []  # outputs
    for si, fi in zip(s, f):
        xi = horizontal_scale_img(x.flip(fi) if fi else x, si, gs=int(self.stride.max()))
        yi = super(self.__class__, self).predict(xi)[0]  # forward
        yi = _descale_pred(yi, fi, si, img_size)
        y.append(yi)
    y = self._clip_augmented(y)  # clip augmented tails
    return torch.cat(y, -1), None  # augmented inference, train


class ScalebarDetector:

    def __init__(
        self,
        statusbar_model="./ckpts/yolov8m_statusbar_det.pt",
        scalebar_model="./ckpts/yolov8m_scalebar_det.pt",
        ocr_type="paddleocr",
        ocr_model="/instrument/micro_img/projects/uniaims/models/scalebar/0630/ch_PP-OCRv4_det_server_infer",
        det_model_dir='/instrument/micro_img/projects/uniaims/models/scalebar/0630/.paddleocr/whl/det/ch/ch_PP-OCRv4_det_infer',
        rec_model_dir='/instrument/micro_img/projects/uniaims/models/scalebar/0630/.paddleocr/whl/rec/ch/ch_PP-OCRv4_rec_infer',
        cls_model_dir='/instrument/micro_img/projects/uniaims/models/scalebar/0630/.paddleocr/whl/cls/ch_ppocr_mobile_v2.0_cls_infer'
    ):
        """Scalebar detector."""
        # init models
        if fileutils.is_relative_path(statusbar_model):
            statusbar_model = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), statusbar_model
            )
        if fileutils.is_relative_path(scalebar_model):
            scalebar_model = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), scalebar_model
            )

        self.statusbar_model = YOLO(statusbar_model)
        self.scalebar_model = YOLO(scalebar_model)
        # load predictor and replace _predict_augment
        predictor = self.scalebar_model._smart_load('predictor')(
            overrides=self.scalebar_model.overrides,
            _callbacks=self.scalebar_model.callbacks
        )
        predictor.setup_model(model=self.scalebar_model.model, verbose=False)
        predictor.model.model._predict_augment = _predict_augment.__get__(predictor.model.model)
        self.scalebar_model.predictor = predictor
        self.ocr_model = ScalebarTextDetector(ocr_type, ocr_model)
        self.rec_model = ScalebarTextRecognizer(use_gpu=False)
        self.supported_units = ["nm", "μm", "mm"]
        self.count = 0

    def get_scalebar_text(
        self, scalarbar_text_candicates: List[scalarbarText], bar_bbox
    ):
        """OCR scalebar text near to scalebar bbox"""
        try:
            if len(scalarbar_text_candicates) == 0:
                return None
            if bar_bbox is None:
                scalarbar_text_candicates.sort(
                    key=lambda scalarbar_text: scalarbar_text.score
                )
                return scalarbar_text_candicates[0]
            x1, y1, x2, y2 = bar_bbox
            polygon1 = Polygon([(x1, y1), (x1, y2), (x2, y2), (x2, y1)])
            distance_text = []
            for scalarbar_text in scalarbar_text_candicates:
                polygon2 = Polygon(scalarbar_text.polygon)
                distance = polygon1.distance(polygon2)
                if polygon1.intersects(polygon2):
                    distance = 0
                # 20251222，scalebar变得更精准了，添加逻辑解决001134568019：
                if distance < 40:
                    distance = 0
                # 存在 bbox/center 完全一致导致 distance 完全相等，进而对 scalarbarText 进行无效排序 TypeError
                # 也可以插入 1,scalarbar_text.text_rect 使得排序成功
                distance_text.append(
                    [distance - scalarbar_text.score * 0.00001, scalarbar_text]
                )
            sorted_distance_text = sorted(distance_text)
            return sorted_distance_text[0][1]
        except:  # noqa
            return None

    def finetune_scalebar(self, image: np.ndarray, scalebar: Scalebar, img_name):
        """Finetune scalebar detection."""

        image = image.copy()

        margin_x = 0.075 # 从0.075修改到0.15
        margin_y = 0.25
        hits_smooth_sigma = 0
        h_kernel = np.array([[0, -1, 1]]).astype(np.float32)
        v_kernel = np.array([[0], [-1], [1]]).astype(np.float32)
        kwargs = dict(threshold=0, prominence=(15, None)) # 从30改成15

        try:
            x1, y1, x2, y2 = scalebar.bar_rect
        except TypeError:
            return

        try:
            tx1, ty1, tx2, ty2 = scalebar.text_rect
        except TypeError:
            tx1, ty1, tx2, ty2 = 0, 0, 1, 1

        h, w = image.shape[:2]
        sw, sh = x2 - x1, y2 - y1
        # ========== 保存调试数据到CSV ==========
        csv_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debugscalebar")
        os.makedirs(csv_dir, exist_ok=True)
        csv_path = os.path.join(csv_dir, "scalebar_train116_15or19wscale.csv")
        
        # 如果CSV文件不存在，创建并写入表头
        if not os.path.exists(csv_path):
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'img_name',
                    'bar_x1', 'bar_y1', 'bar_x2', 'bar_y2',
                    'text_x1', 'text_y1', 'text_x2', 'text_y2',
                    'image_height', 'image_width',
                    'timestamp'
                ])
        # 获取数据
        try:
            bar_x1, bar_y1, bar_x2, bar_y2 = scalebar.bar_rect
        except (TypeError, ValueError):
            bar_x1, bar_y1, bar_x2, bar_y2 = -1, -1, -1, -1
        
        try:
            text_x1, text_y1, text_x2, text_y2 = scalebar.text_rect
        except (TypeError, ValueError):
            text_x1, text_y1, text_x2, text_y2 = -1, -1, -1, -1
        
        h, w = image.shape[:2]
        # 写入CSV
        with open(csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                img_name,
                bar_x1, bar_y1, bar_x2, bar_y2,
                text_x1, text_y1, text_x2, text_y2,
                h, w
            ])
        
        # ========== CSV保存结束 ==========
        v_img_x1 = max(0, int(x1 - max(4, margin_x * sw)))
        v_img_x2 = min(w, int(x2 + max(4, margin_x * sw)))
        v_img_y1 = max(0, int(y1 + margin_y * sh))
        v_img_y2 = min(h, int(y2 - margin_y * sh))

        # mark text area and crop scale bar
        v_image = np.copy(image)
        v_image[ty1:ty2, tx1:tx2] = np.min(v_image[ty1:ty2, tx1:tx2], axis=0, keepdims=True)
        v_cropped_rgb = v_image[v_img_y1:v_img_y2, v_img_x1:v_img_x2]
        del v_image

        # choose most suitable gray channel
        v_grays = [
            v_cropped_rgb[..., 0].copy(),
            v_cropped_rgb[..., 1].copy(),
            v_cropped_rgb[..., 2].copy(),
            cv2.cvtColor(v_cropped_rgb, cv2.COLOR_BGR2GRAY),
            np.min(v_cropped_rgb, axis=2),
            np.max(v_cropped_rgb, axis=2)
        ]
        gray_idx, diff = 0, 0
        for i in range(len(v_grays)):
            c_diff = np.abs(
                convolve2d(v_grays[i], h_kernel, mode="same", boundary="symm")
            ).sum()
            if c_diff > diff:
                gray_idx = i
                diff = c_diff
        v_used = v_grays[gray_idx].copy()

        h_img_x1 = v_img_x1
        h_img_x2 = v_img_x2
        h_img_y1 = max(0, int(y1 - margin_y * sh))
        h_img_y2 = min(h, int(y2 + margin_y * sh))
        h_image = np.copy(image)
        h_image[ty1:ty2, tx1:tx2] = np.percentile(h_image[ty1:ty2, tx1:tx2], 30, axis=1, keepdims=True)
        h_cropped_rgb = h_image[h_img_y1:h_img_y2, h_img_x1:h_img_x2]
        del h_image

        h_grays = [
            h_cropped_rgb[..., 0].copy(),
            h_cropped_rgb[..., 1].copy(),
            h_cropped_rgb[..., 2].copy(),
            cv2.cvtColor(h_cropped_rgb, cv2.COLOR_BGR2GRAY),
            np.min(h_cropped_rgb, axis=2),
            np.max(h_cropped_rgb, axis=2)
        ]
        h_used = h_grays[gray_idx].copy()

        # if binarized
        white, black = 245, 10
        if np.max(np.percentile(v_used, 75, axis=0)) > white:
            v_used = 255 * (v_used > white - 10).astype(np.uint8)
            h_used = 255 * (h_used > white - 10).astype(np.uint8)
        elif np.max(np.percentile(v_used, 75, axis=0)) < black:
            v_used = (v_used < black + 10).astype(np.uint8)
            h_used = (h_used < black + 10).astype(np.uint8)

        # find scale bar edges
        kernel = np.vstack([h_kernel] * v_used.shape[0])
        kernel = kernel / kernel.shape[0]
        v_edge = convolve2d(v_used, kernel, mode="same", boundary="symm")

        kernel = np.hstack([v_kernel] * h_used.shape[1])
        kernel = kernel / kernel.shape[1]
        h_edge = convolve2d(h_used, kernel, mode="same", boundary="symm")

        # sum edges along axis
        v_hits = np.mean(v_edge, axis=0)
        h_hits = np.mean(h_edge, axis=1)
        if hits_smooth_sigma:
            v_hits = gaussian_filter1d(v_hits, hits_smooth_sigma)
            h_hits = gaussian_filter1d(h_hits, hits_smooth_sigma)

        start, end = x1 - v_img_x1, x2 - v_img_x1 + 1
        top, bottom = y1 - h_img_y1, y2 - h_img_y1 + 1

        # pre-find peaks, init params
        p, _ = find_peaks(v_hits, height=20, **kwargs)
        if len(p) >= 5 * 2:
            iters = list(range(20, 40, 5))
        else:
            iters = list(range(40, 10, -5))

        for height in iters:
            peaks_above, peak_heights_above_info = find_peaks(
                v_hits, height=height, **kwargs
            )
            peaks_below, peak_heights_below_info = find_peaks(
                - v_hits, height=height, **kwargs
            )

            peak_heights_above = peak_heights_above_info["peak_heights"]
            peak_heights_below = - peak_heights_below_info["peak_heights"]

            peaks = np.concatenate([peaks_above, peaks_below])
            peak_heights = np.concatenate([peak_heights_above, peak_heights_below])

            if len(peaks) == 0:
                continue
            elif len(peaks) == 1:
                # 端点式，未监测到成对端点，添加一个潜在的端点
                if peak_heights[0] > 0:
                    other = np.argmin(v_hits)
                else:
                    other = np.argmax(v_hits)
                peaks = np.array([other, peaks[0]])
                peak_heights = np.array([v_hits[other], peak_heights[0]])

            if np.max(peaks) - np.min(peaks) > 0.2 * sw:
                break

        if len(peaks) == 0:
            return

        if np.max(peaks) - np.min(peaks) < 0.2 * sw:
            return

        y_weight = 1
        if len(peaks) >= 5 * 2:
            # list 式， 尽量抹平peak_heights差异
            y_weight = 0.1

        try:
            dist_y = (
                np.abs(peak_heights[..., None] - peak_heights[None, ...])
                / 255
                / 2
                * y_weight
            )
            dist_x = np.abs(peaks[..., None] - peaks[None, ...]) / len(v_hits)
            dist = dist_x + dist_y
            row, col = np.unravel_index(np.argmax(dist, axis=None), dist.shape)
            start, end = min(end, max(start, peaks[row])), min(end, max(start, peaks[col]))
            start_h, end_h = peak_heights[row], peak_heights[col]
            if start > end:
                start, end = end, start
                start_h, end_h = end_h, start_h
        except:
            return

        if np.mean(v_used > 128) > 0.2 and sum((start <= peaks) * (peaks <= end)) < 3:
            padding = 20
            for height in range(250, 80, -5):
                peaks_above, peak_heights_above_info = find_peaks(
                    np.pad(h_hits, [padding, padding], "constant"), height=height, **kwargs)
                peaks_below, peak_heights_below_info = find_peaks(
                    - np.pad(h_hits, [padding, padding], "constant"), height=height, **kwargs)
                peaks_above -= padding
                peaks_below -= padding
                if len(peaks_above) == 1 and len(peaks_below) == 1:
                    _top = min(peaks_above[0], peaks_below[0])
                    _bottom = max(peaks_above[0], peaks_below[0])
                    if _bottom - _top >= min(20, max(3, sh / 7)):
                        top, bottom = _top, _bottom
                    else:
                        pass
                    break
                elif len(peaks_above) + len(peaks_below) > 2:
                    break

        if np.abs(start + v_img_x1 - x1) / sw > 0.1 or np.abs(end + v_img_x1 - x2) / sw > 0.1:
            return

        scalebar.bar_rect[0] = int(start + v_img_x1)
        scalebar.bar_rect[1] = int(top + h_img_y1)
        scalebar.bar_rect[2] = int(end + v_img_x1 - 1)
        scalebar.bar_rect[3] = int(bottom + h_img_y1 - 1)

    def detect_cascade(self, image: np.ndarray):
        raise NotImplementedError

    def _pick_best_scalebar_box(self, result, ratio_x, ratio_y):
        """
        从单次 YOLO result 中挑选 scalebar 类别置信度最高的 box。
        返回 dict: { "bar_rect": [x1,y1,x2,y2](原图坐标), "score": float, "width": int }
        """
        names = result.names
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return None

        best = None
        for box in boxes:
            cls_name = names[int(box.cls.item())]
            # 兼容 scale_bar 和 scale_bar_xxx
            if not (cls_name == "scale_bar" or cls_name.startswith("scale_bar")):
                continue

            conf = float(box.conf.item())
            # 关键：利用传入的 ratio_x, ratio_y 将框还原为原图坐标
            bar_rect = self.xywh2xyxy(*box.xywh.cpu().numpy()[0].tolist(), ratio_x, ratio_y)
            width = int(bar_rect[2] - bar_rect[0] + 1)
            cand = {"bar_rect": bar_rect, "score": conf, "width": width}

            if best is None or cand["score"] > best["score"]:
                best = cand
        return best

    def predict(self, image_batch, **kwargs):
        """Detect and return scalebar from input"""

        # get input args
        GRAY = kwargs.get("gray", False)
        IMGSZ = kwargs.get("imgsz", 1280)
        W_SCALE = kwargs.get("w_scale", 1.5)
        RECT = kwargs.get("rect", False)
        exp_name = kwargs.get("exp_name", "error")
    
        # 关键：从det_args中读取图片名列表（若没传，用默认名占位）
        img_names = kwargs.get("img_names", [f"image_{i}" for i in range(len(image_batch))])
        # 校验：确保图片名数量与图片批次数量一致（防止错位）
        if len(img_names) != len(image_batch):
            logger.warning(f"图片名数量({len(img_names)})与图片数量({len(image_batch)})不匹配，使用默认命名！")
            img_names = [f"image_{i}" for i in range(len(image_batch))]

        try:
            image_batch = [datautils.reshape_to_3d(image) for image in image_batch]

            # as 3-c gray
            if GRAY:
                image_batch = [
                    cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in image_batch
                ]
                image_batch = [np.stack([image] * 3, axis=-1) for image in image_batch]

            # ============== 1. Run 辅助流程 (W_SCALE = 1.9, 用于overlay检测) =============
            W_SCALE_AUX = 1.9  # 辅助流程的w_scale
            ratio_xy_aux, images_aux = [], []
            for image in image_batch:
                h0, w0 = image.shape[:2]
                r = IMGSZ / max(h0, w0 / W_SCALE_AUX)
                target_size = (
                    min(math.ceil(w0 / W_SCALE_AUX * r), IMGSZ),
                    min(math.ceil(h0 * r), IMGSZ),
                )
                ratio_x = target_size[0] / image.shape[1]
                ratio_y = target_size[1] / image.shape[0]
                im = cv2.resize(image, tuple(target_size), interpolation=cv2.INTER_LINEAR)
                ratio_xy_aux.append((ratio_x, ratio_y))
                images_aux.append(im)
            
            # 辅助流程的检测结果
            results_aux = self.scalebar_model.predict(
                images_aux, imgsz=(IMGSZ, IMGSZ), rect=RECT, conf=0.0001, iou=0.5, verbose=True, augment=True, 
            )

            # ========== 提取辅助流程的overlay（conf>0.1） ==========
            overlays_aux_batch = []  # 存储每张图的overlay列表
            for i, result in enumerate(results_aux):
                names = result.names
                boxes = result.boxes
                overlays_aux = []
                
                if boxes is not None and len(boxes) > 0:
                    for box in boxes:
                        cls_name = names[int(box.cls.item())]
                        conf = float(box.conf.item())
                        
                        # 只保存overlay类别且置信度>0.1的框
                        if cls_name.endswith("overlay") and conf > 0.1:
                            # 关键：将框从辅助流程缩放坐标转换回原图坐标
                            xyxy = self.xywh2xyxy(
                                *box.xywh.cpu().numpy()[0].tolist(), 
                                ratio_xy_aux[i][0],  # 辅助流程的ratio_x
                                ratio_xy_aux[i][1]   # 辅助流程的ratio_y
                            )
                            overlays_aux.append([*xyxy, conf])  # [x1, y1, x2, y2, conf]
                
                overlays_aux_batch.append(overlays_aux)
            # =========== end 辅助流程 ==============

            # ============== 2. Run 主流程 (W_SCALE = 1.5) =============
            W_SCALE_MAIN = 1.5  # 主流程的w_scale
            ratio_xy_main, images_main = [], []
            for image in image_batch:
                h0, w0 = image.shape[:2]
                r = IMGSZ / max(h0, w0 / W_SCALE_MAIN)
                target_size = (
                    min(math.ceil(w0 / W_SCALE_MAIN * r), IMGSZ),
                    min(math.ceil(h0 * r), IMGSZ),
                )
                ratio_x = target_size[0] / image.shape[1]
                ratio_y = target_size[1] / image.shape[0]
                im = cv2.resize(image, tuple(target_size), interpolation=cv2.INTER_LINEAR)
                ratio_xy_main.append((ratio_x, ratio_y))
                images_main.append(im)

            # 主流程的检测结果
            results_main = self.scalebar_model.predict(
                images_main, imgsz=(IMGSZ, IMGSZ), rect=RECT, conf=0.0001, iou=0.5, verbose=True, augment=True, 
            )

            # ============== 3. 比较并生成最终结果 =============
            final_results = []
            for i in range(len(image_batch)):
                # 1. 从辅助流程结果中提取最佳 scalebar (已转回原图坐标)
                cand_aux = self._pick_best_scalebar_box(results_aux[i], ratio_xy_aux[i][0], ratio_xy_aux[i][1])
                
                # 2. 从主流程结果中提取最佳 scalebar (用于比较)
                cand_main = self._pick_best_scalebar_box(results_main[i], ratio_xy_main[i][0], ratio_xy_main[i][1])

                # 3. 决策：谁的置信度高用谁
                forced_scalebar = None
                
                if cand_aux is not None:
                    if cand_main is None or cand_aux["score"] > cand_main["score"]:
                        forced_scalebar = cand_aux
                
                # 4. 调用 process_result，传入辅助流程的overlay
                res = self.process_result(
                    image_batch[i], 
                    results_main[i], 
                    ratio_xy_main[i][0], 
                    ratio_xy_main[i][1], 
                    img_names[i], 
                    exp_name,
                    forced_scalebar=forced_scalebar,
                    scalebaroverlays_from_aux=overlays_aux_batch[i]  
                )
                final_results.append(res)
            results = final_results
        except:
            logger.exception(f"scalarbar det error: return empty results for {len(image_batch)} image(s).")
            results = [
                Scalebar() for _ in range(len(image_batch))
            ]
        return results

    @staticmethod
    def xywh2xyxy(x, y, w, h, ratio_x, ratio_y):
        x /= ratio_x
        y /= ratio_y
        w /= ratio_x
        h /= ratio_y
        x1 = round(x - w / 2)
        x2 = round(x + w / 2)
        y1 = round(y - h / 2)
        y2 = round(y + h / 2)
        return [x1, y1, x2, y2]

    def process_result(self, image, result, ratio_x, ratio_y, img_name, exp_name, forced_scalebar=None, scalebaroverlays_from_aux=None):
        """Process the result of scalebar detection."""
        image = image.copy()
        text_conf = 0.1
        h0, w0 = image.shape[:2]
        names = result.names
        boxes: Boxes = result.boxes

        # 存储原始检测的overlay（用于后续可视化）
        original_overlays = []
        # find bottom overlay
        text_res_text_overlays = []  # 专门存需要后续删除的 overlay
        overlay_y1, overlay_y2 = self.find_bottom_overlay(image[..., 1])

        # 新逻辑适配4种scalebar
        scale_bar_idx = [i for i in range(len(names)) if names[i] == "scale_bar"][0]

        all_text_bboxes = boxes[(boxes.cls != scale_bar_idx) * (boxes.conf > text_conf / 2)].data[:, :4]

        scalebar = Scalebar()

        # ===== 新增：外部强制指定 scalebar（bar_rect 是原图坐标）=====
        if forced_scalebar is not None:
            scalebar.bar_rect = forced_scalebar["bar_rect"]
            scalebar.width = forced_scalebar["width"]
            scalebar.score = forced_scalebar["score"]
            scalebar.orin_scalebar = scalebar.bar_rect
            scalebar.orin_scalebarwidth = scalebar.width

        # 新增：取res_text最高置信度框放入orin_restext
        res_text_boxes = [(float(b.conf.item()), b.xywh.cpu().numpy()[0]) for b in boxes if result.names[int(b.cls.item())] == "res_text" and float(b.conf.item()) >= text_conf]
        scalebar.orin_restext = self.xywh2xyxy(*res_text_boxes[0][1], ratio_x, ratio_y) if res_text_boxes else None

        if len(boxes) >= 1:
            for box in boxes:
                # 加上scale_bar开头的字符串
                if names[box.cls.item()] == "scale_bar" or names[box.cls.item()].startswith("scale_bar"):
                    # ===== 关键：如果已经强制指定 scalebar，就不要再在这里覆盖 =====
                    if forced_scalebar is not None:
                        continue

                    conf = box.conf
                    if len(all_text_bboxes) > 0:
                        all_iou = box_iou(box.data[:, :4], all_text_bboxes)[0]
                        max_iou = max(all_iou)
                        # conf = conf - max_iou ** 2 #于20251205注释
                    if not scalebar.width or conf > scalebar.score:
                        scalebar.bar_rect = self.xywh2xyxy(
                            *box.xywh.cpu().numpy()[0].tolist(), ratio_x, ratio_y
                        )
                        scalebar.width = scalebar.bar_rect[2] - scalebar.bar_rect[0] + 1
                        scalebar.score = conf
                        scalebar.orin_scalebar = scalebar.bar_rect
                        scalebar.orin_scalebarwidth = scalebar.bar_rect[2] - scalebar.bar_rect[0] + 1

                elif names[box.cls.item()] == "text":
                    if box.conf < text_conf:
                        continue
                    scalebar.overlays.append(
                        self.xywh2xyxy(
                            *box.xywh.cpu().numpy()[0].tolist(), ratio_x, ratio_y
                        )
                    )
                    text_res_text_overlays.append(
                        self.xywh2xyxy(
                            *box.xywh.cpu().numpy()[0].tolist(), ratio_x, ratio_y
                        )
                    )
                    # 新增把text也放入textplain中 20250829
                    scalebar.textplain.append(
                        self.xywh2xyxy(
                            *box.xywh.cpu().numpy()[0].tolist(), ratio_x, ratio_y
                        )
                    )
                    
                elif names[box.cls.item()] == "res_text":
                    if box.conf < text_conf:
                        continue
                    scalebar.overlays.append(
                        self.xywh2xyxy(
                            *box.xywh.cpu().numpy()[0].tolist(), ratio_x, ratio_y
                        )
                    )
                    text_res_text_overlays.append(
                        self.xywh2xyxy(
                            *box.xywh.cpu().numpy()[0].tolist(), ratio_x, ratio_y
                        )
                    )
                elif names[box.cls.item()].endswith("overlay"):
                    scalebar.overlays.append(
                        self.xywh2xyxy(
                            *box.xywh.cpu().numpy()[0].tolist(), ratio_x, ratio_y
                        )
                    )
                    original_overlays.append((self.xywh2xyxy(
                            *box.xywh.cpu().numpy()[0].tolist(), ratio_x, ratio_y
                        ), names[box.cls.item()]))  # 保存边界框和类别
                    # ========== 新增：记录置信度最高的 overlay ==========
                    conf = float(box.conf.item())
                    xyxy = self.xywh2xyxy(*box.xywh.cpu().numpy()[0].tolist(), ratio_x, ratio_y)
                    if not hasattr(scalebar, "orin_overlays"):
                        scalebar.orin_overlays = []

                    # ========== 记录置信度最高的 overlay ==========
                    if not hasattr(scalebar, "orin_overlays"):
                        scalebar.orin_overlays = []
                    
                    # 只保存置信度最高的一个
                    if len(scalebar.orin_overlays) == 0 or conf > scalebar.orin_overlays[0][1]:
                        scalebar.orin_overlays = [[xyxy, conf]]  # 直接替换
                    # ===============================================
                else:
                    raise NotImplementedError


            # 20260105注释
            # if scalebar.width:
            #     # filter out scale bar that is too top
            #     if scalebar.bar_rect[1] / h0 < 0.8:
            #         scalebar.bar_rect = None
            #         scalebar.width = None
            #         scalebar.score = None
            if scalebar.width:
                scalarbar_text_candidates, meta_texts, rec_res, rec_elapse = (
                    self.rec_model.rec(image, scalebar.overlays)
                )
                scalarbar_text = self.get_scalebar_text(
                    scalarbar_text_candidates, scalebar.bar_rect
                )
                if scalarbar_text is not None:

                    if scalarbar_text.unit not in self.supported_units:
                        logger.warning(f'Unknown unit: {scalarbar_text.unit}')
                        scalarbar_text.unit = 'μm'
                    scalebar.value = scalarbar_text.value
                    scalebar.unit = scalarbar_text.unit
                    scalebar.text_rect = scalarbar_text.text_rect

                # remove vertical line if necessary
                if overlay_y1:
                    inside = 0
                    for tm in scalebar.overlays:
                        if overlay_y1 < tm[1] < overlay_y2:
                            inside += 1

                    if inside >= 2:
                        # add valid overlay
                        scalebar.overlays.append([0, overlay_y1, w0 - 1, overlay_y2 - 1])

                        overlay = image[overlay_y1:overlay_y2, :, 1]
                        # 黑底
                        mid_y = np.median(overlay, axis=1)
                        if np.median(mid_y) < 10:
                            # 白色 竖分割线
                            max_x = np.max(overlay, axis=0)
                            mid_x = np.percentile(overlay, 25, axis=0)
                            v_line = np.nonzero((max_x - mid_x <= 2) & (max_x > 100))[0]
                            if v_line.size:
                                image[overlay_y1:overlay_y2, v_line] = np.median(mid_y)
                # finetune
                self.finetune_scalebar(image, scalebar, img_name=img_name)

        # 设置置信度阈值
        confidence_threshold = 0.1  # 根据需求调整此值
        # 过滤置信度低于阈值的检测框
        filtered_boxes = [
            box for box in boxes if box.conf.item() > confidence_threshold
        ]
        filtered_overlay_boxes = []
        for box in filtered_boxes:
            cls_id = int(box.cls.item())
            label = result.names[cls_id]
            if label.endswith("overlay"):
                xyxy = self.xywh2xyxy(*box.xywh.cpu().numpy()[0].tolist(), ratio_x, ratio_y)
                conf = float(box.conf.item())
                filtered_overlay_boxes.append([*xyxy, conf])  # 加上置信度
        
        # ========== 新增：合并1.9w_scale的overlay ==========
        if scalebaroverlays_from_aux:
            filtered_overlay_boxes.extend(scalebaroverlays_from_aux)
        # ================================================
        self.postprocess_overlays(image, scalebar, text_res_text_overlays, overlay_y1, overlay_y2, filtered_overlays=filtered_overlay_boxes, img_name=img_name, exp_name=exp_name)

        return scalebar

    def postprocess_overlays(self, image: np.ndarray, scalebar: Scalebar, text_res_text_overlays, overlay_y1, overlay_y2, filtered_overlays, img_name, exp_name):
        overlay_y_thres = image.shape[0] * 0.8
        if scalebar.text_rect is not None:
            overlay_y_thres = min(scalebar.text_rect[1], overlay_y_thres)
        if scalebar.bar_rect is not None:
            overlay_y_thres = min(scalebar.bar_rect[1], overlay_y_thres)

        scalebar.overlays = [overlay for overlay in scalebar.overlays if overlay[3]
                             <= image.shape[0] * 0.2 or overlay[1] >= overlay_y_thres]
        rectangles = [box(overlay[0], overlay[1], overlay[2], overlay[3]) for overlay in scalebar.overlays]

        if scalebar.text_rect is not None:
            text_bar_rect = box(scalebar.text_rect[0], scalebar.text_rect[1],
                                scalebar.text_rect[2], scalebar.text_rect[3])

        overlays = []

        for i, rect in enumerate(rectangles):
            if scalebar.text_rect is not None and rect.equals(text_bar_rect):
                continue
            contained = False
            for j, other in enumerate(rectangles):
                if i != j and rect.within(other) and rect != other:
                    contained = True
                    break
            if not contained:
                overlays.append([int(rect.bounds[0]), int(rect.bounds[1]), int(rect.bounds[2]), int(rect.bounds[3])])
        
        # ==============================================
        # 新增逻辑1：删除 text/res_text 类型的 overlay
        # ==============================================
        
        if text_res_text_overlays and overlays:
            # 1. 将待删除的overlay转为元组集合（统一格式，避免浮点数/整数差异导致对比失败）
            # 注：若原overlay是浮点数，需先转整数（与 overlays 格式对齐）
            delete_overlay_set = set(
                tuple(map(int, overlay)) for overlay in text_res_text_overlays
            )
            # 2. 过滤：保留不在 delete_overlay_set 中的 overlay
            overlays = [
                overlay for overlay in overlays
                if tuple(overlay) not in delete_overlay_set
            ]
        # ========== 替换原有 overlay 筛选逻辑 ==========
        # 我需要保证yolo的结果也有值（双重验证）
        if overlay_y1 is not None and overlay_y2 is not None and filtered_overlays:
            h, w = image.shape[:2]
            correct_background = [
                int(0),
                int(overlay_y1),
                int(w - 1),
                int(overlay_y2 - 1)
            ]
            overlays = [correct_background]
        else:
            expanded = self.expand_overlay_by_gray_region(image, filtered_overlays)
            if expanded:
                overlays = expanded
            else:
                overlays = []

        scalebar.overlays = overlays

    def nms(self, boxes, iou_threshold=0.5):
        """
        非极大值抑制（NMS），过滤重叠度高的候选框，返回整数坐标的框
        参数:
            boxes (List[List[float]]): 候选框列表，每项为 [x1, y1, x2, y2, conf]
            iou_threshold (float): IoU阈值，超过此值的框会被抑制（0~1之间）
        返回:
            List[List]: 经过NMS后的框列表（按置信度降序），格式为 [x1(int), y1(int), x2(int), y2(int), conf(float)]
        """
        if not boxes:
            return []
        
        # 1. 用浮点数计算IoU（保证精度）
        boxes_np = np.array(boxes, dtype=np.float32)
        x1 = boxes_np[:, 0]
        y1 = boxes_np[:, 1]
        x2 = boxes_np[:, 2]
        y2 = boxes_np[:, 3]
        scores = boxes_np[:, 4]
        
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]  # 按置信度降序
        keep = []
        
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            # 计算与剩余框的IoU（浮点数计算）
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter)
            
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
        
        # 2. 对保留的框进行整数转换（仅坐标部分）
        nms_results = []
        for idx in keep:
            box = boxes_np[idx]
            x1_int = int(box[0])
            y1_int = int(box[1])
            x2_int = int(box[2])
            y2_int = int(box[3])
            conf = box[4]  # 置信度保留浮点数
            nms_results.append([x1_int, y1_int, x2_int, y2_int, conf])
        
        return nms_results

    def expand_overlay_by_gray_region(self, image, overlays):
        """
        当 bottom_overlay 未检测到时，对NMS筛选后的每个框独立处理：
        1. 若框在图像下半部分且宽度 > 原图1/3 → 执行原有扩展逻辑（纵向扩展，横向整图）
        2. 若框在上半部分 → 保持原始框不变
        最终返回所有处理后的有效框列表（Python原生整数类型）。
        """
        if not overlays:
            return []

        # ========== Step 1: NMS筛选（返回整数坐标框） ==========
        nms_boxes = self.nms(overlays, iou_threshold=0.1)
        if not nms_boxes:
            return []
        
        h_img, w_img = image.shape[:2]
        # 确保图像宽高为Python原生int（避免从np.ndarray.shape获取的int64）
        h_img, w_img = int(h_img), int(w_img)
        gray = image[..., 1] if image.ndim == 3 else image
        processed_boxes = []

        # ========== Step 2: 遍历每个NMS后的框，独立判断处理 ==========
        for box_idx, box in enumerate(nms_boxes):
            # 基础坐标转换
            box_coords = list(map(int, box[:4]))
            x1, y1, x2, y2 = box_coords
            
            # 图像尺寸
            h_img, w_img = gray.shape[:2]

            # 1. 统计框内最多的像素值 (背景色)
            cropped = gray[y1:y2, x1:x2]
            if cropped.size == 0:
                processed_boxes.append([x1, y1, x2, y2])
                continue
            
            # 使用 bincount 统计众数 (假设是 0-255 的灰度图)
            counts = np.bincount(cropped.flatten(), minlength=256)
            bg_color = int(np.argmax(counts))

            # 2. 强制扩展 左、右、下 边界
            x1_new = 0
            x2_new = w_img  # 图片最右侧
            y2_new = h_img  # 图片最底部
            
            # 3. 向上寻找上边界 (y1)
            # 逻辑：从 y1 开始往上找，只要不等于背景色，就更新 y1_new。
            # 如果连续 10 行都等于背景色，说明已经到了纯背景区域，停止寻找。
            
            y1_new = y1 # 默认从原始位置开始
            consecutive_bg_rows = 0 # 连续背景行计数
            pixel_tolerance = 5    # 容差：允许像素值有轻微波动（例如噪点或压缩伪影）

            # 从 y1 向上遍历到 0
            for y in range(y1, -1, -1):
                # 获取当前行的数据 (注意：因为x已经拉通到全宽，这里建议判断全宽，或者至少判断原x范围)
                # 这里根据你的描述"左右拉到最边上"，判断逻辑应该基于整行的均值或中位数
                current_row = gray[y, 0:w_img]
                
                # 计算当前行的平均值
                # 算众数
                row_mean = np.argmax(np.bincount(current_row))
                
                # 判断当前行是否近似于背景色
                if abs(row_mean - bg_color) < pixel_tolerance:
                    # 是overlay
                    consecutive_bg_rows = 0
                else:
                    # 不是overlay
                    consecutive_bg_rows += 1
                
                # 终止条件：连续 10 行都不是overlay
                if consecutive_bg_rows >= 10:
                    y1_new = y + 10
                    break
            
            # 构造最终框
            # expanded_box = [x1_new, y1_new, x2_new, y2_new]
            # 纵向扩展不稳定，暂时取消
            expanded_box = [x1_new, y1, x2_new, y2]

            box_width = x2 - x1
            box_center_y = (y1 + y2) // 2  # Python原生int
            img_mid_h = h_img // 2  # Python原生int
            min_width = w_img // 3  # Python原生int
            if box_center_y > img_mid_h and box_width > min_width:
                processed_boxes.append(expanded_box)
            else:
                processed_boxes.append(box_coords)

        # ========== 最终返回全Python原生类型的列表 ==========
        return processed_boxes

    def find_bottom_overlay(self, image: np.ndarray):
        # 取消这个功能
        return None, None
        """Locate the top of the overlay."""
        assert image.ndim == 2

        # offset = 7
        # bg = np.percentile(image[-10:-5].flat, 50)
        # hist: np.ndarray = np.percentile(image, 60 if bg >= 128 else 40, axis=1)
        # raw_hist = hist.copy()

        # # method 1
        # # fill_val = hist[-10:-5].mean()
        # fill_val = np.median(hist[-10:-5])
        # # hist[hist > 150] = fill_val   # horizontal line
        # hist[-5:] = fill_val   # bottom line

        # hist = median_filter(hist, size=5)

        # mark = hist[-20:].mean()
        # raw_mark = np.percentile(raw_hist[-20:].flat, 50)
        # try:
        #     y0 = int(np.max(np.nonzero(~ np.logical_and(hist > mark - offset, hist < mark + offset)))) + 1
        #     percent = np.logical_and(image[y0:] > raw_mark - offset, image[y0:] < raw_mark + offset).mean()
        #     # print(f'mark is {mark} {raw_mark} {y0} {percent}')
        #     if percent > 0.4 and y0 > 0.75 * image.shape[0]:
        #         return y0
        #     else:
        #         return None
        # except Exception as E:
        #     return None

        # method 2
        # peaks, peaks_info = find_peaks(np.abs(np.diff(np.median(image, axis=1))), height=30, prominence=30)
        # try:
        #     y0 = peaks[0] + 1
        #     raw_mark = np.median(raw_hist[-20:-4])
        #     percent = np.logical_and(image[y0:] > raw_mark - offset, image[y0:] < raw_mark + offset).mean()
        #     if percent > 0.5:
        #         return y0
        #     else:
        #         return None
        # except Exception as E:
        #     return None

        sorted_image = np.sort(image, axis=1)
        h, w = sorted_image.shape
        s_col, e_col = int(w * 0.05), int(w * 0.95)
        max_diff_h = np.minimum(
            sorted_image[:, e_col] - sorted_image[:, int(w * 0.5)],
            sorted_image[:, int(w * 0.5)] - sorted_image[:, s_col],
        )

        offset_base = np.percentile(max_diff_h, 5)
        offset = min(max(2 * offset_base + 1, 5), 17)
        lst = max_diff_h < offset
        diff_ratio = np.percentile(max_diff_h, 95) / (np.percentile(max_diff_h, 5) + 1e-5) >= 10 # 把阈值调大4>10，让给yolo检测
        if not diff_ratio:
            return None, None

        arr = np.array(lst)
        diff = np.diff(np.concatenate(([0], arr, [0])))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0] - 1

        found = []
        for idx, (s, e) in enumerate(zip(starts, ends)):
            e = e + 1
            raw_mark = np.percentile(image[s:e], 50)
            mask = np.logical_and(
                image[s:e] > raw_mark - offset, image[s:e] < raw_mark + offset
            )
            percent = mask.mean()

            if percent > 0.4 and s > 0.75 * image.shape[0]:
                found.append([s, e, raw_mark, percent])

        if not found:
            y1, y2 = None, None
        else:
            y1, y2 = found[0][0], found[-1][1]
            for y11, _, raw_mark, percent in found:
                raw_mark = np.percentile(image[y11:y2], 50)
                mask = np.logical_and(
                    image[y11:y2] > raw_mark - offset, image[y11:y2] < raw_mark + offset
                )
                percent = mask.mean()

                if percent > 0.4 and y11 > 0.75 * image.shape[0]:
                    break
            y1 = y11
            for _, y22, raw_mark, percent in found[::-1]:
                raw_mark = np.percentile(image[y1:y22], 50)
                mask = np.logical_and(
                    image[y1:y22] > raw_mark - offset, image[y1:y22] < raw_mark + offset
                )
                percent = mask.mean()

                if percent > 0.4 and y1 > 0.75 * image.shape[0]:
                    break
            y2 = y22
            if y2 - y1 < 20:
                y1, y2 = None, None

        return y1, y2
