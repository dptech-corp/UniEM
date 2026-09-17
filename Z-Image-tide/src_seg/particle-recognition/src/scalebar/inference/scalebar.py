import math
import os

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
        statusbar_model="/instrument/micro_img/projects/uniaims/models/weights/scalebar_ckpts/yolov8m_statusbar_det.pt",
        scalebar_model="/instrument/micro_img/projects/uniaims/models/weights/scalebar_ckpts/yolov8m_scalebar_det.pt",
        ocr_type="paddleocr",
        ocr_model="/instrument/micro_img/projects/uniaims/models/weights/scalebar_ckpts/ch_PP-OCRv4_det_server_infer",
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
        self.supported_units = ["nm", "μm"]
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
                # 存在 bbox/center 完全一致导致 distance 完全相等，进而对 scalarbarText 进行无效排序 TypeError
                # 也可以插入 1,scalarbar_text.text_rect 使得排序成功
                distance_text.append(
                    [distance + np.random.random() * 0.00001, scalarbar_text]
                )
            sorted_distance_text = sorted(distance_text)
            return sorted_distance_text[0][1]
        except:  # noqa
            return None

    def finetune_scalebar(self, image: np.ndarray, scalebar: Scalebar):
        """Finetune scalebar detection."""
        image = image.copy()

        margin_x = 0.075
        margin_y = 0.25
        hits_smooth_sigma = 0
        # canny_threshold = [140, 200]
        h_kernel = np.array([[0, -1, 1]]).astype(np.float32)
        v_kernel = np.array([[0], [-1], [1]]).astype(np.float32)
        kwargs = dict(threshold=0, prominence=(30, None))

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
            # c_diff = cv2.Canny(grays[i], canny_threshold[0], canny_threshold[1], L2gradient=True).sum()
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
                        # check = h_used[_top:_bottom, start:end]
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

    def predict(self, image_batch, **kwargs):
        """Detect and return scalebar from input"""

        # get input args
        GRAY = kwargs.get("gray", False)
        IMGSZ = kwargs.get("imgsz", 1280)
        W_SCALE = kwargs.get("w_scale", 1.5)
        RECT = kwargs.get("rect", False)

        try:
            image_batch = [datautils.reshape_to_3d(image) for image in image_batch]

            # as 3-c gray
            if GRAY:
                image_batch = [
                    cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in image_batch
                ]
                image_batch = [np.stack([image] * 3, axis=-1) for image in image_batch]

            # resize input images
            # method 2
            ratio_xy, images = [], []
            for image in image_batch:
                h0, w0 = image.shape[:2]
                r = IMGSZ / max(h0, w0 / W_SCALE)  # ratio
                target_size = (
                    min(math.ceil(w0 / W_SCALE * r), IMGSZ),
                    min(math.ceil(h0 * r), IMGSZ),
                )
                ratio_x = target_size[0] / image.shape[1]
                ratio_y = target_size[1] / image.shape[0]
                im = cv2.resize(image, tuple(target_size), interpolation=cv2.INTER_LINEAR)

                ratio_xy.append((ratio_x, ratio_y))
                images.append(im)

            # inference
            results = []

            results = self.scalebar_model.predict(
                images, imgsz=(IMGSZ, IMGSZ), rect=RECT, conf=0.0001, iou=0.5, verbose=True, augment=True
            )
            results = [
                self.process_result(
                    image_batch[i], results[i], ratio_xy[i][0], ratio_xy[i][1]
                )
                for i in range(len(image_batch))
            ]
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

    def process_result(self, image, result, ratio_x, ratio_y):
        """Process the result of scalebar detection."""
        image = image.copy()
        text_conf = 0.1
        h0, w0 = image.shape[:2]
        names = result.names
        boxes: Boxes = result.boxes
        # find bottom overlay
        overlay_y1, overlay_y2 = self.find_bottom_overlay(image[..., 1])

        scale_bar_idx = [i for i in range(len(names)) if names[i] == "scale_bar"][0]
        all_text_bboxes = boxes[(boxes.cls != scale_bar_idx) * (boxes.conf > text_conf / 2)].data[:, :4]

        scalebar = Scalebar()
        if len(boxes) >= 1:
            for box in boxes:
                if names[box.cls.item()] == "scale_bar":
                    conf = box.conf
                    if len(all_text_bboxes) > 0:
                        all_iou = box_iou(box.data[:, :4], all_text_bboxes)[0]
                        max_iou = max(all_iou)
                        conf = conf - max_iou ** 2
                    if not scalebar.width or conf > scalebar.score:
                        scalebar.bar_rect = self.xywh2xyxy(
                            *box.xywh.cpu().numpy()[0].tolist(), ratio_x, ratio_y
                        )
                        scalebar.width = scalebar.bar_rect[2] - scalebar.bar_rect[0] + 1
                        scalebar.score = conf
                elif names[box.cls.item()] == "text":
                    if box.conf < text_conf:
                        continue
                    scalebar.overlays.append(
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
                elif names[box.cls.item()].endswith("overlay"):
                    scalebar.overlays.append(
                        self.xywh2xyxy(
                            *box.xywh.cpu().numpy()[0].tolist(), ratio_x, ratio_y
                        )
                    )
                else:
                    raise NotImplementedError

            if scalebar.width:
                # filter out scale bar that is too top
                if scalebar.bar_rect[1] / h0 < 0.8:
                    scalebar.bar_rect = None
                    scalebar.width = None
                    scalebar.score = None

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
                self.finetune_scalebar(image, scalebar)

        self.postprocess_overlays(image, scalebar)
        return scalebar

    def postprocess_overlays(self, image: np.ndarray, scalebar: Scalebar):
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

        scalebar.overlays = overlays

    def find_bottom_overlay(self, image: np.ndarray):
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
        diff_ratio = np.percentile(max_diff_h, 95) / (np.percentile(max_diff_h, 5) + 1e-5) >= 4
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
