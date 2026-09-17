# -*- coding: utf-8 -*-
"""
Module for performing optical character recognition.

.. codeauthor:: Batuhan Yildirim <by256@cam.ac.uk>
"""
import unicodedata
import math
import os
import re
import time
from difflib import SequenceMatcher

import cv2
import imageio
import numpy as np
import paddleocr.tools.infer.predict_rec as predict_rec
import pytesseract
from paddleocr import PaddleOCR
from paddleocr.paddleocr import (BASE_DIR, SUPPORT_DET_MODEL,
                                 SUPPORT_OCR_MODEL_VERSION, SUPPORT_REC_MODEL,
                                 Path)
from paddleocr.paddleocr import __dir__ as PADDLE_ROOT
from paddleocr.paddleocr import (check_gpu, confirm_model_dir_url,
                                 get_model_config, maybe_download, parse_args,
                                 parse_lang)
from PIL import Image
from shapely.geometry import Polygon

from uniaims.utils import datautils, fileutils

from .textroidetection import TextRoiDetector

from loguru import logger


def expand(pix, det_box, shape):
    x0, y0, x1, y1 = det_box
    h, w, c = shape
    tmp_x0 = x0 - pix
    tmp_x1 = x1 + pix
    tmp_y0 = y0 - pix
    tmp_y1 = y1 + pix
    x0_ = tmp_x0 if tmp_x0 >= 0 else 0
    x1_ = tmp_x1 if tmp_x1 <= w else w
    y0_ = tmp_y0 if tmp_y0 >= 0 else 0
    y1_ = tmp_y1 if tmp_y1 <= h else h
    return x0_, y0_, x1_, y1_


class scalarbarText(object):
    def __init__(self, value, unit, score, text_rect, polygon) -> None:
        super(scalarbarText, self).__init__()
        self.value = value
        self.unit = unit
        self.score = score
        self.text_rect = text_rect
        self.polygon = polygon

    def __str__(self):
        return "value: {} unit: {} score: {} ttext_rect: {} polygon: {}".format(
            self.value, self.unit, self.score, self.text_rect, self.polygon
        )

    def __repr__(self):
        return str(self)


class metaText(object):
    def __init__(self, value, score, text_rect):
        super(metaText, self).__init__()
        self.value = value
        self.score = score
        self.text_rect = text_rect

    def __repr__(self):
        return "value: {} score: {} text_rect: {}".format(
            self.value, self.score, self.text_rect
        )


class BaseScalebarTextDetector:
    def __init__(self, model_name):
        self.model_name = model_name
        # 2um^*
        # change in 20251111: 2um^*-
        # self.valid_text_expression = r"\d+(\.0+)?\s*[unμp]m\*?\s*$"
        # self.valid_text_expression = r"\d+(\.0+)?\s*[unμp]m\*?\-?\s*$"
        self.valid_text_expression = r"\d+(\.\d+)?\s*[unμp]m\*?\-?\s*$"
        
        


    def detect_scalebar_text(self, image):
        raise NotImplementedError(
            "The method detect_scalebar_text() must be implemented by the subclass."
        )

    def valid_text(self, text):
        return re.match(self.valid_text_expression, text)

    def parse_scalebar_text(self, text):
        """Parse and split scalebar text into value and unit."""
        text = text.strip()
        unit_pos = text.rfind("m")
        if unit_pos == -1:
            return None, None
        unit = text[unit_pos - 1:unit_pos + 1]
        if unit == "um" or unit == "pm":
            unit = "μm"
        try:
            value = float(re.split(str("[^\d+(\.0+)?]"), text)[0])
        except ValueError:
            return None, None
        
        # add 20251111, 只保留.0结尾或.5结尾的数
        if not (value.is_integer() or (round(value * 10) % 10 == 5)):
            # 比如 3.3 -> 33 % 10 = 3 ≠ 0 or 5，过滤掉
            return None, None
        return value, unit


class TesseractScalebarTextDetector(BaseScalebarTextDetector):
    def __init__(self, model_path):
        super().__init__("tesseract")
        self.text_roi_detector = TextRoiDetector()

    def perform_ocr(self, image, lang="eng", custom_config=None):
        if not custom_config:
            custom_config = "--psm 6 -c tessedit_char_whitelist=0123456789\sunm"
        image = self._preprocess_image(image)
        text = pytesseract.image_to_string(
            image, lang=lang, config=custom_config)
        return text

    def detect_scalebar_text(self, image):
        rois, roi_locs = self.text_roi_detector.get_text_rois(image)
        scalarbar_texts = []

        for i, roi in enumerate(rois):
            text = self.perform_ocr(roi)
            if self.valid_text(text):
                value, unit = self.parse_scalebar_text(text)
                if value is not None:
                    imageio.imwrite("roi_{}.png".format(i), roi)
                    rect = list(roi_locs[i])

                    x1, y1, x2, y2 = roi_locs[i]
                    polygon = Polygon([(x1, y1), (x1, y2), (x2, y2), (x2, y1)])
                    scalarbar_texts.append(
                        scalarbarText(value, unit, 0.0, rect, polygon)
                    )

        return scalarbar_texts

    def _preprocess_image(self, image):
        h, w = image.shape[:2]
        image = Image.fromarray(image)
        # increase resolution
        image = image.resize((int(w * 2.5), int(h * 2.5)),
                             resample=Image.BICUBIC)
        # resize image for text detection (must be multiple of 32)
        h, w = np.array(image).shape[:2]
        new_h = int(h - (h % 32))
        new_w = int(w - (w % 32))
        image = image.resize((new_w, new_h), resample=Image.BICUBIC)
        image = np.array(image)
        return image


class PaddleOCRScalebarTextDetector(BaseScalebarTextDetector):
    def __init__(self, model_path):
        super().__init__("paddleocr")
        if model_path != "":
            if fileutils.is_relative_path(model_path):
                model_path = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), model_path
                )
            self.ocr = PaddleOCR(
                use_gpu=0, lang="ch", det_db_box_thresh=0.3, det_model_dir=model_path
            )
        else:
            self.ocr = PaddleOCR(use_gpu=0, lang="ch")

    def _box2rect(self, box):
        box_np = np.array(box)
        min_x = int(np.min(box_np[:, 0]))
        max_x = math.ceil(np.max(box_np[:, 0]))
        min_y = int(np.min(box_np[:, 1]))
        max_y = math.ceil(np.max(box_np[:, 1]))

        return [min_x, min_y, max_x, max_y]

    def detect_scalebar_text(self, image):
        gray_image = datautils.to_gray(image)
        images = [gray_image]
        scalarbar_texts = []

        augment = True
        if augment:
            # inverted_images =  [255-x for x in images]
            # images = images + inverted_images
            # blur = lambda x: cv2.GaussianBlur(x, (5,5), 0)
            # thresh = lambda x: cv2.threshold(x, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]

            # thresh_images = [thresh(blur(x)) for x in images]

            # images = images + thresh_images  # concat augmented images
            for threshold in range(245, 128, -20):
                white_img = cv2.inRange(gray_image, threshold, 255)
                images.append(white_img)
            for threshold in range(10, 128, 20):
                black_img = cv2.inRange(gray_image, 0, threshold)
                images.append(black_img)

        for test_img in images:
            start_time = time.time()
            result = self.ocr.ocr(test_img, cls=False)[0]
            end_time = time.time()
            logger.info("ocr time: {:.2f}s".format(end_time - start_time))
            # result format:
            # for line in result
            #   boxes = line[0]
            #   txts = line[1][0]
            #   scores = line[1][1]
            if result is not None:
                for line in result:
                    text = line[1][0]
                    if self.valid_text(text):
                        value, unit = self.parse_scalebar_text(text)
                        if value is not None:
                            rect = self._box2rect(line[0])

                            scalarbar_texts.append(
                                scalarbarText(
                                    value, unit, line[1][1], rect, line[0])
                            )
            if len(scalarbar_texts) > 0:
                break
        return scalarbar_texts


class ScalebarTextDetector:

    def __init__(self, model_type, model_path):
        if model_type == "tesseract":
            self.scalebarTextDetector = TesseractScalebarTextDetector(
                model_path)
        elif model_type == "paddleocr":
            self.scalebarTextDetector = PaddleOCRScalebarTextDetector(
                model_path)
        else:
            logger.error("unsupported!")

    def detect_scalebar_text(self, image):
        start_time = time.time()
        result = self.scalebarTextDetector.detect_scalebar_text(image)
        end_time = time.time()
        logger.info("detect scalebar text time: {:.2f}s".format(
            end_time - start_time))
        return result


class ScalebarTextRecognizer(BaseScalebarTextDetector):
    def __init__(self, **kwargs):
        """
        paddleocr package
        args:
            **kwargs: other params show in paddleocr --help
        """
        super(ScalebarTextRecognizer, self).__init__("rec")

        params = parse_args(mMain=False)
        params.__dict__.update(**kwargs)
        assert (
            params.ocr_version in SUPPORT_OCR_MODEL_VERSION
        ), "ocr_version must in {}, but get {}".format(
            SUPPORT_OCR_MODEL_VERSION, params.ocr_version
        )
        params.use_gpu = check_gpu(params.use_gpu)

        self.use_angle_cls = params.use_angle_cls
        lang, det_lang = parse_lang(params.lang)

        # init model dir
        det_model_config = get_model_config(
            "OCR", params.ocr_version, "det", det_lang)
        params.det_model_dir, det_url = confirm_model_dir_url(
            params.det_model_dir,
            os.path.join(BASE_DIR, "whl", "det", det_lang),
            det_model_config["url"],
        )
        rec_model_config = get_model_config(
            "OCR", params.ocr_version, "rec", lang)
        params.rec_model_dir, rec_url = confirm_model_dir_url(
            params.rec_model_dir,
            os.path.join(BASE_DIR, "whl", "rec", lang),
            rec_model_config["url"],
        )
        cls_model_config = get_model_config(
            "OCR", params.ocr_version, "cls", "ch")
        params.cls_model_dir, cls_url = confirm_model_dir_url(
            params.cls_model_dir,
            os.path.join(BASE_DIR, "whl", "cls"),
            cls_model_config["url"],
        )
        if params.ocr_version in ["PP-OCRv3", "PP-OCRv4"]:
            params.rec_image_shape = "3, 48, 320"
        else:
            params.rec_image_shape = "3, 32, 320"
        # download model if using paddle infer
        if not params.use_onnx:
            maybe_download(params.det_model_dir, det_url)
            maybe_download(params.rec_model_dir, rec_url)
            maybe_download(params.cls_model_dir, cls_url)

        if params.det_algorithm not in SUPPORT_DET_MODEL:
            logger.error("det_algorithm must in {}".format(SUPPORT_DET_MODEL))
            raise NotImplementedError
        if params.rec_algorithm not in SUPPORT_REC_MODEL:
            logger.error("rec_algorithm must in {}".format(SUPPORT_REC_MODEL))
            raise NotImplementedError

        if params.rec_char_dict_path is None:
            params.rec_char_dict_path = str(
                Path(PADDLE_ROOT) / rec_model_config["dict_path"]
            )
        logger.info(params)
        self.text_recognizer = predict_rec.TextRecognizer(params)
        self.idx = 0

    def rec(self, image: np.ndarray, bboxes_list):
        # expand bboxes and crop text rects, then feed to text_recognizer
        img_crop_list = []
        for i in range(len(bboxes_list)):
            det_box = bboxes_list[i]
            x0, y0, x1, y1 = expand(4, det_box, image.shape)
            text_rect = image[int(y0): int(y1), int(x0): int(x1), :]
            img_crop_list.append(text_rect)
        rec_res, rec_elapse = self.text_recognizer(img_crop_list)

        # classify texts as scalebar texts or other texts
        scalarbar_texts: list[scalarbarText] = []
        meta_texts: list[metaText] = []
        for (text, conf), rect in zip(rec_res, bboxes_list):
            text = text.strip()
            text = text.replace('\u00B5', '\u03BC')


            if self.valid_text(text):
                value, unit = self.parse_scalebar_text(text)
                # 替换μ为统一字符
                if unit is not None:
                    unit = unit.replace('\u00B5', '\u03BC')
                if value is not None:
                    x1, y1, x2, y2 = rect
                    polygon = Polygon([(x1, y1), (x1, y2), (x2, y2), (x2, y1)])
                    scalarbar_texts.append(
                        scalarbarText(value, unit, conf, rect, polygon)
                    )
                else:
                    meta_texts.append(metaText(text, conf, rect))
            else:
                meta_texts.append(metaText(text, conf, rect))

        # if no scalarbar texts, try to find the most similar text
        if not scalarbar_texts:
            potential = {
                "pm": [],
                "um": ["um", "µm", "Mm", '从m', 'ur', "µm-"], # add ur in 20251104
                "nm": ["hm"], 
                "mm": ["mm"], 
            }
            sims = []
            for m in meta_texts:
                st = m.value
                # compare with potential texts
                st = re.sub(r"\d+", r"0", st)
                st = re.sub(r" |\t", r"", st)
                st = re.sub(r"pm|nm|µm|um|hm", r"nm", st)
                st = re.sub(r"[-|。|.| ](n)", r".0\1", st)
                sim = SequenceMatcher(None, st, "0.0nm").ratio()
                sims.append(sim)

            try:
                # choose the most similar text as the potential scalebar text
                s: list[int] = np.argsort(sims).tolist()[::-1]
                max_valid_sim = 0
                for si in s:
                    if sims[si] < max_valid_sim:
                        break

                    m = meta_texts[si]
                    st = m.value

                    st = re.sub(r"(\d+)", r"\1", st)
                    st = re.sub(r" |\t", r"", st)
                    for k, v in potential.items():
                        for vv in v:
                            st = re.sub(vv, k, st)
                    st = re.sub(r"[-|。|.](n|u|p|µ)", r".0\1", st)
                    value, unit = self.parse_scalebar_text(st)
                    if value is not None:
                        x1, y1, x2, y2 = m.text_rect
                        polygon = Polygon(
                            [(x1, y1), (x1, y2), (x2, y2), (x2, y1)])
                        scalarbar_texts.append(
                            scalarbarText(value, unit, m.score,
                                          m.text_rect, polygon)
                        )
                        meta_texts.pop(si)
                        max_valid_sim = sims[si]
            except:
                pass
        return scalarbar_texts, meta_texts, rec_res, rec_elapse
