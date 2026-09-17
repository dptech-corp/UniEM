# -*- coding: utf-8 -*-
"""
Module for performing text detection.

.. codeauthor:: Batuhan Yildirim <by256@cam.ac.uk>
"""

import os

import cv2
import numpy as np
from PIL import Image


def non_max_suppression(boxes, probs=None, overlapThresh=0.3):
    """
    Taken from
    https://github.com/jrosebr1/imutils/blob/master/imutils/object_detection.py#L4
    Credit to Adrian Rosebrock.
    """

    # if there are no boxes, return an empty list
    if len(boxes) == 0:
        return []

    # if the bounding boxes are integers, convert them to floats -- this
    # is important since we'll be doing a bunch of divisions
    if boxes.dtype.kind == "i":
        boxes = boxes.astype("float")

    # initialize the list of picked indexes
    pick = []

    # grab the coordinates of the bounding boxes
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    # compute the area of the bounding boxes and grab the indexes to sort
    # (in the case that no probabilities are provided, simply sort on the
    # bottom-left y-coordinate)
    area = (x2 - x1 + 1) * (y2 - y1 + 1)
    idxs = y2

    # if probabilities are provided, sort on them instead
    if probs is not None:
        idxs = probs

    # sort the indexes
    idxs = np.argsort(idxs)

    # keep looping while some indexes still remain in the indexes list
    while len(idxs) > 0:
        # grab the last index in the indexes list and add the index value
        # to the list of picked indexes
        last = len(idxs) - 1
        i = idxs[last]
        pick.append(i)

        # find the largest (x, y) coordinates for the start of the bounding
        # box and the smallest (x, y) coordinates for the end of the bounding
        # box
        xx1 = np.maximum(x1[i], x1[idxs[:last]])
        yy1 = np.maximum(y1[i], y1[idxs[:last]])
        xx2 = np.minimum(x2[i], x2[idxs[:last]])
        yy2 = np.minimum(y2[i], y2[idxs[:last]])

        # compute the width and height of the bounding box
        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)

        # compute the ratio of overlap
        overlap = (w * h) / area[idxs[:last]]

        # delete all indexes from the index list that have overlap greater
        # than the provided overlap threshold
        idxs = np.delete(
            idxs, np.concatenate(([last], np.where(overlap > overlapThresh)[0]))
        )

    # return only the bounding boxes that were picked
    return boxes[pick].astype("int")


class TextRoiDetector:
    """
    A lot of this code was adapted from
    https://www.pyimagesearch.com/2018/08/20/opencv-text-detection-east-text-detector/.
    Credit to Adrian Rosebrock.
    """

    def __init__(self):
        self.hardcoded_path = "/instrument/micro_img/projects/uniaims/models/weights/models/frozen_east_text_detection.pb"
        self.env_var = "EAST_TEXT_DETECT_MODEL_PATH"
        
        if os.path.exists(self.hardcoded_path):
            self.model_path = self.hardcoded_path
        else:
            self.model_path = os.getenv(self.env_var)
            if not self.model_path or not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"Please set the environment variable to specify the correct path:\n"
                    f"   export {self.env_var}='/file_to_your_path/frozen_east_text_detection.pb'"
                )
        self.layer_names = ["feature_fusion/Conv_7/Sigmoid", "feature_fusion/concat_3"]
        self.model = cv2.dnn.readNet(self.model_path)
        self.blob_params = {
            "scalefactor": 1.0,
            "size": (),
            "mean": (123.68, 116.78, 103.94),  # ImageNet
            "swapRB": True,
        }  # should maybe be false
        self.confidence_threshold = 0.5

    # ignore boxes
    # 1. condifence lower than self.confidence_threshold(0.5)
    # 2. non_max_suppression
    def postprocess_detections(self, scores, geometry):
        rows, cols = scores.shape[2:]
        rects = []
        confidences = []

        for y in range(0, rows):
            scores_data = scores[0, 0, y]
            x_data_0 = geometry[0, 0, y]
            x_data_1 = geometry[0, 1, y]
            x_data_2 = geometry[0, 2, y]
            x_data_3 = geometry[0, 3, y]
            angles_data = geometry[0, 4, y]
            for x in range(cols):
                # if our score does not have sufficient probability, ignore it
                if scores_data[x] < self.confidence_threshold:
                    continue
                # compute the offset factor as our resulting feature maps will be 4x smaller than the input image
                offset_x, offset_y = x * 4.0, y * 4.0
                # extract the rotation angle for the prediction and then compute the sin and cosine
                angle = angles_data[x]
                cos = np.cos(angle)
                sin = np.sin(angle)
                # use the geometry volume to derive the width and height of the bounding box
                h = x_data_0[x] + x_data_2[x]
                w = x_data_1[x] + x_data_3[x]
                # compute both the starting and ending (x, y)-coordinates for the text prediction bounding box
                end_x = int(offset_x + (cos * x_data_1[x]) + (sin * x_data_2[x]))
                end_y = int(offset_y - (sin * x_data_1[x]) + (cos * x_data_2[x]))
                start_x = int(end_x - w)
                start_y = int(end_y - h)
                # add the bounding box coordinates and probability score to our respective lists
                rects.append((start_x, start_y, end_x, end_y))
                confidences.append(scores_data[x])

        rects = np.array(rects)
        confidences = np.array(confidences)
        # sort confidences in descending order
        sort_idx = np.argsort(confidences)[::-1]
        rects = rects[sort_idx]
        confidences = confidences[sort_idx]

        boxes = non_max_suppression(rects, probs=confidences, overlapThresh=0.3)
        return boxes

    # resize the image to a dimension that is a multiple of 32
    def preprocess_image(self, image):
        h, w = image.shape[:2]
        new_h = int(h - (h % 32))
        new_w = int(w - (w % 32))
        image = Image.fromarray(image).resize((new_w, new_h), resample=Image.BICUBIC)
        return np.array(image)

    # get the candidate boxes
    def detect_text(self, image):
        image = self.preprocess_image(image)
        blob_params = self.blob_params
        blob_params["size"] = (image.shape[1], image.shape[0])
        blob = cv2.dnn.blobFromImage(image, **blob_params)
        self.model.setInput(blob)
        scores, geometry = self.model.forward(self.layer_names)
        boxes = self.postprocess_detections(scores, geometry)
        return boxes

    # crop candidate rois on images
    def get_text_rois(self, image, scale=1, augment=True):
        rois = []
        roi_locs = []
        boxes = self.detect_text(image)
        for x1, y1, x2, y2 in boxes:
            box_w = int(scale * (x2 - x1))
            box_h = int(scale * (y2 - y1))
            start_x, end_x = x1 - box_w, x2 + box_w
            start_y, end_y = y1 - box_h, y2 + box_h
            if start_x < 0:
                start_x = 0
            if start_y < 0:
                start_y = 0

            roi_image = image[start_y:end_y, start_x:end_x]
            rois.append(roi_image)
            roi_locs.append((start_x, start_y, end_x, end_y))

        if augment:
            inverted_rois = [255 - x for x in rois]
            rois = rois + inverted_rois

            def gray(x): return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
            def blur(x): return cv2.GaussianBlur(x, (5, 5), 0)

            def thresh(x): return cv2.threshold(
                x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )[1]

            thresh_rois = [thresh(blur(gray(x))) for x in rois]

            rois = rois + thresh_rois  # concat augmented rois
            roi_locs = roi_locs * 4
        return rois, roi_locs
