import os

import cv2
import numpy as np
from cellpose import metrics, models
from detectron2.config import get_cfg
from detectron2.model_zoo import get_config_file, get_checkpoint_url
from detectron2.engine import DefaultPredictor
from ultralytics import SAM, YOLO
from .bipartis import ParticleSegmenter as BipartisSegmenter
from .d2model import BaseModel
from loguru import logger
from yacs.config import CfgNode as CN

from uniaims.utils import datautils
from uniaims.config.constants import Polygon_key, Score_key


class SegBaseModel(object):
    def __init__(self) -> None:
        super().__init__()

    def detect(self, imgs):
        raise NotImplementedError()

    @staticmethod
    def _gen_instance_result(points, score):
        return {Polygon_key: points.reshape(-1, 2).astype(np.int32), Score_key: float(score)}

    def mask_to_result(self, mask, score_map=None):
        result = []

        for region_label in np.unique(mask):
            if region_label == 0:
                continue
            # region_contours: list of numpy array, the shape of each numpy array is N*2
            # 返回的是 (row, column) 坐标，这相当于 (y, x) 坐标
            # region_contours = find_contours(mask == region_label, 0.5)
            # 用extend，如果有多个contours，每个都单独加入
            # all_contours.extend(region_contours)
            bi_mask = (mask == region_label).astype(np.uint8)
            region_contours, _ = cv2.findContours(
                bi_mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            score = score_map[region_label] if score_map is not None else 1.0
            result.extend(
                [self._gen_instance_result(contour, score) for contour in region_contours]
            )
        return result


class MockModel(SegBaseModel):
    def __init__(self, model_config) -> None:
        super(MockModel, self).__init__()
        self.mask_files = model_config["mask_files"]

    def detect(self, imgs):
        masks = [cv2.imread(file, -1) for file in self.mask_files]
        batch_ret = []
        # opencv函数可以并行
        # 对于每个标签，使用 skimage.measure.find_contours 找到轮廓
        for mask in masks:
            result = self.mask_to_result(mask)
            batch_ret.append(result)
        return batch_ret

class D2Model(SegBaseModel):
    def __init__(self, model_config, device) -> None:
        super().__init__()
        cfg = CN()
        # Allow creating new keys recursively.
        cfg.set_new_allowed(True)
        self.downsample = model_config["downsample"] \
            if "downsample" in model_config else None
        cfg.merge_from_file(model_config["config_path"])

        # Optional runtime override: invert cellprob in post-processing.
        # Equivalent to taking 1 - sigmoid(prob) (i.e. negate the logit).
        if model_config.get("invert_prob", False):
            if "FLOW_PARAMS" not in cfg["MODEL"]:
                cfg["MODEL"]["FLOW_PARAMS"] = CN(new_allowed=True)
            cfg["MODEL"]["FLOW_PARAMS"]["INVERT_PROB"] = True
            logger.info("D2Model: INVERT_PROB enabled, prob will be negated before mask post-processing.")

        self.model = BaseModel(cfg)
        self.model.eval()
        self.model.to(device)

    def detect(self, imgs):
        batch_ret = []
        for img in imgs:
            h, w = img.shape[:2]
            if self.downsample:
                img = cv2.resize(img, (0, 0), fx=self.downsample, fy=self.downsample)
            mask = self.model.infer(img)
            if self.downsample:
                mask = cv2.resize(mask.astype(np.uint16), (w, h), interpolation=cv2.INTER_NEAREST)
            result = self.mask_to_result(mask, None)
            batch_ret.append(result)
        return batch_ret

class MockFibreModel(SegBaseModel):
    def __init__(self, model_name, model_config, device) -> None:
        super(MockFibreModel, self).__init__()

    def detect(self, imgs):
        pass


class MaskRCNNTemModel(SegBaseModel):
    def __init__(self, model_name, model_config, device) -> None:
        super(MaskRCNNTemModel, self).__init__()
        # Get default config in detectron2
        self.cfg = get_cfg()

        # Load config from model_config
        if "det2_config_file" in model_config:
            config_path = get_config_file(model_config["det2_config_file"])
            self.cfg.merge_from_file(config_path)

        # Customized config
        self.cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1 # particles only
        if "confidence_threshold" in model_config:
            threshold = model_config["confidence_threshold"]
            self.cfg.MODEL.RETINANET.SCORE_THRESH_TEST = threshold
            self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = threshold
            self.cfg.MODEL.PANOPTIC_FPN.COMBINE.INSTANCES_CONFIDENCE_THRESH = threshold
        if "instance_limit" in model_config:
            self.cfg.TEST.DETECTIONS_PER_IMAGE = model_config["instance_limit"]

        # Smallest and maximum size of the side of the image during testing, set to zero to disable resize
        if "min_size_test" in model_config:
            self.cfg.INPUT.MIN_SIZE_TEST = model_config["min_size_test"]
        if "max_size_test" in model_config:
            self.cfg.INPUT.MAX_SIZE_TEST = model_config["max_size_test"]

        # Set model weights
        if model_name:
            self.cfg.MODEL.WEIGHTS = model_name
        elif "det2_config_file" in model_config:
            self.cfg.MODEL.WEIGHTS = get_checkpoint_url(model_config["det2_config_file"])
        else:
            raise ValueError("model_name or det2_config_file is required")

        # Set device
        if device is not None:
            self.cfg.MODEL.DEVICE = str(device)  # Convert torch.device to string

        # Create predictor
        self.predictor = DefaultPredictor(self.cfg)

    def detect(self, imgs):
        batch_ret = []
        for img in imgs:
            outputs = self.predictor(img)

            # Extract instance masks
            instances = outputs["instances"]
            masks = instances.pred_masks.cpu().numpy() # shape of masks is (N, H, W), where N is the number of instances
            scores = instances.scores.cpu().numpy() # shape of scores is (N,)

            # Convert masks to contours, different from cellpose
            result = []
            for mask, score in zip(masks, scores):
                # Convert float mask to uint8
                mask = (mask * 255).astype(np.uint8)

                # Find contours
                contours, _ = cv2.findContours(
                    mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                # Add each contour as a result
                result.extend([self._gen_instance_result(contour, score) for contour in contours])

            batch_ret.append(result)

        return batch_ret


class CellPoseModel(SegBaseModel):
    def __init__(self, model_name, model_config, device) -> None:
        super(CellPoseModel, self).__init__()
        MODEL_NAMES = [
            "cyto3",
            "nuclei",
            "cyto2_cp3",
            "tissuenet_cp3",
            "livecell_cp3",
            "yeast_PhC_cp3",
            "yeast_BF_cp3",
            "bact_phase_cp3",
            "bact_fluor_cp3",
            "deepbacs_cp3",
            "cyto2",
            "cyto",
        ]
        if model_name in MODEL_NAMES:
            self.model = models.Cellpose(model_type=model_name, device=device)
        else:
            self.cpmodel = models.CellposeModel(
                pretrained_model=model_name, device=device, backbone=model_config.get("backbone", "default")
            )
            self.model = models.Cellpose(device=device)
            self.model.cp = self.cpmodel
        self.multiscale = model_config.get("multiscale", [])
        self.multiscale.append(1)
        self.multiscale.sort(reverse=True)
        self.flow_threshold = model_config.get("flow_threshold", 0.5)
        self.cellprob_threshold = model_config.get("cellprob_threshold", 0.0)
        self.score_threshold = model_config.get("score_threshold", 0.8)
        self.diameter = model_config.get("diameter", 0.0)
        szmodel = model_config.get("sizemodel", None)
        if szmodel is not None:
            szmodel = models.SizeModel(cp_model=self.model.cp, device=self.model.device, pretrained_size=szmodel)
            self.model.sz = szmodel

    @staticmethod
    def _cal_scores_areas(masks, flows):
        scores = []
        areas = []
        for m, f in zip(masks, flows):
            # metrics.flow_error(masks, flows)
            cp = 1.0 / (1.0 + np.exp(-f[2]))
            s = {}
            a = {}
            for ilabel in np.unique(m):
                # if ilabel == 0:
                #     #s[ilabel] = 0.0
                #     continue
                select = m == ilabel
                s[ilabel] = cp[select].mean()
                a[ilabel] = select.sum()
            scores.append(s)
            areas.append(a)
        return scores, areas

    def _eval(self, imgs, diameter):
        try:
            masks, flows, styles, diams = self.model.eval(
                imgs,
                channels=[[0, 0]],
                diameter=diameter,
                flow_threshold=self.flow_threshold,
            )
            if not isinstance(diams, list):
                diams = [diams] * len(imgs)
            scores, areas = self._cal_scores_areas(masks, flows)
        except:
            logger.exception(
                f"cellpose error: 1st time inference error, return empty results for {len(imgs)} image(s).")
            return [[]] * len(imgs), [[]] * len(imgs)

        try:
            logger.info(f"Predcited Diameters: {str(diams)}")
            if len(self.multiscale) > 1:
                multiscale_masks = []
                multiscale_scores = []
                multiscale_areas = []
                for scale in self.multiscale:
                    if abs(scale - 1) < 1e-3:
                        multiscale_masks.append(masks)
                        multiscale_scores.append(scores)
                        multiscale_areas.append(areas)
                    else:
                        scale_masks, scale_flows, _ = self.cpmodel.eval(
                            imgs,
                            channels=[[0, 0]],
                            diameter=[diam * scale for diam in diams],
                            flow_threshold=self.flow_threshold,
                            cellprob_threshold=self.cellprob_threshold,
                        )
                        scale_scores, scale_areas = self._cal_scores_areas(scale_masks, scale_flows)
                        multiscale_masks.append(scale_masks)
                        multiscale_scores.append(scale_scores)
                        multiscale_areas.append(scale_areas)

                merged_masks = []
                merged_scores = []
                # for image index
                for img_idx in range(len(multiscale_masks[0])):
                    mask0 = multiscale_masks[0][img_idx]
                    score0 = multiscale_scores[0][img_idx]
                    # for diameter index
                    for diam_idx in range(1, len(multiscale_masks)):
                        mask = multiscale_masks[diam_idx][img_idx]
                        score = multiscale_scores[diam_idx][img_idx]
                        area = multiscale_areas[diam_idx][img_idx]
                        # complexity len(x) * len(y), uses jit
                        iou = metrics._intersection_over_union(mask0, mask)
                        iou[0, :] = iou[:, 0] = 0
                        iou = iou > 1e-1
                        # iou = centerinside(masks0, mask)
                        xmax, ymax = iou.shape[0] - 1, iou.shape[1] - 1
                        removex, removey = np.zeros((xmax + 1), dtype=bool), np.zeros(
                            (ymax + 1), dtype=bool
                        )
                        for xlabel in range(1, xmax + 1):
                            if iou[xlabel].sum() < 1:
                                # no intersection with smaller
                                # compare with all smaller objects. remove lower than average score:
                                # y_score = np.array(
                                #     [score[y]
                                #         for y in score if y!= 0]
                                # ).mean()
                                # if score0[xlabel] < y_score:
                                #     removex[xlabel] = 1
                                pass
                                # brightness filter?
                            else:
                                # mean score
                                # y_score = np.array(
                                #     [score[y]
                                #         for y in np.where(iou[xlabel])[0] if y in score]
                                # ).mean()

                                # exp(area) weighted score
                                # y_score = np.array(
                                #     [score[y] * np.exp(area[y])
                                #         for y in np.where(iou[xlabel])[0] if y in score]
                                # ).sum() / np.array(
                                #     [np.exp(area[y])
                                #         for y in np.where(iou[xlabel])[0] if y in area]
                                # ).sum()

                                # max score
                                # y_score = np.array(
                                #     [score[y]
                                #         for y in np.where(iou[xlabel])[0] if y in score]
                                # ).max()

                                # max(area)'s score
                                y_score = np.array(
                                    [score[y]
                                        for y in np.where(iou[xlabel])[0] if y in score]
                                )[np.argmax([area[y] for y in np.where(iou[xlabel])[0] if y in score])]

                                if score0[xlabel] >= y_score * 0.98:
                                    removey[iou[xlabel]] = 1
                                else:
                                    removex[xlabel] = 1

                        # remove and merge on mask0:
                        # remove object in mask0
                        for xlabel in range(1, xmax + 1):
                            if removex[xlabel] or (xlabel in score0 and score0[xlabel] < self.score_threshold):
                                mask0[mask0 == xlabel] = 0
                                score0.pop(xlabel, None)

                        # remove object in maski
                        cnt = 1
                        for ylabel in range(1, ymax + 1):
                            if not (removey[ylabel] or (ylabel in score and score[ylabel] < self.score_threshold)):
                                while cnt <= xmax and not removex[cnt]:
                                    cnt += 1
                                mask0[mask == ylabel] = cnt
                                score0[cnt] = score[ylabel]
                                cnt += 1
                    merged_masks.append(mask0)
                    merged_scores.append(score0)
                masks = merged_masks
                scores = merged_scores
        except:
            logger.exception(
                f"cellpose error: 2nd time inference error, return 1st infer results for {len(imgs)} image(s).")
            return masks, scores

        return masks, scores

    def detect(
        self,
        imgs,
        diameter=None
    ):
        # https://cellpose.readthedocs.io/en/latest/api.html#cellpose.models.Cellpose
        # 串行的
        if diameter is None:
            diameter = self.diameter
        pred_masks, pred_scores = self._eval(imgs, diameter)
        batch_ret = []
        # opencv函数可以并行
        # 对于每个标签，使用 skimage.measure.find_contours 找到轮廓
        for i in range(len(imgs)):
            result = self.mask_to_result(pred_masks[i], pred_scores[i])
            batch_ret.append(result)
        return batch_ret


class YoloModel(object):
    def __init__(self, model_name, model_config, device) -> None:
        super(YoloModel, self).__init__()
        default_models = [
            "sam_b",
            "mobile_sam",
            "yolov8m-seg",
            "yolov8n-seg",
            "yolov8s-seg",
        ]
        if model_name in default_models:
            self.weight_file = self.get_default_model_by_name(model_name)
        else:
            self.weight_file = self.get_custom_model_by_name(model_name)

        # Load a model
        self.model_type = model_config.get("model_type", "yolo")
        if self.model_type == "sam":
            logger.info("sam model")
            self.model = SAM(self.weight_file)
        elif self.model_type == "yolo":
            logger.info("yolo model")
            self.model = YOLO(self.weight_file)
        else:
            raise NotImplementedError(
                "model type [%s] is not supported now." % self.model_type
            )
        self.max_batch = 32
        self.conf = model_config.get("conf", 0.3)
        self.iou = model_config.get("iou", 0.7)
        self.device = device
        self.model.to(device)

    @staticmethod
    def get_default_model_by_name(model_name):
        return "models/seg/{}.pt".format(model_name)

    @staticmethod
    def get_custom_model_by_name(model_name):
        return os.path.join("runs/segment", model_name, "weights/best.pt")

    def detect(
        self,
        imgs,
    ):
        if self.model_type == "sam":
            # sam doesnt support batch input
            model_results = [
                self.model.predict(
                    datautils.reshape_to_3d(img),
                    imgsz=[img.shape[0], img.shape[1]],
                    conf=self.conf,
                    iou=self.iou,
                    max_det=2000,
                )[0]
                for img in imgs
            ]
        else:
            # imgsz?
            if len(imgs) > self.max_batch:
                # avoid oom
                model_results = []
                for i in range(0, len(imgs), self.max_batch):
                    model_results.extend(
                        self.model.predict(
                            [
                                datautils.reshape_to_3d(img)
                                for img in imgs[i:min(len(imgs), i + self.max_batch)]
                            ],
                            conf=self.conf,
                            iou=self.iou,
                            max_det=2000,
                        )
                    )
            else:
                model_results = self.model.predict(
                    [datautils.reshape_to_3d(img) for img in imgs],
                    conf=self.conf,
                    iou=self.iou,
                    max_det=2000,
                )  # , conf=0.5

        batch_ret = []
        for model_result in model_results:
            result = []
            if model_result.masks is not None:
                for i in range(len(model_result.masks.xy)):
                    points = model_result.masks.xy[i]
                    score = model_result.probs[i]
                    result.append(self._gen_instance_result(points, score))
                batch_ret.append(result)
        return batch_ret


class BipartisModel(SegBaseModel):
    def __init__(self, model_name, device):
        super().__init__()
        self.segmenter = BipartisSegmenter(model_name, device=device)

    def detect(
        self,
        imgs
    ):
        batch_ret = []
        for img in imgs:
            segmentation, uncertainty, _ = self.segmenter.segment(img)
            result = self.mask_to_result(segmentation, score_map=None)
            batch_ret.append(result)
        return batch_ret
