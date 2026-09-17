import os
import cv2
import csv
import tqdm
import json
import lmdb
import pickle
import shutil
import datetime
import fastremap
import numpy as np
from numba import jit
from PIL import Image
from pathlib import Path
from loguru import logger
from skimage.io import imsave
from faster_coco_eval import COCO
from faster_coco_eval import COCOeval_faster as COCOeval
from scipy.optimize import linear_sum_assignment

from .plotlyvis import ParticleDrawer
from uniaims.engine.results import Result
from uniaims.utils.datautils import read_file
from uniaims.config.constants import ScenarioSubset

# StarDist average precision estimation: AP = TP / (TP + FP + FN), average over all image APs, ranges in [0, 1]
# area weighted AP a.k.a awAP: awAP = TParea / (TParea + FParea + FNarea) （??awAP = TParea/2 / (TParea/2 + FParea + FNarea)）
# TParea = TPpredarea + TPgtarea, so awAP = TPpredArea + TPgtArea / (predArea + gtArea)


IOU_THRESHOLD = [0.5, 0.75, 0.9]
SIZE_THRESHOLD = [0, 10, 20, 40, 80, 160, 320, 640, 1280]

# ====================================
# add calculator for PQ in 2025/06/17
# ====================================
def panoptic_quality(tp, fp, fn, match_iou, iou_th=0.5):
    """
    use TP, FP, FN and sum of IoU to calculate PQ, SQ, RQ。
    
    args:
        tp (array [len(masks_true) x len(threshold)]):
            number of true positives at thresholds
        fp (array [len(masks_true) x len(threshold)]):
            number of false positives at thresholds
        fn (array [len(masks_true) x len(threshold)]):
            number of false negatives at thresholds
        match_iou: list of np.ndarray, 每张图上每个预测mask与GT匹配的IoU值 (N个图，每个shape=[num_pred, T])
        
    return:
        pq, sq, rq: shape=(len(masks_true),), 每张图片对应的 PQ/SQ/RQ
    """
    tp = tp[:, 0]
    fp = fp[:, 0]
    fn = fn[:, 0]
    alpha = 0.5
    filter_iou = []
    for i in range(len(match_iou)):
        tmp_iou = match_iou[i].squeeze()
        tmp_iou = tmp_iou[tmp_iou >= iou_th]
        filter_iou.append(tmp_iou)
    sum_list_iou = []
    for i in range(len(filter_iou)):
        sum_list_iou.append(filter_iou[i].sum())
    sum_list_iou = np.array(sum_list_iou)


    pq = sum_list_iou / (tp + alpha * fp + alpha * fn + 1e-7)
    sq = sum_list_iou / (tp + 1e-7)
    rq = tp / (tp + alpha * fp + alpha * fn + 1e-7)

    return pq, sq, rq

def average_precision(masks_true, masks_pred, area_weighted=False, threshold=IOU_THRESHOLD):
    """
    Args:
        masks_true (list of np.ndarrays (int) or np.ndarray (int)):
            where 0=NO masks; 1,2... are mask labels
        masks_pred (list of np.ndarrays (int) or np.ndarray (int)):
            np.ndarray (int) where 0=NO masks; 1,2... are mask labels

    Returns:
        ap (array [len(masks_true) x len(threshold)]):
            average precision at thresholds
        tp (array [len(masks_true) x len(threshold)]):
            number of true positives at thresholds
        fp (array [len(masks_true) x len(threshold)]):
            number of false positives at thresholds
        fn (array [len(masks_true) x len(threshold)]):
            number of false negatives at thresholds
    """
    not_list = False
    if not isinstance(masks_true, list):
        masks_true = [masks_true]
        masks_pred = [masks_pred]
        not_list = True

    assert len(masks_true) == len(masks_pred)

    if not isinstance(threshold, list) and not isinstance(threshold, np.ndarray):
        threshold = [threshold]

    if len(masks_true) != len(masks_pred):
        raise ValueError(
            "metrics.average_precision requires len(masks_true)==len(masks_pred)")

    ap = np.zeros((len(masks_true), len(threshold)), np.float32)
    tp = np.zeros((len(masks_true), len(threshold)), np.float32)
    fp = np.zeros((len(masks_true), len(threshold)), np.float32)
    fn = np.zeros((len(masks_true), len(threshold)), np.float32)
    match_iou = [np.zeros((len(np.unique(pred)) - 1, len(threshold)), np.float32) for pred in masks_pred]
    # counter = np.max
    def counter(x): return len(np.unique(x[x > 0]))
    n_true = np.array(list(map(counter, masks_true)))
    n_pred = np.array(list(map(counter, masks_pred)))

    for n in range(len(masks_true)):
        # _,mt = np.reshape(np.unique(masks_true[n], return_index=True), masks_pred[n].shape)
        if n_pred[n] > 0:
            #iou, overlap, pred_area, gt_area = _intersection_over_union(masks_true[n], masks_pred[n])
            iou, overlap, pred_area, gt_area = _intersection_over_union_multichannel(masks_true[n], masks_pred[n])
            iou = iou[1:, 1:]
            pred_area, gt_area = pred_area[1:], gt_area[1:]
            for k, th in enumerate(threshold):
                tp[n, k], true_ind, pred_ind = _true_positive(iou, th, pred_area, gt_area, area_weighted=area_weighted)
                m = np.zeros_like(iou)
                m[true_ind, pred_ind] = 1.
                match_iou[n][..., k] = (m * iou).sum(axis=0)
        if not area_weighted:
            fp[n] = n_pred[n] - tp[n]
            fn[n] = n_true[n] - tp[n]
            ap[n] = tp[n] / (tp[n] + fp[n] + fn[n] + 1e-7)
            # equal to ap = tp / (n_pred + n_true - tp)
        else:
            # TParea = TPpredarea + TPgtarea, so awAP = TPpredArea + TPgtArea / (predArea + gtArea)
            ap[n] = tp[n] / (pred_area.sum() + gt_area.sum() + 1e-7)

    if not_list:
        ap, tp, fp, fn, match_iou = ap[0], tp[0], fp[0], fn[0], match_iou[0]
    return ap, tp, fp, fn, match_iou

def average_precision_by_size(masks_true, masks_pred, area_weighted=False, threshold=SIZE_THRESHOLD):
    #  AP = TP / (TP + FP + FN), different size in the same image, how to tell different FP?
    pass

@jit(nopython=True)
def _label_overlap(x, y):
    """Fast function to get pixel overlaps between masks in x and y.

    Args:
        x (np.ndarray, int): Where 0=NO masks; 1,2... are mask labels.
        y (np.ndarray, int): Where 0=NO masks; 1,2... are mask labels.

    Returns:
        overlap (np.ndarray, int): Matrix of pixel overlaps of size [x.max()+1, y.max()+1].
    """
    # put label arrays into standard form then flatten them
    #     x = (utils.format_labels(x)).ravel()
    #     y = (utils.format_labels(y)).ravel()
    x = x.ravel()
    y = y.ravel()

    # preallocate a "contact map" matrix
    overlap = np.zeros((1 + x.max(), 1 + y.max()), dtype=np.uint)

    # loop over the labels in x and add to the corresponding
    # overlap entry. If label A in x and label B in y share P
    # pixels, then the resulting overlap is P
    # len(x)=len(y), the number of pixels in the whole image
    for i in range(len(x)):
        overlap[x[i], y[i]] += 1
    return overlap

def _intersection_over_union(masks_true, masks_pred):
    """Calculate the intersection over union of all mask pairs.

    Parameters:
        masks_true (np.ndarray, int): Ground truth masks, where 0=NO masks; 1,2... are mask labels.
        masks_pred (np.ndarray, int): Predicted masks, where 0=NO masks; 1,2... are mask labels.

    Returns:
        iou (np.ndarray, float): Matrix of IOU pairs of size [x.max()+1, y.max()+1].

    How it works:
        The overlap matrix is a lookup table of the area of intersection
        between each set of labels (true and predicted). The true labels
        are taken to be along axis 0, and the predicted labels are taken
        to be along axis 1. The sum of the overlaps along axis 0 is thus
        an array giving the total overlap of the true labels with each of
        the predicted labels, and likewise the sum over axis 1 is the
        total overlap of the predicted labels with each of the true labels.
        Because the label 0 (background) is included, this sum is guaranteed
        to reconstruct the total area of each label. Adding this row and
        column vectors gives a 2D array with the areas of every label pair
        added together. This is equivalent to the union of the label areas
        except for the duplicated overlap area, so the overlap matrix is
        subtracted to find the union matrix.
    """
    overlap = _label_overlap(masks_true, masks_pred)
    n_pixels_pred = np.sum(overlap, axis=0, keepdims=True)
    n_pixels_true = np.sum(overlap, axis=1, keepdims=True)
    iou = overlap / (n_pixels_pred + n_pixels_true - overlap)
    iou[np.isnan(iou)] = 0.0
    return iou, overlap, n_pixels_pred.squeeze(), n_pixels_true.squeeze()


def _true_positive(iou, th, pred_area, gt_area, area_weighted=False):
    """Calculate the true positive at threshold th.

    Args:
        iou (float, np.ndarray): Array of IOU pairs. [gtN, predN]
        th (float): Threshold on IOU for positive label.
        pred_area: len == predN + 1
        gt_area:   len == gtN   + 1

    Returns:
        tp (float): Number of true positives at threshold.
        match_ok

    How it works:
        (1) Find minimum number of masks.
        (2) Define cost matrix; for a given threshold, each element is negative
            the higher the IoU is (perfect IoU is 1, worst is 0). The second term
            gets more negative with higher IoU, but less negative with greater
            n_min (but that's a constant...).
        (3) Solve the linear sum assignment problem. The costs array defines the cost
            of matching a true label with a predicted label, so the problem is to
            find the set of pairings that minimizes this cost. The scipy.optimize
            function gives the ordered lists of corresponding true and predicted labels.
        (4) Extract the IoUs from these pairings and then threshold to get a boolean array
            whose sum is the number of true positives that is returned.
    """
    n_min = min(iou.shape[0], iou.shape[1])
    costs = -(iou >= th).astype(float) - iou / (2 * n_min)
    true_ind, pred_ind = linear_sum_assignment(costs)
    match_ok = iou[true_ind, pred_ind] >= th
    if not area_weighted:
        tp = match_ok.sum()
        return tp, true_ind, pred_ind
    else:
        gtTP = gt_area[true_ind[match_ok]].sum()
        predTP = pred_area[pred_ind[match_ok]].sum()
        return gtTP + predTP, true_ind, pred_ind

@jit(nopython=True)
def _label_overlap_multichannel(x, y):
    """Fast function to get pixel overlaps between masks in x and y.

    Args:
        x (np.ndarray, int): Where 0=NO masks; 1,2... are mask labels. [H, W, C]
        y (np.ndarray, int): Where 0=NO masks; 1,2... are mask labels. [H, W, C]

    Returns:
        overlap (np.ndarray, int): Matrix of pixel overlaps of size [x.max()+1, y.max()+1].
    """
    x = [t.ravel() for t in x]
    y = [t.ravel() for t in y]
    xmax = max([np.max(t) for t in x])
    ymax = max([np.max(t) for t in y])
    overlap = np.zeros((xmax+1, ymax+1), dtype=np.uint)
    for i in range(len(x[0])):
        x_nz = []
        y_nz = []
        for u in range(len(x)):
            if x[u][i] != 0:
                x_nz.append(x[u][i])
        for v in range(len(y)):
            if y[v][i] != 0:
                y_nz.append(y[v][i])
        if len(x_nz) == 0 and len(y_nz) == 0:
            overlap[0, 0] += 1
        elif len(x_nz) == 0:
            for yn in y_nz:
                overlap[0, yn] += 1
        elif len(y_nz) == 0:
            for xn in x_nz:
                overlap[xn, 0] += 1
        else:
            for xn in x_nz:
                for yn in y_nz:
                    overlap[xn, yn] += 1
    return overlap

def _intersection_over_union_multichannel(masks_true, masks_pred):
    """Calculate the intersection over union of all mask pairs.

    Parameters:
        masks_true (np.ndarray, int): Ground truth masks, where 0=NO masks; 1,2... are mask labels.
        masks_pred (np.ndarray, int): Predicted masks, where 0=NO masks; 1,2... are mask labels.

    Returns:
        iou (np.ndarray, float): Matrix of IOU pairs of size [x.max()+1, y.max()+1].
        ioleft: intersection over first mask
        ioright: intersection over second mask

    How it works:
        The overlap matrix is a lookup table of the area of intersection
        between each set of labels (true and predicted). The true labels
        are taken to be along axis 0, and the predicted labels are taken 
        to be along axis 1. The sum of the overlaps along axis 0 is thus
        an array giving the total overlap of the true labels with each of
        the predicted labels, and likewise the sum over axis 1 is the
        total overlap of the predicted labels with each of the true labels.
        Because the label 0 (background) is included, this sum is guaranteed
        to reconstruct the total area of each label. Adding this row and
        column vectors gives a 2D array with the areas of every label pair
        added together. This is equivalent to the union of the label areas
        except for the duplicated overlap area, so the overlap matrix is
        subtracted to find the union matrix. 
    """
    if masks_true.ndim == 2:
        masks_true = masks_true[..., None]
    if masks_pred.ndim == 2:
        masks_pred = masks_pred[..., None]
    masks_true = masks_true.transpose(2, 0, 1)
    masks_pred = masks_pred.transpose(2, 0, 1)
    # masks_true, _ = fastremap.renumber(masks_true)
    # masks_pred, _ = fastremap.renumber(masks_pred)
    overlap = _label_overlap_multichannel(masks_true, masks_pred)
    # cant use this, because the overlapping area is calculated multiple times.
    # n_pixels_pred = np.sum(overlap, axis=0, keepdims=True) 
    # n_pixels_true = np.sum(overlap, axis=1, keepdims=True)
    _, _n_pixels_pred = fastremap.unique(masks_pred, return_counts=True)
    _, _n_pixels_true = fastremap.unique(masks_true, return_counts=True)
    assert _n_pixels_pred.shape[0] == masks_pred.max()+1 and _n_pixels_true.shape[0] == masks_true.max()+1, f"Mask index mast be continuous, and renumbering must be done outside of this function. Pred continuous:{_n_pixels_pred.shape[0] == masks_pred.max()+1}, Label continuous:{_n_pixels_true.shape[0] == masks_true.max()+1}"
    n_pixels_pred = _n_pixels_pred[None, :]
    n_pixels_true = _n_pixels_true[:, None]
    iou = overlap / (n_pixels_pred + n_pixels_true - overlap)
    ioleft = overlap / n_pixels_true
    ioright = overlap / n_pixels_pred
    iou[np.isnan(iou)] = 0.0
    ioleft[np.isnan(ioleft)] = 0.0
    ioright[np.isnan(ioright)] = 0.0
    return iou, overlap, n_pixels_true.squeeze(), n_pixels_pred.squeeze()

###################### Evaluator Class ######################


class MaskEvaluator():
    """ StarDist mask evaluator
    """

    def __init__(self, use_lmdb=False, lmdb_path='mask_evaluator_lmdb'):
        self.use_lmdb = use_lmdb
        if self.use_lmdb:
            self.env = lmdb.open(lmdb_path, map_size=1099511627776)  # 1TB map size
            self.txn = self.env.begin(write=True)
            self.index = 0
        else:
            self.preds = []
            self.gts = []
            self.names = []
            self.scores = []
            self.images = []
        self.threshold_results = {}
        self.tag_dict = {}
        """tag_dict{
            type:{
                tagname:[data index, ...]
            }
        }"""

    def load_result(self, obj):
        self.threshold_results = obj['threshold_results']
        self.tag_dict = obj['tag_dict']

    def pack_result(self):
        return {
            'threshold_results': self.threshold_results,
            'tag_dict': self.tag_dict
        }

    def reset(self):
        self.__init__()

    def update(self, pred, gt, tag=None, name=None, score=None, image=None):
        if isinstance(pred, list) and isinstance(gt, list):
            for i in range(len(pred)):
                self.update(
                    pred[i], gt[i],
                    tag[i] if tag is not None else None,
                    name[i] if name is not None else None,
                    score[i] if score is not None else None,
                    image[i] if image is not None else None
                )
            return
        assert pred.shape[:2] == gt.shape[:2], f"first two dims mismatch: {pred.shape[:2]} != {gt.shape[:2]}"

        if self.use_lmdb:
            key = f'data_{self.index}'.encode()
            data = {'pred': pred, 'gt': gt, 'score': score, 'name': name, 'image': image, 'tag': tag}
            self.txn.put(key, pickle.dumps(data))
            self.index += 1
            if tag is not None:
                self.process_tag(tag, index=self.index - 1)
        else:
            self.preds.append(pred)
            self.gts.append(gt)
            self.scores.append(score)
            self.names.append(name)
            self.images.append(image)
            if tag is not None:
                self.process_tag(tag, index=len(self.gts) - 1)
        if self.use_lmdb and self.index % 100 == 0:
            self.txn.commit()
            self.txn = self.env.begin(write=True)

    def process_tag(self, tag, index):
        for tag_type in tag:
            tag_name = tag[tag_type]
            if tag_type == "src":
                continue
            if tag_type not in self.tag_dict:
                self.tag_dict[tag_type] = {tag_name: [index]}
            elif tag_name not in self.tag_dict[tag_type]:
                self.tag_dict[tag_type][tag_name] = [index]
            else:
                self.tag_dict[tag_type][tag_name].append(index)

    def close_and_delete_lmdb(self):
        if self.use_lmdb:
            self.txn.commit()
            self.env.close()
            shutil.rmtree(self.lmdb_path)  

    def get_StarDistAP_by_threshold(self, area_weighted=False, threshold=IOU_THRESHOLD, return_detailed=False, print_result=True):
        if self.use_lmdb:
            self.txn.commit()
            read_txn = self.env.begin()
            gts = []
            preds = []
            scores = []
            ap, tp, fp, fn, match_iou = [], [], [], [], []
            for i in range(self.index):
                key = f'data_{i}'.encode()
                data = pickle.loads(read_txn.get(key))
                scores.append(data['score']) 
                result = average_precision([data['gt']], [data['pred']], area_weighted, threshold)
                ap.append(result[0][0])
                tp.append(result[1][0])
                fp.append(result[2][0])
                fn.append(result[3][0])
                match_iou.append(result[4][0])
        else:
            gts = self.gts
            preds = self.preds
            scores = self.scores
            ap, tp, fp, fn, match_iou = average_precision(gts, preds, area_weighted, threshold)
        result = {threshold[i]: ap[:, i] for i in range(len(threshold))}
        self.threshold_results.update(result)
        if print_result:
            logger.info(f"Saved result for threshold {','.join([str(x) for x in threshold])}")
            logger.info(
                f"@StarDist AP result:{' '.join([ f'AP@{str(x)}:{self.threshold_results[x].mean():.3f}' for x in threshold ])}")
        if return_detailed:
            pq, sq, rq = panoptic_quality(tp, fp, fn, match_iou, threshold[0])
            result = {threshold[i]: {"ap": ap[:, i], "tp": tp[:, i], "fp": fp[:, i], "fn": fn[:, i],
                                    "match_iou": [x[:, i] for x in match_iou], "score": scores, 
                                    "pq": pq, "sq": sq, "rq": rq}
                    for i in range(len(threshold))}
 
        return result

    def get_StarDistAP_by_tag(self, area_weighted=False, threshold=0.5):
        if threshold in self.threshold_results:
            logger.info("Using existing result")
            ap = self.threshold_results[threshold]
        else:
            ap, tp, fp, fn, match_iou = average_precision(self.gts, self.preds, area_weighted, [threshold])
            ap = ap[:, 0]

        result = {"Overall": {f"AP@{threshold}": {'num': len(ap), 'AP': ap.mean()}}}
        for tag_type in self.tag_dict:
            result[tag_type] = {}
            for tag_name in self.tag_dict[tag_type]:
                result[tag_type][tag_name] = {
                    'num': len(self.tag_dict[tag_type][tag_name]),
                    'AP': ap[self.tag_dict[tag_type][tag_name]].mean()
                }

        logger.info(f"@Tag test iou threshold:{threshold}, use area weighted AP:{area_weighted}")
        for tag_type in self.tag_dict:
            logger.info(f"    @Tag type:{tag_type}")
            for tag_name in self.tag_dict[tag_type]:
                logger.info(
                    f"        {tag_name:>10}:{result[tag_type][tag_name]['AP']:.3f} (sum:{result[tag_type][tag_name]['num']})")
        return result

    def get_index_by_tag(self, filters):
        index_list = set([x for x in range(len(self.gts))])
        for tag_type, tag_name in filters.items():
            index_list.intersection(self.tag_dict[tag_type][tag_name])
        return list(index_list)


class COCOSegmentEvaluator():
    """ COCO style segment evaluator
    """

    def __init__(self, gt_anno_dir):
        self.coco_gt = COCO(str(gt_anno_dir))
        self.coco_eval = COCOeval(self.coco_gt, iouType="segm", print_function=logger.info)
        self.coco_eval.params.maxDets = [len(self.coco_gt.anns)]

    def reset(self):
        self.coco_eval = COCOeval(self.coco_gt, iouType="segm", print_function=logger.info)
        self.coco_eval.params.maxDets = [len(self.coco_gt.anns)]

    def update(self, predictions):
        coco_dt = COCO.loadRes(self.coco_gt, predictions) if predictions else COCO()
        self.coco_eval.cocoDt = coco_dt
        img_ids = []
        for p in predictions:
            img_ids.append(p['image_id'])
        self.coco_eval.params.imgIds = list(img_ids)

    def update_cocodt(self, cocodt):
        self.coco_eval = COCOeval(self.coco_gt, cocodt, iouType="segm", print_function=logger.info)

    def get_result(self):
        self.coco_eval.run()

    def cocoAnno_to_cocoResult(self, predictions):
        # gt format to result
        coco_results = []
        for original_id, predictions in predictions.items():
            if len(predictions) == 0:
                continue
            for prediction in predictions:
                rle = prediction["segmentation"]
                rle["counts"] = rle["counts"].decode("utf-8")
                coco_results.append(
                    {
                        "image_id": original_id,
                        "category_id": prediction["category_id"],
                        "segmentation": rle,
                        "score": prediction["score"],
                    }
                )
        return coco_results


class SEMEvaluator():
    def __init__(self, data_dir, split="all", description="", eval_cp=True, eval_coco=True):
        assert split in ["all", "train", "val"]
        self.data_dir = Path(data_dir)
        with open(self.data_dir / (split + ".txt"), "r") as f:
            self.name_list = [x.strip() for x in f.readlines() if len(x.strip()) > 0]
        self.image_list = [x for x in (self.data_dir / "images").glob("./*") if x.stem in self.name_list]
        self.img_dir = self.data_dir / "images"
        self.info_dir = self.data_dir / "infos"
        self.mask_dir = self.data_dir / "cellpose"
        self.pred_mask_dir = None
        self.stardist_evaluator = MaskEvaluator() if eval_cp else None
        self.coco_evaluator = COCOSegmentEvaluator(
            self.data_dir / "annotations" / (split + "_coco.json")) if eval_coco else None
        self.description = description

    def save_result(self, save_dir, description=""):
        result = {
            "description": self.description,
            "mask_eval": self.stardist_evaluator.pack_result()
        }
        if self.pred_mask_dir is not None:
            result["pred_dir"] = str(self.pred_mask_dir)
        with open(Path(save_dir) / ("result_" + datetime.now().strftime("%Y_%m_%d-%I_%M_%S_%p") + ".pkl"), 'wb') as f:
            pickle.dump(result, f)

    def load_result(self, load_dir):
        with open(load_dir, 'rb') as f:
            result = pickle.load(f)
        if "mask_eval" in result:
            self.stardist_evaluator.load_result(result["mask_eval"])
        if "description" in result:
            self.description = result["description"]

    def reset(self):
        if self.stardist_evaluator is not None:
            self.stardist_evaluator.reset()
        if self.coco_evaluator is not None:
            self.coco_evaluator.reset()

    def cocoAP_eval_online(self, extractor):
        for image in tqdm.tqdm(self.image_list):
            name = image.stem
            im = read_file(image)
            if im.dtype == np.uint16:
                im = (im // 256).astype(np.uint8)
            result = extractor.extract(image)
            res = result.to_coco(image_ids=[int(name)], ignore_edge=False, ignore_invalid=True)
            self.coco_evaluator.update(res)
        self.coco_evaluator.get_result()
        # some result is wrong in faster_coco_eval.stats, logs print the right
        # return dict(
        #     zip(["AP@0.50:0.95@all", "AP@0.50@all", "AP@0.75@all", "AP@0.50:0.95@small", "AP@0.50:0.95@medium", "AP@0.50:0.95@large",
        #          "AR@0.50:0.95@all", "AR@0.50@all", "AR@0.75@all", "AR@0.50:0.95@small", "AR@0.50:0.95@medium", "AR@0.50:0.95@large"],
        #          self.coco_evaluator.coco_eval.stats)
        # )

    def cocoAP_eval_offline(self, pred_file_dir):
        cocodt = COCO(pred_file_dir)
        self.coco_evaluator.update_cocodt(cocodt)
        self.coco_evaluator.get_result()
        # return dict(
        #     zip(["AP@0.50:0.95@all", "AP@0.50@all", "AP@0.75@all", "AP@0.50:0.95@small", "AP@0.50:0.95@medium", "AP@0.50:0.95@large",
        #          "AR@0.50:0.95@all", "AR@0.50@all", "AR@0.75@all", "AR@0.50:0.95@small", "AR@0.50:0.95@medium", "AR@0.50:0.95@large"],
        #          self.coco_evaluator.coco_eval.stats)
        # )

    def _eval(self, names, imgs, out_csv_path, out_vis_path):
        # print('================================from SEMEvaluator===================================')
        r1 = self.stardist_evaluator.get_StarDistAP_by_threshold(return_detailed=True)
        r2 = self.stardist_evaluator.get_StarDistAP_by_tag()
        if out_csv_path is not None:
            out_csv_path = Path(out_csv_path)
            out_csv_path.parent.mkdir(exist_ok=True, parents=True)
            self.output_csv(names, r1, out_csv_path)
        if out_vis_path is not None:
            out_vis_path = Path(out_vis_path)
            out_vis_path.mkdir(exist_ok=True, parents=True)
            for i, name in tqdm.tqdm(enumerate(names)):
                thresh = list(r1.keys())[0]
                ious = r1[thresh]['match_iou'][i]
                scores = r1[thresh]['score'][i]
                iou_strs = [f"{j+1}iou:{float(x):.2f}" for j, x in enumerate(ious)]
                score_strs = []
                for j in range(1, len(iou_strs) + 1):
                    if scores is not None and j in scores and scores[j] is not None:
                        score_strs.append(f"{j}scr:{float(scores[j]):.2f}")
                    else:
                        score_strs.append(f"{j}scr:-1")
                out_strs = None  # ["<br>".join([x, y]) for x, y in zip(iou_strs, score_strs)]
                self.mask_vis(self.stardist_evaluator.preds[i], self.stardist_evaluator.gts[i], imgs[i],
                              out_dir=out_vis_path / (name + ".png"),
                              out_str=f"StarDist AP{' '.join([ '@{}:{:.3f} {} {} {}'.format(str(thresh), r1[thresh]['ap'][i].mean(), int(r1[thresh]['tp'][i]), int(r1[thresh]['fp'][i]), int(r1[thresh]['fn'][i]))])}",
                              out_pred_strs=out_strs)
        return r1, r2

    def _get_tag(self, name):
        tag_file = self.info_dir / (name + '.json')
        if not os.path.exists(tag_file):
            return None
        with open(tag_file, "r") as f:
            tag = json.load(f)
        return tag

    def _get_img(self, folder, name, ext=".png"):
        file = folder / (name + ext)
        img = np.array(Image.open(file))
        return img

    def _get_gt(self, name):
        gt = self._get_img(self.mask_dir, name, ".png")
        gt, _ = fastremap.renumber(gt)
        return gt

    def _update_data(self, pred, name, score=None):
        gt = self._get_gt(name)
        tag = self._get_tag(name)
        self.stardist_evaluator.update(pred, gt, tag, name, score)

    def StarDistAP_eval_online(self, extractor, out_csv_path=None, out_vis_path=None):
        """
        params:
            model_evalfunc:
                example: model_evalfunc = lambda input:model.eval([input], diameter=0)[0][0]
        """
        names = []
        imgs = []
        for image in tqdm.tqdm(self.image_list):
            logger.info(f"Processing image {str(image)}")
            name = image.stem
            names.append(name)
            im = read_file(image)
            if im.dtype == np.uint16:
                im = (im // 256).astype(np.uint8)
            imgs.append(im)
            result = extractor.extract(image)
            pred, score = result.to_mask(ignore_edge=False, ignore_invalid=True, return_score=True)
            pred, score = pred[0], score[0]
            self._update_data(pred, name, score=score)
        r1, r2 = self._eval(names, imgs, out_csv_path, out_vis_path)
        return r1, r2

    def StarDistAP_eval_offline(
            self, pred_mask_dir=None, pred_masks=None, pred_json=None, out_csv_path=None, out_vis_path=None):
        # if isinstance(gt_mask_dir, list) and isinstance(pred_mask_dir, list):
        #     gts = gt_mask_dir
        #     preds = pred_mask_dir
        names = []
        imgs = []
        if pred_mask_dir is not None:
            self.pred_mask_dir = pred_mask_dir = Path(pred_mask_dir)
            for name in tqdm.tqdm(self.name_list):
                names.append(name)
                if out_vis_path is not None:
                    image = [x for x in self.img_dir.glob(f"{name}.*")][0]
                    im = read_file(image)
                    if im.dtype == np.uint16:
                        im = (im // 256).astype(np.uint8)
                    imgs.append(im)
                pred = self._get_img(pred_mask_dir, name, ".png")
                self._update_data(pred, name)
        elif pred_masks is not None:
            assert len(pred_masks) == len(self.name_list)
            for filename in pred_masks.keys():
                name = Path(filename).stem
                names.append(name)
                if out_vis_path is not None:
                    image = [x for x in self.img_dir.glob(f"{name}.*")][0]
                    im = read_file(image)
                    if im.dtype == np.uint16:
                        im = (im // 256).astype(np.uint8)
                    imgs.append(im)
                pred = pred_masks[filename]
                self._update_data(pred, name)
        elif pred_json is not None:
            with open(pred_json, "r") as file:
                result_dict = json.load(file)
            result = Result.from_dict(result_dict)
            pred_masks = result.to_mask(ignore_edge=False, ignore_invalid=True)
            filenames = [emdata.file_name for emdata in result.emdatas]
            for i, filename in enumerate(filenames):
                name = Path(filename).stem
                names.append(name)
                if out_vis_path is not None:
                    logger.info(name, self.img_dir)
                    image = [x for x in self.img_dir.glob(f"{name}.*")][0]
                    im = read_file(image)
                    if im.dtype == np.uint16:
                        im = (im // 256).astype(np.uint8)
                    imgs.append(im)
                pred = pred_masks[i]
                self._update_data(pred, name)
        else:
            raise Exception
        r1, r2 = self._eval(names, imgs, out_csv_path, out_vis_path)
        logger.info('ap@0.5: ', r1[0.5]['ap'].mean())
        return r1, r2

    def StarDistAP_result_by_tag(self, filters=None, threshold=0.5):
        """
        params:
            filters:
                {tag_type: tag_name, ...}, if set to None, display all tag results.
                example:{"Type":"SEM-BSE", "Crowdness":"Dense"}

        """
        if filters is None:
            return self.stardist_evaluator.get_StarDistAP_by_tag(threshold=threshold)
        else:
            selected = self.stardist_evaluator.get_index_by_tag(filters)
            if len(selected) == 0:
                raise Exception("no sample left by this filter")
            if threshold in self.stardist_evaluator.threshold_results:
                ap = self.stardist_evaluator.threshold_results[threshold]
            else:
                ap = self.stardist_evaluator.get_StarDistAP_by_threshold(threshold=[threshold])
            ap = ap[selected].mean()
            logger.info(ap)
            return ap

    def mask_vis(self, pred, mask, im, out_dir=None, out_str="", out_pred_strs=None):
        drawer = ParticleDrawer()
        fig = drawer.get_base_figure(im)
        for i, particle in enumerate(self.mask2trace(pred)):
            drawer._draw_particle(fig, particle, line_color="red", line_width=2.5, opacity=1, fill=None,
                                  text=out_pred_strs[i] if out_pred_strs is not None else "")
        for i, particle in enumerate(self.mask2trace(mask)):
            drawer._draw_particle(fig, particle, line_color="green", line_width=2, opacity=1, fill=None)
        fig.add_annotation(x=250, y=200,
                           font=dict(
                               color="white",
                               size=20
                           ),
                           text=out_str)
        if out_dir is not None:
            fig.write_image(out_dir, width=mask.shape[1], height=mask.shape[0])
        return fig

    @staticmethod
    def output_csv(names, result, out_path, write_mode='w'):
        # result = {threshold[i]: {"ap":ap[:, i], "tp":tp[:, i], "fp":fp[:, i], "fn":fn[:, i]} for i in range(len(threshold))}
        fieldnames = ['name']
        data = []
        for i in range(len(names)):
            dt = {'name': names[i]}
            for thresh in result.keys():
                dt[f'ap@{thresh}'] = f'{result[thresh]["ap"][i]:.3f}'
                dt[f'tp@{thresh}'] = int(result[thresh]["tp"][i])
                dt[f'fp@{thresh}'] = int(result[thresh]["fp"][i])
                dt[f'fn@{thresh}'] = int(result[thresh]["fn"][i])
                dt[f'precison@{thresh}'] = f'{(result[thresh]["tp"][i]/(result[thresh]["tp"][i] + result[thresh]["fp"][i] + 1e-7)): .3f}'
                dt[f'recall@{thresh}'] = f'{(result[thresh]["tp"][i]/(result[thresh]["tp"][i] + result[thresh]["fn"][i] + 1e-7)): .3f}'
                if i == 0:
                    fieldnames += [f'ap@{thresh}', f'tp@{thresh}', f'fp@{thresh}',
                                   f'fn@{thresh}', f'precison@{thresh}', f'recall@{thresh}']
            data.append(dt)
        with open(out_path, write_mode, newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)

    @staticmethod
    def mask2trace(mask):
        unique_labels = np.unique(mask)[1:]  # Exclude background (0)
        trace = []
        for label in unique_labels:
            # Find the contour of the mask region
            contours, _ = cv2.findContours(
                (mask == label).astype(
                    np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            # Convert contours to a list of polygon points
            segmentation = []
            for contour in contours:
                contour_points = contour.flatten().tolist()
                contour_points = [int(item) for item in contour_points]
                contour_points = [x for x in zip(contour_points[0::2], contour_points[1::2])]
                segmentation.append(contour_points)
            trace.extend(segmentation)
        return trace


class UniEvaluator(SEMEvaluator):
    def __init__(self, data_dir, description="", eval_cp=True, eval_coco=False):
        super(SEMEvaluator, self).__init__()
        # assert split in ["all", "train", "val"]
        self.data_dir = Path(data_dir)
        self.name_list = []
        self.img_dir = self.data_dir / "img"
        for file in (self.img_dir).glob("./*"):
            self.name_list.append(file.stem)
        self.image_list = [x for x in (self.img_dir).glob("./*") if x.stem in self.name_list]

        self.info_dir = self.data_dir / "infos"
        self.mask_dir = self.data_dir / "mask"
        self.pred_mask_dir = None
        self.stardist_evaluator = MaskEvaluator() if eval_cp else None
        if eval_coco:
            raise Exception
        self.coco_evaluator = None
        self.description = description


def labelme2mask(jsonfile):
    assert Path(jsonfile).exists()
    with open(jsonfile, "r") as file:
        labelme_data = json.load(file)
    overlay = np.zeros(
        (labelme_data["imageHeight"], labelme_data["imageWidth"]), dtype=np.uint16)
    # 绘制标注
    for i, shape in enumerate(labelme_data["shapes"]):
        points = shape["points"]
        if shape["shape_type"] == "polygon":
            cv2.fillPoly(
                overlay, [np.array(points, dtype=np.int32)], color=i + 1)
    return overlay

def labelme2multichannel_mask(jsonfile, max_ch = 15):
    assert Path(jsonfile).exists()
    with open(jsonfile, "r") as file:
        labelme_data = json.load(file)

    # numpy 是C-contiguous, 这样理论效率更高
    # overlay = np.zeros((labelme_data["imageHeight"], labelme_data["imageWidth"], max_ch), dtype=np.uint16)
    overlay = np.zeros((max_ch, labelme_data["imageHeight"], labelme_data["imageWidth"]), dtype=np.uint16)

    cnt_map = np.zeros((labelme_data["imageHeight"], labelme_data["imageWidth"]), dtype=np.uint16)
    draw_mask = np.zeros((labelme_data["imageHeight"], labelme_data["imageWidth"]), dtype=np.uint16)
    # 绘制标注
    index_cnt,  max_ptr = 0, 0
    for _, shape in enumerate(labelme_data["shapes"]):
        points = shape["points"]
        draw_mask = draw_mask * 0
        # draw_mask = np.zeros((labelme_data["imageHeight"], labelme_data["imageWidth"]), dtype=np.uint8)
        if shape["shape_type"] == "polygon" and len(points) > 2:
            cv2.fillPoly(
                draw_mask, [np.array(points, dtype=np.int32)], color=1)
        else:
            continue
        ch_ptr = 0
        while (ch_ptr < max_ch) and (overlay[ch_ptr] * draw_mask).max() != 0:
            ch_ptr += 1
        assert(ch_ptr < max_ch)
        max_ptr = max(max_ptr, ch_ptr)
        overlay[ch_ptr] = overlay[ch_ptr] + draw_mask * (index_cnt + 1)
        index_cnt += 1

    overlay = fastremap.renumber(overlay)[0]
    overlay = overlay[:max_ptr + 1].transpose(1, 2, 0)
    return overlay

# TODO:给ScenarioEvaluator增加PQ的计算并输出PQ，SQ，RQ
class ScenarioEvaluator(SEMEvaluator):
    def __init__(self, data_dir, scenario_list=None, description="", eval_cp=True, eval_coco=False, sub_dir="benchmark"):
        super(SEMEvaluator, self).__init__()
        assert data_dir != "" or scenario_list is not None
        self.data_dir = Path(data_dir) if data_dir else ""
        if scenario_list is None:
            scenario_list = sorted([x.name for x in self.data_dir.glob("*") if x.is_dir()])
            if scenario_list is None:
                raise Exception("No benchmark scenarios found in [{data_dir}]")
        else:
            scenario_list = sorted(scenario_list)
        self.scenario_path_dict = {}
        self.stardist_evaluator_dict = {}
        self.sub_dir = sub_dir
        if eval_coco:
            raise Exception
        self.scenario_list = []
        for scenario in scenario_list:
            if data_dir != '':
                img_list = [img for img in (self.data_dir / scenario / self.sub_dir / "img").glob("./*")]
                if len(img_list) == 0:
                    logger.warning(f"No benchmark images found in [{scenario}].")
                    continue
                logger.info(f"{len(self.scenario_path_dict[scenario])} bm files in [{scenario}].")
            else:
                img_list = []
            self.scenario_list.append(scenario)
            self.scenario_path_dict[scenario] = img_list
            self.stardist_evaluator_dict[scenario] = MaskEvaluator()



    def reset(self):
        for scenario_name in self.scenario_list:
            self.stardist_evaluator_dict[scenario_name].reset()

    def _update_data(self, scenario_name, pred, name=None, score=None, image=None, gt=None):
        # if not convert gt, use previous logic.
        if gt is None:
            gt = self._get_gt(name, scenario_name)
        self.stardist_evaluator_dict[scenario_name].update(pred, gt, tag=None, name=name, score=score, image=image)

    def _get_gt(self, name, scenario_name):
        
        gt_file = [x for x in (self.data_dir / scenario_name / self.sub_dir / 'json').glob(f"./{name}.*")][0]
        # gt_file = [x for x in ( scenario_name / self.sub_dir / 'json').glob(f"./{name}.*")][0]
        # mask = labelme2mask(gt_file)
        # import pdb
        # pdb.set_trace()
        mask = labelme2multichannel_mask(gt_file)
        return mask

    def StarDistAP_eval_online(self, extractor, out_csv_path=None, out_vis_path=None, iou_th=0.5):
        """
        params:
            model_evalfunc:
                example: model_evalfunc = lambda input:model.eval([input], diameter=0)[0][0]
        """
        names = {}
        imgs = {}
        for scenario in self.scenario_list:
            names[scenario] = []
            imgs[scenario] = []
            for image in self.scenario_path_dict[scenario]:
                logger.info(f"Processing scenario [{scenario}] image {image.name}")
                name = image.stem
                names[scenario].append(name)
                im = read_file(str(image))
                if im.dtype == np.uint16:
                    im = (im // 256).astype(np.uint8)
                imgs[scenario].append(im)
                result = extractor.extract(str(image))
                pred, score = result.to_mask(ignore_edge=False, ignore_invalid=False, return_score=True)
                pred, score = pred[0], score[0]
                self._update_data(scenario, pred, name, score=score)
        results = self._eval(names, imgs, out_csv_path, out_vis_path, iou_th=iou_th)
        return results

    def StarDistAP_eval_offline(self, pred_mask_dir=None, pred_masks=None, pred_json=None, out_csv_path=None, out_vis_path=None, iou_th=0.5):
        names = {}
        imgs = {}
        for scenario in self.scenario_list:
            names[scenario] = []
            imgs[scenario] = []

        if pred_json is not None:
            for scenario in self.scenario_list:
                pred_json_path = Path(pred_json)
                scenario_pred_json = pred_json_path.parent / \
                    (pred_json_path.stem + '_' + scenario + pred_json_path.suffix)
                with open(scenario_pred_json, "r") as file:
                    result_dict = json.load(file)
                    result = Result.from_dict(result_dict)
                    pred_masks, scores = result.to_mask(ignore_edge=False, ignore_invalid=False, return_score=True)
                    filenames = [emdata.file_name for emdata in result.emdatas]
                    for i, filename in enumerate(filenames):
                        name = Path(filename).stem
                        names[scenario].append(name)
                        if out_vis_path is not None:
                            im = read_file(filename)
                            if im.dtype == np.uint16:
                                im = (im // 256).astype(np.uint8)
                            imgs[scenario].append(im)
                        pred = pred_masks[i]
                        score = scores[i]
                        self._update_data(scenario, pred, name, score=score)
        elif pred_masks is not None:
            for img_file in pred_masks.keys():
                img_path = Path(filename)
                scenario = img_path.parents[2].name
                name = img_path.stem
                names[scenario].append(name)

                if out_vis_path is not None:

                    im = read_file(filename)
                    if im.dtype == np.uint16:
                        im = (im // 256).astype(np.uint8)
                    imgs[scenario].append(im)
                pred = pred_masks[img_file]
                self._update_data(scenario, pred, name)
        else:
            raise Exception
        results = self._eval(names, imgs, out_csv_path, out_vis_path, iou_th=iou_th)
        return results

    @staticmethod
    def output_csv(names, scene, result, out_path, write_mode='w'):
        # result = {threshold[i]: {"ap":ap[:, i], "tp":tp[:, i], "fp":fp[:, i], "fn":fn[:, i]} for i in range(len(threshold))}
        fieldnames = ['name', 'scenario']
        for thresh in result.keys():
            fieldnames += [f'ap@{thresh}',f'pq@{thresh}',f'sq@{thresh}',f'rq@{thresh}', f'tp@{thresh}', f'fp@{thresh}',
                           f'fn@{thresh}', f'precison@{thresh}', f'recall@{thresh}']
        data = []
        for i in range(len(names)):
            dt = {'name': names[i], 'scenario': scene}
            for thresh in result.keys():
                dt[f'ap@{thresh}'] = f'{result[thresh]["ap"][i]:.3f}'
                dt[f'pq@{thresh}'] = f'{result[thresh]["pq"][i]:.3f}'
                dt[f'sq@{thresh}'] = f'{result[thresh]["sq"][i]:.3f}'
                dt[f'rq@{thresh}'] = f'{result[thresh]["rq"][i]:.3f}'
                dt[f'tp@{thresh}'] = int(result[thresh]["tp"][i])
                dt[f'fp@{thresh}'] = int(result[thresh]["fp"][i])
                dt[f'fn@{thresh}'] = int(result[thresh]["fn"][i])
                dt[f'precison@{thresh}'] = f'{(result[thresh]["tp"][i]/(result[thresh]["tp"][i] + result[thresh]["fp"][i] + 1e-7)): .3f}'
                dt[f'recall@{thresh}'] = f'{(result[thresh]["tp"][i]/(result[thresh]["tp"][i] + result[thresh]["fn"][i] + 1e-7)): .3f}'
            data.append(dt)
        with open(out_path, write_mode, newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            if write_mode == 'w':
                writer.writeheader()
            writer.writerows(data)

    def mask_vis(self, images, labels, masks, file_names, diam=None, dir_above=False, savedir=None, iou_th=0.5):
        import matplotlib.pyplot as plt
        if isinstance(masks, list):
            for image, label, mask, file_name in zip(images, labels, masks, file_names):
                self.mask_vis(image, label, mask, file_name, dir_above=dir_above, savedir=savedir)
            return

        if savedir is None:
            if dir_above:
                savedir = Path(file_names).parent.parent.absolute()
            else:
                savedir = Path(file_names).parent.absolute()


        if not os.path.isdir(savedir):
            os.mkdir(savedir)
        basename = os.path.splitext(os.path.basename(file_names))[0]

        if images.max() > 255:
            images = cv2.convertScaleAbs(images, alpha=(255.0 / 65535.0))
        img = images.copy()
        if img.ndim < 3:
            img = img[:, :, np.newaxis]
        elif img.shape[0] < 8:
            np.transpose(img, (1, 2, 0))

        if img.shape[2] == 1:
            img = img.repeat(3, axis=2)

        # outlines_pred = outlines_list(masks)
        # outlines_gt = outlines_list(labels)
        img_gt = img.copy()
        img_pred = img.copy()
        img_compare = img.copy()
        # pred.png
        self._fast_vis(img_pred, masks, [255, 0, 0], 1)
        # cv2.polylines(img_pred, outlines_pred, isClosed=True, color=[255, 0, 0], thickness=1)
        imsave(os.path.join(savedir, basename + "_pred.png"), img_pred.astype(np.uint8))

        # gt.png
        self._fast_vis(img_gt, labels, [255, 255, 0], 1)
        # cv2.polylines(img_gt, outlines_gt, isClosed=True, color=[255, 255, 0], thickness=1)
        imsave(os.path.join(savedir, basename + "_gt.png"), img_gt.astype(np.uint8))

        # compare.png
        self._fast_vis(img_compare, labels, [255, 255, 0], 1)
        # red for pred
        self._fast_vis(img_compare, masks, [255, 0, 0], 1)
        if diam is not None:
            cv2.polylines(img_compare, [np.array([(30, 30), (30 + int(diam), 30)],
                          dtype=np.int32)], isClosed=True, color=[255, 0, 125], thickness=10)
            
        imsave(os.path.join(savedir, basename + "_compared.png"), img_compare.astype(np.uint8))
        plt.close()

        # fpfn.png
        labels, _ = fastremap.renumber(labels)
        masks, _ = fastremap.renumber(masks)
        iou = _intersection_over_union_multichannel(labels, masks)[0][1:, 1:]
        n_min = min(iou.shape[0], iou.shape[1])
        costs = -(iou >= iou_th).astype(float) - iou / (2 * n_min)
        true_ind, pred_ind = linear_sum_assignment(costs)
        match_ok = iou[true_ind, pred_ind] >= iou_th

        # for true_i in true_ind[match_ok]:
        #     # print((labels==true_i+1).sum())
        #     labels[labels == (true_i + 1)] = 0
        # for pred_i in pred_ind[match_ok]:
        #     masks[masks == (pred_i + 1)] = 0
        labels = fastremap.mask(labels, true_ind[match_ok] + 1)
        masks = fastremap.mask(masks, pred_ind[match_ok] + 1)
        # outlines_pred = outlines_list(masks)
        # outlines_gt = outlines_list(labels)
        self._fast_vis(img, labels, [255, 255, 0], 1)
        self._fast_vis(img, masks, [255, 0, 0], 1)
        imsave(os.path.join(savedir, basename + "_fpfn.png"), img.astype(np.uint8))
    
    def _fast_vis(self, image, mask, color, thickness):
        if mask.ndim == 2:
            mask = mask[..., None]

        kernel = np.ones((3, 3))/ 9
        for j in range(mask.shape[2]):
            m = mask[:, :, j].copy().astype(np.uint16) 
            size = (3, 3)
            shape = cv2.MORPH_RECT
            kernel = cv2.getStructuringElement(shape, size)
            minfilter = cv2.erode(m, kernel)
            maxfilter = cv2.dilate(m, kernel)
            equal_regions = (minfilter == maxfilter)
            object_mask = (equal_regions) * (mask[..., j] > 0)
            edge = np.uint8(mask[:, :, j] > 0) - object_mask
            for c in range(3):
                image[:, :, c] = image[:, :, c] * (1 - edge) + color[c] * edge
    
    def _eval(self, names, imgs, out_csv_path, out_vis_path, iou_th=0.5):
        overall_AP = {}
        overall_PQ = {}
        overall_SQ = {}
        overall_RQ = {}
        overall_official_PQ = {}
        overall_official_SQ = {}
        overall_official_RQ = {}
        results_dict = {}
        # Track APs by subset
        subset_APs = {subset: [] for subset in ScenarioSubset.keys() if subset not in ["blacklist"]}
        subset_PQs = {subset: [] for subset in ScenarioSubset.keys() if subset not in ["blacklist"]}
        subset_SQs = {subset: [] for subset in ScenarioSubset.keys() if subset not in ["blacklist"]}
        subset_RQs = {subset: [] for subset in ScenarioSubset.keys() if subset not in ["blacklist"]}
        subset_official_PQs = {subset: [] for subset in ScenarioSubset.keys() if subset not in ["blacklist"]}
        subset_official_SQs = {subset: [] for subset in ScenarioSubset.keys() if subset not in ["blacklist"]}
        subset_official_RQs = {subset: [] for subset in ScenarioSubset.keys() if subset not in ["blacklist"]}
        subset_scenes = {subset: [] for subset in ScenarioSubset.keys() if subset not in ["blacklist"]}
        out_scenario_csv_path = None
        if out_csv_path is not None:
            out_csv_path = Path(out_csv_path)
            out_scenario_csv_path = out_csv_path.parent / (out_csv_path.stem + '_byScene' + out_csv_path.suffix)
            out_csv_path = out_csv_path.parent / (out_csv_path.stem + '_bySample' + out_csv_path.suffix)
            fieldnames = ['scenario', f'ap@{iou_th}', f'official_pq@{iou_th}', f'official_sq@{iou_th}', f'official_rq@{iou_th}', f'pq@{iou_th}',f'sq@{iou_th}', f'rq@{iou_th}', f'' 'subset']  # Added 'subset' column
            out_scenario_csv = []



        for idx, scene in enumerate(self.scenario_list):
            results_dict[scene] = self.stardist_evaluator_dict[scene].get_StarDistAP_by_threshold(
                return_detailed=True, print_result=False, threshold=[iou_th])
            # Determine which subset this scene belongs to
            scene_subset = "Other"  # Default if not in any subset
            for subset, scenes in ScenarioSubset.items():
                if scene in scenes:
                    scene_subset = subset
                    break
            for thresh in results_dict[scene]:
                ap = np.mean(results_dict[scene][thresh]["ap"])
                pq = np.mean(results_dict[scene][thresh]["pq"])
                sq = np.mean(results_dict[scene][thresh]["sq"])
                rq = np.mean(results_dict[scene][thresh]["rq"])
                official_tp = np.sum(results_dict[scene][thresh]["tp"])
                official_fp = np.sum(results_dict[scene][thresh]["fp"])
                official_fn = np.sum(results_dict[scene][thresh]["fn"])
                match_iou_arrays = results_dict[scene][thresh]["match_iou"]
                merged_array = np.concatenate(match_iou_arrays)
                official_match_iou = np.sum(merged_array[merged_array > iou_th])
                official_pq = official_match_iou / (official_tp + 0.5 * official_fp + 0.5 * official_fn + 1e-7)
                official_sq = official_match_iou / (official_tp + 1e-7)
                official_rq = official_tp / (official_tp + 0.5 * official_fp + 0.5 * official_fn + 1e-7)
                # 存回字典好查找
                results_dict[scene][thresh]["official_pq"] = official_pq
                results_dict[scene][thresh]["official_sq"] = official_sq
                results_dict[scene][thresh]["official_rq"] = official_rq
                # Only track AP for subsets L1-L7
                if scene_subset in subset_APs:
                    subset_APs[scene_subset].append(ap)
                    subset_PQs[scene_subset].append(pq)
                    subset_SQs[scene_subset].append(sq)
                    subset_RQs[scene_subset].append(rq)
                    subset_official_PQs[scene_subset].append(official_pq)
                    subset_official_SQs[scene_subset].append(official_sq)
                    subset_official_RQs[scene_subset].append(official_rq)
                    subset_scenes[scene_subset].append(scene)
                if thresh in overall_AP:
                    overall_AP[thresh].append(ap)
                    overall_PQ[thresh].append(pq)
                    overall_SQ[thresh].append(sq)
                    overall_RQ[thresh].append(rq)
                    overall_official_PQ[thresh].append(official_pq)
                    overall_official_SQ[thresh].append(official_sq)
                    overall_official_RQ[thresh].append(official_rq)
                else:
                    overall_AP[thresh] = [ap]
                    overall_PQ[thresh] = [pq]
                    overall_SQ[thresh] = [sq]
                    overall_RQ[thresh] = [rq]
                    overall_official_PQ[thresh] = [official_pq]
                    overall_official_SQ[thresh] = [official_sq]
                    overall_official_RQ[thresh] = [official_rq]
            # update in 2025/06/18
            # 构建日志内容列表
            log_parts = [f">>> Result for {scene}({len(results_dict[scene][iou_th]['ap'])}):"]
            for thresh in results_dict[scene]:
                ap_mean = np.mean(results_dict[scene][thresh]['ap'])
                log_parts.append(f" AP@{thresh:.2f}:{ap_mean:.3f}")
            for thresh in results_dict[scene]:
                if 'pq' in results_dict[scene][thresh]:
                    pq_mean = np.mean(results_dict[scene][thresh]['pq'])
                    log_parts.append(f" PQ@{thresh:.2f}:{pq_mean:.3f}")
                    log_parts.append(f" Official_PQ@{thresh:.2f}:{results_dict[scene][thresh]['official_pq']:.3f}")
            logger.info("".join(log_parts))

            if scene not in names and len(self.stardist_evaluator_dict[scene].names) != 0:
                names[scene] = self.stardist_evaluator_dict[scene].names

            if out_csv_path is not None:
                out_csv_path = Path(out_csv_path)
                out_csv_path.parent.mkdir(exist_ok=True, parents=True)
                # assert scene in names and len(names[scene]) == len(results_dict[scene]), \
                #     f"Names({len(names[scene])}) and results_dict({len(results_dict[scene])}) have different length for {scene}."
                self.output_csv(names[scene], scene, results_dict[scene],
                                out_csv_path, write_mode='a' if idx > 0 else 'w')
                out_scenario_csv.append({
                    'scenario': scene,
                    'subset': scene_subset,  # Added subset information
                    f'ap@{iou_th}': '%.3f' % np.mean(results_dict[scene][iou_th]['ap']),
                    f'official_pq@{iou_th}': '%.3f' % results_dict[scene][iou_th]['official_pq'],
                    f'official_sq@{iou_th}': '%.3f' % results_dict[scene][iou_th]['official_sq'],
                    f'official_rq@{iou_th}': '%.3f' % results_dict[scene][iou_th]['official_rq'],
                    f'pq@{iou_th}': '%.3f' % np.mean(results_dict[scene][iou_th]['pq']),
                    f'sq@{iou_th}': '%.3f' % np.mean(results_dict[scene][iou_th]['sq']),
                    f'rq@{iou_th}': '%.3f' % np.mean(results_dict[scene][iou_th]['rq'])
                })

            if out_vis_path is not None:
                out_vis_path = Path(out_vis_path)
                (out_vis_path / scene).mkdir(exist_ok=True, parents=True)
                if imgs:
                    images = imgs[scene]
                else:
                    images = self.stardist_evaluator_dict[scene].images
                assert scene in names and \
                    len(names[scene]) == len(self.stardist_evaluator_dict[scene].gts) and \
                    len(names[scene]) == len(self.stardist_evaluator_dict[scene].preds) and \
                    len(names[scene]) == len(images), \
                    f"imgs({len(images)}), gts({len(self.stardist_evaluator_dict[scene].gts)}), preds({len(self.stardist_evaluator_dict[scene].preds)}), names({len(names[scene])}) have different length for {scene}."
                self.mask_vis(
                    images,
                    self.stardist_evaluator_dict[scene].gts,
                    self.stardist_evaluator_dict[scene].preds,
                    names[scene],
                    dir_above=False,
                    savedir=out_vis_path / scene
                )

        # Calculate and log average AP for each subset
        logger.info(">>> Subset Average AP:")
        for subset, aps in subset_APs.items():
            if aps:  # If there are APs for this subset
                avg_ap = np.mean(aps)
                scenes_count = len(subset_scenes[subset])
                logger.info(f"  {subset}: AP@{iou_th}:{avg_ap:.3f} (scenes={scenes_count})")
        logger.info(">>> Subset Average PQ:")
        for subset, pqs in subset_PQs.items():
            if pqs:  # If there are APs for this subset
                avg_pq = np.mean(pqs)
                scenes_count = len(subset_scenes[subset])
                logger.info(f"  {subset}: PQ@{iou_th}:{avg_pq:.3f} (scenes={scenes_count})")
        for subset, official_pqs in subset_official_PQs.items():
            if official_pqs:  # If there are APs for this subset
                avg_pq = np.mean(official_pqs)
                scenes_count = len(subset_scenes[subset])
                logger.info(f"  {subset}: Official_PQ@{iou_th}:{avg_pq:.3f} (scenes={scenes_count})")
        
        # =========================================================================================
        # update in 2025/06/18
        # 构建日志内容列表
        logger.info("".join(
            [">>> Scenario Average AP:"] +
            [f" AP@{thresh:.2f}:{np.mean([overall_AP[thresh]]):.3f}" for thresh in overall_AP] + 
            [f" PQ@{thresh:.2f}:{np.mean([overall_PQ[thresh]]):.3f}" for thresh in overall_PQ] + 
            [f" Official_PQ@{thresh:.2f}:{np.mean([overall_official_PQ[thresh]]):.3f}" for thresh in overall_official_PQ]
        ))
        # ==========================================================================================
        

        if out_scenario_csv_path is not None:
            mean_ap = np.mean([overall_AP[iou_th]])
            mean_pq = np.mean([overall_PQ[iou_th]])
            mean_sq = np.mean([overall_SQ[iou_th]])
            mean_rq = np.mean([overall_RQ[iou_th]])
            mean_official_pq = np.mean([overall_official_PQ[iou_th]])
            mean_official_sq = np.mean([overall_official_SQ[iou_th]])
            mean_official_rq = np.mean([overall_official_RQ[iou_th]])
            out_scenario_csv.append({'scenario': 'average', 'subset': 'ALL', 
                                     f'ap@{iou_th}': '%.3f' % mean_ap,
                                     f'official_pq@{iou_th}': '%.3f' % mean_official_pq,
                                     f'official_sq@{iou_th}': '%.3f' % mean_official_sq,
                                     f'official_rq@{iou_th}': '%.3f' % mean_official_rq,
                                     f'pq@{iou_th}': '%.3f' % mean_pq,
                                     f'sq@{iou_th}': '%.3f' % mean_sq,
                                     f'rq@{iou_th}': '%.3f' % mean_rq,
                                     })

            # Add rows for subset averages
            subsets = sorted(list(subset_APs.keys()))
            for subset in subsets:
                aps = subset_APs.get(subset, [])
                pqs = subset_PQs.get(subset, [])
                sqs = subset_SQs.get(subset, [])
                rqs = subset_RQs.get(subset, [])
                official_pqs = subset_official_PQs.get(subset, [])
                official_sqs = subset_official_SQs.get(subset, [])
                official_rqs = subset_official_RQs.get(subset, [])
                if aps:  # If there are APs for this subset
                    avg_ap = np.mean(aps)
                    avg_pq = np.mean(pqs)
                    avg_sq = np.mean(sqs)
                    avg_rq = np.mean(rqs)
                    avg_official_pq = np.mean(official_pqs)
                    avg_official_sq = np.mean(official_sqs)
                    avg_official_rq = np.mean(official_rqs)
                    out_scenario_csv.append({
                        'scenario': f'{subset} average',
                        'subset': subset,
                        f'ap@{iou_th}': '%.3f' % avg_ap,
                        f'official_pq@{iou_th}': '%.3f' % avg_official_pq,
                        f'official_sq@{iou_th}': '%.3f' % avg_official_sq,
                        f'official_rq@{iou_th}': '%.3f' % avg_official_rq,
                        f'pq@{iou_th}': '%.3f' % avg_pq,
                        f'sq@{iou_th}': '%.3f' % avg_sq,
                        f'rq@{iou_th}': '%.3f' % avg_rq,
                    })
            with open(out_scenario_csv_path, 'w', newline='') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(out_scenario_csv)
        return overall_AP, results_dict
