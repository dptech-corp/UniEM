import math
import os
import shutil
from itertools import repeat
from multiprocessing.pool import ThreadPool
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO
from ultralytics.data import YOLODataset
from ultralytics.data.utils import (FORMATS_HELP_MSG, HELP_URL, IMG_FORMATS,
                                    LOGGER, exif_size, get_hash,
                                    img2label_paths, load_dataset_cache_file,
                                    save_dataset_cache_file)
from ultralytics.utils import LOCAL_RANK, NUM_THREADS, TQDM
from ultralytics.utils.ops import segments2boxes

# Ultralytics dataset *.cache version, >= 1.0.0 for YOLOv8
DATASET_CACHE_VERSION = "1.0.3"


# DATASET_YAML = "/root/code/dp_project/particle-recognition/src/scalebar/train/scale_bar_det/zuxin_yolo-labeled-20251119-realdata-noise-4class.yaml"
# DATASET_YAML = "/root/code/dp_project/particle-recognition/src/scalebar/train/scale_bar_det/zuxin_yolo-labeled-20251211-realdata-4class_mini.yaml"
DATASET_YAML = "/root/code/dp_project/particle-recognition/src/scalebar/train/scale_bar_det/zuxin_yolo-labeled-20250814-realdata-4class.yaml"
# DATASET_YAML = "/root/code/dp_project/particle-recognition/src/scalebar/train/scale_bar_det/zuxin_yolo-labeled-20251202-realdata-7class.yaml"
USED_CLASSES = [0, 1, 2, 3]
# USED_CLASSES = [0, 1, 2, 3, 4, 5, 6]
# USED_CLASSES = [3]
AS_GRAY = False
W_SCALE = 1.5 # change to 1.0 in 1121 from 1.5


"""
| Argument        | Default | Description                                                                                                                                                                                                     |
|-----------------|---------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| model           | None    | Specifies the model file for training. Accepts a path to either a .pt pretrained model or a .yaml configuration file. Essential for defining the model structure or initializing weights.                       |
| data            | None    | Path to the dataset configuration file (e.g., coco8.yaml). This file contains dataset-specific parameters, including paths to training and validation data, class names, and number of classes.                 |
| epochs          | 100     | Total number of training epochs. Each epoch represents a full pass over the entire dataset. Adjusting this value can affect training duration and model performance.                                            |
| time            | None    | Maximum training time in hours. If set, this overrides the epochs argument, allowing training to automatically stop after the specified duration. Useful for time-constrained training scenarios.               |
| patience        | 100     | Number of epochs to wait without improvement in validation metrics before early stopping the training. Helps prevent overfitting by stopping training when performance plateaus.                                |
| batch           | 16      | Batch size for training, indicating how many images are processed before the model's internal parameters are updated. AutoBatch (batch=-1) dynamically adjusts the batch size based on GPU memory availability. |
| imgsz           | 640     | Target image size for training. All images are resized to this dimension before being fed into the model. Affects model accuracy and computational complexity.                                                  |
| save            | True    | Enables saving of training checkpoints and final model weights. Useful for resuming training or model deployment.                                                                                               |
| save_period     | -1      | Frequency of saving model checkpoints, specified in epochs. A value of -1 disables this feature. Useful for saving interim models during long training sessions.                                                |
| cache           | False   | Enables caching of dataset images in memory (True/ram), on disk (disk), or disables it (False). Improves training speed by reducing disk I/O at the cost of increased memory usage.                             |
| device          | None    | Specifies the computational device(s) for training: a single GPU (device=0), multiple GPUs (device=0,1), CPU (device=cpu), or MPS for Apple silicon (device=mps).                                               |
| workers         | 8       | Number of worker threads for data loading (per RANK if Multi-GPU training). Influences the speed of data preprocessing and feeding into the model, especially useful in multi-GPU setups.                       |
| project         | None    | Name of the project directory where training outputs are saved. Allows for organized storage of different experiments.                                                                                          |
| name            | None    | Name of the training run. Used for creating a subdirectory within the project folder, where training logs and outputs are stored.                                                                               |
| exist_ok        | False   | If True, allows overwriting of an existing project/name directory. Useful for iterative experimentation without needing to manually clear previous outputs.                                                     |
| pretrained      | True    | Determines whether to start training from a pretrained model. Can be a boolean value or a string path to a specific model from which to load weights. Enhances training efficiency and model performance.       |
| optimizer       | 'auto'  | Choice of optimizer for training. Options include SGD, Adam, AdamW, NAdam, RAdam, RMSProp etc., or auto for automatic selection based on model configuration. Affects convergence speed and stability.          |
| verbose         | False   | Enables verbose output during training, providing detailed logs and progress updates. Useful for debugging and closely monitoring the training process.                                                         |
| seed            | 0       | Sets the random seed for training, ensuring reproducibility of results across runs with the same configurations.                                                                                                |
| deterministic   | True    | Forces deterministic algorithm use, ensuring reproducibility but may affect performance and speed due to the restriction on non-deterministic algorithms.                                                       |
| single_cls      | False   | Treats all classes in multi-class datasets as a single class during training. Useful for binary classification tasks or when focusing on object presence rather than classification.                            |
| rect            | False   | Enables rectangular training, optimizing batch composition for minimal padding. Can improve efficiency and speed but may affect model accuracy.                                                                 |
| cos_lr          | False   | Utilizes a cosine learning rate scheduler, adjusting the learning rate following a cosine curve over epochs. Helps in managing learning rate for better convergence.                                            |
| close_mosaic    | 10      | Disables mosaic data augmentation in the last N epochs to stabilize training before completion. Setting to 0 disables this feature.                                                                             |
| resume          | False   | Resumes training from the last saved checkpoint. Automatically loads model weights, optimizer state, and epoch count, continuing training seamlessly.                                                           |
| amp             | True    | Enables Automatic Mixed Precision (AMP) training, reducing memory usage and possibly speeding up training with minimal impact on accuracy.                                                                      |
| fraction        | 1.0     | Specifies the fraction of the dataset to use for training. Allows for training on a subset of the full dataset, useful for experiments or when resources are limited.                                           |
| profile         | False   | Enables profiling of ONNX and TensorRT speeds during training, useful for optimizing model deployment.                                                                                                          |
| freeze          | None    | Freezes the first N layers of the model or specified layers by index, reducing the number of trainable parameters. Useful for fine-tuning or transfer learning.                                                 |
| lr0             | 0.01    | Initial learning rate (i.e. SGD=1E-2, Adam=1E-3) . Adjusting this value is crucial for the optimization process, influencing how rapidly model weights are updated.                                             |
| lrf             | 0.01    | Final learning rate as a fraction of the initial rate = (lr0 * lrf), used in conjunction with schedulers to adjust the learning rate over time.                                                                 |
| momentum        | 0.937   | Momentum factor for SGD or beta1 for Adam optimizers, influencing the incorporation of past gradients in the current update.                                                                                    |
| weight_decay    | 0.0005  | L2 regularization term, penalizing large weights to prevent overfitting.                                                                                                                                        |
| warmup_epochs   | 3.0     | Number of epochs for learning rate warmup, gradually increasing the learning rate from a low value to the initial learning rate to stabilize training early on.                                                 |
| warmup_momentum | 0.8     | Initial momentum for warmup phase, gradually adjusting to the set momentum over the warmup period.                                                                                                              |
| warmup_bias_lr  | 0.1     | Learning rate for bias parameters during the warmup phase, helping stabilize model training in the initial epochs.                                                                                              |
| box             | 7.5     | Weight of the box loss component in the loss function, influencing how much emphasis is placed on accurately predicting bounding box coordinates.                                                               |
| cls             | 0.5     | Weight of the classification loss in the total loss function, affecting the importance of correct class prediction relative to other components.                                                                |
| dfl             | 1.5     | Weight of the distribution focal loss, used in certain YOLO versions for fine-grained classification.                                                                                                           |
| pose            | 12.0    | Weight of the pose loss in models trained for pose estimation, influencing the emphasis on accurately predicting pose keypoints.                                                                                |
| kobj            | 2.0     | Weight of the keypoint objectness loss in pose estimation models, balancing detection confidence with pose accuracy.                                                                                            |
| label_smoothing | 0.0     | Applies label smoothing, softening hard labels to a mix of the target label and a uniform distribution over labels, can improve generalization.                                                                 |
| nbs             | 64      | Nominal batch size for normalization of loss.                                                                                                                                                                   |
| overlap_mask    | True    | Determines whether segmentation masks should overlap during training, applicable in instance segmentation tasks.                                                                                                |
| mask_ratio      | 4       | Downsample ratio for segmentation masks, affecting the resolution of masks used during training.                                                                                                                |
| dropout         | 0.0     | Dropout rate for regularization in classification tasks, preventing overfitting by randomly omitting units during training.                                                                                     |
| val             | True    | Enables validation during training, allowing for periodic evaluation of model performance on a separate dataset.                                                                                                |
| plots           | False   | Generates and saves plots of training and validation metrics, as well as prediction examples, providing visual insights into model performance and learning progression.                                        |

| hsv_h         | float | 0.015       | 0.0 - 1.0   | Adjusts the hue of the image by a fraction of the color wheel, introducing color variability. Helps the model generalize across different lighting conditions.      |
| hsv_s         | float | 0.7         | 0.0 - 1.0   | Alters the saturation of the image by a fraction, affecting the intensity of colors. Useful for simulating different environmental conditions.                      |
| hsv_v         | float | 0.4         | 0.0 - 1.0   | Modifies the value (brightness) of the image by a fraction, helping the model to perform well under various lighting conditions.                                    |
| degrees       | float | 0.0         | -180 - +180 | Rotates the image randomly within the specified degree range, improving the model's ability to recognize objects at various orientations.                           |
| translate     | float | 0.1         | 0.0 - 1.0   | Translates the image horizontally and vertically by a fraction of the image size, aiding in learning to detect partially visible objects.                           |
| scale         | float | 0.5         | >=0.0       | Scales the image by a gain factor, simulating objects at different distances from the camera.                                                                       |
| shear         | float | 0.0         | -180 - +180 | Shears the image by a specified degree, mimicking the effect of objects being viewed from different angles.                                                         |
| perspective   | float | 0.0         | 0.0 - 0.001 | Applies a random perspective transformation to the image, enhancing the model's ability to understand objects in 3D space.                                          |
| flipud        | float | 0.0         | 0.0 - 1.0   | Flips the image upside down with the specified probability, increasing the data variability without affecting the object's characteristics.                         |
| fliplr        | float | 0.5         | 0.0 - 1.0   | Flips the image left to right with the specified probability, useful for learning symmetrical objects and increasing dataset diversity.                             |
| bgr           | float | 0.0         | 0.0 - 1.0   | Flips the image channels from RGB to BGR with the specified probability, useful for increasing robustness to incorrect channel ordering.                            |
| mosaic        | float | 1.0         | 0.0 - 1.0   | Combines four training images into one, simulating different scene compositions and object interactions. Highly effective for complex scene understanding.          |
| mixup         | float | 0.0         | 0.0 - 1.0   | Blends two images and their labels, creating a composite image. Enhances the model's ability to generalize by introducing label noise and visual variability.       |
| copy_paste    | float | 0.0         | 0.0 - 1.0   | Copies objects from one image and pastes them onto another, useful for increasing object instances and learning object occlusion.                                   |
| auto_augment  | str   | randaugment | -           | Automatically applies a predefined augmentation policy (randaugment, autoaugment, augmix), optimizing for classification tasks by diversifying the visual features. |
| erasing       | float | 0.4         | 0.0 - 0.9   | Randomly erases a portion of the image during classification training, encouraging the model to focus on less obvious features for recognition.                     |
| crop_fraction | float | 1.0         | 0.1 - 1.0   | Crops the classification image to a fraction of its size to emphasize central features and adapt to object scales, reducing background distractions.                |
"""


def verify_image_label(args):
    """Verify one image-label pair."""
    im_file, lb_file, prefix, keypoint, num_cls, nkpt, ndim = args
    # Number (missing, found, empty, corrupt), message, segments, keypoints
    nm, nf, ne, nc, msg, segments, keypoints = 0, 0, 0, 0, "", [], None
    try:
        # Verify images
        im = Image.open(im_file)
        im.verify()  # PIL verify
        shape = exif_size(im)  # image size
        shape = (shape[1], shape[0])  # hw
        assert (shape[0] > 9) & (
            shape[1] > 9), f"image size {shape} <10 pixels"
        assert (
            im.format.lower() in IMG_FORMATS
        ), f"invalid image format {im.format}. {FORMATS_HELP_MSG}"
        if im.format.lower() in {"jpg", "jpeg"}:
            with open(im_file, "rb") as f:
                f.seek(-2, 2)
                if f.read() != b"\xff\xd9":  # corrupt JPEG
                    ImageOps.exif_transpose(Image.open(im_file)).save(
                        im_file, "JPEG", subsampling=0, quality=100
                    )
                    msg = (
                        f"{prefix}WARNING ⚠️ {im_file}: corrupt JPEG restored and saved"
                    )

        # Verify labels
        if os.path.isfile(lb_file):
            nf = 1  # label found
            with open(lb_file) as f:
                lb = [x.split()
                      for x in f.read().strip().splitlines() if len(x)]
                lb = [one for one in lb if int(one[0]) in USED_CLASSES]
                if any(len(x) > 6 for x in lb) and (not keypoint):  # is segment
                    classes = np.array([x[0] for x in lb], dtype=np.float32)
                    segments = [
                        np.array(x[1:], dtype=np.float32).reshape(-1, 2) for x in lb
                    ]  # (cls, xy1...)
                    lb = np.concatenate(
                        (classes.reshape(-1, 1), segments2boxes(segments)), 1
                    )  # (cls, xywh)
                lb = np.array(lb, dtype=np.float32)
            nl = len(lb)
            if nl:
                if keypoint:
                    assert lb.shape[1] == (
                        5 + nkpt * ndim
                    ), f"labels require {(5 + nkpt * ndim)} columns each"
                    points = lb[:, 5:].reshape(-1, ndim)[:, :2]
                else:
                    assert (
                        lb.shape[1] == 5
                    ), f"labels require 5 columns, {lb.shape[1]} columns detected"
                    points = lb[:, 1:]
                assert (
                    points.max() <= 1
                ), f"non-normalized or out of bounds coordinates {points[points > 1]}"
                assert lb.min() >= 0, f"negative label values {lb[lb < 0]}"

                # All labels
                max_cls = lb[:, 0].max()  # max label count
                assert max_cls <= num_cls, (
                    f"Label class {int(max_cls)} exceeds dataset class count {num_cls}. "
                    f"Possible class labels are 0-{num_cls - 1}"
                )
                _, i = np.unique(lb, axis=0, return_index=True)
                if len(i) < nl:  # duplicate row check
                    lb = lb[i]  # remove duplicates
                    if segments:
                        segments = [segments[x] for x in i]
                    msg = f"{prefix}WARNING ⚠️ {im_file}: {nl - len(i)} duplicate labels removed"
            else:
                ne = 1  # label empty
                lb = np.zeros(
                    (0, (5 + nkpt * ndim) if keypoint else 5), dtype=np.float32
                )
        else:
            nm = 1  # label missing
            lb = np.zeros(
                (0, (5 + nkpt * ndim) if keypoints else 5), dtype=np.float32)
        if keypoint:
            keypoints = lb[:, 5:].reshape(-1, nkpt, ndim)
            if ndim == 2:
                kpt_mask = np.where(
                    (keypoints[..., 0] < 0) | (keypoints[..., 1] < 0), 0.0, 1.0
                ).astype(np.float32)
                keypoints = np.concatenate(
                    [keypoints, kpt_mask[..., None]], axis=-1
                )  # (nl, nkpt, 3)
        lb = lb[:, :5]
        return im_file, lb, shape, segments, keypoints, nm, nf, ne, nc, msg
    except Exception as e:
        nc = 1
        msg = f"{prefix}WARNING ⚠️ {im_file}: ignoring corrupt image/label: {e}"
        return [None, None, None, None, None, nm, nf, ne, nc, msg]


def get_labels(self):
    """Returns dictionary of labels for YOLO training."""
    self.label_files = img2label_paths(self.im_files)
    cache_path = Path(self.label_files[0]).parent.with_suffix(".cache")
    try:
        cache, exists = (
            load_dataset_cache_file(cache_path),
            True,
        )  # attempt to load a *.cache file
        assert cache["version"] == DATASET_CACHE_VERSION + str(
            USED_CLASSES
        )  # matches current version
        assert cache["hash"] == get_hash(
            self.label_files + self.im_files
        )  # identical hash
    except (FileNotFoundError, AssertionError, AttributeError):
        cache, exists = self.cache_labels(cache_path), False  # run cache ops

    # Display cache
    # found, missing, empty, corrupt, total
    nf, nm, ne, nc, n = cache.pop("results")
    if exists and LOCAL_RANK in {-1, 0}:
        d = f"Scanning {cache_path}... {nf} images, {nm + ne} backgrounds, {nc} corrupt"
        TQDM(None, desc=self.prefix + d, total=n, initial=n)  # display results
        if cache["msgs"]:
            LOGGER.info("\n".join(cache["msgs"]))  # display warnings

    # Read cache
    [cache.pop(k) for k in ("hash", "version", "msgs")]  # remove items
    labels = cache["labels"]
    if not labels:
        LOGGER.warning(
            f"WARNING ⚠️ No images found in {cache_path}, training may not work correctly. {HELP_URL}"
        )
    self.im_files = [lb["im_file"] for lb in labels]  # update im_files

    # Check if the dataset is all boxes or all segments
    lengths = (
        (len(lb["cls"]), len(lb["bboxes"]), len(lb["segments"])) for lb in labels
    )
    len_cls, len_boxes, len_segments = (sum(x) for x in zip(*lengths))
    if len_segments and len_boxes != len_segments:
        LOGGER.warning(
            f"WARNING ⚠️ Box and segment counts should be equal, but got len(segments) = {len_segments}, "
            f"len(boxes) = {len_boxes}. To resolve this only boxes will be used and all segments will be removed. "
            "To avoid this please supply either a detect or segment dataset, not a detect-segment mixed dataset."
        )
        for lb in labels:
            lb["segments"] = []
    if len_cls == 0:
        LOGGER.warning(
            f"WARNING ⚠️ No labels found in {cache_path}, training may not work correctly. {HELP_URL}"
        )
    return labels


def cache_labels(self, path=Path("./labels.cache")):
    """
    Cache dataset labels, check images and read shapes.

    Args:
        path (Path): Path where to save the cache file. Default is Path('./labels.cache').

    Returns:
        (dict): labels.
    """
    x = {"labels": []}
    nm, nf, ne, nc, msgs = (
        0,
        0,
        0,
        0,
        [],
    )  # number missing, found, empty, corrupt, messages
    desc = f"{self.prefix}Scanning {path.parent / path.stem}..."
    total = len(self.im_files)
    nkpt, ndim = self.data.get("kpt_shape", (0, 0))
    if self.use_keypoints and (nkpt <= 0 or ndim not in {2, 3}):
        raise ValueError(
            "'kpt_shape' in data.yaml missing or incorrect. Should be a list with [number of "
            "keypoints, number of dims (2 for x,y or 3 for x,y,visible)], i.e. 'kpt_shape: [17, 3]'"
        )
    with ThreadPool(NUM_THREADS) as pool:
        results = pool.imap(
            func=verify_image_label,
            iterable=zip(
                self.im_files,
                self.label_files,
                repeat(self.prefix),
                repeat(self.use_keypoints),
                repeat(len(self.data["names"])),
                repeat(nkpt),
                repeat(ndim),
            ),
        )
        pbar = TQDM(results, desc=desc, total=total)
        for im_file, lb, shape, segments, keypoint, nm_f, nf_f, ne_f, nc_f, msg in pbar:
            nm += nm_f
            nf += nf_f
            ne += ne_f
            nc += nc_f
            if im_file:
                x["labels"].append(
                    {
                        "im_file": im_file,
                        "shape": shape,
                        "cls": lb[:, 0:1],  # n, 1
                        "bboxes": lb[:, 1:],  # n, 4
                        "segments": segments,
                        "keypoints": keypoint,
                        "normalized": True,
                        "bbox_format": "xywh",
                    }
                )
            if msg:
                msgs.append(msg)
            pbar.desc = f"{desc} {nf} images, {nm + ne} backgrounds, {nc} corrupt"
        pbar.close()

    if msgs:
        LOGGER.info("\n".join(msgs))
    if nf == 0:
        LOGGER.warning(
            f"{self.prefix}WARNING ⚠️ No labels found in {path}. {HELP_URL}")
    x["hash"] = get_hash(self.label_files + self.im_files)
    x["results"] = nf, nm, ne, nc, len(self.im_files)
    x["msgs"] = msgs  # warnings
    save_dataset_cache_file(
        self.prefix, path, x, DATASET_CACHE_VERSION + str(USED_CLASSES)
    )
    return x


def load_image(self, i, rect_mode=True):
    """Loads 1 image from dataset index 'i', returns (im, resized hw)."""

    W_SCALE = random.uniform(1.3, 1.9)
    # W_SCALE = random.choice([1.5, 1.7])
    # print(f"w_scale = {W_SCALE}")
    im, f, fn = self.ims[i], self.im_files[i], self.npy_files[i]
    # print(im, f, fn, self.imgsz)
    # raise NotImplementedError
    # print("==========enter load_image==============")
    im = None
    if im is None:  # not cached in RAM
        # print("==========enter im is None=============")
        if fn.exists():  # load npy
            try:
                im = np.load(fn)
            except Exception as e:
                LOGGER.warning(
                    f"{self.prefix}WARNING ⚠️ Removing corrupt *.npy image file {fn} due to: {e}"
                )
                Path(fn).unlink(missing_ok=True)
                if AS_GRAY:
                    im = cv2.imread(f, 0)  # BGR
                else:
                    im = cv2.imread(f)  # BGR
        else:  # read image
            if AS_GRAY:
                im = cv2.imread(f, 0)  # BGR
            else:
                im = cv2.imread(f)  # BGR
        if im is None:
            raise FileNotFoundError(f"Image Not Found {f}")

        if AS_GRAY:
            assert im.ndim == 2
            im = np.stack([im, im, im], axis=-1)

        assert im.ndim == 3

        h0, w0 = im.shape[:2]  # orig hw
        # if rect_mode:  # resize long side to imgsz while maintaining aspect ratio
        #     r = self.imgsz / max(h0, w0)  # ratio
        #     if r != 1:  # if sizes are not equal
        #         w, h = (min(math.ceil(w0 * r), self.imgsz), min(math.ceil(h0 * r), self.imgsz))
        #         im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
        # elif not (h0 == w0 == self.imgsz):  # resize by stretching image to square imgsz
        #     im = cv2.resize(im, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)

        # im = cv2.resize(im, (int(self.imgsz / W_SCALE), self.imgsz), interpolation=cv2.INTER_LINEAR)

        # print("====call w_scale=====")
        r = self.imgsz / max(h0, w0 / W_SCALE)  # ratio
        w, h = (
            min(math.ceil(w0 / W_SCALE * r), self.imgsz),
            min(math.ceil(h0 * r), self.imgsz),
        )
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)

        # Add to buffer if training with augmentations
        if self.augment:
            self.ims[i], self.im_hw0[i], self.im_hw[i] = (
                im,
                (h0, w0),
                im.shape[:2],
            )  # im, hw_original, hw_resized
            self.buffer.append(i)
            if 1 < len(self.buffer) >= self.max_buffer_length:  # prevent empty buffer
                j = self.buffer.pop(0)
                if self.cache != "ram":
                    self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None

        return im, (h0, w0), im.shape[:2]
    

    return self.ims[i], self.im_hw0[i], self.im_hw[i]


# print("==========prepare load_image==============")
YOLODataset.load_image = load_image
YOLODataset.cache_labels = cache_labels
YOLODataset.get_labels = get_labels

if torch.cuda.is_available():
    epochs = int(100 * torch.cuda.device_count())
    batch = 16 * torch.cuda.device_count()
    device = list(range(torch.cuda.device_count()))
else:
    epochs = 100
    batch = 16
    device = None
# model = YOLO("yolov8-p6.yaml")
# model = YOLO("yolo11.yaml").load("yolo11n.pt")
model = YOLO("yolov8.yaml")
# model = YOLO("/root/code/dp_project/particle-recognition/src/scalebar/train/scale_bar_det/runs/detect/train11/weights/best.pt")




results = model.train(
    data=DATASET_YAML,
    device=device,
    epochs=100,
    plots=True,
    save=True,
    rect=False,
    batch=batch,
    translate=0,
    mosaic=0.0,
    mixup=0.0,
    box=50,
    shear=0.0,
    degrees=2.5,
    scale=0.0,
    fliplr=0.5,
    flipud=0.0,
    hsv_h=0.6,
    hsv_s=0.15,
    hsv_v=0.15,
    imgsz=1280, # change from 1280 to 640 in 20251119
)

# val_results = model.val(
#     data=DATASET_YAML,
#     split='val',       # 指定在验证集上跑
#     save_txt=True,     # 保存检测结果到 txt 文件
#     save_conf=True,    
#     save_json=True,    # 保存为 COCO 格式的 predictions.json
#     imgsz=1280,
#     batch=batch,
#     rect=False,         # 保持与训练一致，或者根据需要设为 True
#     device=device,
#     plots=True,
#     save=True,
#     translate=0,
#     mosaic=0.0,
#     mixup=0.0,
#     box=50,
#     shear=0.0,
#     degrees=2.5,
#     scale=0.0,
#     fliplr=0.5,
#     flipud=0.0,
#     hsv_h=0.6,
#     hsv_s=0.15,
#     hsv_v=0.15
# )

print("Validation Results saved.")

# results = model.val()

# print(results)
# model.export(format="onnx")

shutil.copy(__file__, model.trainer.save_dir)
