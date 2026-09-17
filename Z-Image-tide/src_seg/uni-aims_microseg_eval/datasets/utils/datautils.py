import json
import cv2
import numpy as np
from PIL import Image
from ncempy.io import dm
from loguru import logger
import fastremap
import random
from pathlib import Path

def read_numpy(file_name):
    data = np.load(file_name)
    return data

def read_dm(file_name):
    im = dm.dmReader(file_name)
    data = im["data"]
    return data

def labelme2multichannel_mask(jsonfile, max_ch = 50):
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
def labelmejson_to_mask(labelmejson):
    # Assuming we know the image dimensions, or they are provided in the JSON file
    image_width = labelmejson["imageWidth"]
    image_height = labelmejson["imageHeight"]

    overlay = np.zeros((image_height, image_width), dtype=np.uint16)
    # 绘制标注
    for i, shape in enumerate(labelmejson["shapes"]):
        points = shape["points"]
        if shape["shape_type"] == "polygon" and len(points) > 2:
            cv2.fillPoly(
                overlay, [np.array(points, dtype=np.int32)], color=i + 1)
    return overlay

def json_load(filename):
    with open(filename, "r") as file:
        data = json.load(file)
    return data


def read_img(file_name):
    data = np.array(Image.open(file_name))
    return data

def read_gif(file_name):
    cap = cv2.VideoCapture(file_name)
    ret, image = cap.read()
    cap.release()
    return image

def read_file_with_type(file_name, file_type) -> np.ndarray:
    """_summary_

    read file as ndarray, and convert to 3d, float32 type

    Args:
        file_name (_type_): the file name

    Returns:
        np.ndarray: _description_
    """

    data = None
    if file_type == "npy":
        data = read_numpy(file_name)
    elif file_type == "img":
        data = read_img(file_name)
    elif file_type == "dm":
        data = read_dm(file_name)
    elif file_type == "gif":
        data = read_gif(file_name)
    else:
        logger.error("fail to read data, unsupported type:", file_type)
    return data

def read_file(file_name, channel_to_3=False, range_to_255=False) -> np.ndarray:
    extension = str(file_name).split(".")[-1].lower()
    if extension in ["jpg", "jpeg", "png", "tif", "tiff", "webp"]:
        file_type = "img"
    elif extension in ["gif"]:
        file_type = "gif"
    elif extension in ["dm3", "dm4"]:
        file_type = "dm"
    elif extension in ["npy"]:
        file_type = "npy"
    else:
        file_type = extension
        print(file_name)
    img = read_file_with_type(file_name, file_type)

    if channel_to_3:
        if img.ndim == 2:
            img = np.expand_dims(img, axis=-1)
        if img.ndim == 3:
            if img.shape[-1] == 1:
                img = np.concatenate([img, img, img], axis=-1)
            elif img.shape[-1] >= 3:
                img = img[:, :, :3]

    if range_to_255:
        if img.max() == img.min():
            img = np.zeros_like(img).astype(np.uint8)
            logger.warning("all pixel values are the same, set to 0")
        else:
            img = (img - img.min()) / (img.max() - img.min()) * 255
            img = img.astype(np.uint8)
    return img

def get_seg_diameters(masks):
    """
    Calculate the diameters of the objects in the given masks.

    Parameters:
    masks (ndarray): masks (0=no cells, 1=first cell, 2=second cell,...)

    """
    uniq, counts = fastremap.unique(masks.astype("int32"), return_counts=True)
    uniq = uniq[1:]
    counts = counts[1:]
    md = np.median(counts**0.5) # generates runtime error
    if np.isnan(md):
        md = 0
    md /= (np.pi**0.5) / 2
    return md, counts**0.5, uniq

def get_masks_around_random_diameter(masks, filter_diameter_range=None):
    _, diameters, uniq = get_seg_diameters(masks)
    diameter = np.random.choice(diameters)
    if filter_diameter_range is None:
        return masks, diameter
    range = [diameter * filter_diameter_range[0], diameter * filter_diameter_range[1]]
    maskid_within_range = uniq[np.logical_and(diameters >= range[0], diameters <= range[1])]
    masks_within_range = np.zeros_like(masks)
    for maskid in maskid_within_range:
        masks_within_range[masks == maskid] = maskid
    return masks_within_range, diameter


def get_masks_around_median_diameter(masks, filter_diameter_range=None):
    median, diameters, uniq = get_seg_diameters(masks)
    diameter = median
    if filter_diameter_range is None:
        return masks, diameter
    range = [filter_diameter_range[0], filter_diameter_range[1]]
    maskid_within_range = uniq[np.logical_and(diameters >= range[0], diameters <= range[1])]
    masks_within_range = np.zeros_like(masks)
    for maskid in maskid_within_range:
        masks_within_range[masks == maskid] = maskid
    return masks_within_range, diameter


def get_masks_around_specified_diameter(masks, specified_diameter, filter_diameter_range=None, mode='median'):
    _, diameters, uniq = get_seg_diameters(masks)
    if filter_diameter_range is None:
        return masks, specified_diameter
    if mode=='median':
        range = [filter_diameter_range[0], filter_diameter_range[1]]
    elif mode=='random':
        range = [specified_diameter * filter_diameter_range[0], specified_diameter * filter_diameter_range[1]]
    else:
        raise ValueError(f"Invalid diameter selection mode: {mode}")
    maskid_within_range = uniq[np.logical_and(diameters >= range[0], diameters <= range[1])]
    masks_within_range = np.zeros_like(masks)
    for maskid in maskid_within_range:
        masks_within_range[masks == maskid] = maskid
    return masks_within_range, specified_diameter


def flow_to_angle_bins(flow, num_bins=8, onehot=True):
    if flow.shape[0] != 2:
        raise ValueError(f"Flow should have 2 channels, got {flow.shape[0]}")
    _, height, width = flow.shape
    
    angle_bins = np.zeros((2 * num_bins, height, width), dtype=np.float32)
    
    fx, fy = flow[0], flow[1]
    magnitude = np.sqrt(fx**2 + fy**2)
    angle = np.arctan2(fy, fx)
    angle = (angle + 2*np.pi) % (2*np.pi)
    
    bin_size = 2*np.pi / num_bins
    bin_indices = np.floor(angle / bin_size).astype(np.int32)
    
    valid_mask = magnitude > 0
    for i in range(num_bins):
        bin_mask = (bin_indices == i) & valid_mask
        angle_bins[i][bin_mask] = 1.0
    bin_centers = np.arange(num_bins) * bin_size + bin_size/2
    for i in range(num_bins):
        bin_mask = (bin_indices == i) & valid_mask
        if np.any(bin_mask):
            angle_diff = angle[bin_mask] - bin_centers[i]
            angle_diff = (angle_diff + np.pi) % (2*np.pi) - np.pi
            normalized_diff = angle_diff / bin_size
            angle_bins[i + num_bins][bin_mask] = normalized_diff
    
    if onehot:
        return angle_bins
    
    class_angle_bins = np.argmax(angle_bins[:num_bins], axis=0, keepdims=True) + 1
    class_angle_bins = valid_mask * class_angle_bins
    class_angle_bins = np.concatenate([class_angle_bins, angle_bins[num_bins: 2*num_bins]], axis=0)
    return class_angle_bins