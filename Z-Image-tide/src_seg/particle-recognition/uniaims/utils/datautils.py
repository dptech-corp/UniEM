import json
import os

import cv2
import imageio
import numpy as np
from ncempy.io import dm
from loguru import logger

# uint8 0 - 255
# 使用cv2读图，输出为3通道BGR图片，且为uint8类型
# 【Warning】作为底层读图方式，替换时需要检查是否保持一致
def read_img(file_name):
    data = cv2.imread(file_name)
    return data

def read_gif(file_name):
    cap = cv2.VideoCapture(file_name)
    ret, image = cap.read()
    cap.release()
    return image


# def read_tiff(file_name):
#     # with tifffile.TiffFile(file_name) as tif:
#     #     tags = tif.pages[0].tags
#     #     for tag in tags.values():
#     #         print(f'{tag.name}: {tag.value}')
#     data = tifffile.imread(file_name)
#     return data


def read_numpy(file_name):
    data = np.load(file_name)
    return data


def read_dm(file_name):
    im = dm.dmReader(file_name)
    data = im["data"]
    return data


def reshape_to_3d(data):
    if data.ndim == 2 or (data.ndim == 3 and data.shape[-1] == 1):
        data = np.stack((data,) * 3, axis=-1)
    elif data.shape[-1] == 4:
        data = data[..., :3]
    return data


def to_gray(img):
    if img.ndim == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif img.ndim == 3:
        gray = img[:, :, 0]
    else:
        gray = img

    return gray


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
    data = reshape_to_3d(data).astype(np.uint8)

    return data


def read_file(file_name) -> np.ndarray:
    extension = str(file_name).split(".")[-1].lower()
    if extension in ["jpg", "jpeg", "png", "tif", "tiff", "webp","bmp"]:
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
    return read_file_with_type(file_name, file_type)


def normalizeAndConvert2uint8(image):
    return (
        (((image - image.min()) / image.ptp()) * np.iinfo(np.uint8).max).astype(
            np.uint8
        )
        if image.ptp() != 0
        else image.astype(np.uint8)
    )


def _default_dump(obj):
    """Convert numpy classes to JSON serializable objects."""
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif hasattr(obj, "to_dict"):
        return obj.to_dict()
    else:
        return obj


def dump_to_file(obj, out_filename, indent=4):
    os.makedirs(os.path.dirname(out_filename), exist_ok=True)
    with open(out_filename, "w") as outfile:
        json.dump(obj, outfile, indent=indent, default=_default_dump)


def json_load(filename):
    with open(filename, "r") as file:
        data = json.load(file)
    return data


def get_config(config_filename, config_name):
    selected_config = None
    data = json_load(config_filename)
    if config_name in data["configurations"]:
        selected_config = data["configurations"][config_name]
    else:
        logger.error(f'Configuration "{config_name}" not found.')
    return selected_config


def tif2png(file_path, target_dir):
    img = read_img(file_path)
    img = normalizeAndConvert2uint8(img)
    file_name = os.path.basename(file_path)
    imageio.imwrite("{}/{}.png".format(target_dir, file_name), img)
