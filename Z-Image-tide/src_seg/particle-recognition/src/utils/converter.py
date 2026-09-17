import glob
import json
import os
import shutil

import cv2
import tifffile
import numpy as np
from cellpose import dynamics, plot
import torch
from loguru import logger

from uniaims.utils import datautils, fileutils


def _mask_to_labelme(mask, image_size, image_name, out_dir):
    """
    Convert a segmentation mask array into the Labelme JSON format.

    Parameters:
    mask : numpy array
        The 2D array of segmentation labels.
    image_size : tuple(int, int)
        The size of the image (height, width).
    image_name : str
        The file name of the image.
    out_dir : str
        The directory name of output.
    """
    # Create the structure for the Labelme JSON format
    labelme_json = {
        "version": "4.5.0",
        "flags": {},
        "shapes": [],
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": image_size[0],
        "imageWidth": image_size[1],
    }

    for label in np.unique(mask)[1:]:  # Skip 0, as it represents no ROI
        # Find the contour of the mask region
        contours, _ = cv2.findContours(
            (mask == label).astype(
                np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        # Convert contours to a list of polygon points
        for contour in contours:
            # Approximate the contour to a polygon
            # epsilon = 0.02 * cv2.arcLength(contour, True)
            # approx = cv2.approxPolyDP(contour, epsilon, True)
            polygon_points = contour.reshape(-1, 2).astype(np.int32).tolist()

            # Create the shape entry for the object
            shape = {
                "label": "Object",  # Get the class name, default to "unknown" if not found
                "points": polygon_points,
                "group_id": None,
                "shape_type": "polygon",
                "flags": {},
            }
            labelme_json["shapes"].append(shape)

    # Convert the JSON structure to a JSON string
    json_string = json.dumps(labelme_json, indent=4)
    out_filename = os.path.join(
        out_dir, fileutils.get_filename_without_extension(image_name) + ".json")
    os.makedirs(os.path.dirname(out_filename), exist_ok=True)
    with open(out_filename, "w") as outfile:
        outfile.write(json_string)

    return json_string


def _mask_to_coco(mask, image_id, image_name, image_size, out_dir):
    """
    Convert segmentation mask array to COCO format.

    Parameters:
    mask : numpy array
        The 2D array of segmentation labels.
    image_id : int
        The unique identifier for the image.
    image_name : str
        The file name of the image.
    image_size : tuple(int, int)
        The size of the image (width, height).
    out_dir : str
        The directory name of output.
    """
    # Initialize COCO format structure
    coco = {"images": [], "annotations": [], "categories": []}

    categories = {1: "Object"}  # Hypothetical categories

    # Add categories to COCO format
    for cat_id, cat_name in categories.items():
        coco["categories"].append(
            {
                "id": cat_id,
                "name": cat_name,
                "supercategory": "",  # You can add more details if needed
            }
        )

    # Add image information to COCO format
    coco["images"].append(
        {
            "id": image_id,
            "file_name": image_name,
            "width": image_size[0],
            "height": image_size[1],
        }
    )

    # Process mask and create annotations
    unique_labels = np.unique(mask)[1:]  # Exclude background (0)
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
            segmentation.append(contour_points)

        # Create annotation
        annotation = {
            "id": None,  # This should be a unique identifier for each annotation
            "image_id": image_id,
            "category_id": 1,
            "iscrowd": 0,
            "segmentation": segmentation,
            # Calculate the area of the region
            "area": int(mask[mask == label].sum()),
            # Other fields like "bbox" can be added if needed
        }
        coco["annotations"].append(annotation)

    # Assign unique IDs for annotations
    for i, ann in enumerate(coco["annotations"]):
        ann["id"] = i + 1  # Starting from 1 for human-friendly IDs

    # Convert to JSON string
    coco_json = json.dumps(coco, indent=4)
    out_filename = os.path.join(
        out_dir, fileutils.get_filename_without_extension(image_name) + ".json")
    os.makedirs(os.path.dirname(out_filename), exist_ok=True)
    with open(out_filename, "w") as outfile:
        outfile.write(coco_json)

    return coco_json


def _extract_mask_from_segnpy(file):
    # cellpose‘s output
    # https://cellpose.readthedocs.io/en/latest/outputs.html#seg-npy-output
    data = np.load(file, allow_pickle=True).item()
    masks = data["masks"]
    return masks, data["filename"]


def mask_to_coco(file_path, out_dir, img_dir):
    masks = cv2.imread(file_path, -1)
    filename = os.path.join(
        img_dir, fileutils.get_filename_without_extension(file_path) + ".*")
    img_file = glob.glob(filename)[0]
    filename = fileutils.get_filename(img_file)
    _mask_to_coco(masks, 0, filename, masks.shape, out_dir)


def mask_to_flows(file_path, out_dir):
    mask = cv2.imread(file_path, -1)
    flows_filepath = os.path.join(out_dir, fileutils.get_filename_without_extension(file_path) + '.tif')

    # flows 4*ly*lx,
    # flows[0]: mask
    # flows[1]: is cell
    # flows[2]: Y flow
    # flows[3]: X flow
    flows = dynamics.labels_to_flows([mask], device=torch.device("cuda"), return_flows=True)[0]
    tifffile.imwrite(flows_filepath, flows)
    flows_vis = plot.dx_to_circ(flows[2:4, :])
    flows_vis_dir = os.path.join(os.path.dirname(out_dir), '_visualize_' + os.path.basename(out_dir))
    os.makedirs(flows_vis_dir, exist_ok=True)
    flows_vis_filename = os.path.join(flows_vis_dir, fileutils.get_filename(file_path))
    cv2.imwrite(flows_vis_filename, flows_vis)


def mask_to_vis(file_path, out_dir, img_dir):
    mask = cv2.imread(file_path, -1)
    filename = fileutils.get_filename_without_extension(file_path)
    img_file = glob.glob(os.path.join(img_dir, filename + ".*"))[0]
    image = cv2.imread(img_file)
    if len(image.shape) == 2:
        image = image[:, :, np.newaxis].repeat(3, 2)
    unique_values = np.unique(mask)
    vis = np.zeros_like(image)
    cont_list = []
    for i, val in enumerate(unique_values):
        if val == 0:
            continue
        object_mask = np.zeros_like(mask).astype(np.uint8)
        object_mask[mask == val] = 1
        contours, _ = cv2.findContours(
            object_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cont_list.extend(contours)
        vis[object_mask == 1, 2] += 100
    vis = np.minimum(vis, 255)
    image = cv2.addWeighted(vis, 0.5, image, 0.5, 0).astype(np.uint8)
    for i in range(len(cont_list)):
        image = cv2.drawContours(image, cont_list, i, (255, 0, 0))
    cv2.imwrite(os.path.join(out_dir, filename + '.png'), image)


def segnpy_to_coco(file_path, out_dir):
    masks, filename = _extract_mask_from_segnpy(file_path)
    filename = fileutils.get_filename_without_extension(file_path)[:-4] + ".tif"
    _mask_to_coco(masks, 0, filename, masks.shape, out_dir)


def segnpy_to_labelme(file_path, out_dir):
    masks, filename = _extract_mask_from_segnpy(file_path)
    filename = fileutils.get_filename_without_extension(file_path)[:-4] + ".tif"
    _mask_to_labelme(masks, masks.shape, filename, out_dir)


def mask_to_labelme(file_path, out_dir, img_dir):
    mask = cv2.imread(file_path, -1)
    filename = fileutils.get_filename(file_path)
    _mask_to_labelme(mask, mask.shape, filename, out_dir)


def segnpy_to_mask(file_path, out_dir):
    masks, filename = _extract_mask_from_segnpy(file_path)
    filename = fileutils.get_filename_without_extension(file_path)[:-4]
    out_filename = "{}/{}.png".format(out_dir, filename)
    os.makedirs(os.path.dirname(out_filename), exist_ok=True)
    cv2.imwrite(out_filename, masks.astype(np.uint16))


def labelme_to_mask(file_path, out_dir, img_dir):
    with open(file_path, "r") as f:
        labelme_data = json.load(f)
    # Assuming we know the image dimensions, or they are provided in the JSON file
    image_width = labelme_data["imageWidth"]
    image_height = labelme_data["imageHeight"]
    update_labelme = False
    if fileutils.get_filename_without_extension(file_path) != fileutils.get_filename_without_extension(labelme_data["imagePath"]):
        labelme_data["imagePath"] = fileutils.get_filename_without_extension(file_path) + ".tif"
        update_labelme = True
    if img_dir is not None:
        img = cv2.imread(os.path.join(img_dir, labelme_data["imagePath"]))
        if img is None:
            return
        image_width = img.shape[1]
        image_height = img.shape[0]
        if labelme_data["imageWidth"] != image_width or labelme_data["imageHeight"] != image_height:
            labelme_data["imageWidth"] = image_width
            labelme_data["imageHeight"] = image_height
            logger.info(labelme_data["imagePath"], image_height, image_width)
            update_labelme = True
    if update_labelme:
        datautils.dump_to_file(labelme_data, file_path)
    overlay = np.zeros(
        (labelme_data["imageHeight"], labelme_data["imageWidth"]), dtype=np.uint16)
    # 绘制标注
    for i, shape in enumerate(labelme_data["shapes"]):
        points = shape["points"]
        if shape["shape_type"] == "polygon":
            cv2.fillPoly(
                overlay, [np.array(points, dtype=np.int32)], color=i + 1)
    # Determine the output text file name (same as the image file name, but with .txt extension)
    image_file_name = labelme_data["imagePath"]
    output_file_name = os.path.splitext(image_file_name)[0] + ".png"
    output_file_path = os.path.join(out_dir, output_file_name)
    logger.info(output_file_path)
    cv2.imwrite(output_file_path, overlay.astype(np.uint16))


def copy_img_for_label(label_dir, src_dir, out_dir):
    for file_path in fileutils.list_files(label_dir):
        file_name = fileutils.get_filename_without_extension(file_path)[
            :-4] + ".tif"
        source_file = os.path.join(src_dir, file_name)
        target_file = os.path.join(out_dir, file_name)
        if os.path.exists(source_file):
            shutil.copy(source_file, target_file)
            logger.info("copied: ", file_name)
        else:
            logger.info("not found: ", file_name)


def decodeRleString(s: str):
    """
    Decode RLE string into an array of run lengths.
    Args:
    s (str): RLE string.

    Returns:
    list: Array of run lengths.
    """
    p = 0
    cnts = []

    while (p < len(s) and s[p]):
        x = 0
        k = 0
        more = 1

        while (more):
            c = ord(s[p]) - 48
            x |= (c & 0x1f) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1

            if (not more and c & 0x10):
                x |= -1 << (5 * k)

        if (len(cnts) > 2):
            x += cnts[len(cnts) - 2]

        cnts.append(x)

    return cnts


def decodeRleArray(rle: list, length: int):
    """
    Decode RLE array into a mask.
    Args:
    rle (list): RLE array.
    length (int): Length of the mask.

    Returns:
    numpy array: Decoded mask.
    """
    mask = np.zeros(length)
    pixel = 0
    bit = 0

    for i in range(len(rle)):
        count = rle[i]
        for j in range(count):
            mask[pixel] = bit
            pixel += 1

        bit = 1 - bit

    return mask


def dds_to_labelme(coco_json_path, output_dir):
    """
    Convert DeepDataSpace AI-based CompactRLE format annotations to LabelMe format.
    Args:
    coco_json_path (str): Path to the DeepDataSpace COCO JSON file.
    output_dir (str): Directory to save the LabelMe JSON files.
    """
    with open(coco_json_path, "r") as f:
        coco_data = json.load(f)

    # Ensure output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    labelme_datasets = {}

    # Initialize LabelMe data structures for each image
    for image_info in coco_data["images"]:
        image_id = image_info["id"]
        labelme_data = {
            "version": "4.5.6",
            "flags": {},
            "shapes": [],
            "imagePath": image_info["file_name"],
            "imageData": None,
            "imageHeight": image_info["height"],
            "imageWidth": image_info["width"]
        }
        labelme_datasets[image_id] = labelme_data

    # Map category IDs to names
    category_map = {category["id"]: category["name"]
                    for category in coco_data["categories"]}

    # Process each annotation
    for annotation in coco_data["annotations"]:
        image_id = annotation["image_id"]
        category_id = annotation["category_id"]
        segmentation = annotation["segmentation"]
        counts = decodeRleString(segmentation["counts"])
        mask = decodeRleArray(
            counts, segmentation["size"][0] * segmentation["size"][1]).reshape(segmentation["size"])

        # Find contours in the mask
        contours, _ = cv2.findContours(mask.astype(
            np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            contour = contour.squeeze().tolist()
            if len(contour) > 4:  # Filter out very small contours
                labelme_shape = {
                    "label": category_map[category_id],
                    "points": contour,
                    "group_id": None,
                    "shape_type": "polygon",
                    "flags": {}
                }
                labelme_datasets[image_id]["shapes"].append(labelme_shape)

    # Save each image's annotations to a separate LabelMe JSON file
    for image_id, labelme_data in labelme_datasets.items():
        image_file_name = labelme_data["imagePath"]
        image_file_format = image_file_name.split(".")[-1]
        labelme_output_path = os.path.join(
            output_dir, image_file_name.replace(image_file_format, "json"))
        with open(labelme_output_path, "w") as f:
            json.dump(labelme_data, f, indent=4)
        logger.info(f"Saved: {labelme_output_path}")


def labelme_to_yolo(json_path, output_path, img_dir):
    """
    Convert labelme format annotations to yolo format.
    Args:
    json_path (str): Path to the Labelme JSON file.
    output_path (str): Directory to save the yolo format.
    """
    # Load LabelMe JSON file
    with open(json_path, "r") as f:
        labelme_data = json.load(f)

    # Assuming we know the image dimensions, or they are provided in the JSON file
    image_width = labelme_data["imageWidth"]
    image_height = labelme_data["imageHeight"]
    if image_width == 0 and img_dir is not None:
        img = cv2.imread(os.path.join(img_dir, labelme_data["imagePath"]))
        if img is None:
            return
        image_width = img.shape[1]
        image_height = img.shape[0]
        labelme_data["imageWidth"] = image_width
        labelme_data["imageHeight"] = image_height
        logger.info(labelme_data["imagePath"], image_height, image_width)

        datautils.dump_to_file(labelme_data, json_path)

    # Directory to save the YOLO format text files
    output_dir = output_path
    os.makedirs(output_dir, exist_ok=True)

    # Process each shape in the LabelMe JSON file
    for shape in labelme_data["shapes"]:
        points = shape["points"]

        # Convert label to class index (assume "particle" is class 0)
        class_index = 0

        # Normalize points
        normalized_points = []
        if len(points) < 3:
            continue
        for point in points:
            x = point[0] / image_width
            y = point[1] / image_height
            normalized_points.append(f"{x} {y}")

        # Prepare the line to be written to the text file
        yolo_line = f"{class_index} " + " ".join(normalized_points) + "\n"

        # Determine the output text file name (same as the image file name, but with .txt extension)
        image_file_name = labelme_data["imagePath"]
        output_file_name = os.path.splitext(image_file_name)[0] + ".txt"
        output_file_path = os.path.join(output_dir, output_file_name)

        # Write the YOLO line to the text file
        with open(output_file_path, "a") as output_file:
            output_file.write(yolo_line)

    logger.info(f"YOLO format labels saved to: {output_dir}")


def batch_convert(src_dir, out_dir, type, img_dir=None):
    os.makedirs(out_dir, exist_ok=True)
    for file_path in fileutils.list_files(src_dir):
        if '.DS_Store' in file_path:
            continue
        if type == "segnpy2labelme":
            segnpy_to_labelme(file_path, out_dir)
        elif type == "segnpy2coco":
            segnpy_to_coco(file_path, out_dir)
        elif type == "segnpy2mask":
            segnpy_to_mask(file_path, out_dir)
        elif type == "labelme2yolo":
            labelme_to_yolo(file_path, out_dir, img_dir)
        elif type == "labelme2mask":
            labelme_to_mask(file_path, out_dir, img_dir)
        elif type == "mask2coco":
            mask_to_coco(file_path, out_dir, img_dir)
        elif type == "mask2labelme":
            mask_to_labelme(file_path, out_dir, img_dir)
        elif type == "mask2flows":
            mask_to_flows(file_path, out_dir)
        elif type == "mask2vis":
            mask_to_vis(file_path, out_dir, img_dir)
        else:
            logger.error("unsupported!")


def check_mask_dtype(file_name):
    data = cv2.imread(file_name, cv2.IMREAD_UNCHANGED)
    if data.dtype != np.uint16:
        logger.error(f"error! data type is {data.dtype}")


def masklist_to_mask(img_dir, masklist_dir, mask_dir):
    for i in range(1000):
        src_dir = os.path.join(masklist_dir, str(i), "mask")
        img_path = os.path.join(img_dir, "image_{}.png".format(i))
        img = cv2.imread(img_path)
        mask = np.zeros_like(img[:, :, 0], dtype=np.uint16)

        mask_id = 1
        for file_path in fileutils.list_files(src_dir):
            single_mask = cv2.imread(file_path)
            mask[single_mask[:, :, 0] != 0] = mask_id
            mask_id += 1
        out_filename = "{}/image_{}.png".format(mask_dir, i)
        os.makedirs(os.path.dirname(out_filename), exist_ok=True)
        cv2.imwrite(out_filename, mask.astype(np.uint16))


if __name__ == '__main__':
    root = "/mnt/vepfs/fs_uniaims/em/dataset/customise/label/p0/li/test/"
    sub_folder = ''
    npy_dir = "{}npy{}".format(root, sub_folder)
    img_dir = "{}img{}".format(root, sub_folder)
    json_dir = "{}json{}".format(root, sub_folder)
    mask_dir = "{}mask{}".format(root, sub_folder)
    coco_dir = "{}coco{}".format(root, sub_folder)
    flows_dir = "{}flows{}".format(root, sub_folder)
    vis_dir = "{}_visualize{}".format(root, sub_folder)
    masklist_dir = "{}raw/Train_1000{}".format(root, sub_folder)

    # masklist_to_mask(img_dir, masklist_dir, mask_dir)
    # batch_convert(json_dir, mask_dir, "labelme2mask", img_dir)

    # batch_convert(mask_dir, vis_dir, "mask2vis", img_dir)
    batch_convert(mask_dir, flows_dir, "mask2flows", img_dir)
    # batch_convert(mask_dir, json_dir, "mask2labelme", img_dir)
