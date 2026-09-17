# %%
import argparse
import json
import os
import random
import shutil
import string
from enum import Enum

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


class StatusbarType(str, Enum):
    Overlay = "overlay"
    Padding = "padding"


class ScalebarType(str, Enum):
    DiscLine = "dist_line"  # |——5um——|
    LineSeg = "line_seg"  # |———————|
    List = "list"  # | | | | |
    Rect = "rect"  # █████████


class FontType(str, Enum):
    DejaVuSerif = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"
    DejaVuSans = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    DejaVuSansMono = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
    NotoMono = "/usr/share/fonts/truetype/noto/NotoMono-Regular.ttf"


class Icon(str, Enum):
    IC1 = "/vepfs/fs_users/haoyitao/projects/02_SEM/dataset/scalebar_recognization/icons/icon1.png"
    IC2 = "/vepfs/fs_users/haoyitao/projects/02_SEM/dataset/scalebar_recognization/icons/icon2.png"
    IC3 = "/vepfs/fs_users/haoyitao/projects/02_SEM/dataset/scalebar_recognization/icons/icon3.png"


# %%
def random_color(image: np.ndarray):
    colors = np.array(
        [
            (255, 255, 255),
            (220, 220, 220),
            (125, 125, 125),
            (10, 10, 10),
            (10, 10, 250),
            (10, 250, 10),
            (250, 10, 10),
        ]
    )

    bg = image.mean(axis=(0, 1))
    diff = np.power(colors - bg, 2).sum(axis=1)
    diff = np.argsort(diff)
    fg_idx = np.random.choice(diff[-3:])  # drop most similar color
    bg_idx = np.random.choice(diff[:3])  # use most similar color

    fg_color = tuple(
        np.clip(colors[fg_idx] + np.random.randint(-10, 10, 3), 0, 255).tolist()
    )
    bg_color = tuple(
        np.clip(colors[bg_idx] + np.random.randint(-10, 10, 3), 0, 255).tolist()
    )
    return fg_color, bg_color


def random_text(length: int):
    return "".join(
        random.choices(
            string.ascii_uppercase
            + string.digits
            + string.ascii_lowercase
            + string.punctuation
            + " " * 5,
            k=length,
        )
    ).strip(" ")


def random_font():
    return random.choice(
        [
            FontType.DejaVuSans,
            FontType.DejaVuSansMono,
            FontType.DejaVuSerif,
            FontType.NotoMono,
        ]
    )


def random_icon() -> Image.Image:
    ic = random.choice(
        [
            Icon.IC1,
            Icon.IC2,
        ]
    )
    icon = Image.open(ic)
    if icon.mode != "RGBA":
        icon = icon.convert("RGBA")
    return icon


def random_colorize(image: np.ndarray):
    cmap = random.choice(
        [
            "viridis",
            "inferno",
            "cividis",
            "Purples",
            "Blues",
            "YlGnBu",
            "hot",
            "gist_heat",
            "copper",
            "PiYG",
            "coolwarm",
            "RdBu",
            "twilight",
            "twilight_shifted",
            "ocean",
            "gnuplot",
            "rainbow",
        ]
    )

    cm_hot = plt.get_cmap(cmap)
    im = np.array(image)
    im = cm_hot(im)  # RGBA
    im = np.uint8(im[..., :3] * 255)
    return im


def intersection(box1, box2):
    width = min(box1[1][0], box2[1][0]) - max(box1[0][0], box2[0][0]) + 1
    if width <= 0:
        return False
    height = min(box1[1][1], box2[1][1]) - max(box1[0][1], box2[0][1]) + 1
    if height <= 0:
        return False
    return True


# %%


def generate_scalebar_disc_line(image: np.ndarray):
    image = image.copy()
    h, w = image.shape[:2]

    # 配置
    start_x_range = [0.05, 0.8]  # 全图占比
    ctr_y_range = [0.45, 0.55]  # 全图占比
    height_range = [0.18, 0.22]  # 全图占比
    width_range = [0.06, 0.45]  # 全图占比

    thickness_range = [3, 8]  # px

    # 确定绘制参数
    height = int(h * np.random.uniform(*height_range))
    width = int(w * np.random.uniform(*width_range))
    thickness = np.random.randint(*thickness_range)

    line_render = np.random.randint(0, 2)
    end_type = np.random.randint(0, 2)

    fontscale = random.randint(int(1.25 * height), int(1.5 * height))
    myFont = ImageFont.truetype(random_font(), fontscale)

    scale_value = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 50, 100, 200])
    scale_unit = random.choice(["nm", "um", "mm", "cm"])
    msg = f'{scale_value}{random.choice(["", " "])}{scale_unit}'

    fl = int(myFont.getlength(msg))
    x1, y1, x2, y2 = myFont.getbbox(msg)

    # 确定绘制尺寸
    if line_render:
        border = thickness
    else:
        border = thickness // 2

    text = [
        [+width // 2 - fl // 2, -(y2 - y1) // 2],
        [+width // 2 + fl // 2, +(y2 - y1) // 2],
    ]

    rectangle = [
        [-border, -height // 2 - border],
        [+width + border, +height // 2 + border],
    ]

    start_x_range[0] = max(start_x_range[0], max(0, -text[0][0]) / w)
    start_x_range[1] = min(start_x_range[1], 1 - max(width, text[1][0]) / w)
    ctr_y_range[0] = max(ctr_y_range[0], max(height // 2, -text[0][1]) / h)
    ctr_y_range[1] = min(ctr_y_range[1], 1 - max(height // 2, text[1][1]) / h)

    # 确定起始位置
    start_x = int(w * np.random.uniform(*start_x_range))
    ctr_y = int(h * np.random.uniform(*ctr_y_range))

    for var in [text, rectangle]:
        for i in [0, 1]:
            var[i][0] += start_x
            var[i][1] += ctr_y

    # 绘制
    color, _ = random_color(image)
    for x in [start_x, start_x + width]:
        if end_type:
            start = (x, int(ctr_y - height / 2))
            end = (x, int(ctr_y + height / 2))
        else:
            start = (x, int(ctr_y - thickness / 1.5))
            end = (x, int(ctr_y + thickness / 1.5))

        if line_render:
            cv2.line(image, start, end, color, thickness=thickness)
        else:
            image[
                start[1]: end[1] + 1,
                start[0] - thickness // 2: end[0] + thickness // 2 + 1,
            ] = np.array(color, dtype=np.uint8)

    if line_render:
        cv2.line(
            image, (start_x, ctr_y), (start_x + width // 4, ctr_y), color, thickness=2
        )
        cv2.line(
            image,
            (start_x + 3 * width // 4, ctr_y),
            (start_x + width, ctr_y),
            color,
            thickness=2,
        )
    else:
        image[
            ctr_y - thickness // 2: ctr_y + thickness // 2 + 1,
            start_x: start_x + width // 4 + 1,
        ] = np.array(color, dtype=np.uint8)
        image[
            ctr_y - thickness // 2: ctr_y + thickness // 2 + 1,
            start_x + 3 * width // 4: start_x + width + 1,
        ] = np.array(color, dtype=np.uint8)

    im = Image.fromarray(image)
    draw = ImageDraw.Draw(im)

    draw.text(
        ((text[0][0] + text[1][0]) / 2, (text[0][1] + text[1][1]) / 2),
        msg,
        anchor="mm",
        fill=color,
        font=myFont,
    )

    image = np.array(im)

    scalebar_info = dict(
        scalebar_rect=rectangle,
        text_rect=text,
        scale_msg=msg,
    )
    return image, scalebar_info


def generate_scalebar_line_seg(image):
    image = image.copy()
    h, w = image.shape[:2]

    # 配置
    start_x_range = [0.05, 0.8]  # 全图占比
    ctr_y_range = [0.45, 0.55]  # 全图占比
    height_range = [0.18, 0.22]  # 全图占比
    width_range = [0.02, 0.45]  # 全图占比

    thickness_range = [3, 8]  # px

    # 确定绘制参数
    height = int(h * np.random.uniform(*height_range))
    width = int(w * np.random.uniform(*width_range))
    thickness = np.random.randint(*thickness_range)

    line_render = np.random.randint(0, 2)
    end_type = np.random.randint(0, 2)
    text_pos = np.random.choice([1, -1])
    text_axis = np.random.choice([1, 0])
    text_align = np.random.choice([0, 1, 2])

    fontscale = random.randint(int(1.25 * height), int(1.5 * height))
    myFont = ImageFont.truetype(random_font(), fontscale)

    scale_value = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 50, 100, 200])
    scale_unit = random.choice(["nm", "um", "mm", "cm"])
    msg = f'{scale_value}{random.choice(["", " "])}{scale_unit}'

    fl = int(myFont.getlength(msg))
    x1, y1, x2, y2 = myFont.getbbox(msg)

    # 确定绘制尺寸
    if line_render:
        border = thickness
    else:
        border = thickness // 2

    if text_axis == 0:
        x_pos = [fl // 2, width // 2, width - fl // 2][text_align]
        txt_offset = int(
            text_pos
            * random.randint(
                height // 2 + int(0.5 * fontscale), height // 2 + int(0.75 * fontscale)
            )
        )
        text = [
            [x_pos - fl // 2, txt_offset - (y2 - y1) // 2],
            [x_pos + fl // 2, txt_offset + (y2 - y1) // 2],
        ]
    else:
        txt_offset = int(
            text_pos
            * random.randint(width // 2 + int(0.75 * fl), width // 2 + int(0.75 * fl))
        )
        text = [
            [width // 2 + txt_offset - fl // 2, -(y2 - y1) // 2],
            [width // 2 + txt_offset + fl // 2, +(y2 - y1) // 2],
        ]

    rectangle = [
        [-border, -height // 2 - border],
        [width + border, +height // 2 + border],
    ]

    start_x_range[0] = max(start_x_range[0], max(0, -text[0][0]) / w)
    start_x_range[1] = min(start_x_range[1], 1 - max(width, text[1][0]) / w)
    ctr_y_range[0] = max(ctr_y_range[0], max(height // 2, -text[0][1]) / h)
    ctr_y_range[1] = min(ctr_y_range[1], 1 - max(height // 2, text[1][1]) / h)

    # 确定起始位置
    start_x = int(w * np.random.uniform(*start_x_range))
    ctr_y = int(h * np.random.uniform(*ctr_y_range))

    for var in [text, rectangle]:
        for i in [0, 1]:
            var[i][0] += start_x
            var[i][1] += ctr_y

    # 绘制
    color, _ = random_color(image)
    for x in [start_x, start_x + width]:
        if end_type:
            start = (x, int(ctr_y - height / 2))
            end = (x, int(ctr_y + height / 2))
        else:
            start = (x, int(ctr_y - thickness / 1.5))
            end = (x, int(ctr_y + thickness / 1.5))

        if line_render:
            cv2.line(image, start, end, color, thickness=thickness)
        else:
            image[
                start[1]: end[1] + 1,
                start[0] - thickness // 2: end[0] + thickness // 2 + 1,
            ] = np.array(color, dtype=np.uint8)

    if line_render:
        cv2.line(
            image,
            (start_x, ctr_y),
            (start_x + width, ctr_y),
            color,
            thickness=thickness,
        )
    else:
        image[
            ctr_y - thickness // 2: ctr_y + thickness // 2 + 1,
            start_x: start_x + width + 1,
        ] = np.array(color, dtype=np.uint8)

    im = Image.fromarray(image)
    draw = ImageDraw.Draw(im)

    draw.text(
        ((text[0][0] + text[1][0]) / 2, (text[0][1] + text[1][1]) / 2),
        msg,
        anchor="mm",
        fill=color,
        font=myFont,
    )

    image = np.array(im)

    scalebar_info = dict(
        scalebar_rect=rectangle,
        text_rect=text,
        scale_msg=msg,
    )
    return image, scalebar_info


def generate_scalebar_list(image):
    image = image.copy()
    h, w = image.shape[:2]

    # 配置
    start_x_range = [0.05, 0.8]  # 全图占比
    ctr_y_range = [0.45, 0.55]  # 全图占比
    height_range = [0.18, 0.22]  # 全图占比
    width_range = [0.25, 0.45]  # 全图占比

    thickness_range = [2, 6]  # px
    section_range = [5, 10]  # px

    # 确定绘制参数
    height = int(h * np.random.uniform(*height_range))
    width = int(w * np.random.uniform(*width_range))
    thickness = np.random.randint(*thickness_range)

    line_render = int(np.random.choice([0, 1], p=[0.75, 0.25]))
    text_pos = np.random.choice([1, -1])
    text_axis = np.random.choice([1, 0])
    text_align = np.random.choice([0, 1, 2])

    highlight_flag = np.random.randint(0, 2)
    section = np.random.randint(*section_range)

    fontscale = random.randint(int(1.25 * height), int(1.5 * height))
    myFont = ImageFont.truetype(random_font(), fontscale)

    scale_value = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 50, 100, 200])
    scale_unit = random.choice(["nm", "um", "mm", "cm"])
    msg = f'{scale_value}{random.choice(["", " "])}{scale_unit}'

    fl = int(myFont.getlength(msg))
    x1, y1, x2, y2 = myFont.getbbox(msg)

    # 确定绘制尺寸
    if line_render:
        border = thickness
    else:
        border = thickness // 2

    if text_axis == 0:
        x_pos = [fl // 2, width // 2, width - fl // 2][text_align]
        txt_offset = int(
            text_pos
            * random.randint(
                height // 2 + int(0.5 * fontscale), height // 2 + int(0.75 * fontscale)
            )
        )
        text = [
            [+x_pos - fl // 2, +txt_offset - (y2 - y1) // 2],
            [+x_pos + fl // 2, +txt_offset + (y2 - y1) // 2],
        ]
    else:
        txt_offset = int(
            text_pos
            * random.randint(width // 2 + int(0.75 * fl), width // 2 + int(0.75 * fl))
        )
        text = [
            [width // 2 + txt_offset - fl // 2, -(y2 - y1) // 2],
            [width // 2 + txt_offset + fl // 2, +(y2 - y1) // 2],
        ]

    rectangle = [
        [-border, -height // 2 - border - highlight_flag * 2],
        [+width + border, +height // 2 + border + highlight_flag * 2],
    ]

    start_x_range[0] = max(start_x_range[0], max(0, -text[0][0]) / w)
    start_x_range[1] = min(start_x_range[1], 1 - max(width, text[1][0]) / w)
    ctr_y_range[0] = max(ctr_y_range[0], max(height // 2, -text[0][1]) / h)
    ctr_y_range[1] = min(ctr_y_range[1], 1 - max(height // 2, text[1][1]) / h)

    # 确定起始位置
    start_x = int(w * np.random.uniform(*start_x_range))
    ctr_y = int(h * np.random.uniform(*ctr_y_range))

    for var in [text, rectangle]:
        for i in [0, 1]:
            var[i][0] += start_x
            var[i][1] += ctr_y

    # 绘制
    division_length = width / section
    color, _ = random_color(image)
    for i in range(section + 1):
        x = int(start_x + i * division_length)
        y = ctr_y

        offset = 0
        if highlight_flag:
            if i == 0 or i == section:
                offset = 2
        start = (int(x), int(y - height / 2) - offset)
        end = (int(x), int(y + height / 2) + offset)

        if line_render:
            cv2.line(image, start, end, color, thickness=thickness)
        else:
            image[
                start[1]: end[1] + 1,
                start[0] - thickness // 2: end[0] + thickness // 2 + 1,
            ] = np.array(color, dtype=np.uint8)

    im = Image.fromarray(image)
    draw = ImageDraw.Draw(im)

    draw.text(
        ((text[0][0] + text[1][0]) / 2, (text[0][1] + text[1][1]) / 2),
        msg,
        anchor="mm",
        fill=color,
        font=myFont,
    )

    image = np.array(im)

    scalebar_info = dict(
        scalebar_rect=rectangle,
        text_rect=text,
        scale_msg=msg,
    )
    return image, scalebar_info


def generate_scalebar_rect(image):
    image = image.copy()
    h, w = image.shape[:2]

    # 配置
    start_x_range = [0.05, 0.8]  # 全图占比
    ctr_y_range = [0.45, 0.55]  # 全图占比
    height_range = [0.18, 0.22]  # 全图占比
    width_range = [0.05, 0.45]  # 全图占比

    # 确定绘制参数
    height = int(h * np.random.uniform(*height_range))
    width = int(w * np.random.uniform(*width_range))

    text_pos = np.random.choice([1, -1])
    text_axis = np.random.choice([1, 0])
    text_align = np.random.choice([0, 1, 2])

    fontscale = random.randint(int(1.5 * height), int(1.75 * height))
    myFont = ImageFont.truetype(random_font(), fontscale)

    scale_value = np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 50, 100, 200])
    scale_unit = random.choice(["nm", "um", "mm", "cm"])
    msg = f'{scale_value}{random.choice(["", " "])}{scale_unit}'

    fl = int(myFont.getlength(msg))
    x1, y1, x2, y2 = myFont.getbbox(msg)

    # 确定绘制尺寸
    if text_axis == 0:
        x_pos = [fl // 2, width // 2, width - fl // 2][text_align]
        txt_offset = int(
            text_pos
            * random.randint(
                height // 2 + int(0.5 * fontscale), height // 2 + int(0.6 * fontscale)
            )
        )
        text = [
            [x_pos - fl // 2, +txt_offset - (y2 - y1) // 2],
            [x_pos + fl // 2, +txt_offset + (y2 - y1) // 2],
        ]
    else:
        txt_offset = int(
            text_pos
            * random.randint(width // 2 + int(0.75 * fl), width // 2 + int(2 * fl))
        )
        text = [
            [width // 2 + txt_offset - fl // 2, -(y2 - y1) // 2],
            [width // 2 + txt_offset + fl // 2, +(y2 - y1) // 2],
        ]

    rectangle = [[0, -height // 2], [0 + width, +height // 2]]
    start_x_range[0] = max(start_x_range[0], max(0, -text[0][0]) / w)
    start_x_range[1] = min(start_x_range[1], 1 - max(width, text[1][0]) / w)
    ctr_y_range[0] = max(ctr_y_range[0], max(height // 2, -text[0][1]) / h)
    ctr_y_range[1] = min(ctr_y_range[1], 1 - max(height // 2, text[1][1]) / h)

    # 确定起始位置
    start_x = int(w * np.random.uniform(*start_x_range))
    ctr_y = int(h * np.random.uniform(*ctr_y_range))

    for var in [text, rectangle]:
        for i in [0, 1]:
            var[i][0] += start_x
            var[i][1] += ctr_y

    # 绘制
    color, _ = random_color(image)
    image[
        ctr_y - height // 2: ctr_y + height // 2 + 1, start_x: start_x + width + 1
    ] = np.array(color, dtype=np.uint8)

    im = Image.fromarray(image)
    draw = ImageDraw.Draw(im)

    draw.text(
        ((text[0][0] + text[1][0]) / 2, (text[0][1] + text[1][1]) / 2),
        msg,
        anchor="mm",
        fill=color,
        font=myFont,
    )

    image = np.array(im)

    scalebar_info = dict(
        scalebar_rect=rectangle,
        text_rect=text,
        scale_msg=msg,
    )
    return image, scalebar_info


def generate_scalebar(image, scalebar_type: ScalebarType):
    if scalebar_type == ScalebarType.DiscLine:
        return generate_scalebar_disc_line(image)
    elif scalebar_type == ScalebarType.LineSeg:
        return generate_scalebar_line_seg(image)
    elif scalebar_type == ScalebarType.List:
        return generate_scalebar_list(image)
    elif scalebar_type == ScalebarType.Rect:
        return generate_scalebar_rect(image)
    else:
        raise NotImplementedError


def generate_metadata(image, num_of_text=5, length_range=(4, 10), bg=True):
    image = image.copy()
    h, w = image.shape[:2]

    im = Image.fromarray(image)
    draw = ImageDraw.Draw(im)

    s = min(40, max(20, int(0.03 * h)))

    text_rects, text_msgs = [], []
    failed = 0
    while len(text_rects) < num_of_text:
        if failed >= 10:
            break

        msg = random_text(random.randint(*length_range))

        fontscale = random.randint(int(1 * s), int(1.75 * s))
        myFont = ImageFont.truetype(random_font(), fontscale)

        fl = int(myFont.getlength(msg))
        x1, y1, x2, y2 = myFont.getbbox(msg)

        start_x_range = [0.05, 1 - 1.2 * fl / w]  # 全图占比
        start_y_range = [0.05, 1 - 1.2 * fl / w]  # 全图占比

        start_x = max(5, int(w * np.random.uniform(*start_x_range)))
        start_y = max(5, int(h * np.random.uniform(*start_y_range)))

        border = random.randint(2, 5)
        tmp_rect = [
            [start_x - border, start_y - border],
            [start_x + fl + border, start_y + y2 + border],
        ]
        for bbox2 in text_rects:
            if intersection(tmp_rect, bbox2):
                failed += 1
                break
        else:
            failed = 0
            text_rects.append(tmp_rect)
            text_msgs.append(msg)

            fg_color, bg_color = random_color(
                image[
                    start_y - border: start_y + y2 + border,
                    start_x - border: start_x + fl + border,
                ]
            )
            if bg and np.random.randint(0, 2):
                draw.rectangle(
                    [
                        start_x - border,
                        start_y - border,
                        start_x + fl + border,
                        start_y + y2 + border,
                    ],
                    outline=fg_color,
                    fill=fg_color,
                )
                draw.text(
                    (start_x, start_y), msg, anchor="lt", fill=bg_color, font=myFont
                )
            else:
                draw.text(
                    (start_x, start_y), msg, anchor="lt", fill=fg_color, font=myFont
                )

    image = np.array(im)
    return image, text_rects, text_msgs


def generate_icon(image: np.ndarray):
    image: Image.Image = Image.fromarray(image)
    icon = random_icon()
    rw = random.randint(icon.width, int(max(icon.width + 1, image.width * 0.08)))
    icon = icon.resize((rw, int(icon.height * rw / icon.width)))
    pos = tuple(
        [random.randint(0, f - i) for f, i in zip(image.size, icon.size)]
    )  # W,H -> x,y
    image.paste(icon, pos, icon)
    return np.ascontiguousarray(np.array(image))


def generate(
    image: np.ndarray,
    fine_grained: bool,
    scalebar_type: ScalebarType,
    statusbar_type: StatusbarType,
):
    H, W = image.shape[:2]

    if statusbar_type == StatusbarType.Overlay:
        h_ratio = np.random.uniform(0.1, 0.2)
        sh = int(H * h_ratio)
        bottom_range = [0.02, 0.1]  # 全图占比
        bottom = int(H * np.random.uniform(*bottom_range))
        start_y = H - bottom - sh
        length_range = random.choice([(2, 10), (7, 30)])

        scalebar, scalebar_info = generate_scalebar(
            image[start_y: start_y + sh, :], scalebar_type
        )
        draw, text_rects, text_msgs = generate_metadata(
            generate_icon(image[:start_y]), num_of_text=5, length_range=length_range
        )

        rectangle = scalebar_info["scalebar_rect"]
        text = scalebar_info["text_rect"]
        scale_msg = scalebar_info["scale_msg"]

        image[:start_y] = draw
        image[start_y: start_y + sh, :] = scalebar
        text[0][1] += start_y
        text[1][1] += start_y
        rectangle[0][1] += start_y
        rectangle[1][1] += start_y
    elif statusbar_type == StatusbarType.Padding:
        h_lines = 2
        v_lines = 2
        h_ratio = np.random.uniform(0.1, 0.2)
        statusbar_bg = random.choice([255, 0])
        line_color = int(np.clip(255 - statusbar_bg + random.randint(-10, 10), 0, 255))
        length_range = random.choice([(2, 10), (7, 30)])

        icon = random_icon()
        iw, ih = icon.size
        tiw = int(iw * int(H * h_ratio) / ih)
        icon = icon.resize((tiw, int(H * h_ratio)))
        statusbar_icon = Image.new(
            "RGB", (tiw, int(H * h_ratio)), color=(statusbar_bg,) * 3
        )
        statusbar_icon.paste(icon, (0, 0), icon)
        statusbar_icon = np.array(statusbar_icon)

        statusbar = (
            np.ones((int(H * h_ratio), W - statusbar_icon.shape[1], 3), dtype=np.uint8)
            * statusbar_bg
        )
        scalebar, scalebar_info = generate_scalebar(statusbar, scalebar_type)
        stack_flag = random.randint(0, 1)
        if stack_flag:
            scalebar = np.hstack([statusbar_icon, scalebar])
        else:
            scalebar = np.hstack([scalebar, statusbar_icon])
        draw, text_rects, text_msgs = generate_metadata(
            generate_icon(image), num_of_text=5, length_range=length_range
        )

        rectangle = scalebar_info["scalebar_rect"]
        text = scalebar_info["text_rect"]
        scale_msg = scalebar_info["scale_msg"]

        if stack_flag:
            text[0][0] += statusbar_icon.shape[1]
            text[1][0] += statusbar_icon.shape[1]
            rectangle[0][0] += statusbar_icon.shape[1]
            rectangle[1][0] += statusbar_icon.shape[1]

        # 添加信息栏分割线
        min_x = min(rectangle[0][0], text[0][0]) + 1
        min_y = min(rectangle[0][1], text[0][1]) + 1
        max_x = max(rectangle[1][0], text[1][0]) - 1
        max_y = max(rectangle[1][1], text[1][1]) - 1

        try:
            hl_idx = np.random.choice(range(min_y), h_lines // 2)
            scalebar[hl_idx, :] = line_color
            hl_idx = np.random.choice(
                range(max_y, scalebar.shape[0], 1), h_lines - h_lines // 2
            )
            scalebar[hl_idx, :] = line_color
        except ValueError:
            print("ValueError", scalebar.shape, min_y, max_y)

        try:
            vl_idx = np.random.choice(range(min_x), v_lines // 2)
            scalebar[:, vl_idx] = line_color
            vl_idx = np.random.choice(
                range(max_x, scalebar.shape[1], 1), v_lines - v_lines // 2
            )
            scalebar[:, vl_idx] = line_color
        except ValueError:
            print("ValueError", scalebar.shape, min_x, max_x)

        # 添加信息栏文字
        l, r = min(rectangle[0][0], text[0][0]), min(
            W - rectangle[1][0], W - text[1][0]
        )
        if l > r:
            with_txt, bottom_text_rects, bottom_text_msgs = generate_metadata(
                scalebar[:, : l - 2], num_of_text=2, bg=False
            )
            scalebar[:, : l - 2] = with_txt
            for idx in range(len(bottom_text_rects)):
                bottom_text_rects[idx][0][1] += H
                bottom_text_rects[idx][1][1] += H
        else:
            with_txt, bottom_text_rects, bottom_text_msgs = generate_metadata(
                scalebar[:, -r + 2:], num_of_text=2, bg=False
            )
            scalebar[:, -r + 2:] = with_txt
            for idx in range(len(bottom_text_rects)):
                bottom_text_rects[idx][0][1] += H
                bottom_text_rects[idx][1][1] += H
                bottom_text_rects[idx][0][0] += W - r + 2
                bottom_text_rects[idx][1][0] += W - r + 2
        text_rects += bottom_text_rects
        text_msgs += bottom_text_msgs

        # 添加内容分割线
        if random.choice([True, False]):
            horizontal_line = np.ones((random.randint(1, 3), W, 3), dtype=np.uint8) * (
                255 - statusbar_bg
            )
            image = np.concatenate([draw, horizontal_line, scalebar], axis=0)
        else:
            image = np.concatenate([draw, scalebar], axis=0)

        text[0][1] += H
        text[1][1] += H
        rectangle[0][1] += H
        rectangle[1][1] += H
    else:
        raise NotImplementedError

    image_height, image_width = image.shape[:2]
    labelme_anno = {
        "version": "5.4.1",
        "flags": {},
        "shapes": [
            {
                "label": "bar" if not fine_grained else "bar_" + scalebar_type,
                "points": rectangle,
                "group_id": None,
                "description": scalebar_type,
                "shape_type": "rectangle",
                "flags": {},
                "mask": None,
            }
        ],
        "imagePath": None,
        "imageData": None,
        "imageHeight": image_height,
        "imageWidth": image_width,
    }
    if statusbar_type == StatusbarType.Padding:
        labelme_anno["shapes"].append(
            {
                "label": "overlay",
                "points": [[0, H], [W, image_height]],
                "group_id": None,
                "description": scale_msg,
                "shape_type": "rectangle",
                "flags": {},
                "mask": None,
            }
        )
    labelme_anno["shapes"].append(
        {
            "label": "res_text",
            "points": text,
            "group_id": None,
            "description": scale_msg,
            "shape_type": "rectangle",
            "flags": {},
            "mask": None,
        }
    )
    for r, m in zip(text_rects, text_msgs):
        labelme_anno["shapes"].append(
            {
                "label": "text",
                "points": r,
                "group_id": None,
                "description": m,
                "shape_type": "rectangle",
                "flags": {},
                "mask": None,
            }
        )

    yolo_anno = []
    if not fine_grained:
        all_labels = ["bar", "res_text", "text"]
    else:
        all_labels = ["bar_" + s for s in ScalebarType] + ["res_text", "text"]
    if statusbar_type == StatusbarType.Padding:
        all_labels.append("overlay")
    for shape in labelme_anno["shapes"]:
        assert shape["shape_type"] == "rectangle"
        label_idx = all_labels.index(shape["label"])
        points = np.clip(np.array(shape["points"]), [0, 0], [image_width, image_height])

        x1, y1 = points[0]
        x2, y2 = points[1]
        # Calculate center coordinates and width/height
        center_x = (x1 + x2) / 2 / image_width
        center_y = (y1 + y2) / 2 / image_height
        width = abs(x2 - x1) / image_width
        height = abs(y2 - y1) / image_height
        yolo_anno.append((label_idx, center_x, center_y, width, height))
    # plt.figure(figsize=(4,4))
    # plt.imshow(image)
    # plt.show()
    return image, labelme_anno, yolo_anno


def main(seed, load, save, repeats, train_ratio, clear, fine_grained, overlay):
    # %%
    random.seed(seed)
    np.random.seed(seed)

    # %%
    DATA_ROOT = os.getenv("DATA_ROOT")

    load_root = f"{DATA_ROOT}/{load}"
    assert os.path.exists(load_root), f"{load_root} does not exist"

    if fine_grained:
        save += "_fine"
    if overlay:
        save += "_overlay"

    save_root = f"{DATA_ROOT}/{save}"
    if clear:
        shutil.rmtree(save_root, ignore_errors=True)
    os.makedirs(save_root, exist_ok=True)
    shutil.copy(__file__, os.path.join(DATA_ROOT, save + ".py"))

    # 输入背景增广
    T = A.Compose(
        [
            A.HorizontalFlip(),
            A.VerticalFlip(),
            A.RandomScale(),
            A.GaussianBlur(),
            A.Rotate(),
            A.RandomBrightnessContrast(),
        ]
    )

    # 输出图片增广
    z_p = 0.1
    colorize_p = 0.1

    # generate
    img_idx = 0
    for img_file in tqdm(sorted(os.listdir(load_root))):
        try:
            # load
            raw_image = cv2.imread(os.path.join(load_root, img_file))  # gray 3c
            raw_image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB)

            if np.prod(raw_image.shape[:2]) < 512 * 512:
                raw_image = cv2.resize(
                    raw_image, (512, 512), interpolation=cv2.INTER_LINEAR
                )

            is_gray = raw_image[..., 0].mean() == raw_image[..., 1].mean()

            if raw_image.shape[0] * raw_image.shape[1] > 1280 * 1280:
                Z = A.Compose(
                    [
                        A.OneOf(
                            transforms=[
                                A.ImageCompression(quality_range=[50, 80], p=z_p),
                                A.GaussNoise(var_limit=(10, 40), p=z_p),
                                A.GaussianBlur(blur_limit=7, p=z_p),
                                A.Defocus(radius=(3, 5), alias_blur=(0.01, 0.1), p=z_p),
                            ],
                            p=1.0,
                        ),
                        A.RandomBrightnessContrast(),
                        A.HueSaturationValue(),
                    ]
                )
            else:
                Z = A.Compose(
                    [
                        A.OneOf(
                            transforms=[
                                A.ImageCompression(quality_range=[80, 100], p=z_p),
                                A.GaussNoise(var_limit=(3, 17), p=z_p),
                                A.GaussianBlur(blur_limit=3, p=z_p),
                                A.Defocus(radius=(1, 2), alias_blur=(0.01, 0.1), p=z_p),
                            ],
                            p=1.0,
                        ),
                        A.RandomBrightnessContrast(),
                        A.HueSaturationValue(),
                    ]
                )

            # types
            for status_type in [
                StatusbarType.Overlay,
                StatusbarType.Padding,
            ]:
                for scalebar_type in [
                    ScalebarType.DiscLine,
                    ScalebarType.LineSeg,
                    ScalebarType.List,
                    ScalebarType.Rect,
                ]:
                    for i in range(repeats):
                        print(
                            f"No.{img_idx:08d} - {img_file} | {status_type} {scalebar_type} {i}"
                        )

                        if is_gray and random.random() < colorize_p:
                            image = random_colorize(raw_image[..., 0])
                        else:
                            image = raw_image.copy()
                        transformed = T(image=image)["image"]

                        m1, m2, m3, m4 = np.random.randint(1, 64, 4)
                        cropped = np.ascontiguousarray(transformed[m1:-m2, m3:-m4])
                        draw, labelme_anno, yolo_anno = generate(
                            cropped, fine_grained, scalebar_type, status_type
                        )
                        draw = Z(image=draw)["image"]

                        while os.path.exists(
                            os.path.join(save_root, f"{img_idx:08d}.png")
                        ):
                            img_idx += 1

                        labelme_anno["imagePath"] = f"{img_idx:08d}.png"
                        json_file = os.path.join(save_root, f"{img_idx:08d}.json")
                        json.dump(labelme_anno, open(json_file, "w"), indent=4)

                        output_file = os.path.join(save_root, f"{img_idx:08d}.txt")
                        with open(output_file, "w") as f:
                            for label in yolo_anno:
                                f.write(" ".join(map(str, label)) + "\n")

                        draw = cv2.cvtColor(draw, cv2.COLOR_RGB2BGR)
                        cv2.imwrite(os.path.join(save_root, f"{img_idx:08d}.png"), draw)
        except Exception:
            import traceback

            traceback.print_exc()

    # split_images_into_train_and_val
    output_dir = f"{DATA_ROOT}/yolo-{save}"
    shutil.rmtree(output_dir, ignore_errors=True)

    for root, dirs, files in os.walk(save_root):
        image_files = []
        for file in files:
            if (
                file.endswith(".jpg")
                or file.endswith(".png")
                or file.endswith(".jpeg")
                or file.endswith(".tif")
                or file.endswith(".tiff")
            ):
                image_files.append(os.path.join(root, file))
        if not image_files:
            continue

        random.shuffle(image_files)

        train_size = int(len(image_files) * train_ratio)
        train_files = image_files[:train_size]
        val_files = image_files[train_size:]

        for file_list, folder_name in [(train_files, "train"), (val_files, "val")]:
            for image_file in file_list:
                images_dir = os.path.join(output_dir, "images", folder_name)
                os.makedirs(images_dir, exist_ok=True)
                # shutil.copy(image_file, images_dir)
                os.symlink(
                    image_file, os.path.join(images_dir, os.path.basename(image_file))
                )

                labels_dir = os.path.join(output_dir, "labels", folder_name)
                os.makedirs(labels_dir, exist_ok=True)
                json_file = os.path.splitext(image_file)[0] + ".txt"
                if os.path.exists(json_file):
                    # shutil.copy(json_file, labels_dir)
                    os.symlink(
                        json_file, os.path.join(labels_dir, os.path.basename(json_file))
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--load", type=str, default="background")
    parser.add_argument("--save", type=str, default="generated")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--clear", default=False, action="store_true")
    parser.add_argument("--fine_grained", default=False, action="store_true")
    parser.add_argument("--overlay", default=False, action="store_true")
    args = parser.parse_args()
    print(args)

    main(**vars(args))

    # TODO:
    # [x] add icons
    # [x] add image compress aug
    # [x] remove short disc line
    # [x] long text
    # [x] more char
