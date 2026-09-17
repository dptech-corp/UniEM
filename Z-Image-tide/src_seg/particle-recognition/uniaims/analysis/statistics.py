import colorsys
import json
import math
import os
import random
import warnings

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import plotly.express as px
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, PercentFormatter
from PIL import Image

from uniaims.utils import fileutils


def find_bind_width(range):
    if range == 0:
        return 0

    # 计算以10为底的对数，然后取整
    log_val = math.log10(range)
    power = round(log_val)

    # 返回10的幂次
    return 10**power


def _calculate_bins(data):
    if data.size == 0:
        return 1, np.arange(0, 1, 1)
    # 确定数据范围
    min_val, max_val = np.min(data), np.max(data)

    # 计算跨度
    range_span = max(1, (max_val - min_val) / 20)

    # 计算10的幂次，使得10的幂次小于等于数据跨度
    power = np.floor(np.log10(range_span))

    # 根据幂次计算bin width
    bin_width = 10**power

    # 计算起始点
    start = np.floor(min_val / bin_width) * bin_width

    # 计算bins的数量
    num_bins = int(np.ceil((max_val - start) / bin_width) + 1)

    # 计算bins的边界
    bins = np.arange(start, start + num_bins * bin_width, bin_width)

    return bin_width, bins


def static_and_vis(filename, out_folder, identifier):
    with open(filename, "r") as f:
        data = json.load(f)

    font = font_manager.FontProperties(fname="assets/fonts/simhei.ttf")

    os.makedirs("{}/vis".format(out_folder), exist_ok=True)

    for img_idx in range(-1, len(data["images"])):
        if img_idx == -1 and len(data["images"]) == 1:
            continue
        if img_idx == -1:
            all = True
        else:
            all = False
        if all:
            selected_img_id = list(range(len(data["images"])))  #
        else:
            selected_img_id = [img_idx]

        unit = data["images"][img_idx]["scalebar"]["unit"]
        particle_sizes = []
        segs = []
        metrics = []
        bbox = []
        img_files = {}
        for i in range(len(data["images"])):
            img_files[data["images"][i]["id"]] = data["images"][i]["file_name"]

        ids = len(data["annotations"])

        if all:
            # 创建一个工作簿
            workbook = openpyxl.Workbook()

            # 选择活动工作表
            sheet = workbook.active
            sheet["A1"] = "particle id"
            sheet["B1"] = "file name"
            sheet["C1"] = "diameter({})".format(unit)

        for i in range(ids):
            if data["annotations"][i]["image_id"] in selected_img_id:
                particle_size = float(data["annotations"][i]["metrics"]["diameter"])
                particle_sizes.append(particle_size)
                if all:
                    # 向单元格写入数据
                    sheet["A{}".format(i + 2)] = i + 1
                    sheet["B{}".format(i + 2)] = (
                        fileutils.get_filename_without_extension(
                            img_files[data["annotations"][i]["image_id"]]
                        )
                    )
                    sheet["C{}".format(i + 2)] = particle_size
                if data["annotations"][i]["image_id"] == selected_img_id[0]:
                    segs.append(data["annotations"][i]["segmentation"][0])
                    metrics.append(data["annotations"][i]["metrics"])
                    bbox.append(data["annotations"][i]["bbox"])

        if all:
            # 保存工作簿到文件
            workbook.save("{}/diameter_{}.xlsx".format(out_folder, identifier))

        a = np.array(particle_sizes)

        mean_val = np.mean(a)
        std = np.std(a)
        variance = np.var(a)
        min = np.min(a) if a.size > 0 else 0
        max = np.max(a) if a.size > 0 else 1

        # 添加计算结果到字符串中，并使输出对齐
        result_str = ""
        if len(selected_img_id) > 1:
            result_str += f"图片数:    {len(selected_img_id)}\n"
        result_str += f"颗粒数:    {len(a)}\n"
        result_str += f"平均值:  {mean_val:>6.2f}\n"

        result_str += f"最小值:  {min:>6.2f}\n"
        result_str += f"最大值:  {max:>6.2f}\n"

        result_str += f"标准差:  {std:>6.2f}\n"
        result_str += f"方差:    {variance:>6.2f}\n"

        # 计算百分位数
        D = ""
        if a.size > 0:
            a = np.sort(a)
            D0 = np.percentile(a, 0)
            D5 = np.percentile(a, 5)

            D10 = np.percentile(a, 10)
            D50 = np.percentile(a, 50)
            D90 = np.percentile(a, 90)
            D95 = np.percentile(a, 95)
            D100 = np.percentile(a, 100)

            D += f"D0:  {D0:>6.2f}\nD5:  {D5:>6.2f}\nD10: {D10:>6.2f}\n" + \
                f"D50: {D50:>6.2f}\nD90: {D90:>6.2f}\nD95: {D95:>6.2f}\nD100:{D100:>6.2f}"

        diameter = ""
        # diameter += f"小颗粒(<0.3μm):    {np.sum(a < 0.3) / len(a)*100:>6.2f} %\n"
        # filtered_arr = a[(a >= 0.3) & (a <= 1)]

        # 计算满足条件的元素个数
        # count = len(filtered_arr)
        # diameter += f"中颗粒(0.3μm ~ 1μm):    {len(filtered_arr)/ len(a)*100:>6.2f} %\n"
        # diameter += f"大颗粒(> 1μm):    {np.sum(a>1) / len(a)*100:>6.2f} %\n"

        fig, ((ax1, ax4), (ax2, ax3)) = plt.subplots(2, 2, figsize=(12, 8))
        # fontsize1 = 1.4 * fig.get_figwidth() + 0.3 * fig.get_figheight()
        fontsize2 = 0.8 * fig.get_figwidth() + 0.3 * fig.get_figheight()

        A = "颗粒分布统计结果({}):\n\n".format(unit)

        ax1.text(
            0,
            1,
            A,
            fontproperties=font,
            transform=ax1.transAxes,
            fontsize=20,
            verticalalignment="top",
        )
        ax1.text(
            0.05,
            0.8,
            result_str,
            fontproperties=font,
            transform=ax1.transAxes,
            fontsize=fontsize2,
            verticalalignment="top",
        )

        ax1.text(
            0.4,
            0.8,
            D,
            fontproperties=font,
            transform=ax1.transAxes,
            fontsize=fontsize2,
            verticalalignment="top",
        )

        ax1.text(
            0.7,
            0.8,
            diameter,
            transform=ax1.transAxes,
            fontsize=fontsize2,
            verticalalignment="top",
        )

        ax1.axis("off")

        # 在右侧子图中绘制粒度分布图
        cdf = np.arange(len(a)) / (len(a) - 1)
        ax2.plot(a, cdf, marker="o")
        ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax2.set_ylim(0, 1)
        ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax2.set_xlabel("diameter/{}".format(unit), fontsize=14)
        ax2.set_title("Cumulative Distribution", fontsize=17)

        ax2.grid(True)

        bin_width, bins = _calculate_bins(a)
        # print("bins", len(bins), bins)
        hist, _ = np.histogram(a, bins=bins)
        total = len(a)
        hist = hist / total

        ax3.bar(bins[:-1], hist, width=bin_width, align="edge", edgecolor="black")
        ax3.set_title("Distribution", fontsize=17)
        ax3.set_xlabel("diameter/{}".format(unit), fontsize=14)
        # ax2.text(1.03, -0.05, "/μm", transform=ax2.transAxes, horizontalalignment="right", verticalalignment="bottom", fontsize=12)
        warnings.filterwarnings("ignore", category=UserWarning)
        ax3.set_yticklabels(["{:.0%}".format(x) for x in ax3.get_yticks()])

        # x_major_locator = MultipleLocator(1)
        ax3 = plt.gca()
        plt.xticks(rotation=45)
        ax3.plot(bins[:-1] + bin_width / 2, hist, "k-")

        # font_props = FontProperties(family="DejaVu Sans", size=12)

        for i, v in enumerate(hist):
            percentage = v * 100
            ax3.text(
                bins[i] + bin_width / 2,
                v,
                f"{percentage:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6,
            )

        plt.subplots_adjust(right=0.96)
        plt.subplots_adjust(left=0.08)

        # plt.figure()  # 创建新的图像窗口
        # fig, ax = plt.subplots(1)
        file_name = fileutils.get_filename_without_extension(
            img_files[selected_img_id[0]]
        )
        img = Image.open(img_files[selected_img_id[0]])

        width, height = img.size
        # print(f'The image width is {width} and the height is {height}')
        ax4.set_title(file_name, fontproperties=font)
        ax4.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax4.axis("off")  # 不显示坐标轴

        # # segs为筛选后
        n = len(segs)
        hsv_tuples = [(x / n, 1.0, 1.0) for x in range(n)]
        colors = list(map(lambda x: colorsys.hsv_to_rgb(*x), hsv_tuples))
        colors = list(
            map(lambda x: (int(x[0] * 255), int(x[1] * 255), int(x[2] * 255)), colors)
        )
        random.seed(42)
        random.shuffle(colors)
        random.seed(None)

        gray_image = cv2.imread(img_files[selected_img_id[0]], cv2.IMREAD_GRAYSCALE)

        # Convert the gray image to a color image
        color_image = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2RGB)
        overlay = np.zeros_like(color_image, dtype=np.uint8)
        color_image2 = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2RGB)

        for s in range(n):
            seg = np.array(segs[s]).reshape(-1, 2)
            (r, g, b) = colors[s]
            color = (r / 255, g / 255, b / 255)
            polygon = patches.Polygon(
                seg, closed=True, fill=True, color=color, alpha=0.5
            )
            ax4.add_patch(polygon)
            cv2.fillPoly(overlay, [seg.astype(np.int32)], color=(b, g, r))
            # add particle id
            # cv2.putText(overlay, str(s), (bbox[s][0]+int(bbox[s][2]/2), bbox[s][1]+int(bbox[s][3]/2)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 2)
            cv2.polylines(
                color_image2,
                [seg.astype(np.int32)],
                True,
                color=(0, 256, 256),
                thickness=1,
            )
            # print(f"{s} {metrics[s]["particle_size"]}   {metrics[s]["area"]}    {metrics[s]["perimeter"]}   {metrics[s]["aspect_ratio"]}    {metrics[s]["sphericity"]}  {metrics[s]["form_factor_AR"]}   {metrics[s]["diameter"]}   {metrics[s]["smoothness"]}")

        # 设置透明度 (0 到 1 之间，1 表示完全不透明)
        alpha = 0.4

        # 将透明层叠加到原图像上
        color_image = cv2.addWeighted(color_image, 1, overlay, alpha, 0)

        if all:
            file_name = "all"
        else:
            bar_rect = data["images"][img_idx]["scalebar"]["bar_rect"]
            if bar_rect is not None:
                cv2.rectangle(
                    color_image,
                    (bar_rect[0], bar_rect[1]),
                    (bar_rect[2], bar_rect[3]),
                    (255, 255, 0),
                    1,
                )
            text_rect = data["images"][img_idx]["scalebar"]["text_rect"]
            value = data["images"][img_idx]["scalebar"]["value"]
            if value is not None:
                cv2.putText(
                    color_image,
                    "{} {}".format(value, unit.replace("μ", "u")),
                    (text_rect[0], text_rect[1] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 255, 0),
                    2,
                )

                cv2.rectangle(
                    color_image,
                    (text_rect[0], text_rect[1]),
                    (text_rect[2], text_rect[3]),
                    (255, 255, 0),
                    1,
                )
            for overlay in data["images"][img_idx]["overlays"]:
                cv2.rectangle(
                    color_image,
                    (overlay[0], overlay[1]),
                    (overlay[2], overlay[3]),
                    (255, 255, 0),
                    1,
                )
        cv2.imwrite(
            "{}/vis/mask_{}_{}.png".format(out_folder, file_name, identifier),
            color_image,
        )
        cv2.imwrite(
            "{}/vis/outlines_{}_{}.png".format(out_folder, file_name, identifier),
            color_image2,
        )
        plt.tight_layout()
        plt.savefig("{}/vis/static_{}_{}.png".format(out_folder, file_name, identifier))

        df = pd.DataFrame({"diameter/{}".format(unit): a})
        fig = px.violin(df, y="diameter/{}".format(unit), box=True, points="all")

        # 显示图表
        # fig.show()

        fig.write_image(
            "{}/vis/violin_plot_{}_{}.png".format(out_folder, file_name, identifier)
        )
