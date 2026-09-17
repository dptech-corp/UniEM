import os
import cv2
import numpy as np


def _calculate_iou_np(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """
    计算单张图的 IoU (Jaccard)，pred_mask / gt_mask 可以是任意非负值，
    内部会根据 >0 转成 0/1 掩码。
    """
    if not isinstance(pred_mask, np.ndarray):
        pred_mask = np.array(pred_mask)
    if not isinstance(gt_mask, np.ndarray):
        gt_mask = np.array(gt_mask)

    pred_mask_bool = pred_mask > 0
    gt_mask_bool = gt_mask > 0

    intersection = np.logical_and(pred_mask_bool, gt_mask_bool).sum()
    union = np.logical_or(pred_mask_bool, gt_mask_bool).sum()
    if union == 0:
        # 如果真值和预测都是空的，这是一个完美的匹配
        return 1.0
    return float(intersection / union)


def visualize_combined_report_overlay(
    prob_map_np: np.ndarray,
    mask_gt_np: np.ndarray,
    file_name: str,
    savedir: str,
) -> None:
    """
    通用可视化函数：
    - 左侧：原始图像 + GT（黄色）叠加
    - 右侧：原始图像 + 预测（红色）叠加
    - 右下角：显示 IoU

    该函数不依赖任何 Evaluator 类，可在多个 evaluator 中通过 import 复用。
    """
    original_image_bgr = cv2.imread(str(file_name))
    if original_image_bgr is None:
        print(f"!! [Vis Warning] 无法读取原始图像: {file_name}")
        return

    # 二值化预测和 GT
    binary_mask_pred = (prob_map_np > 0).astype(np.uint8) * 255
    if mask_gt_np.ndim == 3:
        mask_gt_np = mask_gt_np[..., 0]  # 保险措施
    binary_mask_gt = (mask_gt_np > 0).astype(np.uint8) * 255

    # 尺寸检查（严格要求与原图一致）
    h, w = original_image_bgr.shape[:2]
    if binary_mask_pred.shape != (h, w):
        raise ValueError(f"概率图尺寸不匹配: {binary_mask_pred.shape} != ({h}, {w})")
    if binary_mask_gt.shape != (h, w):
        raise ValueError(f"掩码尺寸不匹配: {binary_mask_gt.shape} != ({h}, {w})")

    # 右侧：预测红色叠加
    img_right = original_image_bgr.copy()
    red_overlay = np.zeros_like(img_right)
    red_overlay[binary_mask_pred == 255] = [0, 0, 255]  # BGR 红色
    HEATMAP_ALPHA = 0.5
    img_right = cv2.addWeighted(
        red_overlay, HEATMAP_ALPHA, img_right, 1 - HEATMAP_ALPHA, 0
    )

    # 左侧：GT 黄色叠加
    img_left = original_image_bgr.copy()
    blue_overlay = np.zeros_like(img_left)
    blue_overlay[binary_mask_gt == 255] = [0, 255, 255]  # BGR 黄色
    img_left = cv2.addWeighted(
        blue_overlay, HEATMAP_ALPHA, img_left, 1 - HEATMAP_ALPHA, 0
    )

    # 拼接 A|B
    final_image = cv2.hconcat([img_left, img_right])

    # 计算 IoU 并添加文本
    iou = _calculate_iou_np(binary_mask_pred, binary_mask_gt)
    iou_text = f"IoU: {iou:.4f}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    font_color = (255, 255, 255)  # 白色
    font_thickness = 2

    text_size, _ = cv2.getTextSize(iou_text, font, font_scale, font_thickness)
    text_w, text_h = text_size
    img_h, img_w = final_image.shape[:2]
    text_x = img_w - text_w - 10
    text_y = img_h - 10
    cv2.rectangle(
        final_image,
        (text_x - 5, text_y - text_h - 5),
        (text_x + text_w + 5, text_y + 5),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        final_image,
        iou_text,
        (text_x, text_y),
        font,
        font_scale,
        font_color,
        font_thickness,
        cv2.LINE_AA,
    )

    basename = os.path.splitext(os.path.basename(file_name))[0]
    save_path = os.path.join(savedir, basename + "_report.png")
    if not os.path.isdir(savedir):
        os.makedirs(savedir, exist_ok=True)
    cv2.imwrite(save_path, final_image)


