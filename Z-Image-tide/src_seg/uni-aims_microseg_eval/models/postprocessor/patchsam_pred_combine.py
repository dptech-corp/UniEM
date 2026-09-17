import os
import cv2
import torch
import numpy as np
from skimage import morphology
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from .registry import register_postprocessor

def visualize_complete_prediction(input_dict, complete_pred_mask, save_path='./vis_complete_pred'):
    # visualize predictions of cellpose and SAM differently
    os.makedirs(save_path, exist_ok=True)

    img = input_dict['image']
    if torch.is_tensor(img):
        img_np = img.detach().cpu().permute(1, 2, 0).numpy()
    else:
        img_np = np.asarray(img)
    img_np = np.squeeze(img_np)
    if img_np.ndim == 2:
        img_np = np.stack([img_np] * 3, axis=-1)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img_np, cmap='gray' if img_np.shape[-1] == 1 else None)
    ax.axis('off')

    base_color = '#00FFFF'
    refined_color = '#FF00FF'
    object_list = np.unique(complete_pred_mask)
    object_list = np.sort(object_list[object_list != 0])

    for layer_idx, layer_mask in enumerate(complete_pred_mask):
        layer_object_list = np.unique(layer_mask)
        layer_object_list = layer_object_list[layer_object_list != 0]
        for obj_id in layer_object_list:
            binary_mask = layer_mask == obj_id
            binary_mask = (binary_mask > 0).astype(np.uint8)
            binary_mask = morphology.remove_small_holes(binary_mask.astype(bool), area_threshold=15).astype(np.uint8)
            if not binary_mask.any():
                continue
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            color = base_color if layer_idx == 0 else refined_color
            for contour in contours:
                contour = contour.squeeze()
                if contour.ndim != 2 or contour.size == 0:
                    continue
                # Fill with transparent color
                polygon = Polygon(contour, closed=True, facecolor=color, edgecolor=color, alpha=0.1, linewidth=1.5)
                ax.add_patch(polygon)
                # Draw contour outline
                ax.plot(np.append(contour[:, 0], contour[0, 0]),
                        np.append(contour[:, 1], contour[0, 1]), color=color, linewidth=1.5)

    plt.tight_layout()
    plt.savefig(f"{save_path}/{input_dict['file_name'].split('/')[-1]}")
    plt.close(fig)

@register_postprocessor
def get_patchsam_pred_combine_postprocessor(config):
    return PatchSAM_Pred_Combine_Postprocessor(config)

class PatchSAM_Pred_Combine_Postprocessor:
    def __init__(self, config, **kwargs):
        self.config = config
        self.kwargs = kwargs
        self.save_vis = self.config.get('SAVE_VIS', False)
        self.iou_threshold = self.config.get('IOU_THRESHOLD', 0.)

    def __call__(self, input_dict, results_dict, device):
        filtered_dict = {}
        for key, value in results_dict.items():
            if key in self.config['PRECURSOR']:
                filtered_dict.update(value)
        complete_pred_mask = self.get_complete_pred_mask(filtered_dict['stage1_mask'], filtered_dict['bbox_pred']) # np.ndarray of [c, h, w]
        if self.save_vis:
            visualize_complete_prediction(input_dict, complete_pred_mask)

        return {'patchsam_pred_combine': {'instance_mask': complete_pred_mask.transpose(1, 2, 0)}}

    def get_complete_pred_mask(self, pred_mask, pred_patch):
        mask_size = pred_mask.shape
        pred_mask = np.expand_dims(pred_mask, axis=0)
        for patch in pred_patch:
            if patch["iou"] < self.iou_threshold:
                continue
            object_id = patch["object_id"]
            pred_mask[pred_mask == object_id] = 0
            patch_mask = np.zeros((1, *mask_size), dtype=pred_mask.dtype)

            x1, y1, x2, y2 = patch["bbox"]
            patch_mask[:, y1:y2+1, x1:x2+1] = patch["mask"]
            pred_mask = np.concatenate([pred_mask, patch_mask], axis=0)
        return pred_mask