import numpy as np
from skimage import morphology, measure
from .registry import register_postprocessor
from ..utils.cellpose_tools import transforms
from ..utils import dynamics, dynamics_skl

@register_postprocessor
def get_patchsam_flow2bbox_postprocessor(config):
    return PatchSAM_Flow2BBox_Postprocessor(config)

class PatchSAM_Flow2BBox_Postprocessor:
    def __init__(self, config, **kwargs):
        self.config = config
        self.kwargs = kwargs
        self.flow_type = self.config.get('TYPE', 'cellpose')
        radius = self.config.get('DILATE_KERNEL_RADIUS', 5)
        self.disk = morphology.disk(radius)

    def __call__(self, input_dict, results_dict, device):
        filtered_dict = {}
        for key, value in results_dict.items():
            if key in self.config['PRECURSOR']:
                filtered_dict.update(value)
        mask, p, inds = self.run_flow2mask(filtered_dict['flow_pred'], filtered_dict['prob_pred'], input_dict['image'].shape[1:3], device)
        bboxes = self.get_bbox(filtered_dict['overlap_pred'], mask, p, inds)
        return {'patchsam_flow2bbox': {'instance_mask': mask, 'bboxes': bboxes}}

    def run_flow2mask(self, flow_pred, prob_pred, image_shape, device):
        resample = self.config['RESAMPLE']
        niter = self.config['NITER']
        cellprob_threshold = self.config['CELLPROB_THRESHOLD']
        flow_threshold = self.config['FLOW_THRESHOLD']
        interp = self.config['INTERP']
        min_size = self.config['MIN_SIZE']

        flow = flow_pred
        prob = prob_pred
        if resample:
            # should be chan-last
            flow = transforms.resize_image(flow.transpose(1, 2, 0), image_shape[-2], image_shape[-1])
            prob = transforms.resize_image(prob.transpose(1, 2, 0), image_shape[-2], image_shape[-1])
            flow = flow.transpose(2, 0, 1)
            #prob = prob.transpose(2, 0, 1)
            #print(flow.shape, prob.shape, image_shape)
        resize = [image_shape[-2], image_shape[-1]] if (not resample) else None

        if self.flow_type == "cellpose":
            resize_and_compute_masks = dynamics.resize_and_compute_masks
        elif self.flow_type == "skeleton":
            resize_and_compute_masks = dynamics_skl.resize_and_compute_masks
        else:
            raise ValueError(f"Invalid flow type: {self.flow_type}")

        # should be chan-first
        outputs = resize_and_compute_masks(
            flow,
            prob,
            niter=niter,
            cellprob_threshold=cellprob_threshold,
            flow_threshold=flow_threshold,
            interp=interp,
            resize=resize,
            min_size=min_size,  # turn off for 3D stitching
            device=device,
            return_inds=True)
        mask = outputs[0].squeeze()
        p = outputs[1]
        inds = outputs[2]

        return mask, p, inds

    def get_bbox(self, overlap_pred, pred_mask, p, inds):
        if inds is None:
            return []

        min_size = self.config['MIN_SIZE']
        img_h, img_w = pred_mask.shape
        # process p and inds to get points after path integral
        final_y = p[0][inds[:, 0], inds[:, 1]]
        final_x = p[1][inds[:, 0], inds[:, 1]]
        final_y_px = np.clip(np.round(final_y).astype(int), 0, img_h - 1)
        final_x_px = np.clip(np.round(final_x).astype(int), 0, img_w - 1)
        final_point_set = set(zip(final_y_px.tolist(), final_x_px.tolist()))

        non_overlap_region, overlap_region = overlap_pred[0], overlap_pred[1]
        overlap_mask = (1 / (1 + np.exp(-overlap_region))) > 0.5

        overlap_mask = morphology.remove_small_holes(overlap_mask, area_threshold=min_size)
        overlap_mask = morphology.remove_small_objects(overlap_mask, min_size=min_size)

        overlap_connected = measure.label(overlap_mask, connectivity=2)  # connectivity=2 is 8-connected
        # get ids for overlap regions
        overlap_list = np.unique(overlap_connected)
        overlap_list = overlap_list[overlap_list != 0]
        uncertain_objects = []
        for overlap_id in overlap_list:
            id_mask = overlap_connected == overlap_id
            dilated_id_mask = morphology.dilation(id_mask, footprint=self.disk)

            uncertain_object_ids = np.unique(pred_mask[dilated_id_mask & (pred_mask > 0)])
            uncertain_object_ids = uncertain_object_ids[uncertain_object_ids != 0]

            uncertain_objects.extend(uncertain_object_ids)
        uncertain_objects = sorted(set(uncertain_objects))

        # For each id in uncertain_objects, get its bbox from pred_mask, extend it to 150% and return the new bbox (handle boundaries)
        bboxes = []
        for obj_id in uncertain_objects:
            ys, xs = np.where(pred_mask == obj_id)
            if len(xs) == 0 or len(ys) == 0:
                continue  # skip empty
            obj_point_set = set(zip(ys.tolist(), xs.tolist()))
            overlap_points = sorted(obj_point_set & final_point_set)
            min_y, max_y = ys.min(), ys.max()
            min_x, max_x = xs.min(), xs.max()

            # current bbox
            cx = (min_x + max_x) / 2
            cy = (min_y + max_y) / 2
            width = (max_x - min_x + 1) * 1.5
            height = (max_y - min_y + 1) * 1.5
            # Calculate new extended coordinates
            new_min_x = int(round(cx - width / 2))
            new_max_x = int(round(cx + width / 2))
            new_min_y = int(round(cy - height / 2))
            new_max_y = int(round(cy + height / 2))
            # Clamp to image boundaries
            new_min_x = max(0, new_min_x)
            new_max_x = min(img_w - 1, new_max_x)
            new_min_y = max(0, new_min_y)
            new_max_y = min(img_h - 1, new_max_y)
            # Format: (min_x, min_y, max_x, max_y)
            bboxes.append({
                "object_id": int(obj_id),
                "bbox": (new_min_x, new_min_y, new_max_x, new_max_y),
                "overlap_points": [(int(y), int(x)) for y, x in overlap_points]
            })
        return bboxes