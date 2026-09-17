from .registry import register_postprocessor
from ..utils.cellpose_tools import transforms
from ..utils import dynamics, dynamics_skl

@register_postprocessor
def get_flow2mask_postprocessor(config):
    return Flow2Mask_Postprocessor(config)
    
class Flow2Mask_Postprocessor:
    def __init__(self, config, **kwargs):
        # super(Flow2Mask_Postprocessor, self).__init__()
        self.config = config
        self.kwargs = kwargs
        self.flow_type = self.config.get('TYPE', 'cellpose')

    def __call__(self, input_dict, results_dict, device):
        filtered_dict = {}
        for key, value in results_dict.items():
            if key in self.config['PRECURSOR']:
                filtered_dict.update(value) 
        mask = self.run_flow2mask(filtered_dict['flow_pred'], filtered_dict['prob_pred'], input_dict['image'].shape[1:3], device)
        return {'flow2mask': {'instance_mask': mask}}
    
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
            device=device)
        mask = outputs[0].squeeze()
        p = outputs[1]

        return mask