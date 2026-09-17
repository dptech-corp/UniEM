import os
import logging

import torch
import torch.nn as nn
import albumentations as A

from .utils.model import align_and_update_state_dicts
from .utils.cellpose_tools import transforms
from .utils.image_list import ImageList
from .architectures import build_model
from .postprocessor import build_postprocessor
from .backbone.promptnucseg_sam import build_sam_vit_b as build_promptnucseg_vit_b # avoid using build_sam_vit_b to prevent confusion
import numpy as np

logger = logging.getLogger(__name__)

def build_base_model(cfg):
    model_cfg = cfg['MODEL']
    bmodel = MODELS[model_cfg['TYPE']]
    available_head_list = get_head_list(model_cfg)
    model = bmodel(cfg, build_model(model_cfg), build_postprocessor(model_cfg['POSTPROCESSOR'], available_head_list=available_head_list))
    return model

def get_head_list(model_cfg):
    if 'MULTIHEAD' in model_cfg:
        return model_cfg['MULTIHEAD']['NAME']
    elif 'HEAD' in model_cfg:
        return [model_cfg['HEAD']['NAME']]
    elif 'MULTIDECODER' in model_cfg:
        available_head_list = []
        for decoder_name in model_cfg['MULTIDECODER']['NAME']:
            decoder_cfg = model_cfg['MULTIDECODER'][decoder_name.upper()]
            available_head_list.extend(get_head_list(decoder_cfg))
        return available_head_list
    else:
        raise ValueError(f"No head list found in model config")

def percentile_normalize(x, low=1, high=99):
    # p_low = torch.quantile(x, low/100)
    # p_high = torch.quantile(x, high/100)
    # 防止分母为 0
    
    if x.numel() > 10000000:
        step = int(x.numel() / 1000000)
        x_calc = x.view(-1)[::step] # 只是为了算出 p_low 值
    else:
        x_calc = x
    p_low = torch.quantile(x_calc, low/100)
    p_high = torch.quantile(x_calc, high/100)
    if p_high - p_low < 1e-3:
        return x * 0
    return (x - p_low) / (p_high - p_low)

def channelwise_normalize(x, low=1, high=99):
    xx = x.clone()
    if xx.ndim == 3:
        for c in range(x.shape[0]):
            xx[c] = percentile_normalize(x[c], low, high)
    elif xx.ndim == 2:
        xx = percentile_normalize(x, low, high)
    else:
        raise ValueError(f"Input tensor must be 2D or 3D, but got {xx.ndim}D")
    return xx

class BaseModel(nn.Module):
    def __init__(self, cfg, module: nn.Module, postprocessor):
        super(BaseModel, self).__init__()
        self.cfg = cfg
        self.model = module
        self.postprocessor = postprocessor
        self.prepare_image_params = self.cfg['MODEL']['PREPARE_IMAGE']
        if cfg['MODEL'].get('WEIGHTS', None):
            logger.info(f"Loading weights from {cfg['MODEL']['WEIGHTS']}")
            self.from_pretrained(cfg['MODEL']['WEIGHTS'])

    @property
    def device(self):
        return next(self.model.parameters()).device
    
    def save_pretrained(self, save_path):
        torch.save(self.model.state_dict(), save_path)

    def from_pretrained(self, load_dir):
        state_dict = torch.load(load_dir, map_location='cpu')
        if 'model' in state_dict:
            state_dict=state_dict['model']
        state_dict={k[6:]:v for k,v in state_dict.items() if k.startswith('model.')}
        state_dict = align_and_update_state_dicts(self.model.state_dict(), state_dict)
        self.model.load_state_dict(state_dict, strict=False)
        return self

    def forward(self, inputs, **kwargs):
        if self.training:
            model_inputs = {'image': self.prepare_image(inputs), 'listed_input':inputs}
            outputs = self.model(model_inputs, **kwargs)
        else:
            with torch.no_grad():
                outputs = []
                for single_input in inputs:
                    single_result = self.model({'image': self.prepare_image([single_input]).tensor, 'listed_input':[single_input]}, **kwargs)
                    outputs.append(self.postprocessor(single_input, single_result, self.device))
        return outputs

    def prepare_image(self, data):
        if self.prepare_image_params.get('RGB_TO_GRAY', False):
            images = [d['image'].mean(dim=0, keepdim=True) for d in data]
            images = [d.repeat(2, 1, 1).to(self.device) for d in images]
        else:
            images = [d['image'].to(self.device) for d in data] 
            
        if self.prepare_image_params.get('NORMALIZE', False):
            lower = self.prepare_image_params['NORMALIZE'].get('LOWER', 1)
            upper = self.prepare_image_params['NORMALIZE'].get('UPPER', 99)
            images = [channelwise_normalize(d['image'].float().to(self.device), lower, upper) for d in data]
        images = ImageList.from_tensors(images, self.prepare_image_params.get('SIZE_DIVISIBILITY', 32))
        return images
    
    def get_all_pipeline_names(self):
        return self.postprocessor.get_all_pipeline_names()


class TileStitchModel(BaseModel):
    def __init__(self, cfg, module: nn.Module, postprocessor):
        super(TileStitchModel, self).__init__(cfg, module, postprocessor)
        self.tile_params = cfg['MODEL']['TILE_PARAMS']
    
    def forward(self, inputs, execute_pp_groups=[], **kwargs):
        model_inputs = None
        if isinstance(inputs, dict):
            # Training & Multi dataset
            outputs = {}
            for dataset_name, dataset_inputs in inputs.items():
                if self.training:
                    model_inputs = {'image': self.prepare_image(dataset_inputs).tensor, 'listed_input':dataset_inputs, 'gt_keys': dataset_inputs[0].keys()}
                    outputs.update(self.model(model_inputs, **kwargs))
                else:
                    raise ValueError(f"Inference mode not supported for multiple datasets")
            return outputs
        
        if self.training:
            # Training & one dataset
            model_inputs = {'image': self.prepare_image(inputs).tensor, 'listed_input':inputs}
            outputs = self.model(model_inputs, **kwargs)
            return outputs

        # Inference
        execute_head_name_list = self.postprocessor.get_heads_from_pp_groups(execute_pp_groups)
        with torch.no_grad():
            outputs = []
            for single_input in inputs:
                single_result = self.tile_evaluation({'image': self.prepare_image([single_input]).tensor, 'listed_input':[single_input]}, execute_head_name_list, **kwargs)[0]
                outputs.append(self.postprocessor(single_input, single_result, self.device, execute_pp_groups=execute_pp_groups))
        return outputs

    def tile_evaluation(self, inputs, execute_head_name_list, **kwargs):
        images = inputs['image']
        outputs = []
        for image in images:
            if isinstance(image, torch.Tensor):
                image = image.cpu().numpy()
            img = image
            if img.ndim == 3:
                pass
                #img = np.transpose(img, (2, 0, 1))
            elif img.ndim == 2:
                img = img[np.newaxis, :, :]
            img, ysub, xsub = transforms.pad_image_ND(img, div=32)
            IMG, ysub_t, xsub_t, Ly, Lx = transforms.make_tiles(
                img,
                bsize=self.tile_params['TILE_SIZE'],
                augment=self.tile_params['TTA'],
                tile_overlap=self.tile_params['TILE_OVERLAP']
            )
            ny, nx, nchan, ly, lx = IMG.shape
            IMG = np.reshape(IMG, (ny * nx, nchan, ly, lx))
            niter = int(np.ceil(IMG.shape[0] / self.tile_params['TILE_BATCHSIZE']))
            y = {}
            for k in range(niter):
                irange = slice(self.tile_params['TILE_BATCHSIZE'] * k, min(IMG.shape[0], self.tile_params['TILE_BATCHSIZE'] * k + self.tile_params['TILE_BATCHSIZE']))
                img_batch = torch.from_numpy(IMG[irange]).to(self.device)
                # Multi-head inference
                y_batch = self.model({'image': img_batch}, execute_head_name_list=execute_head_name_list, **kwargs)
                # y_batch is a dict
                for head, results in y_batch.items():
                    for res_name, res in results.items():
                        if head not in y:
                            y[head] = {}
                        if res_name not in y[head]:
                            y[head][res_name] = []
                        y[head][res_name].append(res.cpu().numpy())
            
            for head, results in y.items():
                for res_name, res in results.items():
                    yt = np.concatenate(res, axis=0)
                    if self.tile_params['TTA']:
                        yt = np.reshape(yt, (ny, nx, *yt.shape[1:]))
                        yt = transforms.unaugment_tiles(yt, is_directive=res_name in self.tile_params['TTA_DIRECTIVE'])
                        yt = np.reshape(yt, (-1, *yt.shape[2:]))
                    yf = transforms.average_tiles(yt, ysub_t, xsub_t, Ly, Lx)
                    yf = yf[:, :img.shape[1], :img.shape[2]]
                    yf = yf[:, ysub[0]:ysub[-1] + 1, xsub[0]:xsub[-1] + 1]
                    y[head][res_name] = yf
            outputs.append(y)
        return outputs


class TileStitch2StageModel(TileStitchModel):
    def __init__(self, cfg, module: nn.Module, postprocessor):
        super(TileStitch2StageModel, self).__init__(cfg, module, postprocessor)
        self.cfg = cfg
        self.model = module
        self.postprocessor = postprocessor
        self.prepare_image_params = cfg['MODEL']['PREPARE_IMAGE']
        self.tile_params = cfg['MODEL']['TILE_PARAMS']

        # Build model and postprocessor for stage 2 separately, only used for inference
        model_stage2_cfg = cfg['MODEL']['STAGE2_MODEL']
        self.model_stage2 = build_promptnucseg_vit_b(model_stage2_cfg)
        model_stage2_weights = model_stage2_cfg.get('WEIGHTS', None)
        if model_stage2_weights is not None:
            model_stage2_weights = torch.load(model_stage2_weights)['model']
            self.model_stage2.load_state_dict(model_stage2_weights)
            # Set to eval mode and fix params as it's only for inference
            self.model_stage2.eval()
            for param in self.model_stage2.parameters():
                param.requires_grad = False
        else:
            logger.warning("Stage 2 model weights not provided. It will be randomly initialized. The inference performance will be affected.")

        # Define transform for stage 2 inference, no augmentation
        self.transform_stage2 = A.Compose([
            A.Resize(256, 256),
            A.ToTensorV2()
        ], keypoint_params=A.KeypointParams(format='yx')) # assuming already normalized when creating lmdb

        self.postprocessor_stage2 = build_postprocessor(model_stage2_cfg['STAGE2_POSTPROCESSOR'], available_head_list=[model_stage2_cfg.SEGMENTOR.TYPE])

    def prepare_data(self, data):
        if self.prepare_image_params.get('NORMALIZE', False):
            lower = self.prepare_image_params['NORMALIZE'].get('LOWER', 1)
            upper = self.prepare_image_params['NORMALIZE'].get('UPPER', 99)
            data = channelwise_normalize(data.float(), lower, upper)
        return data

    def forward(self, inputs, execute_pp_groups=[], **kwargs):
        stage1_outputs = super(TileStitch2StageModel, self).forward(inputs, execute_pp_groups=execute_pp_groups, **kwargs)
        if self.training:
            return stage1_outputs
        else: # run stage 2 only when inferencing
            outputs = []
            for stage1_single_output, single_input in zip(stage1_outputs, inputs):
                stage1_mask = stage1_single_output['instance_mask']
                bboxes = stage1_single_output['bboxes']
                input_image = single_input['image']

                cropped_patches = []
                for bbox_dict in bboxes:
                    min_x, min_y, max_x, max_y = bbox_dict['bbox']
                    overlap_points = bbox_dict['overlap_points']
                    if len(overlap_points) > 0:
                        prompt_point = overlap_points[np.random.randint(len(overlap_points))]
                    else:
                        prompt_point = ((min_y + max_y) // 2, (min_x + max_x) // 2) # Use the center of the bbox as the prompt_point
                    # Crop using slicing; add 1 to max indices to include the endpoint
                    patch = input_image[:, min_y:max_y+1, min_x:max_x+1]
                    cropped_patches.append({
                        "object_id": bbox_dict["object_id"],
                        "patch": patch,
                        "prompt_point": (prompt_point[0] - min_y, prompt_point[1] - min_x),
                        "bbox": bbox_dict['bbox']
                    })

                predictions = []
                with torch.no_grad():
                    for patch_dict in cropped_patches:
                        patch_np = self.prepare_data(patch_dict['patch']).detach().cpu().permute(1, 2, 0).numpy() # normalize

                        transformed = self.transform_stage2(image=patch_np, keypoints=[patch_dict['prompt_point']])
                        transformed_image = transformed['image'].unsqueeze(0).to(self.device)
                        keypoints = transformed['keypoints']
                        y, x = keypoints[0]
                        prompt_points = torch.tensor([[[x, y]]], dtype=torch.float32, device=self.device)
                        prompt_labels = torch.ones(prompt_points.shape[:2])
                        stage2_outputs = self.model_stage2(
                            transformed_image,
                            prompt_points=prompt_points,
                            prompt_labels=prompt_labels,
                            cell_nums=torch.ones((1,), dtype=torch.int64, device=self.device)
                        )
                        original_h, original_w = patch_dict["patch"].shape[1:]
                        resized_mask = nn.functional.interpolate(
                            stage2_outputs.get("pred_masks").unsqueeze(1),
                            size=(original_h, original_w),
                            mode='bilinear',
                            align_corners=False
                        ).squeeze(1)
                        predictions.append({
                            "object_id": patch_dict["object_id"],
                            "mask": ((nn.functional.sigmoid(resized_mask) > 0.5).int() * patch_dict["object_id"]).cpu().numpy(),
                            "iou": stage2_outputs.get("pred_ious"),
                            "bbox": patch_dict["bbox"]
                        })

                outputs.append(self.postprocessor_stage2(single_input,
                                                         {self.cfg['MODEL']['STAGE2_MODEL']['SEGMENTOR']['TYPE']:
                                                             {'stage1_mask': stage1_mask,
                                                              'bbox_pred': predictions}},
                                                         self.device))
                return outputs

MODELS = {
    'BaseModel': BaseModel,
    'TileStitchModel': TileStitchModel,
    'TileStitch2StageModel': TileStitch2StageModel
}
