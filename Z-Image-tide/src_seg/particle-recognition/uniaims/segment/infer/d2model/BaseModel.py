import numpy as np
import torch
import torch.nn as nn
from .utils import dynamics, transforms, configurable, ImageList
from .build import build_backbone, build_size_model, build_model

def align_and_update_state_dicts(model_state_dict, ckpt_state_dict):
    model_keys = sorted(model_state_dict.keys())
    ckpt_keys = sorted(ckpt_state_dict.keys())
    result_dicts = {}
    matched_log = []
    unmatched_log = []
    unloaded_log = []
    for model_key in model_keys:
        model_weight = model_state_dict[model_key]
        if model_key in ckpt_keys:
            ckpt_weight = ckpt_state_dict[model_key]
            if model_weight.shape == ckpt_weight.shape:
                result_dicts[model_key] = ckpt_weight
                ckpt_keys.pop(ckpt_keys.index(model_key))
                matched_log.append("Loaded {}, Model Shape: {} <-> Ckpt Shape: {}".format(model_key, model_weight.shape, ckpt_weight.shape))
            else:
                unmatched_log.append("*UNMATCHED* {}, Model Shape: {} <-> Ckpt Shape: {}".format(model_key, model_weight.shape, ckpt_weight.shape))
        else:
            unloaded_log.append("*UNLOADED* {}, Model Shape: {}".format(model_key, model_weight.shape))

    return result_dicts

class BaseModel(nn.Module):
    def __init__(self, cfg):
        super(BaseModel, self).__init__()
        self.model = build_model(cfg)

        self.from_pretrained(cfg['MODEL']['WEIGHTS'])

    def forward(self, *inputs, **kwargs):
        outputs = self.model(*inputs, **kwargs)
        return outputs

    def infer(self, image):
        image = self.normalize_image(image)
        if image.ndim == 2:
            image = image[:, :, np.newaxis]
            image = image.repeat(3, axis=2)
        image = image.transpose(2, 0, 1)#[None, ...]
        out = self.model([{"image": torch.from_numpy(image)}])
        out = out[0]['instance_mask']
        return out

    def normalize_image(self, image):
        image = image.astype(float)
        if image.ndim == 2:
            image = transforms.normalize99(image, lower=1., upper=99.)
        elif image.ndim == 3:
            for i in range(image.shape[2]):
                image[:, :, i] = transforms.normalize99(image[:, :, i], lower=1., upper=99.)
        return image

    def save_pretrained(self, save_path):
        torch.save(self.model.state_dict(), save_path)

    def from_pretrained(self, load_dir):
        state_dict = torch.load(load_dir, map_location='cpu')
        if 'model' in state_dict:
            state_dict=state_dict['model']
        state_dict={k[6:]:v for k,v in state_dict.items() if k.startswith('model.')}

        state_dict = align_and_update_state_dicts(self.model.state_dict(), state_dict)
        self.model.load_state_dict(state_dict, strict=True)
        return self



class CellposeModel(nn.Module):
    """
    Main class for mask classification semantic segmentation architectures.
    """
    @configurable
    def __init__(
        self,
        *,
        backbone,
        size_model,
        size_divisibility: int,
        rgb_to_gray: bool,
        tile_size: int,
        tile_overlap: float,
        tile_batchsize: int,
        TTA: bool,
        flow_params: dict,
    ):
        super().__init__()
        self.backbone = backbone
        self.size_model = size_model
        self.size_divisibility = size_divisibility
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.tile_batchsize = tile_batchsize
        self.TTA = TTA
        self.rgb_to_gray = rgb_to_gray
        self.flow_params = {
            'RESAMPLE':True,
            'NITER':800,
            'CELLPROB_THRESHOLD':0.0,
            'FLOW_THRESHOLD':0.4,
            'INTERP':True,
            'MIN_SIZE':15,
            'INVERT_PROB':False,
        }
        self.flow_params.update(flow_params)

    @classmethod
    def from_config(cls, cfg):
        backbone = build_backbone(cfg)
        if "SIZE" in cfg['MODEL']:
            size_model = build_size_model(cfg)
        else:
            size_model = None
        rgb_to_gray = cfg['MODEL']['PREPARE_IMAGE']['RGB_TO_GRAY']
        size_divisibility = cfg['MODEL']['PREPARE_IMAGE']['SIZE_DIVISIBILITY']
        tile_size = cfg['MODEL']['TEST']['TILE_SIZE']
        tile_overlap = cfg['MODEL']['TEST']['TILE_OVERLAP']
        tile_batchsize = cfg['MODEL']['TEST']['TILE_BATCHSIZE']
        TTA = cfg['MODEL']['TEST']['TTA']
        if "FLOW_PARAMS" in cfg['MODEL']:
            flow_params = cfg['MODEL']['FLOW_PARAMS']
        else:
            flow_params = {}
        return {
            "backbone": backbone,
            "size_model":size_model,
            "size_divisibility":size_divisibility,
            "rgb_to_gray":rgb_to_gray,
            "tile_size":tile_size,
            "tile_overlap":tile_overlap,
            "tile_batchsize":tile_batchsize,
            "TTA":TTA,
            "flow_params":flow_params,
        }

    def prepare_image(self, data, togray=False):
        if togray:
            images = [d['image'].mean(dim=0, keepdim=True) for d in data]
            images = [d.repeat(2, 1, 1).to(self.device) for d in images]
        else:
            images = [d['image'].to(self.device) for d in data]
        images = ImageList.from_tensors(images, self.size_divisibility)
        return images


    def forward(self, batched_inputs, inference_task='seg'):
        data = batched_inputs if type(batched_inputs)==list else batched_inputs['SEMScenario']
        with torch.no_grad():
            if inference_task == 'seg':
                pass
            images = self.prepare_image(data, togray=self.rgb_to_gray)
            if self.size_model is not None:
                diameters = self.size_model(images, self)
            else:
                diameters = None

            masks, flows, probs = self.run_cp(images, diameters=diameters)
            return [{'instance_mask': mask, 'flow': flow, 'prob': prob} for mask, flow, prob in zip(masks, flows, probs)]

    def forward_backbone(self, x):
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).to(self.device)
        ret = self.backbone(x)
        return ret

    def run_cp(
        self,
        images,
        diameters=None,
        return_style=False,
    ):
        #images = [x["image"] for x in batched_inputs]
        resample = self.flow_params['RESAMPLE']
        niter = self.flow_params['NITER']
        cellprob_threshold = self.flow_params['CELLPROB_THRESHOLD']
        flow_threshold = self.flow_params['FLOW_THRESHOLD']
        interp = self.flow_params['INTERP']
        min_size = self.flow_params['MIN_SIZE']
        invert_prob = self.flow_params.get('INVERT_PROB', False)

        styles = []
        masks, p, flows, probs = [], [], [], []
        for idx, image in enumerate(images):
            if isinstance(image, torch.Tensor):
                image = image.cpu().numpy()

            # >>> rescale
            img = image
            image_shape = img.shape

            if diameters is not None:
                rescale = self.size_model.diam_mean / diameters[idx]
            else:
                rescale = 1.
            if image_shape[0] < 5:
                img = img.transpose(1, 2, 0)
            if rescale != 1.0:
                img = transforms.resize_image(img, rsz=rescale)

            # >>> pad
            if img.ndim == 3:
                # make image nchan x Ly x Lx for net
                img = np.transpose(img, (2, 0, 1))
                detranspose = (1, 2, 0)
            elif img.ndim == 2:
                img = img[np.newaxis, :, :]
                detranspose = (1, 2, 0)

            # pad image for net so Ly and Lx are divisible by 4
            img, ysub, xsub = transforms.pad_image_ND(img, div=32)
            #imgs, ysub, xsub = transforms.pad_image_ND(imgs, div=224)

            # slices from padding
            #         slc = [slice(0, self.nclasses) for n in range(imgs.ndim)] # changed from imgs.shape[n]+1 for first slice size
            slc = [slice(0, img.shape[n] + 1) for n in range(img.ndim)]
            slc[-3] = slice(0, 3)
            slc[-2] = slice(ysub[0], ysub[-1] + 1)
            slc[-1] = slice(xsub[0], xsub[-1] + 1)
            slc = tuple(slc)

            # >>> run_tiled
            # should be chan-first
            y, style = self.run_tiled(img)
            styles.append(style)
            if return_style:
                continue

            # >>> unpad
            y = y[slc]
            # transpose so channels axis is last again
            y = np.transpose(y, detranspose)

            # >>> unrescale
            if resample:
                # should be chan-last
                y = transforms.resize_image(y, image_shape[1], image_shape[2])
            y = np.transpose(y, (2, 0, 1))
            #results.append(y)
            resize = [image_shape[1], image_shape[2]] if (not resample and rescale != 1) else None
            cellprob_logit = -y[2, ...] if invert_prob else y[2, ...]
            # should be chan-first
            outputs = dynamics.resize_and_compute_masks(
                y[:2, ...],
                cellprob_logit,
                niter=niter,
                cellprob_threshold=cellprob_threshold,
                flow_threshold=flow_threshold,
                interp=interp,
                resize=resize,
                min_size=min_size,  # turn off for 3D stitching
                device=self.device)
            masks.append(outputs[0].squeeze())
            p.append(outputs[1])
            flows.append(y[:2, ...])
            probs.append(cellprob_logit)
        # masks = np.array(masks)
        # p = np.array(p)

        # masks, dP, cellprob, p = masks.squeeze(), dP.squeeze(), cellprob.squeeze(
        # ), p.squeeze()
        if return_style:
            return styles
        return masks, flows, probs

    def run_tiled(self, x):
        #nchan, Ly, Lx = x.shape
        bsize = self.tile_size
        augment = self.TTA
        tile_overlap = self.tile_overlap
        batch_size = self.tile_batchsize
        nout = self.backbone.nout
        IMG, ysub, xsub, Ly, Lx = transforms.make_tiles(x, bsize=bsize,
                                                        augment=augment,
                                                        tile_overlap=tile_overlap)
        ny, nx, nchan, ly, lx = IMG.shape
        IMG = np.reshape(IMG, (ny * nx, nchan, ly, lx))
        niter = int(np.ceil(IMG.shape[0] / batch_size))
        y = np.zeros((IMG.shape[0], nout, ly, lx))
        for k in range(niter):
            irange = slice(batch_size * k, min(IMG.shape[0],
                                               batch_size * k + batch_size))
            ret = self.forward_backbone(IMG[irange])
            y0, style = ret['feature'].cpu().numpy(), ret['style'].cpu().numpy()
            y[irange] = y0.reshape(irange.stop - irange.start, y0.shape[-3],
                                   y0.shape[-2], y0.shape[-1])
            assert np.isnan(y0).sum() == 0
            assert np.isnan(style).sum() == 0
            # check size models!
            if k == 0:
                styles = style.sum(axis=0)
            else:
                styles += style.sum(axis=0)
        styles /= IMG.shape[0]
        if augment:
            y = np.reshape(y, (ny, nx, nout, bsize, bsize))
            y = transforms.unaugment_tiles(y)
            y = np.reshape(y, (-1, nout, bsize, bsize))

        yf = transforms.average_tiles(y, ysub, xsub, Ly, Lx)
        yf = yf[:, :x.shape[1], :x.shape[2]]
        styles /= (styles**2).sum()**0.5
        return yf, styles

    @property
    def device(self):
        return next(self.parameters()).device

from .registry import register_model

@register_model('cellpose_model')
def get_cellpose_model(cfg, **kwargs):
    return CellposeModel(cfg)

######################


import torch.nn.functional as F
from .segment_anything.modeling import Sam
from .segment_anything.utils.transforms import ResizeLongestSide
from .segment_anything.build_sam import sam_model_registry

def build_sam_backbone(cfg):
    return sam_model_registry[cfg['MODEL']['BACKBONE']['NAME']](checkpoint=cfg['MODEL']['BACKBONE']['PRETRAINED'])

@register_model("cellpose_sam")
def get_cellpose_sam(cfg, **kwargs):
    return TrainableSAM(cfg)

# simple wrapper around SAM in order to keep things trainable
class TrainableSAM(nn.Module):
    """Wrapper to make the Segment Anything model trainable.

    Args:
        sam: The Segment Anything Model.
    """

    @configurable
    def __init__(
        self,
        *,
        backbone: Sam,
        size_model,
        size_divisibility: int,
        rgb_to_gray: bool,
        tile_size: int,
        tile_overlap: float,
        tile_batchsize: int,
        TTA: bool,
        flow_params: dict,
    ):
        super().__init__()
        self.size_model = size_model
        self.size_divisibility = size_divisibility
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.tile_batchsize = tile_batchsize
        self.TTA = TTA
        self.rgb_to_gray = rgb_to_gray
        self.flow_params = {
            'RESAMPLE':True, 
            'NITER':200,
            'CELLPROB_THRESHOLD':0.0,
            'FLOW_THRESHOLD':0.4,
            'INTERP':True,
            'MIN_SIZE':15,
            'INVERT_PROB':False,
        }
        self.flow_params.update(flow_params)

        self.sam = backbone
        # self.sam.image_encoder.img_size = tile_size
        # self.sam.prompt_encoder.input_image_size = (tile_size, tile_size)
        # self.sam.prompt_encoder.image_embedding_size=(tile_size//16, tile_size//16)
        self.transform = ResizeLongestSide(self.sam.image_encoder.img_size)

    @classmethod
    def from_config(cls, cfg):
        backbone = build_sam_backbone(cfg)
        if "SIZE" in cfg['MODEL']:
            size_model = build_size_model(cfg)
        else:
            size_model = None
        rgb_to_gray = cfg['MODEL']['PREPARE_IMAGE']['RGB_TO_GRAY']
        size_divisibility = cfg['MODEL']['PREPARE_IMAGE']['SIZE_DIVISIBILITY']
        tile_size = cfg['MODEL']['TEST']['TILE_SIZE']
        tile_overlap = cfg['MODEL']['TEST']['TILE_OVERLAP']  
        tile_batchsize = cfg['MODEL']['TEST']['TILE_BATCHSIZE']
        TTA = cfg['MODEL']['TEST']['TTA']
        if "FLOW_PARAMS" in cfg['MODEL']:
            flow_params = cfg['MODEL']['FLOW_PARAMS']
        else:
            flow_params = {}
        return {
            "backbone": backbone,
            "size_model":size_model,
            "size_divisibility":size_divisibility,
            "rgb_to_gray":rgb_to_gray,
            "tile_size":tile_size,
            "tile_overlap":tile_overlap,
            "tile_batchsize":tile_batchsize,
            "TTA":TTA,
            "flow_params":flow_params,
        }

    def prepare_image(self, data, togray=False):
        if togray:
            images = [d['image'].mean(dim=0, keepdim=True) for d in data]
            images = [d.repeat(2, 1, 1).to(self.device) for d in images]
        else:
            images = [d['image'].to(self.device) for d in data] 
        images = ImageList.from_tensors(images, self.size_divisibility)
        return images

    def image_embeddings_oft(self, batched_inputs):
        # Compute the input images.
        input_images, input_size = self.preprocess(
            torch.stack([x["image"] for x in batched_inputs], dim=0).to(self.sam.device, non_blocking=True)
        )
        # Update the input size for each input in the batch.
        for i in range(len(batched_inputs)):
            batched_inputs[i]["input_size"] = input_size
        # Compute the image embeddings.
        image_embeddings = self.sam.image_encoder(input_images)

        return image_embeddings, batched_inputs
    
    def forward(self, batched_inputs, inference_task='seg'):
        data = batched_inputs if type(batched_inputs)==list else batched_inputs['SEMScenario']
        with torch.no_grad():
            if inference_task == 'seg':
                pass
            images = self.prepare_image(data, togray=self.rgb_to_gray)
            
            # 提取prompts
            prompts = [d.get('prompt', None) for d in data] if isinstance(data, list) else None
            
            if self.size_model is not None:
                diameters = self.size_model(images, self)
            else:
                diameters = None
                
            # 传递prompts到run_cp
            masks, flows, probs = self.run_cp(images, diameters=diameters, prompts=prompts)
            return [{'instance_mask': mask, 'flow': flow, 'prob': prob} for mask, flow, prob in zip(masks, flows, probs)]

    def forward_backbone(self, x, data=None, image_embeddings=None):
        if not isinstance(x, torch.Tensor):
            x = torch.Tensor(x).to(self.device)
            
        if image_embeddings is None:
            curr_embeddings = self.sam.image_encoder(x)
        else:
            curr_embeddings = image_embeddings

        outputs = []
        for i, curr_embedding in enumerate(curr_embeddings):
            # 初始化点和框为None
            points = None
            boxes = None
            
            if data is not None and 'prompt' in data[i]:
                prompt = data[i]['prompt']
                
                # 处理点提示（第一个元素）
                if prompt[0] is not None:
                    points = (prompt[0][0].to(self.device), prompt[0][1].to(self.device))
                
                # 处理框提示（第二个元素）
                if len(prompt) > 1 and prompt[1] is not None:
                    # 获取框坐标，转换为适合SAM的格式
                    box_coords = prompt[1][0].to(self.device)
                    labels = prompt[1][1].to(self.device)
                    # SAM期望框格式为Nx4 tensor，每行是[x1,y1,x2,y2]
                    boxes = (box_coords, labels)
                    
                # 注：也可以支持第三个元素（如mask提示）如果需要
            
            # 将点和框提示输入到prompt_encoder
            sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
                points=points, 
                boxes=boxes, 
                masks=None
            )

            low_res_masks, iou_predictions = self.sam.mask_decoder(
                image_embeddings=curr_embedding.unsqueeze(0),
                image_pe=self.sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True
            )
            masks = F.interpolate(
                low_res_masks,
                (self.tile_size, self.tile_size),
                mode="bilinear",
                align_corners=False,
            )
            outputs.append(masks)
        outputs = torch.cat(outputs, dim=0)
        return outputs

    def run_cp(
        self, 
        images, 
        diameters=None,
        prompts=None,
    ):
        #images = [x["image"] for x in batched_inputs]
        resample = self.flow_params['RESAMPLE']
        niter = self.flow_params['NITER']
        cellprob_threshold = self.flow_params['CELLPROB_THRESHOLD']
        flow_threshold = self.flow_params['FLOW_THRESHOLD']
        interp = self.flow_params['INTERP']
        min_size = self.flow_params['MIN_SIZE']
        invert_prob = self.flow_params.get('INVERT_PROB', False)

        masks, p, flows, probs = [], [], [], []
        for idx, image in enumerate(images):
            if isinstance(image, torch.Tensor):
                image = image.cpu().numpy()

            # >>> rescale
            img = image
            image_shape = img.shape

            if diameters is not None:
                rescale = self.size_model.diam_mean / diameters[idx]
            else:
                rescale = 1.
            if image_shape[0] < 5:
                img = img.transpose(1, 2, 0)
            if rescale != 1.0:
                img = transforms.resize_image(img, rsz=rescale)

            # >>> pad
            if img.ndim == 3:
                # make image nchan x Ly x Lx for net
                img = np.transpose(img, (2, 0, 1))
                detranspose = (1, 2, 0)
            elif img.ndim == 2:
                img = img[np.newaxis, :, :]
                detranspose = (1, 2, 0)

            # pad image for net so Ly and Lx are divisible by 4
            img, ysub, xsub = transforms.pad_image_ND(img, div=32)
            #imgs, ysub, xsub = transforms.pad_image_ND(imgs, div=224)

            # slices from padding
            #         slc = [slice(0, self.nclasses) for n in range(imgs.ndim)] # changed from imgs.shape[n]+1 for first slice size
            slc = [slice(0, img.shape[n] + 1) for n in range(img.ndim)]
            slc[-3] = slice(0, 3)
            slc[-2] = slice(ysub[0], ysub[-1] + 1)
            slc[-1] = slice(xsub[0], xsub[-1] + 1)
            slc = tuple(slc)

            # >>> run_tiled
            # should be chan-first
            current_prompt = None
            if prompts is not None and idx < len(prompts):
                current_prompt = prompts[idx]
            y = self.run_tiled(img, prompt=current_prompt)

            # >>> unpad
            y = y[slc]
            # transpose so channels axis is last again
            y = np.transpose(y, detranspose)

            # >>> unrescale
            if resample:
                # should be chan-last
                y = transforms.resize_image(y, image_shape[1], image_shape[2])
            y = np.transpose(y, (2, 0, 1))
            #results.append(y)
            resize = [image_shape[1], image_shape[2]] if (not resample and rescale != 1) else None
            cellprob_logit = -y[2, ...] if invert_prob else y[2, ...]
            # should be chan-first
            outputs = dynamics.resize_and_compute_masks(
                y[:2, ...],
                cellprob_logit,
                niter=niter,
                cellprob_threshold=cellprob_threshold,
                flow_threshold=flow_threshold,
                interp=interp,
                resize=resize,
                min_size=min_size,  # turn off for 3D stitching
                device=self.device)
            masks.append(outputs[0].squeeze())
            p.append(outputs[1])
            flows.append(y[:2, ...])
            probs.append(cellprob_logit)
        # masks = np.array(masks)
        # p = np.array(p)

        # masks, dP, cellprob, p = masks.squeeze(), dP.squeeze(), cellprob.squeeze(
        # ), p.squeeze()
        return masks, flows, probs
    
    def run_tiled(self, x, prompt=None):
        bsize = self.tile_size
        augment = self.TTA
        tile_overlap = self.tile_overlap
        batch_size = self.tile_batchsize
        nout = 3
        IMG, ysub, xsub, Ly, Lx = transforms.make_tiles(x, bsize=bsize,
                                                        augment=augment,
                                                        tile_overlap=tile_overlap)
        ny, nx, nchan, ly, lx = IMG.shape
        IMG = np.reshape(IMG, (ny * nx, nchan, ly, lx))
        
        # 为每个tile准备数据，包括调整prompt坐标
        tile_data = []
        if prompt is not None:
            for y_idx in range(ny):
                for x_idx in range(nx):
                    # 计算当前tile在原始图像中的偏移
                    y_offset = ysub[y_idx]
                    x_offset = xsub[x_idx]
                    
                    # 创建每个tile的数据，调整prompt坐标
                    points_prompt = None
                    boxes_prompt = None
                    
                    # 处理点提示
                    if prompt[0] is not None:
                        points_prompt = self.adjust_point_prompt_for_tile(prompt[0], y_offset, x_offset, bsize)
                    
                    # 处理框提示（如果存在）
                    if len(prompt) > 1 and prompt[1] is not None:
                        boxes_prompt = self.adjust_box_prompt_for_tile(prompt[1], y_offset, x_offset, bsize)
                    
                    # 只有当有效的提示时才添加到tile数据
                    if points_prompt is not None or boxes_prompt is not None:
                        # 创建包含点和框的prompt列表
                        tile_prompt = [points_prompt, boxes_prompt]
                        tile_data.append({'prompt': tile_prompt})
                    else:
                        # 如果没有有效提示，则添加空的数据
                        tile_data.append({'prompt': [None, None]})
        
        niter = int(np.ceil(IMG.shape[0] / batch_size))
        y = np.zeros((IMG.shape[0], nout, ly, lx))
        
        for k in range(niter):
            irange = slice(batch_size * k, min(IMG.shape[0], batch_size * k + batch_size))
            
            # 为当前批次准备数据
            batch_data = None
            if tile_data:
                batch_data = tile_data[irange]
            
            # 传递数据到forward_backbone
            ret = self.forward_backbone(IMG[irange], data=batch_data)
            
            y0= ret.detach().cpu().numpy()
            y[irange] = y0.reshape(irange.stop - irange.start, y0.shape[-3],
                                   y0.shape[-2], y0.shape[-1])
            assert np.isnan(y0).sum() == 0 

        if augment:
            y = np.reshape(y, (ny, nx, nout, bsize, bsize))
            y = transforms.unaugment_tiles(y)
            y = np.reshape(y, (-1, nout, bsize, bsize))

        yf = transforms.average_tiles(y, ysub, xsub, Ly, Lx)
        yf = yf[:, :x.shape[1], :x.shape[2]]
        return yf

    @property
    def device(self):
        return next(self.parameters()).device

    def adjust_point_prompt_for_tile(self, prompt, y_offset, x_offset, tile_size):
        """
            prompt: 原始点prompt，格式为(坐标, 标签)
            y_offset: tile在y方向的偏移
            x_offset: tile在x方向的偏移
            tile_size: tile的大小
        """
        if prompt is None:
            return None
        
        coords, labels = prompt
        coords, labels = coords[0], labels[0]
        adjusted_coords = coords.clone() if isinstance(coords, torch.Tensor) else coords.copy()
        
        # 调整坐标以适应tile
        adjusted_coords[:, 0] = coords[:, 0] - x_offset[0]  # x
        adjusted_coords[:, 1] = coords[:, 1] - y_offset[0]  # y
        
        # 过滤掉超出tile范围的点
        mask = (adjusted_coords[:, 0] >= 0) & (adjusted_coords[:, 0] < tile_size) & \
               (adjusted_coords[:, 1] >= 0) & (adjusted_coords[:, 1] < tile_size)
        
        if mask.sum() == 0:
            # 如果没有点落在这个tile中，返回None
            return None
        
        return (adjusted_coords[None, mask], labels[None, mask])
        
    def adjust_box_prompt_for_tile(self, prompt, y_offset, x_offset, tile_size):
        """
            prompt: 原始框prompt，格式为(坐标, 标签)
            y_offset: tile在y方向的偏移
            x_offset: tile在x方向的偏移
            tile_size: tile的大小
        """
        if prompt is None:
            return None
        
        boxes, labels = prompt
        boxes, labels = boxes[0], labels[0]
        adjusted_boxes = boxes.clone() if isinstance(boxes, torch.Tensor) else boxes.copy()
        
        # 调整框坐标以适应tile
        # 假设框格式为 [x1, y1, x2, y2]
        adjusted_boxes[:, 0] = boxes[:, 0] - x_offset[0]  # x1
        adjusted_boxes[:, 1] = boxes[:, 1] - y_offset[0]  # y1
        adjusted_boxes[:, 2] = boxes[:, 2] - x_offset[0]  # x2
        adjusted_boxes[:, 3] = boxes[:, 3] - y_offset[0]  # y2
        
        # 判断框是否与tile相交
        intersects = (
            (adjusted_boxes[:, 0] < tile_size) &  # x1 < tile_size
            (adjusted_boxes[:, 2] > 0) &          # x2 > 0
            (adjusted_boxes[:, 1] < tile_size) &  # y1 < tile_size
            (adjusted_boxes[:, 3] > 0)            # y2 > 0
        )
        
        if not torch.any(intersects):
            # 如果没有框与tile相交，返回None
            return None
        
        # 裁剪框，确保它们在tile范围内
        adjusted_boxes[:, 0] = torch.clamp(adjusted_boxes[:, 0], 0, tile_size)  # x1
        adjusted_boxes[:, 1] = torch.clamp(adjusted_boxes[:, 1], 0, tile_size)  # y1
        adjusted_boxes[:, 2] = torch.clamp(adjusted_boxes[:, 2], 0, tile_size)  # x2
        adjusted_boxes[:, 3] = torch.clamp(adjusted_boxes[:, 3], 0, tile_size)  # y2
        
        # 过滤有效的框
        valid_boxes = (
            (adjusted_boxes[:, 2] - adjusted_boxes[:, 0] > 0) &  # 宽度 > 0
            (adjusted_boxes[:, 3] - adjusted_boxes[:, 1] > 0)    # 高度 > 0
        )
        
        mask = intersects & valid_boxes
        
        if torch.sum(mask) == 0:
            # 如果没有有效的框，返回None
            return None
        
        return (adjusted_boxes[None, mask], labels[None, mask])