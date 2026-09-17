import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

from .registry import register_backbone
from .segment_anything.build_sam import sam_model_registry
from ..neck import build_neck
from loguru import logger

def build_sam_backbone(sam_cfg):
    return sam_model_registry[sam_cfg['NAME']](checkpoint=sam_cfg['WEIGHTS'])

@register_backbone
def get_vit_sam(cfg):
    sam_cfg = cfg['SAM_MODEL']
    sam = build_sam_backbone(sam_cfg)
    neck_cfg = sam_cfg.get('NECK', None)
    rdrop = sam_cfg.get('RDROP', 0)
    image_size = sam_cfg['IMAGE_SIZE']
    patch_size = sam_cfg['PATCH_SIZE']
    return TrainableSAM(cfg, sam, neck_cfg, image_size, patch_size, rdrop)

# simple wrapper around SAM in order to keep things trainable
class TrainableSAM(nn.Module):
    def __init__(
        self,
        cfg,
        sam,
        neck_cfg,
        image_size,
        patch_size,
        rdrop,
    ):
        super().__init__()
        self.cfg = cfg
        self.image_encoder = sam.image_encoder
        self.prompt_encoder = None
        self.mask_decoder = None
        self.postprocess_masks = None
        self.neck_cfg = neck_cfg
        if self.neck_cfg is not None and self.neck_cfg['NAME'] and self.neck_cfg['NAME'] != 'maskdecoder':
            self.neck_cfg['IN_CHANNELS'] = self.image_encoder.out_chans
            self.neck_cfg['NOUT'] = 3
            self.neck_cfg['IMG_SIZE'] = image_size
            self.neck_cfg['PATCH_SIZE'] = patch_size
            self.neck_cfg['HIDDEN_DIM'] = self.image_encoder.out_chans
            self.neck = build_neck(self.neck_cfg)
            self.backbone_type = 'encoder-decoder'
        elif self.neck_cfg is not None and self.neck_cfg['NAME'] and self.neck_cfg['NAME'] == 'maskdecoder':
            logger.warning("Using default mask_decoder")
            self.prompt_encoder = sam.prompt_encoder
            self.mask_decoder = sam.mask_decoder
            self.postprocess_masks = sam.postprocess_masks
            self.neck = None
            self.neck_cfg = {}
            self.neck_cfg['NOUT'] = 3
            self.backbone_type = 'encoder-decoder'
        else:
            logger.warning("No neck config found for SAM model, using encoder only")
            self.neck = None
            self.neck_cfg = {}
            self.neck_cfg['IMG_SIZE'] = image_size
            self.neck_cfg['PATCH_SIZE'] = patch_size
            self.neck_cfg['HIDDEN_DIM'] = self.image_encoder.out_chans
            self.neck_cfg['IN_CHANNELS'] = self.image_encoder.out_chans # for last hidden dim
            self.neck_cfg['NOUT'] = self.image_encoder.out_chans
            self.backbone_type = 'encoder-only'
            
        self.nout = 3
        self.image_size = image_size
        ps = self.patch_size = patch_size

        w = self.image_encoder.patch_embed.proj.weight.detach()
        nchan = w.shape[0]
        self.image_encoder.patch_embed.proj = nn.Conv2d(3, nchan, stride=ps, kernel_size=ps)
        self.image_encoder.patch_embed.proj.weight.data = w[:,:,::16//ps,::16//ps]
        self.rdrop = rdrop

        # adjust position embeddings for new bsize and new token size
        ds = (1024 // 16) // (self.image_size // self.patch_size)
        self.image_encoder.pos_embed = nn.Parameter(self.image_encoder.pos_embed[:,::ds,::ds], requires_grad=True)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, images):
        features, hidden_states = self.forward_sam(images)
        B, C, H, W = features.shape
        if self.backbone_type == 'encoder-only':
            return {'orgnized_feature':features, 'hidden_states': hidden_states}
        return {"feature": features}

    def forward_encoder(self, x):
        hidden_ = []
        if self.training and self.rdrop > 0:
            x = self.image_encoder.patch_embed(x)
            
            if self.image_encoder.pos_embed is not None:
                x = x + self.image_encoder.pos_embed
            nlay = len(self.image_encoder.blocks)
            rdrop = (torch.rand((len(x), nlay), device=x.device) < torch.linspace(0, self.rdrop, nlay, device=x.device)).to(x.dtype)
            for i, blk in enumerate(self.image_encoder.blocks):            
                mask = rdrop[:, i].unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                x = x * mask + blk(x) * (1 - mask)
                hidden_.append(x)
        else:
            x = self.image_encoder.patch_embed(x)
            if self.image_encoder.pos_embed is not None:
                x = x + self.image_encoder.pos_embed
            for i, blk in enumerate(self.image_encoder.blocks):            
                x = x + blk(x)
                hidden_.append(x)
        

        x = self.image_encoder.neck(x.permute(0, 3, 1, 2))
        hidden_.append(x)
        
        hidden_states = []
        for h in hidden_:
            B, C, H, W = x.shape
            flat_features = x.view(B, C, -1).transpose(1, 2)
            padding_features = F.pad(flat_features, (0, 0, 1, 4))
            hidden_states.append(padding_features)

        return x, hidden_states

    def forward_sam(self, x, data=None, image_embeddings=None, use_interpolation_upsampling=True):
        if not isinstance(x, torch.Tensor):
            x = torch.Tensor(x).to(self.device)
            
        if image_embeddings is None:
            curr_embeddings, hidden_states = self.forward_encoder(x)
        else:
            curr_embeddings, hidden_states = image_embeddings, None

        if self.backbone_type == 'encoder-only':
            return curr_embeddings, hidden_states

        outputs = []
        for i, curr_embedding in enumerate(curr_embeddings):
            # 初始化点和框为None
            points = None
            boxes = None
            
            # if data is not None and 'prompt' in data[i]:
            #     prompt = data[i]['prompt']
                
            #     # 处理点提示（第一个元素）
            #     if prompt[0] is not None:
            #         points = (prompt[0][0].to(self.device), prompt[0][1].to(self.device))
                
            #     # 处理框提示（第二个元素）
            #     if len(prompt) > 1 and prompt[1] is not None:
            #         # 获取框坐标，转换为适合SAM的格式
            #         box_coords = prompt[1][0].to(self.device)
            #         labels = prompt[1][1].to(self.device)
            #         # SAM期望框格式为Nx4 tensor，每行是[x1,y1,x2,y2]
            #         boxes = (box_coords, labels)
                    
            if self.neck is not None:
                # predictions = self.neck({"orgnized_feature": curr_embedding})
                current_hidden_states = [h[i].unsqueeze(0) for h in hidden_states]
                
                # 1. 传入时加维度 (unsqueeze)
                neck_output = self.neck({
                    "orgnized_feature": curr_embedding.unsqueeze(0),
                    "hidden_states": current_hidden_states
                })
                
                # 2. 【关键】输出后把这个多余的维度去掉 (squeeze)
                # 从 (1, C, H, W) 变回 (C, H, W)，这样后面的 stack 才会变成正常的 (B, C, H, W)
                predictions = neck_output.squeeze(0)
                
            else:
                sparse_embeddings, dense_embeddings = self.prompt_encoder(
                    points=points, 
                    boxes=boxes, 
                    masks=None
                )

                low_res_predictions, _ = self.mask_decoder(
                    image_embeddings=curr_embedding.unsqueeze(0),
                    image_pe=self.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    multimask_output=True
                )
                predictions = self.postprocess_masks(
                    low_res_predictions,
                    input_size=(self.image_size, self.image_size),
                    original_size=(self.image_size, self.image_size)
                ).squeeze(0)
            outputs.append(predictions)
        outputs = torch.stack(outputs, dim=0)
        return outputs, None
