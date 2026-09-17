from .crack_head import CrackHead, dice_loss  # 确保导入原类
from .registry import register_head
import torch
from torch import nn

@register_head
class AgglomerationHead(CrackHead):
    """
    继承自 CrackHead，专门用于团聚物（Agglomeration）检测。
    所有损失 Key 和返回 Key 已更新。
    """
    def __init__(self, *args, **kwargs):
        # 1. 先调用父类的初始化
        super().__init__(*args, **kwargs)
        
        # 2. 【核心修改】覆盖父类的 GT 检查 Key
        # 这样 check_gt_keys 就会去检查数据里有没有 'agglomeration_gt'
        self.require_gt_keys = ['agglomeration_gt']
    @classmethod
    def from_config(cls, cfg):
        # 1. 映射配置：支持在 YAML 中使用 PROB_AGGLOMERATION_LOSS
        if 'PROB_AGGLOMERATION_LOSS' in cfg:
            cfg['PROB_CRACK_LOSS'] = cfg.pop('PROB_AGGLOMERATION_LOSS')
        
        # 2. 调用父类获取基础配置
        return super().from_config(cfg)

    def forward(self, features, data_dict=None):
        features_input = features['feature']
        
        if self.training:
            # 运行父类的网络前向
            prob_pred = self.forward_network(features_input)
            # 计算损失
            loss = self.get_loss_seg(data_dict, prob_pred, features_input.device)
            
            
            
            return loss
            
        with torch.no_grad():
            prob_pred = self.forward_network(features_input)
            # 【要求改名】推理结果 Key 修改
            return {'agglomeration_head': {'prob_pred': prob_pred}}

    def get_gt_flow_prob(self, data_dict, device):
        """
        【核心修改】从 data_dict 中提取团聚物的真值
        """
        # 这里的 x['agglomeration_gt'] 必须对应你 DatasetMapper 里的输出名字
        probs = [x['agglomeration_gt'] for x in data_dict]
        probs = torch.stack(probs).to(device)
        return probs

    def get_loss_seg(self, data_dict, prob_pred, device):
        # 检查是否有 'agglomeration_gt'
        if not self.check_gt_keys(data_dict):
            return {}
        
        # 这里会调用上面重写的 get_gt_flow_prob
        prob_lbl = self.get_gt_flow_prob(data_dict['listed_input'], device)
        mask = (prob_lbl > 0.5).to(device).float().squeeze(1)
        
        # 计算 Loss
        prob_loss = self.get_binary_loss(prob_pred, mask)
        
        # 返回新的 Loss Key
        return {'prob_agglomeration_loss': prob_loss}
@register_head
def get_flow_prob_head(cfg, *args, **kwargs):
    return AgglomerationHead(cfg, *args, **kwargs)