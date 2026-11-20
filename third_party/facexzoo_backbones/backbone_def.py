"""
@author: Jun Wang 
@date: 20201019 
@contact: jun21wangustc@gmail.com    
"""

import sys
import yaml
from facexzoo_backbones.ResNets import Resnet
from facexzoo_backbones.MobileFaceNets import MobileFaceNet
from facexzoo_backbones.LightCNN import LightCNN
from facexzoo_backbones.RepVGG import RepVGG, get_RepVGG_func_by_name
from facexzoo_backbones.Swin_Transformer import SwinTransformer

class BackboneFactory:
    """Factory to produce backbone according the backbone_conf.yaml.
    
    Attributes:
        backbone_type(str): which backbone will produce.
        backbone_param(dict):  parsed params and it's value. 
    """
    def __init__(self, backbone_type, backbone_conf_file):
        self.backbone_type = backbone_type
        with open(backbone_conf_file) as f:
            backbone_conf = yaml.load(f, Loader=yaml.FullLoader)
            self.backbone_param = backbone_conf[backbone_type]
        print('backbone param:')
        print(self.backbone_param)

    def get_backbone(self):
        if self.backbone_type == 'MobileFaceNet':
            feat_dim = self.backbone_param['feat_dim'] # dimension of the output features, e.g. 512.
            out_h = self.backbone_param['out_h'] # height of the feature map before the final features.
            out_w = self.backbone_param['out_w'] # width of the feature map before the final features.
            backbone = MobileFaceNet(feat_dim, out_h, out_w)
        elif self.backbone_type == 'ResNet':
            depth = self.backbone_param['depth'] # depth of the ResNet, e.g. 50, 100, 152.
            drop_ratio = self.backbone_param['drop_ratio'] # drop out ratio.
            net_mode = self.backbone_param['net_mode'] # 'ir' for improved by resnt, 'ir_se' for SE-ResNet.
            feat_dim = self.backbone_param['feat_dim'] # dimension of the output features, e.g. 512.
            out_h = self.backbone_param['out_h'] # height of the feature map before the final features.
            out_w = self.backbone_param['out_w'] # width of the feature map before the final features.
            backbone = Resnet(depth, drop_ratio, net_mode, feat_dim, out_h, out_w)
        elif self.backbone_type == 'LightCNN':
            depth = self.backbone_param['depth']
            out_h = self.backbone_param['out_h']
            out_w = self.backbone_param['out_w']
            feat_dim = self.backbone_param['feat_dim']            
            drop_ratio = self.backbone_param['dropout_ratio']
            backbone = LightCNN(depth, drop_ratio, out_h, out_w, feat_dim)
        elif self.backbone_type == 'RepVGG':
            blocks1 = self.backbone_param['blocks1']
            blocks2 = self.backbone_param['blocks2']
            blocks3 = self.backbone_param['blocks3']
            blocks4 = self.backbone_param['blocks4']
            width1 = self.backbone_param['width1']
            width2 = self.backbone_param['width2']
            width3 = self.backbone_param['width3']
            width4 = self.backbone_param['width4']
            out_h = self.backbone_param['out_h']
            out_w = self.backbone_param['out_w']
            feat_dim = self.backbone_param['feat_dim']
            # backbone = RepVGG([blocks1, blocks2, blocks3, blocks4],
            #                   [width1, width2, width3, width4],
            #                   feat_dim, out_h, out_w)
            type = self.backbone_param['type']
            backbone = get_RepVGG_func_by_name(type)()
        elif self.backbone_type == 'SwinTransformer':
            img_size = self.backbone_param['img_size']
            patch_size= self.backbone_param['patch_size']
            in_chans = self.backbone_param['in_chans']
            embed_dim = self.backbone_param['embed_dim']
            depths = self.backbone_param['depths']
            num_heads = self.backbone_param['num_heads']
            window_size = self.backbone_param['window_size']
            mlp_ratio = self.backbone_param['mlp_ratio']
            drop_rate = self.backbone_param['drop_rate']
            drop_path_rate = self.backbone_param['drop_path_rate']
            backbone = SwinTransformer(img_size=img_size,
                                       patch_size=patch_size,
                                       in_chans=in_chans,
                                       embed_dim=embed_dim,
                                       depths=depths,
                                       num_heads=num_heads,
                                       window_size=window_size,
                                       mlp_ratio=mlp_ratio,
                                       qkv_bias=True,
                                       qk_scale=None,
                                       drop_rate=drop_rate,
                                       drop_path_rate=drop_path_rate,
                                       ape=False,
                                       patch_norm=True,
                                       use_checkpoint=False)
        else:
            pass
        return backbone
