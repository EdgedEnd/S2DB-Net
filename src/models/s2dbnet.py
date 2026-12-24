import torch
import torch.nn as nn
from mmseg.models import build_backbone
from models.backbones.vmamba import Backbone_VSSM
from models.backbones.mscan import MSCAN_local
from models.necks.neck_SVI import NeckSVI
from models.necks.neck_sate import NeckSate
from models.necks.neck_fusion import BaseFusionModule
from models.heads.head_fusionNet import MultiBranchDecoder

from models.processor.processor_SVI import ProcessorSVI



class S2DB_Net(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()

        # 这里的cfg实际上是配置文件中的model部分
        n_obj_classes = cfg['n_obj_classes']

        self.sate_input_dim = cfg['sate_backbone']['embed_dims']
        self.neck_output_dim = cfg['neck_output_dim']
        self.branch_output_dim = cfg['branch_output_dim']
        self.decoder_dim = cfg['decoder_dim']

        # 读入config
        self.svi_encoder_backbone_config = cfg['svi_backbone']
        self.svi_encoder_neck_config = cfg['svi_encoder_neck']
        self.svi_encoder_processer_config = cfg['svi_encoder_processer']
        

        self.sate_encoder_backbone_config = cfg['sate_backbone']

        self.device = device
        self.sate_size = cfg['sate_size']
        self.embed_dims = cfg['mem_feature_dim']

        # 街景分支使用VSSM

        self.svi_encoder_backbone = Backbone_VSSM(
            **self.svi_encoder_backbone_config
        )
        self.svi_encoder_neck = NeckSVI(
            **self.svi_encoder_neck_config
        )
        self.svi_encoder_processer = ProcessorSVI(
            **self.svi_encoder_processer_config
        )


        self.sate_neck = NeckSate(self.sate_input_dim,self.neck_output_dim, self.branch_output_dim)

        self.fusion_module = BaseFusionModule()


        # 卫星分支使用MSCAN
        sate_backbone = build_backbone(self.sate_encoder_backbone_config)
        sate_backbone.init_weights()
        self.sate_encoder_backbone = sate_backbone


        self.head = MultiBranchDecoder(self.embed_dims, n_obj_classes)

        

    def svi_extract_feature(self, svi_image):
        x = self.svi_encoder_backbone(svi_image)
        x = self.svi_encoder_neck(x)
        return self.svi_encoder_processer(x)

    def sate_extract_feature(self, sate_image):
        return self.sate_encoder_backbone(sate_image)

    def forward(self, svi_image, sate_image):
        svi_feature = self.svi_extract_feature(svi_image)
        sate_feature = self.sate_extract_feature(sate_image)
        sate_feature = self.sate_neck(sate_feature)
        fused_feature = self.fusion_module(sate_feature, svi_feature)

        observed_masks = torch.ones(
            (sate_image.size(0), self.sate_size, self.sate_size),
            dtype=torch.bool, device=fused_feature.device
        )

        if self.training:
            svi_seg_map, sate_seg_map, seg_map = self.head(fused_feature, sate_feature, svi_feature)
            return svi_seg_map, sate_seg_map, seg_map, observed_masks
        seg_map = self.head(fused_feature, sate_feature, svi_feature)
        return seg_map, observed_masks
