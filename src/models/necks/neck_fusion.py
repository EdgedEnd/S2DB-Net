import torch
import random
import torch.nn as nn
import torch.nn.functional as F

from mmengine.model import BaseModule
from models.utils.linear_mlp import LinearMLP


class BaseFusionModule(BaseModule):
    def __init__(self):
        super().__init__()



    def forward(self, sate_feature_map, svi_feature_map):
        fusion_feature_map = torch.cat([sate_feature_map, svi_feature_map],dim=1)


        return fusion_feature_map
