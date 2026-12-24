import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmengine.model import BaseModule, ModuleList, xavier_init
from mmengine.registry import MODELS



@MODELS.register_module()
class Sampling(BaseModule):
    """
    采样模块，用于在多视图变换中采样特征。
    
    Args:
        embed_dims (int): 嵌入维度大小。
        num_locations (int): 每个查询点的采样位置数。
    """

    def __init__(self, embed_dims=128, num_locations=5, **kwargs):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_levels = 1
        self.num_points = num_locations * num_locations
        self.num_locations = num_locations
        # 用于生成采样点的线性层
        self.sampling_points = nn.Linear(embed_dims, num_locations * 2)
        # 用于生成采样偏移的线性层
        self.sampling_offsets = nn.Linear(embed_dims, self.num_points * 2)
        # 用于投影价值的线性层
        self.value_proj = nn.Linear(embed_dims, embed_dims)
        self.init_weights()

    def init_weights(self):
        """
        初始化权重，使用xavier均匀分布初始化。
        """
        xavier_init(self.sampling_offsets, distribution='uniform', bias=0.)
        xavier_init(self.sampling_points, distribution='uniform', bias=0.)
        xavier_init(self.value_proj, distribution='uniform', bias=0.)

    @staticmethod
    def sampling(
        value,
        value_spatial_shapes,
        sampling_locations,
        bev_h,
        bev_w,
    ):
        """
        根据给定的采样位置从特征图中采样特征。
        
        Args:
            value (Tensor): 输入特征图。
            value_spatial_shapes (List[Tuple[int, int]]): 输入特征图的空间形状列表。
            sampling_locations (Tensor): 采样位置。
            bev_h (int): 俯视图的高度。
            bev_w (int): 俯视图的宽度。
        
        Returns:
            Tensor: 采样后的特征。
        """
        # 获取输入特征图的批量大小、通道数和嵌入维度
        bs, _, embed_dims = value.shape
        # 获取采样位置的维度信息
        _, _, _, num_points, _ = sampling_locations.shape
        # 将输入特征图根据其空间形状进行分割
        value_list = value.split([H_ * W_ for H_, W_ in value_spatial_shapes],
                                dim=1)
        # 将采样位置归一化到[-1, 1]区间，以适应grid_sample函数的要求
        sampling_grids = 2 * sampling_locations - 1
        # 初始化一个列表用于存储各个尺度下的采样特征
        sampling_value_list = []
        # 遍历每个尺度的特征图和采样位置
        for level, (H_, W_) in enumerate(value_spatial_shapes):
            # 对当前尺度的特征图进行维度转换和重塑
            value_l_ = value_list[level].transpose(1, 2).reshape(
                bs, embed_dims, H_, W_)
            # 获取当前尺度的采样位置
            sampling_grid_l_ = sampling_grids[:, :, level]
            # 使用grid_sample函数根据采样位置从特征图中采样
            sampling_value_l_ = F.grid_sample(value_l_,
                                            sampling_grid_l_,
                                            mode='bilinear',
                                            padding_mode='zeros',
                                            align_corners=False)
            # 将采样得到的特征添加到列表中
            sampling_value_list.append(sampling_value_l_)
        
        # 将所有尺度下的采样特征沿着新的维度堆叠并展平
        output = torch.stack(sampling_value_list, dim=-2).flatten(-2)
        
        # 对采样后的特征进行维度变换，以适应后续处理
        output = output.view(bs, embed_dims, -1, int(math.sqrt(num_points)),
                            int(math.sqrt(num_points)))
        output = output.view(bs, embed_dims, bev_h, bev_w,
                            int(math.sqrt(num_points)),
                            int(math.sqrt(num_points)))
        # 通过维度重排和重塑，将采样特征整合为最终的输出特征图
        output = output.permute(0, 1, 2, 4, 3,
                                5).reshape(bs, embed_dims,
                                        bev_h * int(math.sqrt(num_points)),
                                        bev_w * int(math.sqrt(num_points)))
        # 返回最终的采样特征图
        return output

    def forward(self, query, value, bev_pos, spatial_shapes, bev_h, bev_w,
                    **kwargs):
            """
            前向传播函数。
            
            Args:
                query (Tensor): 查询特征。
                value (Tensor): 输入特征图。
                bev_pos (Tensor): 俯视图的位置编码。
                spatial_shapes (List[Tuple[int, int]]): 输入特征图的空间形状列表。
                bev_h (int): 俯视图的高度。
                bev_w (int): 俯视图的宽度。
            
            Returns:
                Tensor: 采样后的特征。
            """
            # 获取查询特征和输入特征图的形状信息
            bs, num_query, _ = query.shape 
            _, num_value, bs, _ = value.shape  
            
            # 调整输入特征图的维度顺序并重塑，以便后续处理
            value = value.permute(2, 0, 1, 3).reshape(
                bs, num_value, self.embed_dims
            )  
            
            # 计算采样点的位置，并进行sigmoid激活和重塑
            reference_points = self.sampling_points(bev_pos).sigmoid().view(
                bs, num_query, self.num_locations,
                2)  
            
            # 对输入特征图进行线性变换，以匹配后续注意力机制的需求
            value = self.value_proj(value).view(
                bs, num_value,
                self.embed_dims) 
            
            # 计算采样偏移量，并进行适当的维度重塑
            sampling_offsets = self.sampling_offsets(query).view(
                bs, num_query, self.num_levels, self.num_points,
                2)  
            
            # 计算偏移量的归一化因子，以适应不同大小的输入特征图
            offset_normalizer = torch.stack(
                [spatial_shapes[..., 1], spatial_shapes[..., 0]],
                -1) 
            
            # 为后续的维度扩展做准备
            bs, num_query, num_locations, xy = reference_points.shape  
            
            # 扩展reference_points的维度，以便与sampling_offsets进行广播
            reference_points = reference_points[:, :, None,
                                                None, :, :]  
            
            # 对采样偏移量进行归一化
            sampling_offsets = sampling_offsets / \
                offset_normalizer[None, None, :, None, :] 
            
            # 重新调整采样偏移量的维度顺序和形状
            bs, num_query, num_levels, num_all_points, xy = sampling_offsets.shape  
            sampling_offsets = sampling_offsets.view(
                bs, num_query, num_levels, num_all_points // num_locations,
                num_locations, xy
            )  
            
            # 计算最终的采样位置
            sampling_locations = reference_points + sampling_offsets  
            
            # 获取重新调整后的维度信息，确保num_all_points等于num_points * num_locations
            bs, num_query, num_levels, num_points, num_locations, xy = sampling_locations.shape
            assert num_all_points == num_points * num_locations
            
            # 重新调整采样位置的形状，以便后续的采样操作
            sampling_locations = sampling_locations.view(
                bs, num_query, num_levels, num_all_points,
                xy)  
            
            # 执行特征采样并返回结果
            output = self.sampling(value, spatial_shapes, sampling_locations,
                                bev_h, bev_w)
            return output


@MODELS.register_module()
class MVTLayer(BaseModule):
    """
    多视图变换层，包含采样和视图空间注意力机制。
    """

    def __init__(self,
                 sampling_cfgs=None,
                 vssm_cfgs=None,
                 **kwargs):

        super().__init__()
        self.vssm = MODELS.build(vssm_cfgs)
        self.sampling = MODELS.build(sampling_cfgs)

    def forward(self,
                query,
                value=None,
                bev_pos=None,
                bev_h=None,
                bev_w=None,
                spatial_shapes=None,
                **kwargs):
        """
        前向传播函数。
        
        Args:
            query (Tensor): 查询特征。
            value (Tensor): 输入特征图。
            bev_pos (Tensor): 俯视图的位置编码。
            spatial_shapes (List[Tuple[int, int]]): 输入特征图的空间形状列表。
            bev_h (int): 俯视图的高度。
            bev_w (int): 俯视图的宽度。
        
        Returns:
            Tensor: 变换后的查询特征。
        """
        query = self.sampling(query, value, bev_pos, spatial_shapes, bev_h,
                              bev_w, **kwargs)
        query = self.vssm(query)
        return query


@MODELS.register_module()
class MambaViewTransformation(BaseModule):
    """
    Mamba多视图变换，包含多个MVTLayer。
    
    Args:
        num_layers (int): 层数。
        mvt_layers (List[Dict]): 每层的配置。
    """

    def __init__(self, num_layers, mvt_layers=None):
        """
        初始化函数，用于构建具有多个层次的模型。

        参数:
        - num_layers (int): 模型的层数。
        - mvt_layers (dict | list, optional): 多变量时间序列模型的层配置。
        可以是一个字典（表示所有层共享相同的配置），或者是一个层配置字典的列表。
        
        返回:
        无返回值，但会初始化模型的层数和具体的层配置。
        """
        super().__init__()

        # 检查mvt_layers类型，如果是字典，则表示所有层共享同一配置
        # 深拷贝此配置以避免层与层之间的干扰
        if isinstance(mvt_layers, dict):
            mvt_layers = [copy.deepcopy(mvt_layers) for _ in range(num_layers)]
        else:
            # 如果mvt_layers是列表，则确保其长度与num_layers匹配
            assert isinstance(mvt_layers, list) and \
                len(mvt_layers) == num_layers
        self.num_layers = num_layers
        self.layers = ModuleList()
        for i in range(num_layers):
            # 根据每层的配置构建模型并添加到layers列表中
            self.layers.append(MODELS.build(mvt_layers[i]))

    def forward(self,
                bev_query,
                value,
                bev_h=None,
                bev_w=None,
                bev_pos=None,
                spatial_shapes=None,
                level_start_index=None,
                **kwargs):
        """
        前向传播函数。
        
        Args:
            bev_query (Tensor): 俯视图查询特征。
            value (Tensor): 输入特征图。
            bev_pos (Tensor): 俯视图的位置编码。
            spatial_shapes (List[Tuple[int, int]]): 输入特征图的空间形状列表。
            bev_h (int): 俯视图的高度。
            bev_w (int): 俯视图的宽度。
        
        Returns:
            Tensor: 最终的俯视图特征。

        MVT_Layer
        ModuleList (4 x MVTLayer)
        ├── MVTLayer[0-3]: 
        │    ├── vssm:
        │    │    ├── patch_embed:
        │    │    │    ├── Conv2d (128 -> 128, kernel_size=(5, 5), stride=(5, 5))
        │    │    │    ├── Permute()
        │    │    │    ├── LayerNorm(128,)
        │    │    ├── layers:
        │    │    │    ├── VSSBlock[0-1]:
        │    │    │    │    ├── norm: LayerNorm(128,)
        │    │    │    │    ├── op:
        │    │    │    │    │    ├── in_proj: Linear(128 -> 256)
        │    │    │    │    │    ├── act: SiLU()
        │    │    │    │    │    ├── conv2d: Conv2d (128 -> 128, kernel_size=(3, 3))
        │    │    │    │    │    ├── out_proj: Linear(128 -> 128)
        │    │    │    │    │    ├── dropout: Identity()
        │    │    │    │    ├── drop_path: timm.DropPath(0.0 or 0.2)
        │    │    ├── downsample: Identity()
        │    ├── sampling:
        │    │    ├── sampling_points: Linear(128 -> 10)
        │    │    ├── sampling_offsets: Linear(128 -> 50)
        │    │    ├── value_proj: Linear(128 -> 128)

        """
        bev_query = bev_query.permute(
            1, 0, 2)
        bev_pos = bev_pos.permute(
            1, 0, 2)
        for layer in self.layers:
            output = layer(
                bev_query, 
                value,  
                bev_h=bev_h,
                bev_w=bev_w,
                bev_pos=bev_pos, 
                spatial_shapes=spatial_shapes,
                **kwargs)
            bev_query = output
        return output