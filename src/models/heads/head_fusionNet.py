import torch.nn as nn

class Decoder(nn.Module):
    def __init__(self, feat_dim, n_obj_classes):
        super(Decoder, self).__init__()

        self.layer = nn.Sequential(
                                   # 街景和卫星分支各输出 128 个通道，沿通道维度拼接后共 256 个通道。
                                   nn.Conv2d(256, 128, kernel_size=7, stride=1, padding=3, bias=False),
                                   nn.BatchNorm2d(128),
                                   nn.ReLU(inplace=True),
                                   nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1, bias=False),
                                   nn.BatchNorm2d(64),
                                   nn.ReLU(inplace=True),
                                   nn.Conv2d(64, 48, kernel_size=3, stride=1, padding=1, bias=False),
                                   nn.BatchNorm2d(48),
                                   nn.ReLU(inplace=True),
                                   )

        self.obj_layer = nn.Sequential(nn.Conv2d(48, 48, kernel_size=3, stride=1, padding=1, bias=False),
                                       nn.BatchNorm2d(48),
                                       nn.ReLU(inplace=True),
                                       nn.Conv2d(48, n_obj_classes,
                                                 kernel_size=1, stride=1,
                                                 padding=0, bias=True),
                                       )

    def forward(self, memory):
        l1 = self.layer(memory)
        out_obj = self.obj_layer(l1)
        return out_obj

class support_Decoder(nn.Module):
    def __init__(self, n_obj_classes):
        super(support_Decoder, self).__init__()

        self.layer = nn.Sequential(
                                   nn.Conv2d(128, 64, kernel_size=5, stride=1, padding=2, bias=False),
                                   nn.BatchNorm2d(64),
                                   nn.ReLU(inplace=True),
                                   nn.Conv2d(64, 48, kernel_size=3, stride=1, padding=1, bias=False),
                                   nn.BatchNorm2d(48),
                                   nn.ReLU(inplace=True),
                                   )

        self.obj_layer = nn.Sequential(nn.Conv2d(48, 24, kernel_size=3, stride=1, padding=1, bias=False),
                                       nn.BatchNorm2d(24),
                                       nn.ReLU(inplace=True),
                                       nn.Conv2d(24, n_obj_classes,
                                                 kernel_size=1, stride=1,
                                                 padding=0, bias=True),
                                       )

    def forward(self, memory):
        l1 = self.layer(memory)
        out_obj = self.obj_layer(l1)
        return out_obj

class MultiBranchDecoder(nn.Module):

    def __init__(self, feat_dim, n_obj_classes):
        super(MultiBranchDecoder, self).__init__()

        self.svi_decoder = support_Decoder(n_obj_classes)
        self.sate_decoder = support_Decoder(n_obj_classes)

        self.fusion_decoder = Decoder(feat_dim, n_obj_classes)

    def forward(self, fusion_feature, sate_feature, svi_feature):
        if self.training:
            # Return multiple outputs during training
            svi_out_obj = self.svi_decoder(svi_feature)
            sate_out_obj = self.sate_decoder(sate_feature)
            fusion_out_obj = self.fusion_decoder(fusion_feature)
            return svi_out_obj, sate_out_obj, fusion_out_obj
        else:
            # Only return fusion output during eval
            fusion_out_obj = self.fusion_decoder(fusion_feature)
            return fusion_out_obj

class MultiBranch_SingleDecoder(nn.Module):

    def __init__(self, feat_dim, n_obj_classes):
        super(MultiBranch_SingleDecoder, self).__init__()

        self.channel_conv = nn.Conv2d(128, 256, kernel_size=1, stride=1, padding=0, bias=True)

        self.fusion_decoder = Decoder(feat_dim, n_obj_classes)

    def forward(self, fusion_feature, sate_feature, svi_feature):
        if self.training:
            sate_feature = self.channel_conv(sate_feature)
            svi_feature = self.channel_conv(svi_feature)

            # Return multiple outputs during training
            svi_out_obj = self.fusion_decoder(svi_feature)
            sate_out_obj = self.fusion_decoder(sate_feature)
            fusion_out_obj = self.fusion_decoder(fusion_feature)
            return svi_out_obj, sate_out_obj, fusion_out_obj
        else:
            # Only return fusion output during eval
            fusion_out_obj = self.fusion_decoder(fusion_feature)
            return fusion_out_obj


