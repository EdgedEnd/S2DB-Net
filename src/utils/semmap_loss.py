from torch import nn


class SemmapLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = nn.CrossEntropyLoss(reduction="none")

    def forward(self, obj_gt, obj_pred, mask):
        loss = self.loss(obj_pred, obj_gt)
        return (loss * mask).sum() / mask.sum()
