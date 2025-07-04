import torch
import torch.nn as nn

# Applies an average on seq, of shape (nodes, features)
# While taking into account the masking of msk
class AvgReadout(nn.Module):
    def __init__(self):
        super(AvgReadout, self).__init__()

    def forward(self, seq, msk):
        if msk is None:
            return torch.mean(seq, 0)  # 在节点维度上计算平均值
        else:
            msk = torch.unsqueeze(msk, -1)  # 在最后一维添加一个维度
            return torch.sum(seq * msk, 0) / torch.sum(msk)  # 在节点维度上计算加权平均
