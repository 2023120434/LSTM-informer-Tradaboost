"""
前馈网络模块 - 统一的前馈网络实现

合并了所有前馈网络相关的功能
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class IRFFN(nn.Module):
    """改进的残差前馈网络 (Improved Residual Feed-Forward Network)"""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1, 
                 activation: str = 'gelu', use_residual: bool = False):
        super(IRFFN, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.gelu if activation == 'gelu' else F.relu
        self.use_residual = use_residual

    def forward(self, x):
        residual = x
        x = self.conv1(x.transpose(-1, 1))
        x = self.dropout(self.activation(x))
        x = self.dropout(self.conv2(x).transpose(-1, 1))
        if self.use_residual:
            x = x + residual
        return x


# 为了向后兼容，保留原有类名
class EncoderIRFFN(IRFFN):
    """编码器IRFFN - 改进的残差前馈网络"""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super(EncoderIRFFN, self).__init__(d_model, d_ff, dropout)


class DecoderIRFFN(IRFFN):
    """解码器IRFFN - 改进的残差前馈网络"""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super(DecoderIRFFN, self).__init__(d_model, d_ff, dropout)


__all__ = [
    'IRFFN',
    'EncoderIRFFN',
    'DecoderIRFFN',
]


