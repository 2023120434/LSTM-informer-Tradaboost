"""
输出层模块 - 统一的输出实现

合并了所有输出层相关的功能
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Union
import math


class TimeSeriesFCL(nn.Module):
    """时间序列预测专用FCL"""
    
    def __init__(self, 
                 input_dim: int,
                 pred_length: int,
                 target_dim: int = 1,
                 hidden_dims: List[int] = [512, 256],
                 activation: str = 'gelu',
                 dropout: float = 0.1,
                 use_confidence: bool = False,
                 confidence_level: float = 0.95):
        super(TimeSeriesFCL, self).__init__()
        
        self.input_dim = input_dim
        self.pred_length = pred_length
        self.target_dim = target_dim
        self.use_confidence = use_confidence
        
        # 置信区间z分数
        if use_confidence:
            alpha = 1 - confidence_level
            self.z_score = 1.96  # 95%置信区间
        else:
            self.z_score = None
        
        # 构建网络层
        self.layers = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            self.layers.append(nn.Linear(current_dim, hidden_dim))
            self.dropouts.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        
        # 预测头
        self.prediction_head = nn.Linear(current_dim, pred_length * target_dim)
        
        # 置信度头
        if use_confidence:
            self.uncertainty_head = nn.Linear(current_dim, pred_length * target_dim)
        
        # 激活函数
        self.activation = nn.GELU() if activation == 'gelu' else nn.ReLU()
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)
        
        nn.init.xavier_uniform_(self.prediction_head.weight, gain=0.1)
        if self.prediction_head.bias is not None:
            nn.init.constant_(self.prediction_head.bias, 0)
        
        if self.use_confidence and hasattr(self, 'uncertainty_head'):
            nn.init.xavier_uniform_(self.uncertainty_head.weight, gain=0.01)
    
    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """前向传播"""
        # 处理序列输入
        if x.dim() == 3:  # [batch_size, seq_len, input_dim]
            batch_size, seq_len, input_dim = x.shape
            x = x.view(-1, input_dim)  # [batch_size * seq_len, input_dim]
            is_sequence = True
        else:  # [batch_size, input_dim]
            batch_size = x.shape[0]
            is_sequence = False
        
        # 通过隐藏层
        for layer, dropout in zip(self.layers, self.dropouts):
            x = layer(x)
            x = self.activation(x)
            x = dropout(x)
        
        # 预测值
        prediction = self.prediction_head(x)
        prediction = prediction.view(-1, self.pred_length, self.target_dim)
        
        if not self.use_confidence:
            # 恢复序列维度
            if is_sequence:
                prediction = prediction.view(batch_size, seq_len, self.pred_length, self.target_dim)
            return prediction
        
        # 置信区间
        uncertainty = self.uncertainty_head(x)
        uncertainty = uncertainty.view(-1, self.pred_length, self.target_dim)
        uncertainty = F.softplus(uncertainty)
        
        # 计算置信区间
        lower_bound = prediction - self.z_score * uncertainty
        upper_bound = prediction + self.z_score * uncertainty
        
        # 恢复序列维度
        if is_sequence:
            prediction = prediction.view(batch_size, seq_len, self.pred_length, self.target_dim)
            lower_bound = lower_bound.view(batch_size, seq_len, self.pred_length, self.target_dim)
            upper_bound = upper_bound.view(batch_size, seq_len, self.pred_length, self.target_dim)
        
        return {
            'prediction': prediction,
            'lower': lower_bound,
            'upper': upper_bound,
            'uncertainty': uncertainty
        }


class FCL(nn.Module):
    """简单的全连接层输出"""
    def __init__(self, input_dim: int, output_dim: int, 
                 dropout: float = 0.1):
        super(FCL, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.linear(x))


__all__ = [
    'TimeSeriesFCL',
    'FCL'
]


