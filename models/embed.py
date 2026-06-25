"""
嵌入层模块 - 统一的嵌入实现

合并了所有嵌入相关的功能，包括：
- TokenEmbedding: 令牌嵌入
- FixedEmbedding: 固定嵌入
- PositionalEncoding: 位置编码
- TemporalEmbedding: 时间嵌入
- DataEmbedding: 数据嵌入（主入口）
"""

import torch
import torch.nn as nn
import math
from typing import Optional


class PositionalEncoding(nn.Module):
    """位置编码层"""
    def __init__(self, d_model: int = 256, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        # 处理d_model为奇数的情况
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[:d_model//2])
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(1), :].transpose(0, 1)


class TokenEmbedding(nn.Module):
    """令牌嵌入层 - 使用1D卷积"""
    def __init__(self, c_in: int, d_model: int):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(
            in_channels=c_in, 
            out_channels=d_model,
            kernel_size=3, 
            padding=padding, 
            padding_mode='circular'
        )
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1))
        x = x.transpose(1, 2)
        return x


class FixedEmbedding(nn.Module):
    """固定嵌入层"""
    def __init__(self, c_in: int, d_model: int = 256):
        super(FixedEmbedding, self).__init__()
        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False
        
        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()
        
        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)
        
        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    """时间嵌入层"""
    def __init__(self, d_model: int = 256, embed_type: str = 'fixed', freq: str = 'h'):
        super(TemporalEmbedding, self).__init__()
        self.d_model = d_model
        self.freq = freq

        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if embed_type == 'fixed' else nn.Embedding
        
        if freq == 't':
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x):
        x = x.long()
        
        year = x[:, :, 0]
        month = x[:, :, 1]
        day = x[:, :, 2]
        hour = x[:, :, 3]
        minute = x[:, :, 4] if x.shape[-1] > 4 else torch.zeros_like(hour)
        
        minute_x = self.minute_embed(minute) if hasattr(self, 'minute_embed') else 0.
        hour_x = self.hour_embed(hour)
        weekday_x = self.weekday_embed(day % 7)
        day_x = self.day_embed(day)
        month_x = self.month_embed(month)
        
        return hour_x + weekday_x + day_x + month_x + minute_x


class DataEmbedding(nn.Module):
    """数据嵌入层 - 主入口"""
    def __init__(self, c_in: int, d_model: int = 256, dropout: float = 0.1, 
                 embed_type: str = 'timeF', freq: str = 'h', learn_pos: bool = False):
        super(DataEmbedding, self).__init__()
        
        # 值嵌入
        if embed_type == 'timeF':
            # 时间特征嵌入
            self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
            self.position_embedding = PositionalEncoding(d_model=d_model)
            self.temporal_embedding = TemporalEmbedding(d_model=d_model, 
                                                        embed_type='fixed', freq=freq)
            self.learn_pos = learn_pos
            if learn_pos:
                self.learned_position = nn.Parameter(torch.randn(1, 1000, d_model))
        else:
            # 传统嵌入
            self.value_embedding = nn.Linear(c_in, d_model)
            self.position_embedding = PositionalEncoding(d_model=d_model)
            
        self.dropout = nn.Dropout(p=dropout)
        self.embed_type = embed_type

    def forward(self, x: torch.Tensor, time_mark: Optional[torch.Tensor] = None):
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, seq_len, c_in]
            time_mark: 时间标记张量 [batch_size, seq_len, 5] (年、月、日、时、分)
        """
        if self.embed_type == 'timeF':
            # 值嵌入
            x = self.value_embedding(x) * math.sqrt(self.value_embedding.tokenConv.out_channels)
            
            # 位置编码
            if self.learn_pos and hasattr(self, 'learned_position'):
                x = x + self.learned_position[:, :x.size(1), :]
            else:
                x = self.position_embedding(x)
            
            # 时间嵌入
            if time_mark is not None:
                x = x + self.temporal_embedding(time_mark)
        else:
            # 传统模式
            x = self.value_embedding(x)
            x = self.position_embedding(x)
        
        return self.dropout(x)


__all__ = [
    'PositionalEncoding',
    'TokenEmbedding',
    'FixedEmbedding',
    'TemporalEmbedding',
    'DataEmbedding'
]


