"""
编码器模块 - 统一的编码器实现

合并了所有编码器相关的功能，包括：
- ConvLayer: 序列压缩层
- EncoderLayer: 编码器层
- Encoder: 编码器主类
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any, List


class ConvLayer(nn.Module):
    """卷积层 - 用于序列长度压缩"""
    def __init__(self, c_in):
        super(ConvLayer, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.downConv = nn.Conv1d(in_channels=c_in,
                                  out_channels=c_in,
                                  kernel_size=3,
                                  padding=padding,
                                  padding_mode='circular')
        self.norm = nn.BatchNorm1d(c_in)
        self.activation = nn.ELU()
        self.maxPool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        x = self.downConv(x.permute(0, 2, 1))
        x = self.norm(x)
        x = self.activation(x)
        x = self.maxPool(x)
        x = x.transpose(1, 2)
        return x


class SimpleDistilling(nn.Module):
    """简化的蒸馏操作"""
    def __init__(self, input_dim: int, output_dim: int, 
                 compression_ratio: float = 0.5, dropout: float = 0.1):
        super(SimpleDistilling, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.compression_ratio = compression_ratio
        
        hidden_dim = int(input_dim * compression_ratio)
        
        self.compression = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.refinement = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim)
        )
        
        self.use_residual = (input_dim == output_dim)
        if self.use_residual:
            self.residual_proj = nn.Linear(input_dim, output_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        compressed = self.compression(x)
        refined = self.refinement(compressed)
        
        if self.use_residual:
            residual_proj = self.residual_proj(residual)
            output = refined + residual_proj
        else:
            output = refined
        
        return output


class AdaptiveDistilling(nn.Module):
    """自适应蒸馏操作（支持多头注意力）"""
    def __init__(self, input_dim: int, output_dim: int, 
                 num_heads: int = 8, dropout: float = 0.1):
        super(AdaptiveDistilling, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_heads = num_heads
        
        # 多头注意力机制的蒸馏
        self.multi_head_distilling = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(input_dim, input_dim)
            ) for _ in range(num_heads)
        ])
        
        # 合并层
        self.merge = nn.Linear(input_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 多头蒸馏
        distilled_outputs = []
        for head in self.multi_head_distilling:
            distilled_outputs.append(head(x))
        
        # 合并多头输出
        merged = sum(distilled_outputs) / len(distilled_outputs)
        
        # 最终输出
        output = self.merge(merged)
        output = self.norm(output)
        output = self.dropout(output)
        
        return output


class DistillingAddNorm(nn.Module):
    """蒸馏后的Add&Norm层"""
    def __init__(self, d_model: int, dropout: float = 0.1,
                 distilling_enhanced: bool = True):
        super(DistillingAddNorm, self).__init__()
        self.d_model = d_model
        self.dropout = dropout
        
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout_layer = nn.Dropout(dropout)
        
        if distilling_enhanced:
            self.distilling_norm = nn.LayerNorm(d_model)
            self.feature_fusion = nn.Linear(d_model, d_model)
            self.gate = nn.Linear(d_model, d_model)
            self.gate_activation = nn.Sigmoid()
        
        self.distilling_enhanced = distilling_enhanced
    
    def forward(self, input_tensor: torch.Tensor, 
                distilling_output: torch.Tensor) -> torch.Tensor:
        if self.distilling_enhanced:
            distilling_output = self._enhance_distilling_output(distilling_output)
        
        residual_output = input_tensor + distilling_output
        normalized_output = self.layer_norm(residual_output)
        output = self.dropout_layer(normalized_output)
        
        return output
    
    def _enhance_distilling_output(self, distilling_output: torch.Tensor):
        normalized_distilling = self.distilling_norm(distilling_output)
        fused_features = self.feature_fusion(normalized_distilling)
        gate_weights = self.gate_activation(self.gate(normalized_distilling))
        enhanced_output = gate_weights * fused_features + (1 - gate_weights) * normalized_distilling
        return enhanced_output


class EncoderLayer(nn.Module):
    """编码器层"""
    def __init__(self, attention, d_model: int, d_ff: int = None, 
                 dropout: float = 0.1, activation: str = "gelu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        # 自注意力
        new_x, attn = self.attention(x, x, x, attn_mask=attn_mask)
        x = x + self.dropout(new_x)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x + y), attn


class Encoder(nn.Module):
    """编码器主类"""
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers is not None else None
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        attns = []
        if self.conv_layers is not None:
            for attn_layer, conv_layer in zip(self.attn_layers, self.conv_layers):
                x, attn = attn_layer(x, attn_mask=attn_mask)
                x = conv_layer(x)
                attns.append(attn)
            x, attn = self.attn_layers[-1](x, attn_mask=attn_mask)
            attns.append(attn)
        else:
            for attn_layer in self.attn_layers:
                x, attn = attn_layer(x, attn_mask=attn_mask)
                attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns


__all__ = [
    'ConvLayer',
    'SimpleDistilling',
    'AdaptiveDistilling',
    'DistillingAddNorm',
    'EncoderLayer',
    'Encoder'
]

