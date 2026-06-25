"""
注意力机制模块 - 统一的注意力实现

合并了所有注意力相关功能，包括：
- FullAttention: 标准注意力
- ProbAttention: 概率稀疏注意力
- AttentionLayer: 注意力层封装
- MultiHeadSelfAttention: 多头自注意力
- CrossAttention: 交叉注意力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Optional, Tuple


# ==================== 辅助类和函数 ====================

class ProbMask:
    """概率掩码类 - 用于概率注意力的掩码处理"""
    def __init__(self, B, H, L, index, scores, device="cpu"):
        _mask = torch.ones(L, scores.shape[-1], dtype=torch.bool).to(device).triu(1)
        _mask_ex = _mask[None, None, :].expand(B, H, L, scores.shape[-1])
        indicator = _mask_ex[torch.arange(B)[:, None, None],
                            torch.arange(H)[None, :, None],
                            index, :].to(device)
        self.mask = indicator.view(scores.shape).to(device)


class TriangularCausalMask:
    """三角因果掩码"""
    def __init__(self, B, L, device="cpu"):
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=device), diagonal=1)
        self.mask = ~mask.unsqueeze(0).unsqueeze(0).expand(B, 1, L, L)


def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                                mask: Optional[torch.Tensor] = None,
                                dropout: Optional[nn.Dropout] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    缩放点积注意力计算函数
    
    Args:
        Q: 查询张量 [..., seq_len_q, d_k]
        K: 键张量 [..., seq_len_k, d_k]
        V: 值张量 [..., seq_len_v, d_v]
        mask: 注意力掩码，可选
        dropout: Dropout层，可选
        
    Returns:
        (output, attention_weights): 输出和注意力权重
    """
    d_k = Q.size(-1)
    
    # 计算注意力分数
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    
    # 应用掩码
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    
    # 应用softmax
    attention_weights = F.softmax(scores, dim=-1)
    
    # 应用dropout
    if dropout is not None:
        attention_weights = dropout(attention_weights)
    
    # 计算加权值
    output = torch.matmul(attention_weights, V)
    
    return output, attention_weights


# ==================== 核心注意力类 ====================

class FullAttention(nn.Module):
    """标准全注意力机制"""
    
    def __init__(self, mask_flag: bool = True, factor: int = 5, 
                 scale: Optional[float] = None, attention_dropout: float = 0.1, 
                 output_attention: bool = False):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask):
        """前向传播"""
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / math.sqrt(E)

        # 计算注意力分数
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        
        # 应用掩码
        if self.mask_flag:
            if attn_mask is None:
                # 创建因果掩码
                attn_mask = TriangularCausalMask(B, L, device=queries.device)
            scores.masked_fill_(attn_mask.mask, -np.inf)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return (V.contiguous(), A)
        else:
            return (V.contiguous(), None)


class ProbAttention(nn.Module):
    """概率稀疏注意力机制 - 高效的稀疏注意力实现"""
    
    def __init__(self, mask_flag: bool = True, factor: int = 5, 
                 scale: Optional[float] = None, attention_dropout: float = 0.1, 
                 output_attention: bool = False):
        super(ProbAttention, self).__init__()
        self.factor = factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def _prob_QK(self, Q: torch.Tensor, K: torch.Tensor, 
                 sample_k: int, n_top: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """概率查询-键计算"""
        B, H, L_K, E = K.shape
        _, _, L_Q, _ = Q.shape

        K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, E)
        index_sample = torch.randint(L_K, (L_Q, sample_k), device=K.device)
        K_sample = K_expand[:, :, torch.arange(L_Q).unsqueeze(1), index_sample, :]
        Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze(-2)

        M = Q_K_sample.max(-1)[0] - torch.div(Q_K_sample.sum(-1), L_K)
        M_top = M.topk(n_top, sorted=False)[1]

        Q_reduce = Q[torch.arange(B)[:, None, None],
                     torch.arange(H)[None, :, None],
                     M_top, :]
        Q_K = torch.matmul(Q_reduce, K.transpose(-2, -1))

        return Q_K, M_top

    def _get_initial_context(self, V: torch.Tensor, L_Q: int) -> torch.Tensor:
        """获取初始上下文"""
        B, H, L_V, D = V.shape
        if not self.mask_flag:
            V_sum = V.mean(dim=-2)
            contex = V_sum.unsqueeze(-2).expand(B, H, L_Q, V_sum.shape[-1]).clone()
        else:
            assert(L_Q == L_V)
            contex = V.cumsum(dim=-2)
        return contex

    def _update_context(self, context_in: torch.Tensor, V: torch.Tensor, 
                       scores: torch.Tensor, index: torch.Tensor, 
                       L_Q: int, attn_mask: Optional[torch.Tensor] = None):
        """更新上下文"""
        B, H, L_V, D = V.shape

        if self.mask_flag:
            attn_mask = ProbMask(B, H, L_Q, index, scores, device=V.device)
            scores.masked_fill_(attn_mask.mask, -np.inf)

        attn = torch.softmax(scores, dim=-1)

        context_in[torch.arange(B)[:, None, None],
                   torch.arange(H)[None, :, None],
                   index, :] = torch.matmul(attn, V).type_as(context_in)
        
        if self.output_attention:
            attns = (torch.ones([B, H, L_V, L_V]) / L_V).type_as(attn).to(attn.device)
            attns[torch.arange(B)[:, None, None], torch.arange(H)[None, :, None], index, :] = attn
            return (context_in, attns)
        else:
            return (context_in, None)

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, 
                values: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        """前向传播"""
        B, L_Q, H, D = queries.shape
        _, L_K, _, _ = keys.shape

        queries = queries.transpose(2, 1)
        keys = keys.transpose(2, 1)
        values = values.transpose(2, 1)

        U_part = self.factor * np.ceil(np.log(L_K)).astype('int').item()
        u = self.factor * np.ceil(np.log(L_Q)).astype('int').item()

        U_part = U_part if U_part < L_K else L_K
        u = u if u < L_Q else L_Q

        scores_top, index = self._prob_QK(queries, keys, sample_k=U_part, n_top=u)

        scale = self.scale or 1. / math.sqrt(D)
        if scale is not None:
            scores_top = scores_top * scale
            
        context = self._get_initial_context(values, L_Q)
        context, attn = self._update_context(context, values, scores_top, index, L_Q, attn_mask)

        return context.transpose(2, 1).contiguous(), attn


class AttentionLayer(nn.Module):
    """注意力层封装类 - 将注意力机制封装成标准的PyTorch模块"""
    
    def __init__(self, attention, d_model: int, n_heads: int,
                 d_keys: Optional[int] = None, d_values: Optional[int] = None, 
                 mix: bool = False):
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model//n_heads)
        d_values = d_values or (d_model//n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads
        self.mix = mix
    
    def forward(self, queries: torch.Tensor, keys: torch.Tensor, 
                values: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        """前向传播"""
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out, attn = self.inner_attention(queries, keys, values, attn_mask)

        if self.mix:
            out = out.transpose(2, 1).contiguous()
        out = out.view(B, L, -1)

        return self.out_projection(out), attn


class MultiHeadSelfAttention(nn.Module):
    """多头自注意力机制 - 标准的Transformer自注意力实现"""
    
    def __init__(self, d_model: int = 256, n_heads: int = 8, d_k: Optional[int] = None, 
                 d_v: Optional[int] = None, dropout: float = 0.1, 
                 attention_type: str = 'standard', **kwargs):
        super(MultiHeadSelfAttention, self).__init__()
        
        assert d_model % n_heads == 0, "d_model必须能被n_heads整除"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k or (d_model // n_heads)
        self.d_v = d_v or (d_model // n_heads)
        self.attention_type = attention_type
        
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.attention_dropout = nn.Dropout(dropout)
        self.scale = 1.0 / math.sqrt(self.d_k)
        
        if attention_type == 'prob':
            self.prob_attention = ProbAttention(
                mask_flag=True,
                factor=kwargs.get('factor', 5),
                scale=self.scale,
                attention_dropout=dropout,
                output_attention=kwargs.get('output_attention', False)
            )
        else:
            self.prob_attention = None
    
    def _standard_attention(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, 
                           mask: Optional[torch.Tensor] = None):
        """标准注意力计算"""
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.attention_dropout(attention_weights)
        output = torch.matmul(attention_weights, V)
        
        return output, attention_weights
    
    def _prob_attention(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, 
                       mask: Optional[torch.Tensor] = None):
        """概率稀疏注意力计算"""
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        output, attention_weights = self.prob_attention(Q, K, V, mask)
        output = output.transpose(1, 2)
        
        return output, attention_weights
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """前向传播"""
        batch_size, seq_len, _ = x.shape
        
        Q = self.w_q(x)
        K = self.w_k(x)
        V = self.w_v(x)
        
        Q = Q.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.n_heads, self.d_v).transpose(1, 2)
        
        if self.attention_type == 'prob' and self.prob_attention is not None:
            attn_output, attention_weights = self._prob_attention(Q, K, V, mask)
        else:
            attn_output, attention_weights = self._standard_attention(Q, K, V, mask)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )
        
        output = self.w_o(attn_output)
        output = self.dropout(output)
        
        return output, attention_weights


class CrossAttention(nn.Module):
    """交叉注意力机制 - 用于编码器-解码器之间的注意力"""
    
    def __init__(self, d_model: int = 256, n_heads: int = 8, d_k: Optional[int] = None,
                 d_v: Optional[int] = None, dropout: float = 0.1):
        super(CrossAttention, self).__init__()
        
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_k or (d_model // n_heads)
        self.d_v = d_v or (d_model // n_heads)
        
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.attention_dropout = nn.Dropout(dropout)
        self.scale = 1.0 / math.sqrt(self.d_k)
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                mask: Optional[torch.Tensor] = None):
        """前向传播"""
        batch_size, seq_len_q, _ = query.shape
        _, seq_len_k, _ = key.shape
        
        Q = self.w_q(query)
        K = self.w_k(key)
        V = self.w_v(value)
        
        Q = Q.view(batch_size, seq_len_q, self.n_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len_k, self.n_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len_k, self.n_heads, self.d_v).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.attention_dropout(attention_weights)
        attn_output = torch.matmul(attention_weights, V)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len_q, self.d_model
        )
        
        output = self.w_o(attn_output)
        output = self.dropout(output)
        
        return output, attention_weights


# ==================== 简化的工具函数 ====================

def create_causal_mask(batch_size: int, seq_len: int, device: str = 'cpu'):
    """创建因果掩码"""
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
    return ~mask.unsqueeze(0).unsqueeze(0)


def create_padding_mask(seq: torch.Tensor, padding_idx: int = 0):
    """创建填充掩码"""
    return (seq == padding_idx).unsqueeze(1).unsqueeze(2)


# ==================== 导出 ====================

__all__ = [
    'ProbMask',
    'FullAttention',
    'ProbAttention',
    'AttentionLayer',
    'MultiHeadSelfAttention',
    'CrossAttention',
    'scaled_dot_product_attention',
    'create_causal_mask',
    'create_padding_mask',
]

