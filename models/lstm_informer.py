"""
LSTM-Informer 完整模型实现

基于 ARCHITECTURE.md 架构文档实现的编码器-解码器模型
专门用于时间序列预测任务（如溶解氧预测）

架构特点：
1. 编码器：多头概率稀疏自注意力 + 蒸馏操作 + IRFFN
2. 解码器：LSTM + 多头自注意力 + 交叉注意力 + IRFFN
3. 输出层：全连接层（FCL）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Optional, Tuple, Dict, List


# ==================== 嵌入层模块 ====================

class PositionalEncoding(nn.Module):
    """
    固定位置编码
    
    使用正余弦函数对时间序列进行位置编码：
    PE(pos, 2j) = sin(pos / 10000^(2j/d_model))
    PE(pos, 2j+1) = cos(pos / 10000^(2j/d_model))
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[:d_model//2])
        
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch_size, seq_len, d_model]"""
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TemporalEmbedding(nn.Module):
    """
    全局时间戳嵌入
    
    提取月、日、时等周期性时间要素，处理溶解氧数据的周期性和季节性变化
    """
    def __init__(self, d_model: int):
        super(TemporalEmbedding, self).__init__()
        
        self.hour_embed = nn.Embedding(24, d_model)
        self.day_embed = nn.Embedding(32, d_model)
        self.month_embed = nn.Embedding(13, d_model)
        self.weekday_embed = nn.Embedding(7, d_model)
    
    def forward(self, time_mark: torch.Tensor) -> torch.Tensor:
        """
        time_mark: [batch_size, seq_len, 4] - (month, day, weekday, hour)
        """
        if time_mark is None:
            return 0
        
        time_mark = time_mark.long()
        month = self.month_embed(time_mark[:, :, 0])
        day = self.day_embed(time_mark[:, :, 1])
        weekday = self.weekday_embed(time_mark[:, :, 2])
        hour = self.hour_embed(time_mark[:, :, 3])
        
        return month + day + weekday + hour


class TokenEmbedding(nn.Module):
    """
    令牌嵌入层 - 使用1D卷积进行线性投影
    
    将原始输入映射到高维向量空间
    """
    def __init__(self, c_in: int, d_model: int):
        super(TokenEmbedding, self).__init__()
        self.conv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode='circular'
        )
        # Kaiming初始化
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_in', nonlinearity='leaky_relu')
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch_size, seq_len, c_in]"""
        x = self.conv(x.permute(0, 2, 1))  # [batch, d_model, seq_len]
        return x.transpose(1, 2)  # [batch, seq_len, d_model]


class DataEmbedding(nn.Module):
    """
    数据嵌入层 - 主入口
    
    融合方式：全局时间戳 + 固定位置编码 + 线性投影
    """
    def __init__(self, c_in: int, d_model: int, dropout: float = 0.1):
        super(DataEmbedding, self).__init__()
        
        self.token_embedding = TokenEmbedding(c_in, d_model)
        self.position_encoding = PositionalEncoding(d_model, dropout=dropout)
        self.temporal_embedding = TemporalEmbedding(d_model)
        self.dropout = nn.Dropout(p=dropout)
    
    def forward(self, x: torch.Tensor, time_mark: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: [batch_size, seq_len, c_in]
        time_mark: [batch_size, seq_len, 4] (可选)
        """
        # 令牌嵌入
        x = self.token_embedding(x)
        
        # 位置编码
        x = self.position_encoding(x)
        
        # 时间嵌入（如果提供）
        if time_mark is not None:
            x = x + self.temporal_embedding(time_mark)
        
        return self.dropout(x)


# ==================== 注意力机制模块 ====================

class ProbSparseAttention(nn.Module):
    """
    概率稀疏自注意力机制
    
    通过采样策略选择最重要的查询，提高计算效率
    """
    def __init__(self, d_model: int, n_heads: int, factor: int = 5, 
                 dropout: float = 0.1, output_attention: bool = False):
        super(ProbSparseAttention, self).__init__()
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.factor = factor
        self.output_attention = output_attention
        
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = 1.0 / math.sqrt(self.d_k)
    
    def _prob_QK(self, Q: torch.Tensor, K: torch.Tensor, 
                 sample_k: int, n_top: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """概率查询-键计算"""
        B, H, L_K, E = K.shape
        _, _, L_Q, _ = Q.shape
        
        # 采样K
        K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, E)
        index_sample = torch.randint(L_K, (L_Q, sample_k), device=K.device)
        K_sample = K_expand[:, :, torch.arange(L_Q).unsqueeze(1), index_sample, :]
        
        # 计算采样注意力分数
        Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze(-2)
        
        # 计算稀疏度量M
        M = Q_K_sample.max(-1)[0] - torch.div(Q_K_sample.sum(-1), L_K)
        M_top = M.topk(n_top, sorted=False)[1]
        
        # 选择top-k查询
        Q_reduce = Q[torch.arange(B)[:, None, None],
                     torch.arange(H)[None, :, None],
                     M_top, :]
        Q_K = torch.matmul(Q_reduce, K.transpose(-2, -1))
        
        return Q_K, M_top
    
    def forward(self, queries: torch.Tensor, keys: torch.Tensor, 
                values: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """前向传播"""
        B, L_Q, _ = queries.shape
        _, L_K, _ = keys.shape
        H = self.n_heads
        
        # 线性投影
        Q = self.W_Q(queries).view(B, L_Q, H, self.d_k).transpose(1, 2)
        K = self.W_K(keys).view(B, L_K, H, self.d_k).transpose(1, 2)
        V = self.W_V(values).view(B, L_K, H, self.d_k).transpose(1, 2)
        
        # 计算采样参数
        U_part = self.factor * int(np.ceil(np.log(L_K)))
        u = self.factor * int(np.ceil(np.log(L_Q)))
        U_part = min(U_part, L_K)
        u = min(u, L_Q)
        
        # 概率稀疏注意力
        scores_top, index = self._prob_QK(Q, K, sample_k=U_part, n_top=u)
        scores_top = scores_top * self.scale
        
        # 初始化上下文
        context = V.mean(dim=-2).unsqueeze(-2).expand(B, H, L_Q, self.d_k).clone()
        
        # 更新选中的查询位置
        attn = torch.softmax(scores_top, dim=-1)
        attn = self.dropout(attn)
        
        context[torch.arange(B)[:, None, None],
                torch.arange(H)[None, :, None],
                index, :] = torch.matmul(attn, V)
        
        # 输出投影
        context = context.transpose(1, 2).contiguous().view(B, L_Q, self.d_model)
        output = self.W_O(context)
        
        if self.output_attention:
            return output, attn
        return output, None


class MultiHeadSelfAttention(nn.Module):
    """
    多头自注意力机制
    
    标准的Transformer自注意力实现
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super(MultiHeadSelfAttention, self).__init__()
        
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = 1.0 / math.sqrt(self.d_k)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """x: [batch_size, seq_len, d_model]"""
        B, L, _ = x.shape
        
        Q = self.W_Q(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(x).view(B, L, self.n_heads, self.d_k).transpose(1, 2)
        
        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # 加权求和
        context = torch.matmul(attn, V)
        context = context.transpose(1, 2).contiguous().view(B, L, self.d_model)
        
        output = self.W_O(context)
        return output, attn


class CrossAttention(nn.Module):
    """
    交叉注意力机制
    
    用于编码器-解码器之间的信息传递
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super(CrossAttention, self).__init__()
        
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = 1.0 / math.sqrt(self.d_k)
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, 
                value: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """
        query: 来自解码器 [batch, seq_q, d_model]
        key, value: 来自编码器 [batch, seq_k, d_model]
        """
        B, L_Q, _ = query.shape
        _, L_K, _ = key.shape
        
        Q = self.W_Q(query).view(B, L_Q, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(key).view(B, L_K, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(value).view(B, L_K, self.n_heads, self.d_k).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        context = torch.matmul(attn, V)
        context = context.transpose(1, 2).contiguous().view(B, L_Q, self.d_model)
        
        output = self.W_O(context)
        return output, attn


# ==================== 蒸馏操作模块 ====================

class DistillingLayer(nn.Module):
    """
    蒸馏操作层
    
    功能：特征压缩和提炼，减少序列长度
    """
    def __init__(self, d_model: int, dropout: float = 0.1):
        super(DistillingLayer, self).__init__()
        
        self.conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode='circular'
        )
        self.norm = nn.BatchNorm1d(d_model)
        self.activation = nn.ELU()
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch_size, seq_len, d_model]"""
        x = x.transpose(1, 2)  # [batch, d_model, seq_len]
        x = self.conv(x)
        x = self.norm(x)
        x = self.activation(x)
        x = self.pool(x)
        x = self.dropout(x)
        return x.transpose(1, 2)  # [batch, seq_len//2, d_model]


# ==================== IRFFN模块 ====================

class IRFFN(nn.Module):
    """
    改进的残差前馈网络 (Improved Residual Feed-Forward Network)
    
    结构：
    1. 扩展层（1×1 Conv）：增加通道数
    2. GELU + BN：激活与归一化
    3. 深度卷积层（3×3 DWConv）：局部特征提取
    4. 残差连接：扩展层输出直接连接到深度卷积输出
    5. GELU + BN：激活与归一化
    6. 投影层（1×1 Conv）：减少通道数
    
    公式：IRFFN(X) = Conv₁(GELU(BN(Conv₃(GELU(BN(Conv₁(X)))) + Conv₁(X))))
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super(IRFFN, self).__init__()
        
        # 扩展层 (1x1 Conv)
        self.expand_conv = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.expand_bn = nn.BatchNorm1d(d_ff)
        
        # 深度可分离卷积层 (3x3 DWConv)
        self.dwconv = nn.Conv1d(d_ff, d_ff, kernel_size=3, padding=1, groups=d_ff)
        self.dwconv_bn = nn.BatchNorm1d(d_ff)
        
        # 残差投影 (用于残差连接)
        self.residual_conv = nn.Conv1d(d_model, d_ff, kernel_size=1)
        
        # 投影层 (1x1 Conv)
        self.project_conv = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.project_bn = nn.BatchNorm1d(d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch_size, seq_len, d_model]"""
        # 转换为 [batch, d_model, seq_len]
        x = x.transpose(1, 2)
        
        # 保存残差
        residual = self.residual_conv(x)
        
        # 扩展层 + GELU + BN
        out = self.expand_conv(x)
        out = self.expand_bn(out)
        out = self.activation(out)
        out = self.dropout(out)
        
        # 深度卷积层
        out = self.dwconv(out)
        
        # 残差连接
        out = out + residual
        
        # GELU + BN
        out = self.dwconv_bn(out)
        out = self.activation(out)
        out = self.dropout(out)
        
        # 投影层
        out = self.project_conv(out)
        out = self.project_bn(out)
        out = self.activation(out)
        
        # 转换回 [batch, seq_len, d_model]
        return out.transpose(1, 2)


# ==================== 编码器模块 ====================

class EncoderLayer(nn.Module):
    """
    编码器层
    
    结构：多头概率稀疏自注意力 → 蒸馏操作 → Add&Norm → IRFFN
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, 
                 factor: int = 5, dropout: float = 0.1, use_distilling: bool = True):
        super(EncoderLayer, self).__init__()
        
        # 多头概率稀疏自注意力
        self.self_attention = ProbSparseAttention(
            d_model=d_model,
            n_heads=n_heads,
            factor=factor,
            dropout=dropout
        )
        
        # 蒸馏操作（可选）
        self.use_distilling = use_distilling
        if use_distilling:
            self.distilling = DistillingLayer(d_model, dropout)
        
        # Add&Norm
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        
        # IRFFN
        self.irffn = IRFFN(d_model, d_ff, dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """x: [batch_size, seq_len, d_model]"""
        # 多头概率稀疏自注意力
        attn_out, attn = self.self_attention(x, x, x, mask)
        
        # 蒸馏操作
        if self.use_distilling:
            distilled = self.distilling(attn_out)
        else:
            distilled = attn_out
        
        # Add&Norm（残差连接）
        # 注意：如果使用蒸馏，需要对x进行下采样以匹配维度
        if self.use_distilling:
            x_down = F.avg_pool1d(x.transpose(1, 2), kernel_size=2, stride=2).transpose(1, 2)
            x = self.norm1(x_down + self.dropout1(distilled))
        else:
            x = self.norm1(x + self.dropout1(distilled))
        
        # IRFFN（内部包含残差连接和归一化，直接输出）
        out = self.irffn(x)
        
        return out, attn


class Encoder(nn.Module):
    """
    编码器
    
    由多个EncoderLayer堆叠组成
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, 
                 n_layers: int = 2, factor: int = 5, dropout: float = 0.1):
        super(Encoder, self).__init__()
        
        self.layers = nn.ModuleList([
            EncoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                factor=factor,
                dropout=dropout,
                use_distilling=(i < n_layers - 1)  # 最后一层不使用蒸馏
            )
            for i in range(n_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """x: [batch_size, seq_len, d_model]"""
        attns = []
        
        for layer in self.layers:
            x, attn = layer(x, mask)
            attns.append(attn)
        
        x = self.norm(x)
        return x, attns


# ==================== 解码器模块 ====================

class DecoderLayer(nn.Module):
    """
    解码器层
    
    结构：LSTM → 多头自注意力 → 交叉注意力 → Add&Norm → IRFFN
    
    LSTM门控机制：
    - 输入门：选择性存储与溶解氧变化相关的特征
    - 遗忘门：忽略无关的历史数据
    - 输出门：将处理后的细胞状态转化为特征表示
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int,
                 lstm_hidden: int = 128, lstm_layers: int = 2, dropout: float = 0.1):
        super(DecoderLayer, self).__init__()
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=False
        )
        self.lstm_proj = nn.Linear(lstm_hidden, d_model)
        self.lstm_norm = nn.LayerNorm(d_model)
        self.lstm_dropout = nn.Dropout(dropout)
        
        # 多头自注意力
        self.self_attention = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        
        # 交叉注意力
        self.cross_attention = CrossAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)
        
        # IRFFN
        self.irffn = IRFFN(d_model, d_ff, dropout)
    
    def forward(self, x: torch.Tensor, encoder_output: torch.Tensor,
                self_mask: Optional[torch.Tensor] = None,
                cross_mask: Optional[torch.Tensor] = None):
        """
        x: 解码器输入 [batch_size, seq_len, d_model]
        encoder_output: 编码器输出 [batch_size, enc_seq_len, d_model]
        """
        # LSTM层
        lstm_out, _ = self.lstm(x)
        lstm_out = self.lstm_proj(lstm_out)
        x = self.lstm_norm(x + self.lstm_dropout(lstm_out))
        
        # 多头自注意力
        self_attn_out, _ = self.self_attention(x, self_mask)
        x = self.norm1(x + self.dropout1(self_attn_out))
        
        # 交叉注意力（接收编码器IRFFN输出）
        cross_attn_out, _ = self.cross_attention(x, encoder_output, encoder_output, cross_mask)
        x = self.norm2(x + self.dropout2(cross_attn_out))
        
        # IRFFN（内部包含残差连接和归一化，直接输出）
        out = self.irffn(x)
        
        return out


class Decoder(nn.Module):
    """
    解码器
    
    由多个DecoderLayer堆叠组成
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int,
                 n_layers: int = 2, lstm_hidden: int = 128, 
                 lstm_layers: int = 2, dropout: float = 0.1):
        super(Decoder, self).__init__()
        
        self.layers = nn.ModuleList([
            DecoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                lstm_hidden=lstm_hidden,
                lstm_layers=lstm_layers,
                dropout=dropout
            )
            for _ in range(n_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor, encoder_output: torch.Tensor,
                self_mask: Optional[torch.Tensor] = None,
                cross_mask: Optional[torch.Tensor] = None):
        """
        x: 解码器输入 [batch_size, seq_len, d_model]
        encoder_output: 编码器输出 [batch_size, enc_seq_len, d_model]
        """
        for layer in self.layers:
            x = layer(x, encoder_output, self_mask, cross_mask)
        
        x = self.norm(x)
        return x


# ==================== 输出层模块 ====================

class OutputFCL(nn.Module):
    """
    全连接输出层 (FCL)
    
    将解码器输出映射到预测维度
    """
    def __init__(self, d_model: int, pred_len: int, target_dim: int = 1,
                 hidden_dims: List[int] = [256, 128], dropout: float = 0.1):
        super(OutputFCL, self).__init__()
        
        self.pred_len = pred_len
        self.target_dim = target_dim
        
        # 构建MLP
        layers = []
        in_dim = d_model
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            in_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(in_dim, pred_len * target_dim))
        
        self.mlp = nn.Sequential(*layers)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch_size, seq_len, d_model]
        返回: [batch_size, pred_len, target_dim]
        """
        # 使用最后一个时间步
        x = x[:, -1, :]  # [batch, d_model]
        
        # MLP
        out = self.mlp(x)  # [batch, pred_len * target_dim]
        
        # 重塑
        out = out.view(-1, self.pred_len, self.target_dim)
        
        return out


# ==================== 完整模型 ====================

class LSTMInformer(nn.Module):
    """
    LSTM-Informer 完整模型
    
    架构：
    1. 编码器嵌入层 → 编码器（多头概率稀疏自注意力 + 蒸馏 + IRFFN）
    2. 解码器嵌入层 → 解码器（LSTM + 多头自注意力 + 交叉注意力 + IRFFN）
    3. 全连接输出层（FCL）
    
    应用场景：时间序列预测（如溶解氧预测）
    """
    def __init__(self,
                 # 输入参数
                 enc_in: int,           # 编码器输入特征数
                 dec_in: int,           # 解码器输入特征数
                 # 序列长度
                 seq_len: int,          # 输入序列长度
                 label_len: int,        # 标签长度（解码器起始部分）
                 pred_len: int,         # 预测长度
                 # 模型参数
                 d_model: int = 256,    # 模型维度
                 n_heads: int = 8,      # 注意力头数
                 d_ff: int = 512,       # 前馈网络维度
                 e_layers: int = 2,     # 编码器层数
                 d_layers: int = 2,     # 解码器层数
                 # LSTM参数
                 lstm_hidden: int = 128,
                 lstm_layers: int = 2,
                 # 其他参数
                 factor: int = 5,       # 概率稀疏注意力因子
                 dropout: float = 0.1,
                 target_dim: int = 1):  # 目标维度
        super(LSTMInformer, self).__init__()
        
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len
        
        # 编码器嵌入层
        self.enc_embedding = DataEmbedding(enc_in, d_model, dropout)
        
        # 解码器嵌入层
        self.dec_embedding = DataEmbedding(dec_in, d_model, dropout)
        
        # 编码器
        self.encoder = Encoder(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_layers=e_layers,
            factor=factor,
            dropout=dropout
        )
        
        # 解码器
        self.decoder = Decoder(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_layers=d_layers,
            lstm_hidden=lstm_hidden,
            lstm_layers=lstm_layers,
            dropout=dropout
        )
        
        # 输出层
        self.output_layer = OutputFCL(
            d_model=d_model,
            pred_len=pred_len,
            target_dim=target_dim,
            hidden_dims=[256, 128],
            dropout=dropout
        )
    
    def forward(self, x_enc: torch.Tensor, x_dec: torch.Tensor,
                enc_time: Optional[torch.Tensor] = None,
                dec_time: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x_enc: 编码器输入 [batch, seq_len, enc_in]
            x_dec: 解码器输入 [batch, label_len + pred_len, dec_in]
            enc_time: 编码器时间标记（可选）
            dec_time: 解码器时间标记（可选）
        
        Returns:
            预测结果 [batch, pred_len, target_dim]
        """
        # 编码器
        enc_out = self.enc_embedding(x_enc, enc_time)
        enc_out, _ = self.encoder(enc_out)
        
        # 解码器
        dec_out = self.dec_embedding(x_dec, dec_time)
        dec_out = self.decoder(dec_out, enc_out)
        
        # 输出层
        output = self.output_layer(dec_out)
        
        return output
    
    def get_model_info(self) -> Dict:
        """获取模型信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'seq_len': self.seq_len,
            'label_len': self.label_len,
            'pred_len': self.pred_len
        }


# ==================== 简化版模型（用于快速测试）====================

class LSTMInformerSimple(nn.Module):
    """
    简化版LSTM-Informer模型
    
    仅使用编码器输入，适用于简单的时间序列预测任务
    """
    def __init__(self,
                 n_features: int,       # 输入特征数
                 d_model: int = 256,    # 模型维度
                 n_heads: int = 8,      # 注意力头数
                 d_ff: int = 512,       # 前馈网络维度
                 n_past: int = 36,      # 历史长度
                 n_future: int = 12,    # 预测长度
                 e_layers: int = 2,     # 编码器层数
                 d_layers: int = 2,     # 解码器层数
                 lstm_hidden: int = 128,
                 lstm_layers: int = 2,
                 dropout: float = 0.1):
        super(LSTMInformerSimple, self).__init__()
        
        self.n_past = n_past
        self.n_future = n_future
        
        # 嵌入层
        self.embedding = DataEmbedding(n_features, d_model, dropout)
        
        # 编码器
        self.encoder = Encoder(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_layers=e_layers,
            dropout=dropout
        )
        
        # 解码器（简化版，直接使用编码器输出）
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                lstm_hidden=lstm_hidden,
                lstm_layers=lstm_layers,
                dropout=dropout
            )
            for _ in range(d_layers)
        ])
        self.decoder_norm = nn.LayerNorm(d_model)
        
        # 输出层
        self.output_layer = OutputFCL(
            d_model=d_model,
            pred_len=n_future,
            target_dim=1,
            hidden_dims=[256, 128],
            dropout=dropout
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch_size, n_past, n_features]
        返回: [batch_size, n_future]
        """
        # 嵌入
        x = self.embedding(x)
        
        # 编码器
        enc_out, _ = self.encoder(x)
        
        # 解码器
        dec_out = enc_out
        for layer in self.decoder_layers:
            dec_out = layer(dec_out, enc_out)
        dec_out = self.decoder_norm(dec_out)
        
        # 输出
        output = self.output_layer(dec_out)
        
        return output.squeeze(-1)  # [batch, n_future]


# ==================== 导出 ====================

__all__ = [
    # 嵌入层
    'PositionalEncoding',
    'TemporalEmbedding', 
    'TokenEmbedding',
    'DataEmbedding',
    # 注意力机制
    'ProbSparseAttention',
    'MultiHeadSelfAttention',
    'CrossAttention',
    # 其他模块
    'DistillingLayer',
    'IRFFN',
    # 编码器
    'EncoderLayer',
    'Encoder',
    # 解码器
    'DecoderLayer',
    'Decoder',
    # 输出层
    'OutputFCL',
    # 完整模型
    'LSTMInformer',
    'LSTMInformerSimple',
]
