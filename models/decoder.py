import torch
import torch.nn as nn
from models.attn import MultiHeadSelfAttention, CrossAttention
from models.feedforward import DecoderIRFFN
from models.lstm import LSTM  # 如需自定义LSTM可以切换，否则可用nn.LSTM

class LSTMDecoder(nn.Module):
    """
    LSTM增强解码器
    - LSTM层
    - 多头自注意力
    - 交叉注意力
    - 改进残差前馈网络
    - 层归一化
    """
    def __init__(self, d_model=256, hidden_size=128, num_lstm_layers=2, n_heads=8, d_ff=1024, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
            batch_first=True
        )
        self.lstm_proj = nn.Linear(hidden_size, d_model)
        self.self_attention = MultiHeadSelfAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.cross_attention = CrossAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.feed_forward = DecoderIRFFN(d_model=d_model, d_ff=d_ff, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
    
    def forward(self, x, encoder_output, self_attn_mask=None):
        lstm_out, _ = self.lstm(x)
        lstm_out = self.lstm_proj(lstm_out)
        x = self.norm1(x + self.dropout1(lstm_out))
        self_attn_out, _ = self.self_attention(x, self_attn_mask)
        x = self.norm2(x + self.dropout2(self_attn_out))
        cross_attn_out, _ = self.cross_attention(x, encoder_output, encoder_output)
        x = self.norm3(x + self.dropout3(cross_attn_out))
        ff_out = self.feed_forward(x)
        x = x + ff_out
        return x

    def get_model_info(self):
        return {
            'd_model': self.d_model,
            'hidden_size': self.hidden_size,
            'total_params': sum(p.numel() for p in self.parameters()),
            'trainable_params': sum(p.numel() for p in self.parameters() if p.requires_grad)
        }


__all__ = ['LSTMDecoder']
