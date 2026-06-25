import torch
import torch.nn as nn
from .attn import FullAttention, ProbAttention, AttentionLayer, MultiHeadSelfAttention, CrossAttention
from .embed import DataEmbedding
from .encoder import Encoder, EncoderLayer, ConvLayer
from .decoder import LSTMDecoder
from .feedforward import EncoderIRFFN, DecoderIRFFN
from .lstm import LSTM
from .output import TimeSeriesFCL

class InformerLikeModel(nn.Module):
    def __init__(self, c_in, d_model=256, n_heads=8, e_layers=2, d_ff=1024, dropout=0.1, pred_len=24):
        super().__init__()
        self.embedding = DataEmbedding(c_in=c_in, d_model=d_model, dropout=dropout)
        attn_layers = [
            EncoderLayer(
                AttentionLayer(FullAttention(), d_model, n_heads),
                d_model, d_ff, dropout=dropout
            ) for _ in range(e_layers)
        ]
        self.encoder = Encoder(attn_layers, conv_layers=None, norm_layer=nn.LayerNorm(d_model))
        self.decoder = LSTMDecoder(d_model=d_model, hidden_size=128, num_lstm_layers=2, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
        self.head = TimeSeriesFCL(input_dim=d_model, pred_length=pred_len)

    def forward(self, x, x_time=None):
        x_embedded = self.embedding(x, x_time)
        enc_out, _ = self.encoder(x_embedded)
        dec_out = self.decoder(x_embedded, enc_out)
        out = self.head(dec_out)
        return out

__all__ = ['InformerLikeModel']
