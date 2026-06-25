import torch
import torch.nn as nn
from typing import Optional


class LSTM(nn.Module):
    def __init__(self, 
                 input_size: int, 
                 hidden_size: int, 
                 num_layers: int = 1, 
                 output_size: int = 1,
                 dropout: float = 0.1,
                 batch_first: bool = True):
        super(LSTM, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        last_output = self.dropout(last_output)
        output = self.fc(last_output)
        return output

    def init_hidden(self, batch_size, device=None):
        if device is None:
            device = next(self.parameters()).device
            
        h_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        c_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        
        return h_0, c_0


class BidirectionalLSTM(nn.Module):
    def __init__(self, 
                 input_size: int, 
                 hidden_size: int, 
                 num_layers: int = 1, 
                 output_size: int = 1,
                 dropout: float = 0.1,
                 batch_first: bool = True):
        super(BidirectionalLSTM, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.fc = nn.Linear(hidden_size * 2, output_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        last_output = self.dropout(last_output)
        output = self.fc(last_output)
        return output


class StackedLSTM(nn.Module):
    def __init__(self, 
                 input_size: int, 
                 hidden_sizes: list, 
                 output_size: int = 1,
                 dropout: float = 0.1,
                 batch_first: bool = True):
        super(StackedLSTM, self).__init__()
        
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.num_layers = len(hidden_sizes)
        self.output_size = output_size
        
        self.lstm_layers = nn.ModuleList()
        
        self.lstm_layers.append(nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_sizes[0],
            num_layers=1,
            batch_first=batch_first
        ))
        
        for i in range(1, len(hidden_sizes)):
            self.lstm_layers.append(nn.LSTM(
                input_size=hidden_sizes[i-1],
                hidden_size=hidden_sizes[i],
                num_layers=1,
                batch_first=batch_first
            ))
        
        self.fc = nn.Linear(hidden_sizes[-1], output_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        for i, lstm_layer in enumerate(self.lstm_layers):
            x, _ = lstm_layer(x)
            if i < len(self.lstm_layers) - 1:
                x = self.dropout(x)
        
        last_output = x[:, -1, :]
        output = self.fc(last_output)
        return output


__all__ = [
    'LSTM',
    'BidirectionalLSTM', 
    'StackedLSTM'
]