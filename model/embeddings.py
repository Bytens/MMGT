"""Signal and position embeddings used in Section IV-C."""

import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """Sinusoidal position embedding for a sequence of shape [B, T, D]."""

    def __init__(self, d_model, max_len=128):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[: x.size(1), :].unsqueeze(0)
        return x


class PeriodicSignalEmbedding(nn.Module):
    """Token and position embeddings for the periodic pathway."""

    def __init__(self, input_dim, d_model, dropout=0.1, use_conv=True, max_len=128):
        super().__init__()
        self.use_conv = use_conv

        if use_conv:
            self.token_embedding = nn.Sequential(
                nn.Conv1d(input_dim, d_model, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm1d(d_model),
                nn.GELU(),
            )
        else:
            self.token_embedding = nn.Linear(input_dim, d_model)

        self.positional_encoding = PositionalEncoding(d_model, max_len=max_len)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        if self.use_conv:
            x_conv = x.permute(0, 2, 1)

            x = self.token_embedding(x_conv)
            x = x.permute(0, 2, 1)
        else:
            x = self.token_embedding(x)

        x = self.positional_encoding(x)
        x = self.layer_norm(x)
        return self.dropout(x)
