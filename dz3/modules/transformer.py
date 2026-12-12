"""Transformer encoder building blocks (pre-norm architecture)"""

from __future__ import annotations

import torch
import torch.nn as nn

from modules.attention import MultiHeadAttention
from modules.embeddings import TokenEmbeddingPipeline


# Задание 3.1. Transformer Encoder Block

class TransformerEncoderBlock(nn.Module):
    """Один блок Transformer encoder с **pre-norm** архитектурой"""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        """Инициализирует все компоненты блока"""
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.gelu = nn.GELU()
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Применяет один блок Transformer encoder к входному тензору"""
        normalized = self.norm1(x)
        x = x + self.dropout1(self.self_attn(normalized, normalized, normalized, mask=mask))
        normalized = self.norm2(x)
        x = x + self.dropout3(self.linear2(self.dropout2(self.gelu(self.linear1(normalized)))))
        return x


# Задание 3.2. Transformer Encoder

class TransformerEncoder(nn.Module):
    """Полный Transformer encoder"""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int,
        max_len: int,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ) -> None:
        """Инициализирует embedding-пайплайн, стек блоков и финальный LayerNorm"""
        super().__init__()
        self.embedding = TokenEmbeddingPipeline(vocab_size, d_model, max_len, pos_encoding="sinusoidal", dropout=dropout, layer_norm=True, pad_idx=pad_idx)
        self.layers = nn.ModuleList([TransformerEncoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Кодирует батч последовательностей token-id"""
        x = self.embedding(input_ids)
        mask = attention_mask
        if mask is not None and mask.ndim == 2:
            mask = mask.unsqueeze(1)
        for layer in self.layers:
            x = layer(x, mask=mask)
        return self.final_norm(x)
