"""Раздел 1b. Эмбеддинги: позиционное кодирование, collate, pipeline"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


# Задание 1.3a. Синусоидальное позиционное кодирование

def sinusoidal_positional_encoding(
    max_len: int,
    d_model: int,
) -> torch.Tensor:
    """Вычисляет синусоидальное позиционное кодирование"""
    if max_len < 1 or d_model < 1:
        raise ValueError("max_len и d_model должны быть положительными")
    positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    angles = positions * frequencies
    encoding = torch.zeros(max_len, d_model, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(angles)
    encoding[:, 1::2] = torch.cos(angles[:, :d_model // 2])
    return encoding


# Задание 1.3b. Обучаемое позиционное кодирование

class LearnablePositionalEmbedding(nn.Module):
    """Обучаемое позиционное кодирование"""

    def __init__(self, max_len: int, d_model: int) -> None:
        """Инициализирует обучаемую матрицу позиционных эмбеддингов"""
        super().__init__()
        if max_len < 1 or d_model < 1:
            raise ValueError("max_len и d_model должны быть положительными")
        self.max_len = max_len
        self.embedding = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Прибавляет позиционные эмбеддинги к входному тензору"""
        length = x.size(1)
        if length > self.max_len:
            raise ValueError(f"Длина {length} превышает max_len {self.max_len}")
        positions = torch.arange(length, device=x.device)
        return x + self.embedding(positions).unsqueeze(0)


# Задание 1.4. Collate-функция

def collate_fn(
    sequences: list[list[int]],
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Собирает батч из последовательностей разной длины с паддингом"""
    if not sequences:
        raise ValueError("Батч не должен быть пустым")
    lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
    max_length = int(lengths.max())
    input_ids = torch.full((len(sequences), max_length), pad_id, dtype=torch.long)
    for i, sequence in enumerate(sequences):
        input_ids[i, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
    attention_mask = torch.arange(max_length).unsqueeze(0) < lengths.unsqueeze(1)
    return input_ids, attention_mask


# Задание 1.5. Входной эмбеддинг-пайплайн

class TokenEmbeddingPipeline(nn.Module):
    """Входной блок Transformer encoder"""

    _VALID_PE_TYPES = ("sinusoidal", "learnable")

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_len: int,
        pos_encoding: str = "sinusoidal",
        dropout: float = 0.1,
        layer_norm: bool = True,
        pad_idx: int = 0,
    ) -> None:
        """Инициализирует все компоненты пайплайна"""
        super().__init__()
        if pos_encoding not in self._VALID_PE_TYPES:
            raise ValueError(f"Неизвестный тип кодирования {pos_encoding}")
        self.d_model = d_model
        self.max_len = max_len
        self.pos_encoding = pos_encoding
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        if pos_encoding == "sinusoidal":
            self.register_buffer("pe", sinusoidal_positional_encoding(max_len, d_model), persistent=False)
        else:
            self.position_embedding = LearnablePositionalEmbedding(max_len, d_model)
        self.layer_norm = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Пропускает входные идентификаторы через эмбеддинг-пайплайн"""
        length = input_ids.size(1)
        if length > self.max_len:
            raise ValueError(f"Длина {length} превышает max_len {self.max_len}")
        x = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        if self.pos_encoding == "sinusoidal":
            x = x + self.pe[:length]
        else:
            x = self.position_embedding(x)
        return self.dropout(self.layer_norm(x))
