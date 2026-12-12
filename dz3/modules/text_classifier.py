"""Раздел 4N. Классификация текста на своем Transformer encoder"""

from __future__ import annotations

import torch
import torch.nn as nn

from modules.transformer import TransformerEncoder


# Задание 4.1N. Masked mean pooling и TextClassifier

def masked_mean_pooling(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Усредняет скрытые состояния только по настоящим токенам"""
    if hidden_states.ndim != 3 or attention_mask.ndim != 2 or hidden_states.shape[:2] != attention_mask.shape:
        raise ValueError(f"Несогласованные формы {tuple(hidden_states.shape)} и {tuple(attention_mask.shape)}")
    mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
    return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


class TextClassifier(nn.Module):
    """Классификатор текста: ``TransformerEncoder`` -> pooling -> ``Linear``"""

    _VALID_POOLING = ("mean", "cls")

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 128,
        num_heads: int = 4,
        d_ff: int = 256,
        num_layers: int = 2,
        max_len: int = 128,
        dropout: float = 0.1,
        pad_idx: int = 0,
        pooling: str = "mean",
    ) -> None:
        """Создает encoder, dropout и классификационную голову"""
        super().__init__()
        if pooling not in self._VALID_POOLING:
            raise ValueError(f"Неизвестный pooling {pooling}")
        self.pooling = pooling
        self.pad_idx = pad_idx
        self.encoder = TransformerEncoder(vocab_size, d_model, num_heads, d_ff, num_layers, max_len, dropout, pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Возвращает логиты классов для батча токенизированных текстов"""
        if attention_mask is None:
            attention_mask = input_ids != self.pad_idx
        hidden = self.encoder(input_ids, attention_mask)
        pooled = hidden[:, 0] if self.pooling == "cls" else masked_mean_pooling(hidden, attention_mask)
        return self.head(self.dropout(pooled))
