"""Извлечение эмбеддингов из TransformerEncoder с пулингом"""

from __future__ import annotations

import torch

from modules.transformer import TransformerEncoder

_VALID_POOLING: frozenset[str] = frozenset({"mean", "cls"})


# Задание B1.2. Извлечение эмбеддингов

def extract_embeddings(
    model: TransformerEncoder,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str = "mean",
) -> torch.Tensor:
    """Извлекает пулированные эмбеддинги из TransformerEncoder"""
    if pooling not in _VALID_POOLING:
        raise ValueError(f"Неизвестный pooling {pooling}")
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            hidden = model(input_ids, attention_mask)
            if pooling == "cls":
                return hidden[:, 0, :].detach()
            mask = attention_mask.to(hidden.dtype).unsqueeze(-1)
            return ((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)).detach()
    finally:
        model.train(was_training)
