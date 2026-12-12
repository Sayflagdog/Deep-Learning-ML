"""Метрики расстояния между распределениями для детекции дрифта"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# Вспомогательные функции (НЕ ИЗМЕНЯТЬ)

def _pairwise_squared_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Матрица квадратов евклидовых расстояний между строками ``a`` и ``b``"""
    a_sq = (a * a).sum(dim=1, keepdim=True)       # (N, 1)
    b_sq = (b * b).sum(dim=1, keepdim=True).T     # (1, M)
    cross = a @ b.T                                # (N, M)
    return (a_sq + b_sq - 2.0 * cross).clamp_min(0.0)


# Задание B1.1a. MMD с RBF-ядром

def mmd_rbf(
    X: torch.Tensor,
    Y: torch.Tensor,
    gamma: float | None = None,
) -> torch.Tensor:
    """Квадрат Maximum Mean Discrepancy с гауссовым (RBF) ядром"""
    if X.ndim != 2 or Y.ndim != 2 or X.size(1) != Y.size(1) or X.size(0) < 1 or Y.size(0) < 1:
        raise ValueError("Нужны непустые матрицы с одинаковой размерностью признаков")
    if gamma is None:
        Z = torch.cat([X, Y], dim=0)
        distances = _pairwise_squared_distances(Z, Z)
        indices = torch.triu_indices(len(Z), len(Z), offset=1, device=Z.device)
        median = distances[indices[0], indices[1]].median()
        gamma = 1.0 if median.item() == 0 else 1.0 / (2.0 * median)
    xx = torch.exp(-gamma * _pairwise_squared_distances(X, X)).mean()
    yy = torch.exp(-gamma * _pairwise_squared_distances(Y, Y)).mean()
    xy = torch.exp(-gamma * _pairwise_squared_distances(X, Y)).mean()
    return xx - 2.0 * xy + yy


# Задание B1.1b. Косинусное расстояние между центроидами

def cosine_centroid_distance(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """Косинусное расстояние между центроидами (средними) выборок"""
    if X.ndim != 2 or Y.ndim != 2 or X.size(1) != Y.size(1) or X.size(0) < 1 or Y.size(0) < 1:
        raise ValueError("Нужны непустые матрицы с одинаковой размерностью признаков")
    return 1.0 - F.cosine_similarity(X.mean(dim=0), Y.mean(dim=0), dim=0, eps=1e-12)


# Задание B1.1c. Sliced Wasserstein Distance

def sliced_wasserstein_distance(
    X: torch.Tensor,
    Y: torch.Tensor,
    n_projections: int = 100,
    seed: int | None = None,
) -> torch.Tensor:
    """Монте-Карло оценка Sliced Wasserstein-1 расстояния"""
    if X.ndim != 2 or Y.ndim != 2 or X.size(1) != Y.size(1) or X.size(0) < 1 or Y.size(0) < 1 or n_projections < 1:
        raise ValueError("Неверные формы выборок или число проекций")
    generator = None if seed is None else torch.Generator(device=X.device).manual_seed(int(seed))
    directions = torch.randn(n_projections, X.size(1), generator=generator, device=X.device, dtype=X.dtype)
    directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-12)
    projected_x = (X @ directions.T).sort(dim=0).values
    projected_y = (Y @ directions.T).sort(dim=0).values
    if X.size(0) != Y.size(0):
        grid = torch.linspace(0.0, 1.0, steps=max(X.size(0), Y.size(0)), device=X.device, dtype=X.dtype)
        projected_x = _quantile_resample(projected_x, grid)
        projected_y = _quantile_resample(projected_y, grid)
    return (projected_x - projected_y).abs().mean()


def _quantile_resample(
    sorted_values: torch.Tensor,
    quantile_grid: torch.Tensor,
) -> torch.Tensor:
    """Линейная интерполяция отсортированных значений на квантильной сетке"""
    s = sorted_values.size(0)
    if s == 1:
        return sorted_values.expand(quantile_grid.size(0), -1)

    source_positions = torch.linspace(
        0.0, 1.0, steps=s, device=sorted_values.device, dtype=sorted_values.dtype
    )

    indices = torch.searchsorted(source_positions, quantile_grid)
    indices = indices.clamp(min=1, max=s - 1)

    left = indices - 1
    right = indices

    left_pos = source_positions[left]
    right_pos = source_positions[right]

    weights = (quantile_grid - left_pos) / (right_pos - left_pos)

    left_values = sorted_values[left]    # (T, K)
    right_values = sorted_values[right]  # (T, K)
    return left_values + weights.unsqueeze(1) * (right_values - left_values)
