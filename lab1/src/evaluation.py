"""Метрики и разбиения для проверки регрессии."""

import numpy as np


def _pair(y, pred):
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    if y.ndim != 1 or y.shape != pred.shape or not len(y):
        raise ValueError("Expected two non-empty vectors of equal length")
    return y, pred


def mse(y, pred):
    y, pred = _pair(y, pred)
    return np.mean((y - pred)**2)


def mae(y, pred):
    y, pred = _pair(y, pred)
    return np.mean(np.abs(y - pred))


def r2(y, pred):
    y, pred = _pair(y, pred)
    if len(y) < 2:
        return np.nan
    total = np.sum((y - y.mean())**2)
    if total == 0:
        return float(np.array_equal(y, pred))
    return 1 - np.sum((y - pred)**2) / total


def mape(y, pred):
    y, pred = _pair(y, pred)
    return np.mean(np.abs(y - pred) / np.maximum(np.abs(y), np.finfo(float).eps))


def k_fold(n, k=5, seed=42):
    if not 2 <= k <= n:
        raise ValueError("Expected 2 <= k <= n")
    order = np.random.RandomState(seed).permutation(n)
    for fold in np.array_split(order, k):
        valid = np.zeros(n, dtype=bool)
        valid[fold] = True
        yield np.flatnonzero(~valid), np.flatnonzero(valid)


def leave_one_out(n):
    if n < 2:
        raise ValueError("At least two samples required")
    rows = np.arange(n)
    for i in rows:
        yield rows[rows != i], np.array([i])
