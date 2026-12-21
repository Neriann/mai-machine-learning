"""Линейная регрессия для одной целевой переменной."""

import numpy as np


class Scaler:
    def __init__(self, mode="zscore", min_scale=0):
        self.mode = mode
        self.min_scale = min_scale

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if self.mode == "zscore":
            self.offset_ = X.mean(axis=0)
            scale = X.std(axis=0)
        elif self.mode == "minmax":
            self.offset_ = X.min(axis=0)
            scale = np.ptp(X, axis=0)
        else:
            raise ValueError("Expected zscore or minmax")
        self.scale_ = np.maximum(np.where(scale == 0, 1, scale), self.min_scale)
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.offset_) / self.scale_


class LinearRegression:
    """Минимизирует MSE/2 + l1*||w||₁ + l2*||w||²/2 + lp*sum(|w|^p)/p."""

    def __init__(self, method="analytic", *, l1=0, l2=0, lp=0, p=2,
                 epochs=500, rate=0.1, seed=42):
        if method not in ("analytic", "gd", "sgd"):
            raise ValueError("Expected analytic, gd or sgd")
        if min(l1, l2, lp) < 0 or p < 1 or epochs < 1 or rate <= 0:
            raise ValueError("Check penalty, exponent and optimization parameters")
        if method == "analytic" and (l1 or (lp and p != 2)):
            raise ValueError("Only quadratic penalties have an analytic solver")
        self.method = method
        self.l1, self.l2, self.lp, self.p = l1, l2, lp, p
        self.epochs, self.rate, self.seed = epochs, rate, seed

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if X.ndim != 2 or y.shape != (len(X),) or not len(X):
            raise ValueError("Expected X (n, d) and y (n,)")
        # Центрирование исключает свободный член из штрафа.
        x_mean, y_mean = X.mean(axis=0), y.mean()
        A, b = X - x_mean, y - y_mean
        if self.method == "analytic":
            alpha = len(A) * (self.l2 + self.lp)
            if alpha:
                gram = A.T @ A
                gram.flat[::len(gram) + 1] += alpha
                self.coef_ = np.linalg.solve(gram, A.T @ b)
            else:
                # Решение МНК через SVD устойчиво и при линейной зависимости.
                self.coef_ = np.linalg.lstsq(A, b, rcond=None)[0]
        else:
            self.coef_ = self._descent(A, b)
        self.intercept_ = y_mean - x_mean @ self.coef_
        return self

    def _descent(self, A, b):
        rng = np.random.default_rng(self.seed)
        w = np.zeros(A.shape[1])
        threshold = self.l1 + (self.lp if self.p == 1 else 0)
        steps = 0
        for _ in range(self.epochs):
            # GD использует все строки, SGD — по одной в случайном порядке.
            indices = [slice(None)] if self.method == "gd" else rng.permutation(len(A))
            for i in indices:
                x = A[i]
                if self.method == "gd":
                    grad = x.T @ (x @ w - b) / len(A)
                    eta = self.rate
                else:
                    grad = x * (x @ w - b[i])
                    eta = self.rate / (1 + self.rate * steps / 10)
                grad += self.l2 * w
                if self.lp and self.p > 1:
                    grad += self.lp * np.sign(w) * np.abs(w)**(self.p - 1)
                w -= eta * grad
                if threshold:
                    w = np.sign(w) * np.maximum(np.abs(w) - eta * threshold, 0)
                steps += 1
        return w

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
