"""Shared volatility forecast evaluation metrics (log-RV MSE and QLIKE)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _validate_pair(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.size == 0:
        raise ValueError("Cannot evaluate metrics on empty arrays.")
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape} vs y_pred={yp.shape}")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("Non-finite values encountered in y_true or y_pred.")
    return yt, yp


def mse_log_rv(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean squared error on log realized volatility."""
    yt, yp = _validate_pair(y_true, y_pred)
    return float(np.mean((yt - yp) ** 2))


def qlike(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """QLIKE loss comparing true variance exp(2*y_true) vs forecast exp(2*y_pred).

    Computes mean(expm1(d) - d) where d = 2 * (y_true - y_pred), which is algebraically
    identical to mean(sigma^2 / sigma_hat^2 - log(sigma^2 / sigma_hat^2) - 1) while
    avoiding overflow/underflow and catastrophic cancellation near d = 0.
    """
    yt, yp = _validate_pair(y_true, y_pred)
    d = 2.0 * (yt - yp)
    if np.any(d > 700.0):
        return float("inf")
    return float(np.mean(np.expm1(d) - d))


def evaluate_predictions(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    """Compute full suite of regression and variance-scale metrics on original log-RV scale."""
    yt, yp = _validate_pair(y_true, y_pred)
    err = yt - yp
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - np.sum(err**2) / ss_tot) if ss_tot > 0.0 else float("nan")
    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "qlike": qlike(yt, yp),
        "r2": r2,
        "n": int(yt.size),
    }
