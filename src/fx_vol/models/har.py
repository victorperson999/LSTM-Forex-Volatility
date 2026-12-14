"""Hourly HAR-D (Heterogeneous Autoregressive with hour-of-day dummies) OLS baseline.

Matches proposal Section 2, Equation (2):
    y_hat_{t+1} = beta_0 + beta_h * y_t + beta_d * y_bar^{(24)}_t
                  + beta_w * y_bar^{(120)}_t + beta_m * y_bar^{(504)}_t + delta_{tau(t+1)}
where hour 0 is absorbed into beta_0 for full rank.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HAR_BASE_COLS = ("y", "y_bar_24", "y_bar_120", "y_bar_504")


def build_har_design_matrix(df: pd.DataFrame, end_indices: np.ndarray) -> np.ndarray:
    """Build OLS design matrix of shape (len(end_indices), 28) for feature-end rows `t`."""
    sub = df.iloc[end_indices]
    base = sub[list(HAR_BASE_COLS)].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(base)):
        raise ValueError("Non-finite HAR features encountered in build_har_design_matrix.")

    taus = sub["target_tau"].to_numpy(dtype=np.int64)
    if np.any((taus < 0) | (taus > 23)):
        raise ValueError("target_tau values must lie in 0..23.")

    n = len(end_indices)
    intercept = np.ones((n, 1), dtype=np.float64)
    # 23 hour-of-day dummies for tau in 1..23 (tau == 0 absorbed into intercept)
    dummies = np.zeros((n, 23), dtype=np.float64)
    nonzero_mask = taus > 0
    dummies[nonzero_mask, taus[nonzero_mask] - 1] = 1.0

    return np.hstack([intercept, base, dummies])


class HARDModel:
    """Ordinary least squares estimator for the hourly HAR-D model."""

    def __init__(self) -> None:
        self.coef_: np.ndarray | None = None
        self.feature_names_: list[str] = (
            ["intercept", *HAR_BASE_COLS] + [f"hour_{h}" for h in range(1, 24)]
        )

    def fit(self, df: pd.DataFrame, end_indices: np.ndarray) -> HARDModel:
        X = build_har_design_matrix(df, end_indices)
        y = df["target_y"].iloc[end_indices].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(y)):
            raise ValueError("Non-finite target_y values in HAR-D fit.")
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        self.coef_ = coef
        return self

    def predict(self, df: pd.DataFrame, end_indices: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("HARDModel must be fit before calling predict.")
        X = build_har_design_matrix(df, end_indices)
        return X @ self.coef_

    def coefficients_dict(self) -> dict[str, float]:
        if self.coef_ is None:
            raise RuntimeError("HARDModel is not fit.")
        return {name: float(val) for name, val in zip(self.feature_names_, self.coef_, strict=True)}
