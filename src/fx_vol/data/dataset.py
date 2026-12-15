"""Contiguous tensor PyTorch Dataset and locked timestamp alignment for HAR-D & LSTM."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from fx_vol.config import (
    CYCLICAL_FEATURE_COLS,
    DATA_PROCESSED_DIR,
    FEATURE_COLS,
    MIN_LOCKED_TARGET_IDX,
    SCALED_FEATURE_COLS,
)


@dataclass(frozen=True)
class PreparedPairData:
    """In-memory standardized tensors + raw DataFrame for one currency pair."""

    symbol: str
    df: pd.DataFrame
    meta: dict[str, Any]
    x_std: torch.Tensor  # shape (T, 7), float32 (warmup rows 0..502 contain NaN, never accessed)
    y_std: torch.Tensor  # shape (T,), float32
    y_raw: np.ndarray  # shape (T,), float64
    target_mean: float
    target_std: float
    train_end_indices: np.ndarray
    val_end_indices: np.ndarray
    test_end_indices: np.ndarray


def get_locked_split_indices(
    df: pd.DataFrame,
    split: str,
    *,
    min_target_idx: int = MIN_LOCKED_TARGET_IDX,
) -> np.ndarray:
    """Return 0-based feature-end row indices `t` for targets `t + 1` in `split`.

    Locks `t + 1 >= min_target_idx` (default 623 = 503 + max_N) so every LSTM window
    `[t - N + 1 .. t]` for all N in {12, 24, 48, 120} contains zero NaN HAR-504 values
    and HAR-D + every LSTM config evaluate on the exact same target timestamps.
    """
    min_end_idx = min_target_idx - 1
    row_positions = np.arange(len(df), dtype=np.int64)
    split_match = (df["split"] == split).fillna(False).to_numpy(dtype=bool)
    mask = (row_positions >= min_end_idx) & split_match
    end_indices = row_positions[mask]
    # Defensive invariant: every selected row must have a valid next-hour target t + 1 < len(df)
    if len(end_indices) > 0 and int(end_indices[-1]) >= len(df) - 1:
        raise ValueError(f"Split '{split}' includes final row without target t+1.")
    return end_indices


def build_standardized_arrays(
    df: pd.DataFrame,
    meta: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Standardize the first 5 features and target y using train-only stats from meta.json."""
    scaler = meta["scaler"]
    cols_arr: list[np.ndarray] = []
    for col in SCALED_FEATURE_COLS:
        mean = float(scaler[col]["mean"])
        std = float(scaler[col]["std"])
        vals = (df[col].to_numpy(dtype=np.float64) - mean) / std
        cols_arr.append(vals)
    for col in CYCLICAL_FEATURE_COLS:
        cols_arr.append(df[col].to_numpy(dtype=np.float64))

    if len(cols_arr) != len(FEATURE_COLS):
        raise AssertionError("Feature column mismatch.")

    x_np = np.column_stack(cols_arr).astype(np.float32)
    y_raw = df["y"].to_numpy(dtype=np.float64)
    target_mean = float(meta["target_scaler"]["mean"])
    target_std = float(meta["target_scaler"]["std"])
    y_std_np = ((y_raw - target_mean) / target_std).astype(np.float32)

    return torch.from_numpy(np.ascontiguousarray(x_np)), torch.from_numpy(
        np.ascontiguousarray(y_std_np)
    ), y_raw


def load_prepared_pair(
    symbol: str,
    *,
    processed_root: Path = DATA_PROCESSED_DIR,
    min_target_idx: int = MIN_LOCKED_TARGET_IDX,
) -> PreparedPairData:
    """Load preprocessed Parquet + meta JSON and build aligned split indices."""
    parquet_path = processed_root / f"{symbol}_hourly.parquet"
    meta_path = processed_root / f"{symbol}_meta.json"
    if not parquet_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing preprocessed files for {symbol}: {parquet_path}, {meta_path}"
        )

    df = pd.read_parquet(parquet_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    x_std, y_std, y_raw = build_standardized_arrays(df, meta)

    return PreparedPairData(
        symbol=symbol,
        df=df,
        meta=meta,
        x_std=x_std,
        y_std=y_std,
        y_raw=y_raw,
        target_mean=float(meta["target_scaler"]["mean"]),
        target_std=float(meta["target_scaler"]["std"]),
        train_end_indices=get_locked_split_indices(df, "train", min_target_idx=min_target_idx),
        val_end_indices=get_locked_split_indices(df, "val", min_target_idx=min_target_idx),
        test_end_indices=get_locked_split_indices(df, "test", min_target_idx=min_target_idx),
    )


class VolatilityWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Self-contained (N, 7) sequence windows predicting standardized y_{t+1}."""

    def __init__(
        self,
        x_std: torch.Tensor,
        y_std: torch.Tensor,
        end_indices: np.ndarray,
        seq_len: int,
    ) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if len(end_indices) == 0:
            raise ValueError("end_indices must be non-empty.")

        min_start = int(np.min(end_indices)) - seq_len + 1
        max_target = int(np.max(end_indices)) + 1
        if min_start < 0:
            raise ValueError(
                f"Minimum window start index {min_start} < 0 for seq_len={seq_len}."
            )
        if max_target >= len(y_std):
            raise ValueError(
                f"Maximum target index {max_target} out of bounds for length {len(y_std)}."
            )

        # Verify every accessible feature row and target is strictly finite (zero NaN poisoning)
        used_x = x_std[min_start : int(np.max(end_indices)) + 1]
        if not torch.isfinite(used_x).all():
            raise ValueError(
                f"Non-finite feature values found in accessible window range "
                f"[{min_start}..{int(np.max(end_indices))}] for seq_len={seq_len}."
            )
        used_y = y_std[torch.as_tensor(end_indices + 1, dtype=torch.long)]
        if not torch.isfinite(used_y).all():
            raise ValueError("Non-finite target values found in VolatilityWindowDataset.")

        self.x_std = x_std
        self.y_std = y_std
        self.end_indices = np.asarray(end_indices, dtype=np.int64)
        self.seq_len = int(seq_len)

    def __len__(self) -> int:
        return int(len(self.end_indices))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = int(self.end_indices[idx])
        x_win = self.x_std[t - self.seq_len + 1 : t + 1]
        y_next = self.y_std[t + 1]
        return x_win, y_next
