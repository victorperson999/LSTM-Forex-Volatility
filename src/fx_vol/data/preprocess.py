"""Preprocess raw 1-minute UTC bid candles into hourly log-RV datasets.

Implements proposal Sections 3.1-3.3 and Section 4 feature definitions:
- Close-availability timestamps (`open_time + 1 min`, UTC)
- Exact duplicate removal and strict unique-timestamp assertion
- OHLC and positivity validation
- Strict 1-minute log returns (delta_t == 60s, no interpolation/extrapolation)
- Hour-start UTC bucketing; retain only hours with exactly 60 valid returns and RV > 0
- Raw unscaled features saved in Parquet; train-only StandardScaler & diagnostics in meta.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fx_vol.config import (
    ALL_YEARS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    HAR_LAGS,
    MIN_LOCKED_TARGET_IDX,
    PAIRS,
    SCALED_FEATURE_COLS,
    TEST_YEAR,
    TRAIN_END_YEAR,
    TRAIN_START_YEAR,
    VAL_YEAR,
)

REQUIRED_RAW_COLS = ("open_time", "open", "high", "low", "close", "volume")


def load_raw_pair_data(
    symbol: str,
    *,
    raw_root: Path = DATA_RAW_DIR,
    years: tuple[int, ...] = ALL_YEARS,
) -> pd.DataFrame:
    """Load and concatenate yearly raw Parquet files for a pair."""
    pair_dir = raw_root / symbol
    frames: list[pd.DataFrame] = []
    for year in years:
        path = pair_dir / f"{year}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing raw yearly file: {path}")
        frames.append(pd.read_parquet(path))
    if not frames:
        raise ValueError(f"No raw files loaded for {symbol}")
    return pd.concat(frames, ignore_index=True)


def aggregate_minutes_to_hourly(
    raw_df: pd.DataFrame,
    *,
    rv_sampling_minutes: int = 1,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate 1-minute candles and aggregate into valid hourly log-RV rows.

    `rv_sampling_minutes` (a divisor of 60) sets the return interval used for RV: with k > 1,
    each retained hour's 60 consecutive 1-minute returns are summed into 60 / k clock-aligned
    k-minute returns before squaring. Hour selection (exactly 60 valid 1-minute returns) is
    unchanged, so every k keeps the identical set of hours and timestamps.

    Returns (hourly_df, diagnostics) with raw unscaled features and HAR rolling means.
    """
    if rv_sampling_minutes < 1 or 60 % rv_sampling_minutes != 0:
        raise ValueError(f"rv_sampling_minutes must divide 60, got {rv_sampling_minutes}")
    missing_cols = [c for c in REQUIRED_RAW_COLS if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Raw DataFrame missing required columns: {missing_cols}")

    diag: dict[str, Any] = {
        "raw_candle_count": int(len(raw_df)),
        "rv_sampling_minutes": int(rv_sampling_minutes),
    }

    df = raw_df.loc[:, list(REQUIRED_RAW_COLS)].copy()
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True).dt.as_unit("s")
    df["close_time"] = df["open_time"] + pd.Timedelta(minutes=1)

    df = df.sort_values("close_time", kind="mergesort").reset_index(drop=True)

    # Remove identical duplicate rows
    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    diag["dropped_exact_duplicates"] = int(before_dedup - len(df))

    # Fail loudly on conflicting duplicate timestamps
    dup_ts_mask = df["close_time"].duplicated(keep=False)
    n_conflicting = int(dup_ts_mask.sum())
    diag["conflicting_timestamp_rows"] = n_conflicting
    if n_conflicting > 0:
        sample_ts = df.loc[dup_ts_mask, "close_time"].head(5).astype(str).tolist()
        raise ValueError(
            f"Found {n_conflicting} rows with conflicting duplicate close_time values "
            f"(samples: {sample_ts})"
        )

    # Track zero-volume flat candles for diagnostics before validation
    diag["zero_volume_candles"] = int((df["volume"] == 0).sum())
    is_flat = (
        (df["open"] == df["high"]) & (df["high"] == df["low"]) & (df["low"] == df["close"])
    )
    diag["flat_ohlc_candles"] = int(is_flat.sum())

    # Validate OHLC invariants, finite values, positive prices, non-negative volume
    price_cols = ["open", "high", "low", "close"]
    finite_mask = np.isfinite(df[price_cols].to_numpy(dtype=np.float64)).all(axis=1) & np.isfinite(
        df["volume"].to_numpy(dtype=np.float64)
    )
    valid_mask = (
        df["open_time"].notna()
        & finite_mask
        & (df["open"] > 0)
        & (df["high"] > 0)
        & (df["low"] > 0)
        & (df["close"] > 0)
        & (df["volume"] >= 0)
        & (df["low"] <= df["open"])
        & (df["open"] <= df["high"])
        & (df["low"] <= df["close"])
        & (df["close"] <= df["high"])
    )
    diag["dropped_invalid_candles"] = int((~valid_mask).sum())
    df = df.loc[valid_mask].reset_index(drop=True)
    diag["valid_candle_count"] = int(len(df))

    # Compute exact 1-minute log returns (delta_t == 60s)
    dt_sec = df["close_time"].diff().dt.total_seconds()
    log_close = np.log(df["close"].to_numpy(dtype=np.float64))
    log_ret = np.empty_like(log_close)
    if len(log_ret) > 0:
        log_ret[0] = np.nan
        log_ret[1:] = np.diff(log_close)

    valid_ret_mask = (dt_sec == 60.0).to_numpy()
    diag["valid_1min_returns"] = int(valid_ret_mask.sum())
    diag["non_consecutive_gaps"] = int((~valid_ret_mask).sum() - 1) if len(df) > 0 else 0

    ret_df = pd.DataFrame(
        {
            "hour_start": df.loc[valid_ret_mask, "open_time"].dt.floor("h").to_numpy(),
            "r": log_ret[valid_ret_mask],
            "r2": log_ret[valid_ret_mask] ** 2,
        }
    )

    hourly_all = (
        ret_df.groupby("hour_start", sort=True)
        .agg(
            n_returns=("r", "size"),
            rv_sq=("r2", "sum"),
            ret_1h=("r", "sum"),
        )
        .reset_index()
    )
    if rv_sampling_minutes > 1:
        # A candle opening at minute m carries the return from price(m) to price(m + 1), so
        # bucket m // k groups returns into clock-aligned k-minute intervals within the hour.
        ret_minute = df.loc[valid_ret_mask, "open_time"].dt.minute.to_numpy()
        ret_df["bucket"] = ret_minute // rv_sampling_minutes
        bucket_ret = ret_df.groupby(["hour_start", "bucket"], sort=True)["r"].sum()
        rv_sq_k = (bucket_ret**2).groupby(level="hour_start").sum()
        hourly_all["rv_sq"] = rv_sq_k.reindex(hourly_all["hour_start"]).to_numpy()

    hourly_all["hour_start"] = pd.to_datetime(hourly_all["hour_start"], utc=True).dt.as_unit("s")
    hourly_all["tau"] = hourly_all["hour_start"].dt.hour.astype(np.int64)

    diag["total_observed_hours"] = int(len(hourly_all))
    incomplete_mask = hourly_all["n_returns"] != 60
    diag["dropped_incomplete_hours"] = int(incomplete_mask.sum())
    diag["dropped_incomplete_by_tau"] = {
        str(h): int(c)
        for h, c in hourly_all.loc[incomplete_mask, "tau"].value_counts().sort_index().items()
    }

    complete = hourly_all.loc[~incomplete_mask].copy()
    zero_rv_mask = complete["rv_sq"] <= 0.0
    diag["dropped_zero_rv_hours"] = int(zero_rv_mask.sum())

    hourly = complete.loc[~zero_rv_mask].sort_values("hour_start").reset_index(drop=True)
    diag["retained_hours"] = int(len(hourly))
    diag["retained_by_tau"] = {
        str(h): int(c) for h, c in hourly["tau"].value_counts().sort_index().items()
    }

    # Realized volatility & target y = log(RV)
    hourly["rv"] = np.sqrt(hourly["rv_sq"].to_numpy(dtype=np.float64))
    hourly["y"] = np.log(hourly["rv"].to_numpy(dtype=np.float64))

    # Cyclical hour-of-day encoding
    angles = 2.0 * np.pi * hourly["tau"].to_numpy(dtype=np.float64) / 24.0
    hourly["hour_sin"] = np.sin(angles)
    hourly["hour_cos"] = np.cos(angles)

    # HAR rolling averages over valid trading-hour observations (inclusive of current hour t)
    for lag in HAR_LAGS:
        hourly[f"y_bar_{lag}"] = hourly["y"].rolling(window=lag, min_periods=lag).mean()

    # Next valid trading-hour target columns (final row has no t+1 -> NaT / NA / None)
    hourly["target_hour"] = hourly["hour_start"].shift(-1)
    hourly["target_y"] = hourly["y"].shift(-1)
    hourly["target_tau"] = hourly["tau"].shift(-1).astype("Int64")

    # Chronological split determined by target_hour year (no future leakage)
    target_years = hourly["target_hour"].dt.year
    splits = pd.Series(pd.NA, index=hourly.index, dtype="object")
    splits.loc[(target_years >= TRAIN_START_YEAR) & (target_years <= TRAIN_END_YEAR)] = "train"
    splits.loc[target_years == VAL_YEAR] = "val"
    splits.loc[target_years == TEST_YEAR] = "test"
    hourly["split"] = splits

    return hourly, diag


def fit_train_scaler(hourly_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Fit StandardScaler (mean, std with ddof=0) strictly on valid non-NaN training rows.

    Uses rows where `TRAIN_START_YEAR <= hour_start.year <= TRAIN_END_YEAR` and all 5 scaled
    features are non-NaN, guaranteeing zero validation/test information enters scaling stats.
    """
    years = hourly_df["hour_start"].dt.year
    train_feat_mask = (
        (years >= TRAIN_START_YEAR)
        & (years <= TRAIN_END_YEAR)
        & (hourly_df[list(SCALED_FEATURE_COLS)].notna().all(axis=1))
    )
    train_rows = hourly_df.loc[train_feat_mask]
    if len(train_rows) == 0:
        raise ValueError("No valid non-NaN training rows available to fit scaler.")

    scaler: dict[str, dict[str, float]] = {}
    for col in SCALED_FEATURE_COLS:
        vals = train_rows[col].to_numpy(dtype=np.float64)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=0))
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
            raise ValueError(f"Invalid scaler stats for {col}: mean={mean}, std={std}")
        scaler[col] = {"mean": mean, "std": std}
    return scaler


def compute_split_summary(hourly_df: pd.DataFrame) -> dict[str, Any]:
    """Compute summary statistics per chronological split for reporting & diagnostics."""
    summary: dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        sub = hourly_df.loc[hourly_df["split"] == split_name]
        locked = sub.loc[sub.index >= (MIN_LOCKED_TARGET_IDX - 1)]
        if len(sub) == 0:
            summary[split_name] = {"rows": 0, "locked_targets": 0}
            continue
        y_vals = sub["target_y"].to_numpy(dtype=np.float64)
        rv_vals = np.exp(y_vals)
        summary[split_name] = {
            "rows": int(len(sub)),
            "locked_targets": int(len(locked)),
            "first_target_hour": str(sub["target_hour"].iloc[0]),
            "last_target_hour": str(sub["target_hour"].iloc[-1]),
            "target_y_mean": float(np.mean(y_vals)),
            "target_y_std": float(np.std(y_vals, ddof=0)),
            "target_y_min": float(np.min(y_vals)),
            "target_y_q25": float(np.quantile(y_vals, 0.25)),
            "target_y_median": float(np.median(y_vals)),
            "target_y_q75": float(np.quantile(y_vals, 0.75)),
            "target_y_max": float(np.max(y_vals)),
            "target_rv_mean": float(np.mean(rv_vals)),
            "target_rv_median": float(np.median(rv_vals)),
        }
    return summary


def preprocess_pair(
    symbol: str,
    *,
    raw_root: Path = DATA_RAW_DIR,
    processed_root: Path = DATA_PROCESSED_DIR,
    years: tuple[int, ...] = ALL_YEARS,
    rv_sampling_minutes: int = 1,
) -> tuple[Path, Path]:
    """Run full preprocessing for one currency pair and write Parquet + meta JSON."""
    raw_df = load_raw_pair_data(symbol, raw_root=raw_root, years=years)
    hourly_df, diag = aggregate_minutes_to_hourly(raw_df, rv_sampling_minutes=rv_sampling_minutes)
    scaler = fit_train_scaler(hourly_df)
    split_summary = compute_split_summary(hourly_df)

    processed_root.mkdir(parents=True, exist_ok=True)
    parquet_path = processed_root / f"{symbol}_hourly.parquet"
    meta_path = processed_root / f"{symbol}_meta.json"

    hourly_df.to_parquet(parquet_path, index=False, engine="pyarrow")

    meta = {
        "symbol": symbol,
        "years": list(years),
        "min_locked_target_idx": MIN_LOCKED_TARGET_IDX,
        "rv_sampling_minutes": int(rv_sampling_minutes),
        "scaler_fit_rule": f"hour_start.year <= {TRAIN_END_YEAR} and all scaled features non-NaN",
        "scaler": scaler,
        "target_scaler": scaler["y"],
        "diagnostics": diag,
        "splits": split_summary,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"[ok] {symbol}: {diag['retained_hours']:,} valid hours "
        f"(train={split_summary['train']['locked_targets']:,}, "
        f"val={split_summary['val']['locked_targets']:,}, "
        f"test={split_summary['test']['locked_targets']:,} locked targets) -> {parquet_path}"
    )
    return parquet_path, meta_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess 1-min FX candles into hourly log-RV.")
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=list(PAIRS.keys()),
        choices=list(PAIRS.keys()),
    )
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument(
        "--rv-sampling-minutes",
        type=int,
        default=1,
        help="Return interval in minutes for hourly RV (must divide 60; default 1).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    for symbol in args.pairs:
        preprocess_pair(
            symbol,
            raw_root=args.raw_dir,
            processed_root=args.processed_dir,
            rv_sampling_minutes=args.rv_sampling_minutes,
        )


if __name__ == "__main__":
    main()
