"""Ablation A: No-HAR LSTM and Residual (HAR-D + LSTM) LSTM vs. HAR-D and the full LSTM.

Both variants reuse each pair's tuned config from `results/search/{PAIR}/summary.json`, the same
5 final seeds, and the identical locked train/val/test target hours as HAR-D and the full LSTM.

- `no_har`: inputs reduced to `[y, ret_1h, hour_sin, hour_cos]` (drops the 24h/120h/504h HAR
  averages), testing whether the explicit HAR features help the LSTM.
- `residual`: HAR-D is fit on the train split only (exactly as the baseline), and the LSTM (same
  7 inputs) is trained on `y_{t+1} - y_hat_HAR_{t+1}`; the forecast is `y_hat_HAR + residual`.
  MSE/QLIKE/RMSE/MAE depend only on `y - y_hat`, so residual-scale training and early stopping
  are equivalent to final-scale ones; R^2 is recomputed on the original log-RV scale.

Outputs go to `{results_dir}/{variant}/final/{PAIR}/` (default `results_ablation/`) and never touch
the committed `results/final/`.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from fx_vol.analysis import _qlike_per_sample, diebold_mariano
from fx_vol.config import (
    DATA_PROCESSED_DIR,
    DEFAULT_FINAL_SEEDS,
    FEATURE_COLS,
    PAIRS,
    REPO_ROOT,
    RESULTS_DIR,
)
from fx_vol.data.dataset import PreparedPairData, load_prepared_pair
from fx_vol.metrics import evaluate_predictions
from fx_vol.models.har import HARDModel
from fx_vol.train import LSTMConfig, get_device, train_single_lstm

VARIANTS = ("no_har", "residual")
NO_HAR_FEATURE_COLS = ("y", "ret_1h", "hour_sin", "hour_cos")
ABLATION_RESULTS_DIR = REPO_ROOT / "results_ablation"


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\r\n")
    os.replace(tmp, path)


def make_no_har_data(data: PreparedPairData) -> PreparedPairData:
    """Return a copy of `data` whose inputs keep only `NO_HAR_FEATURE_COLS` (same targets)."""
    cols = [FEATURE_COLS.index(c) for c in NO_HAR_FEATURE_COLS]
    return replace(data, x_std=data.x_std[:, cols].contiguous())


def make_residual_data(data: PreparedPairData) -> tuple[PreparedPairData, np.ndarray]:
    """Return (residual-target data, har_next) where har_next[t + 1] is HAR-D's forecast.

    HAR-D is fit on train targets only. The residual target is standardized with train-split
    residual statistics. Rows that are not a locked target stay NaN and are never accessed.
    """
    har = HARDModel().fit(data.df, data.train_end_indices)
    all_end = np.concatenate([data.train_end_indices, data.val_end_indices, data.test_end_indices])
    har_next = np.full(len(data.y_raw), np.nan, dtype=np.float64)
    har_next[all_end + 1] = har.predict(data.df, all_end)

    resid = data.y_raw - har_next
    train_resid = resid[data.train_end_indices + 1]
    mean = float(np.mean(train_resid))
    std = float(np.std(train_resid, ddof=0))
    if not np.isfinite(std) or std <= 0.0:
        raise ValueError(f"Invalid residual std {std} for {data.symbol}.")
    y_std = torch.from_numpy(((resid - mean) / std).astype(np.float32))
    return replace(data, y_std=y_std, y_raw=resid, target_mean=mean, target_std=std), har_next


def _agg(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def run_ablation(
    symbol: str,
    variant: str,
    *,
    seeds: tuple[int, ...] = DEFAULT_FINAL_SEEDS,
    processed_root: Path = DATA_PROCESSED_DIR,
    search_root: Path = RESULTS_DIR,
    results_root: Path = ABLATION_RESULTS_DIR,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train `variant` with the pair's tuned config over `seeds` and evaluate on test."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}.")
    search_summary = json.loads(
        (search_root / "search" / symbol / "summary.json").read_text(encoding="utf-8")
    )
    cfg = LSTMConfig(**search_summary["best_config"])
    base = load_prepared_pair(symbol, processed_root=processed_root)
    har_next: np.ndarray | None = None
    if variant == "no_har":
        data = make_no_har_data(base)
        input_features = list(NO_HAR_FEATURE_COLS)
    else:
        data, har_next = make_residual_data(base)
        input_features = list(FEATURE_COLS)

    val_idx, test_idx = base.val_end_indices, base.test_end_indices
    y_val_true = base.y_raw[val_idx + 1]
    y_test_true = base.y_raw[test_idx + 1]
    out_dir = results_root / variant / "final" / symbol
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_results: list[dict[str, Any]] = []
    for seed in seeds:
        seed_path = out_dir / f"seed_{seed}.json"
        preds_path = out_dir / f"seed_{seed}_test_preds.parquet"
        if seed_path.exists() and preds_path.exists():
            saved = json.loads(seed_path.read_text(encoding="utf-8"))
            if saved.get("config") == asdict(cfg):
                print(f"[resume] {variant} {symbol} seed={seed}", flush=True)
                seed_results.append(saved)
                continue

        res = train_single_lstm(
            data, cfg, seed=seed, device=device, eval_test=True, verbose=True,
            return_val_preds=True,
        )
        val_preds = res.pop("_val_preds")
        test_preds = res.pop("_test_preds")
        if har_next is not None:
            val_preds = val_preds + har_next[val_idx + 1]
            test_preds = test_preds + har_next[test_idx + 1]
        # Recompute on the original log-RV scale (identical for no_har; fixes R^2 for residual)
        res["val_metrics"] = evaluate_predictions(y_val_true, val_preds)
        res["test_metrics"] = evaluate_predictions(y_test_true, test_preds)
        res["variant"] = variant
        res["input_features"] = input_features

        pd.DataFrame(
            {
                "target_hour": base.df["target_hour"].iloc[test_idx].to_numpy(),
                "target_tau": base.df["target_tau"].iloc[test_idx].to_numpy(dtype=np.int64),
                "y_true": y_test_true,
                "y_pred": test_preds,
            }
        ).to_parquet(preds_path, index=False, engine="pyarrow")
        _write_json_atomic(res, seed_path)
        tm = res["test_metrics"]
        print(
            f"  -> {variant} {symbol} seed={seed} final-scale test_mse={tm['mse']:.5f} "
            f"test_qlike={tm['qlike']:.5f} test_r2={tm['r2']:.4f}",
            flush=True,
        )
        seed_results.append(res)

    summary = {
        "symbol": symbol,
        "variant": variant,
        "input_features": input_features,
        "config": asdict(cfg),
        "param_count": seed_results[0]["param_count"],
        "seeds": list(seeds),
        "val_summary": {
            m: _agg([r["val_metrics"][m] for r in seed_results]) for m in ("mse", "qlike", "r2")
        },
        "test_summary": {
            m: _agg([r["test_metrics"][m] for r in seed_results])
            for m in ("mse", "rmse", "mae", "qlike", "r2")
        },
        "per_seed": [
            {
                "seed": r["seed"],
                "best_epoch": r["best_epoch"],
                "val_mse": r["val_metrics"]["mse"],
                "val_qlike": r["val_metrics"]["qlike"],
                "test_mse": r["test_metrics"]["mse"],
                "test_qlike": r["test_metrics"]["qlike"],
                "test_r2": r["test_metrics"]["r2"],
            }
            for r in seed_results
        ],
    }
    _write_json_atomic(summary, out_dir / "summary.json")
    ts = summary["test_summary"]
    print(
        f"[ABLATION {variant} {symbol}] test_mse={ts['mse']['mean']:.5f} +/- "
        f"{ts['mse']['std']:.5f} | test_qlike={ts['qlike']['mean']:.5f} +/- "
        f"{ts['qlike']['std']:.5f}",
        flush=True,
    )
    return summary


def _load_seed_preds(final_dir: Path, y_true: np.ndarray, hours: pd.DatetimeIndex) -> np.ndarray:
    summary = json.loads((final_dir / "summary.json").read_text(encoding="utf-8"))
    preds = []
    for seed in summary["seeds"]:
        s_df = pd.read_parquet(final_dir / f"seed_{seed}_test_preds.parquet")
        if not pd.DatetimeIndex(s_df["target_hour"]).equals(hours):
            raise ValueError(f"{final_dir} seed {seed} target hours do not align with HAR-D.")
        if not np.array_equal(s_df["y_true"].to_numpy(dtype=np.float64), y_true):
            raise ValueError(f"{final_dir} seed {seed} y_true does not match HAR-D.")
        preds.append(s_df["y_pred"].to_numpy(dtype=np.float64))
    return np.vstack(preds)


def compare(
    *, base_root: Path = RESULTS_DIR, results_root: Path = ABLATION_RESULTS_DIR
) -> dict[str, Any]:
    """Compare HAR-D, full LSTM, and each ablation variant on the 2025 test set."""
    models = [("full", None), *[(v, v) for v in VARIANTS]]
    report: dict[str, Any] = {}
    print(
        f"{'pair':7} {'model':8} {'params':>6} {'metric':6} {'seeds (mean+/-sd)':>21} "
        f"{'vsHAR%':>7} {'wins':>5} {'ens':>8} {'DMp HAR':>8} {'DMp full':>8}"
    )
    for symbol in PAIRS:
        har_df = pd.read_parquet(base_root / "har" / f"{symbol}_test_preds.parquet")
        y_true = har_df["y_true"].to_numpy(dtype=np.float64)
        y_har = har_df["y_pred"].to_numpy(dtype=np.float64)
        hours = pd.DatetimeIndex(har_df["target_hour"])
        har_m = evaluate_predictions(y_true, y_har)
        losses_har = {"mse": (y_true - y_har) ** 2, "qlike": _qlike_per_sample(y_true, y_har)}
        report[symbol] = {"har": {k: har_m[k] for k in ("mse", "qlike", "r2")}}
        n_har = len(HARDModel().feature_names_)
        for metric in ("mse", "qlike"):
            print(f"{symbol:7} {'HAR-D':8} {n_har:>6} {metric:6} {har_m[metric]:12.5f}")

        losses_full: dict[str, np.ndarray] = {}
        for name, variant in models:
            final_dir = (
                base_root / "final" / symbol
                if variant is None
                else results_root / variant / "final" / symbol
            )
            summary = json.loads((final_dir / "summary.json").read_text(encoding="utf-8"))
            preds = _load_seed_preds(final_dir, y_true, hours)
            y_ens = preds.mean(axis=0)
            ens_m = evaluate_predictions(y_true, y_ens)
            losses = {"mse": (y_true - y_ens) ** 2, "qlike": _qlike_per_sample(y_true, y_ens)}
            if variant is None:
                losses_full = losses
            entry: dict[str, Any] = {
                "params": summary["param_count"]["total"],
                "lstm_ensemble": {k: ens_m[k] for k in ("mse", "qlike", "r2")},
            }
            for metric in ("mse", "qlike"):
                vals = np.array([evaluate_predictions(y_true, p)[metric] for p in preds])
                dm_har = diebold_mariano(losses[metric], losses_har[metric])
                dm_full = (
                    diebold_mariano(losses[metric], losses_full[metric]) if variant else None
                )
                entry[metric] = {
                    "seed_mean": float(vals.mean()),
                    "seed_std": float(vals.std(ddof=1)),
                    "seeds_beating_har": int((vals < har_m[metric]).sum()),
                    "rel_pct_seed_mean_vs_har": float(
                        100.0 * (vals.mean() - har_m[metric]) / har_m[metric]
                    ),
                    "dm_ens_vs_har": dm_har,
                    "dm_ens_vs_full_lstm_ens": dm_full,
                }
                e = entry[metric]
                dm_full_str = f"{dm_full['p_value']:8.4f}" if dm_full else ""
                print(
                    f"{symbol:7} {name:8} {entry['params']:>6} {metric:6} "
                    f"{e['seed_mean']:12.5f} +/- {e['seed_std']:.5f} "
                    f"{e['rel_pct_seed_mean_vs_har']:+7.2f} {e['seeds_beating_har']:>3}/5 "
                    f"{ens_m[metric]:8.5f} {dm_har['p_value']:8.4f} "
                    f"{dm_full_str:>8}"
                )
            report[symbol][name] = entry

    _write_json_atomic(report, results_root / "comparison.json")
    print(f"[ok] wrote {results_root / 'comparison.json'}")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ablation A: No-HAR and Residual LSTM variants.")
    parser.add_argument("--processed-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--base-results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=ABLATION_RESULTS_DIR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="Train one variant over the final seeds for one pair.")
    p_run.add_argument("--variant", required=True, choices=VARIANTS)
    p_run.add_argument("--pair", required=True, choices=list(PAIRS.keys()))
    p_run.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_FINAL_SEEDS))
    sub.add_parser("compare", help="Compare HAR-D, full LSTM, and all variants on test.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    if args.cmd == "run":
        run_ablation(
            args.pair,
            args.variant,
            seeds=tuple(args.seeds),
            processed_root=args.processed_dir,
            search_root=args.base_results_dir,
            results_root=args.results_dir,
            device=get_device(args.device),
        )
    else:
        compare(base_root=args.base_results_dir, results_root=args.results_dir)


if __name__ == "__main__":
    main()
