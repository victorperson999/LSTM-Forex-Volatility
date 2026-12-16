"""Compare HAR-D vs. 5-seed LSTM conclusions under 1-minute and 5-minute realized volatility.

Expects the standard results tree in `results/` (1-minute RV) and a second tree built from
`preprocess --rv-sampling-minutes 5` in `results/rv5min/` (HAR-D + `eval-seeds` with the same
tuned configs). Writes `results/rv5min/comparison.json` and prints a summary table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fx_vol.analysis import _qlike_per_sample, diebold_mariano
from fx_vol.config import PAIRS, RESULTS_DIR
from fx_vol.metrics import evaluate_predictions


def summarize_tree(results_root: Path, symbol: str) -> dict[str, Any]:
    """HAR-D vs. per-seed and seed-averaged LSTM test metrics plus DM tests for one pair."""
    har_df = pd.read_parquet(results_root / "har" / f"{symbol}_test_preds.parquet")
    final = json.loads((results_root / "final" / symbol / "summary.json").read_text("utf-8"))
    y_true = har_df["y_true"].to_numpy(dtype=np.float64)
    y_har = har_df["y_pred"].to_numpy(dtype=np.float64)
    hours = pd.DatetimeIndex(har_df["target_hour"])

    preds = []
    for seed in final["seeds"]:
        s_df = pd.read_parquet(results_root / "final" / symbol / f"seed_{seed}_test_preds.parquet")
        if not pd.DatetimeIndex(s_df["target_hour"]).equals(hours):
            raise ValueError(f"{symbol} seed {seed} target hours do not align with HAR-D.")
        if not np.array_equal(s_df["y_true"].to_numpy(dtype=np.float64), y_true):
            raise ValueError(f"{symbol} seed {seed} y_true does not match HAR-D.")
        preds.append(s_df["y_pred"].to_numpy(dtype=np.float64))
    preds_arr = np.vstack(preds)
    y_ens = preds_arr.mean(axis=0)

    har_m = evaluate_predictions(y_true, y_har)
    seed_m = [evaluate_predictions(y_true, p) for p in preds_arr]
    ens_m = evaluate_predictions(y_true, y_ens)
    out: dict[str, Any] = {
        "n_test": int(len(y_true)),
        "first_target_hour": str(hours[0]),
        "last_target_hour": str(hours[-1]),
        "config": final["config"],
        "har": {k: har_m[k] for k in ("mse", "qlike", "r2")},
        "lstm_ensemble": {k: ens_m[k] for k in ("mse", "qlike", "r2")},
        "dm_ens_vs_har_mse": diebold_mariano((y_true - y_ens) ** 2, (y_true - y_har) ** 2),
        "dm_ens_vs_har_qlike": diebold_mariano(
            _qlike_per_sample(y_true, y_ens), _qlike_per_sample(y_true, y_har)
        ),
    }
    for metric in ("mse", "qlike"):
        vals = np.array([m[metric] for m in seed_m])
        out[f"lstm_seed_{metric}"] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)),
            "seeds_beating_har": int((vals < har_m[metric]).sum()),
            "rel_pct_mean_vs_har": float(100.0 * (vals.mean() - har_m[metric]) / har_m[metric]),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rv1-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--rv5-dir", type=Path, default=RESULTS_DIR / "rv5min")
    args = parser.parse_args(argv)

    report: dict[str, Any] = {}
    print(
        f"{'pair':7} {'RV':4} {'metric':6} {'HAR-D':>8} {'LSTM seeds (mean+/-sd)':>24} "
        f"{'rel%':>6} {'wins':>5} {'ens':>8} {'DM p':>7}"
    )
    for symbol in PAIRS:
        report[symbol] = {}
        for label, root in (("1min", args.rv1_dir), ("5min", args.rv5_dir)):
            res = summarize_tree(root, symbol)
            report[symbol][label] = res
            for metric in ("mse", "qlike"):
                s = res[f"lstm_seed_{metric}"]
                print(
                    f"{symbol:7} {label:4} {metric:6} {res['har'][metric]:8.5f} "
                    f"{s['mean']:12.5f} +/- {s['std']:.5f} {s['rel_pct_mean_vs_har']:+6.2f} "
                    f"{s['seeds_beating_har']:>3}/5 {res['lstm_ensemble'][metric]:8.5f} "
                    f"{res[f'dm_ens_vs_har_{metric}']['p_value']:7.4f}"
                )

    out_path = args.rv5_dir / "comparison.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\r\n")
    print(f"[ok] wrote {out_path}")


if __name__ == "__main__":
    main()
