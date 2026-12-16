"""Ablation B: Jensen's Inequality / QLIKE Variance-Bias Correction.

Training with MSE on log RV estimates E[log RV]. Naive exponentiation sigma_hat^2 = exp(2 * y_hat)
systematically underestimates E[RV^2] = exp(2 * y_hat) * E[exp(2 * eps)] by Jensen's inequality.
Because QLIKE penalizes underestimation more heavily than overestimation, a train-only scale
variance correction improves QLIKE on variance forecasts without changing log-RV MSE rankings.

Compares three variance-scale estimators across HAR-D, Full LSTM (5 seeds), and Residual LSTM
(5 seeds) on identical 2025 test timestamps:
1. `naive`:         sigma_hat^2 = exp(2 * y_hat)
2. `gaussian`:      sigma_hat^2 = exp(2 * y_hat + 2 * Var_train(y - y_hat))
                    (and also reports `gaussian_saved` from saved epoch train_mse, zero retraining)
3. `duan_smearing`: sigma_hat^2 = c_hat * exp(2 * y_hat),
                    where c_hat = mean_{train}(exp(2 * (y_train - y_hat_train))) (Duan 1983)

Outputs go to `results_ablation/qlike_bias/` and `figures/qlike_bias_correction.png`.
Never modifies committed `results/har/`, `results/search/`, or `results/final/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fx_vol.ablation import ABLATION_RESULTS_DIR, make_residual_data
from fx_vol.analysis import _qlike_per_sample, diebold_mariano
from fx_vol.config import DATA_PROCESSED_DIR, DEFAULT_FINAL_SEEDS, PAIRS, REPO_ROOT, RESULTS_DIR
from fx_vol.data.dataset import load_prepared_pair
from fx_vol.metrics import qlike
from fx_vol.models.har import HARDModel
from fx_vol.train import LSTMConfig, get_device, train_single_lstm

QLIKE_BIAS_DIR = ABLATION_RESULTS_DIR / "qlike_bias"
FIGURES_DIR = REPO_ROOT / "figures"
PAIR_ORDER = ("EURUSD", "USDCAD", "USDJPY")


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def compute_bias_shifts_from_residuals(train_residuals: np.ndarray) -> dict[str, float]:
    """Compute log-RV additive shifts delta such that exp(2*(y_hat + delta)) = c * exp(2*y_hat).

    For eps = y_train - y_hat_train:
      - Gaussian variance factor: exp(2 * mse_train) -> log-RV shift = mse_train
      - Duan smearing factor:     mean(exp(2 * eps)) -> log-RV shift = 0.5 * log(c_duan)
    """
    eps = np.asarray(train_residuals, dtype=np.float64).reshape(-1)
    if eps.size == 0 or not np.all(np.isfinite(eps)):
        raise ValueError("train_residuals must be non-empty and finite.")
    two_eps = 2.0 * eps
    if np.any(two_eps > 700.0):
        raise ValueError("Overflow in Duan smearing: 2 * residual > 700.")

    train_mse = float(np.mean(eps**2))
    train_var = float(np.var(eps, ddof=0))
    train_mean = float(np.mean(eps))
    if 2.0 * train_mse > 700.0:
        raise ValueError("Overflow in Gaussian variance factor: 2 * train_mse > 700.")

    # Exact Gaussian E[exp(2*eps)] = exp(2*mu + 2*var); centered Gaussian uses 2*mse
    c_gauss = float(math.exp(2.0 * train_mse))
    shift_gauss = train_mse

    c_duan = float(np.mean(np.exp(two_eps)))
    if not np.isfinite(c_duan) or c_duan <= 0.0:
        raise ValueError("Invalid Duan smearing factor (non-finite or non-positive).")
    shift_duan = 0.5 * math.log(c_duan)

    return {
        "train_residual_mean": train_mean,
        "train_residual_var": train_var,
        "train_mse_eval": train_mse,
        "c_gaussian": c_gauss,
        "shift_gaussian": shift_gauss,
        "c_duan": c_duan,
        "shift_duan": shift_duan,
    }


def _collect_seed_train_residuals(
    symbol: str,
    model_kind: str,
    base_data: Any,
    har_hours: pd.DatetimeIndex,
    y_test: np.ndarray,
    *,
    seeds: tuple[int, ...] = DEFAULT_FINAL_SEEDS,
    base_results_root: Path = RESULTS_DIR,
    ablation_root: Path = ABLATION_RESULTS_DIR,
    out_root: Path = QLIKE_BIAS_DIR,
    device: torch.device | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[str, float]]:
    """Obtain per-seed and exact ensemble train-set residuals for `full` or `residual` LSTM.

    Verifies that every committed `seed_{s}_test_preds.parquet` shares exact `target_hour` and
    `y_true` with `har_hours` / `y_test`, and that retrained test predictions agree closely
    with the committed predictions (allowing minor cross-CPU float32 BLAS drift across deep
    multi-epoch trajectories while failing loudly on mismatched configs/data).
    """
    cache_dir = out_root / "train_stats" / model_kind / symbol
    cache_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = cache_dir / "bundle.json"

    search_summary = json.loads(
        (base_results_root / "search" / symbol / "summary.json").read_text(encoding="utf-8")
    )
    cfg = LSTMConfig(**search_summary["best_config"])

    saved_final_dir = (
        base_results_root / "final" / symbol
        if model_kind == "full"
        else ablation_root / "residual" / "final" / symbol
    )

    # Compute input fingerprint so stale cache never bypasses fidelity check if parquets/data change
    hasher = hashlib.sha256()
    hasher.update(base_data.y_raw[base_data.train_end_indices + 1].tobytes())
    for seed in seeds:
        hasher.update((saved_final_dir / f"seed_{seed}_test_preds.parquet").read_bytes())
    input_fingerprint = hasher.hexdigest()

    if bundle_path.exists():
        cached = json.loads(bundle_path.read_text(encoding="utf-8"))
        if (
            cached.get("config") == cfg.__dict__
            and cached.get("seeds") == list(seeds)
            and cached.get("input_fingerprint") == input_fingerprint
            and "per_seed" in cached
            and "ensemble" in cached
        ):
            print(f"[resume] ablation-b {model_kind} {symbol} (all {len(seeds)} seeds)", flush=True)
            return {int(k): v for k, v in cached["per_seed"].items()}, cached["ensemble"]

    if model_kind == "full":
        data = base_data
        har_next: np.ndarray | None = None
    elif model_kind == "residual":
        data, har_next = make_residual_data(base_data)
    else:
        raise ValueError(f"Unsupported model_kind: {model_kind}")

    train_idx = base_data.train_end_indices
    test_idx = base_data.test_end_indices
    y_train_true = base_data.y_raw[train_idx + 1]

    out: dict[int, dict[str, Any]] = {}
    all_train_preds: list[np.ndarray] = []

    for seed in seeds:
        res = train_single_lstm(
            data,
            cfg,
            seed=seed,
            device=device,
            eval_test=True,
            verbose=False,
            return_train_preds=True,
        )
        train_preds = res.pop("_train_preds")
        test_preds = res.pop("_test_preds")

        if har_next is not None:
            train_preds = train_preds + har_next[train_idx + 1]
            test_preds = test_preds + har_next[test_idx + 1]

        # Alignment & fidelity check against committed test predictions
        committed_df = pd.read_parquet(saved_final_dir / f"seed_{seed}_test_preds.parquet")
        if not pd.DatetimeIndex(committed_df["target_hour"]).equals(har_hours):
            raise ValueError(f"{saved_final_dir} seed {seed} timestamp mismatch vs HAR-D.")
        if not np.allclose(committed_df["y_true"].to_numpy(dtype=np.float64), y_test, atol=0.0):
            raise ValueError(f"{saved_final_dir} seed {seed} y_true mismatch vs HAR-D.")

        committed_preds = committed_df["y_pred"].to_numpy(dtype=np.float64)
        if not (np.all(np.isfinite(test_preds)) and np.all(np.isfinite(committed_preds))):
            raise RuntimeError(f"Non-finite test predictions for {model_kind} {symbol} seed={seed}")
        abs_diff = np.abs(test_preds - committed_preds)
        max_diff = float(np.max(abs_diff))
        mean_abs_diff = float(np.mean(abs_diff))
        retrain_test_mse = float(np.mean((y_test - test_preds) ** 2))
        committed_test_mse = float(np.mean((y_test - committed_preds) ** 2))
        test_mse_diff = abs(retrain_test_mse - committed_test_mse)
        if not (
            np.isfinite(mean_abs_diff)
            and np.isfinite(test_mse_diff)
            and mean_abs_diff <= 0.02
            and test_mse_diff <= 1e-3
        ):
            raise RuntimeError(
                f"Retrain mismatch for {model_kind} {symbol} seed={seed}: "
                f"mean_abs_diff={mean_abs_diff:.3e}, max_diff={max_diff:.3e}, "
                f"test_mse_diff={test_mse_diff:.3e}"
            )

        all_train_preds.append(train_preds)
        shifts = compute_bias_shifts_from_residuals(y_train_true - train_preds)

        saved_train_mse: float | None = None
        c_gauss_saved: float | None = None
        shift_gauss_saved: float | None = None
        saved_json_path = saved_final_dir / f"seed_{seed}.json"
        if saved_json_path.exists():
            saved_seed_json = json.loads(saved_json_path.read_text(encoding="utf-8"))
            if "best_epoch" in saved_seed_json and "history" in saved_seed_json:
                best_ep = int(saved_seed_json["best_epoch"])
                saved_train_mse = float(saved_seed_json["history"][best_ep - 1]["train_mse"])
                c_gauss_saved = float(math.exp(2.0 * saved_train_mse))
                shift_gauss_saved = saved_train_mse

        record = {
            "symbol": symbol,
            "model_kind": model_kind,
            "seed": seed,
            "config": cfg.__dict__,
            "repro_mean_abs_test_pred_diff": mean_abs_diff,
            "repro_max_test_pred_diff": max_diff,
            "repro_test_mse_diff": test_mse_diff,
            "saved_epoch_train_mse": saved_train_mse,
            "c_gaussian_saved": c_gauss_saved,
            "shift_gaussian_saved": shift_gauss_saved,
            **shifts,
        }
        print(
            f"[ok] ablation-b {model_kind:8s} {symbol} seed={seed}: "
            f"c_gauss={shifts['c_gaussian']:.4f}, c_duan={shifts['c_duan']:.4f}, "
            f"mean_diff={mean_abs_diff:.2e}, max_diff={max_diff:.2e}",
            flush=True,
        )
        out[seed] = record

    ens_train_preds = np.mean(np.vstack(all_train_preds), axis=0)
    ens_factors = compute_bias_shifts_from_residuals(y_train_true - ens_train_preds)
    _write_json_atomic(
        {
            "symbol": symbol,
            "model_kind": model_kind,
            "config": cfg.__dict__,
            "seeds": list(seeds),
            "input_fingerprint": input_fingerprint,
            "per_seed": {str(k): v for k, v in out.items()},
            "ensemble": ens_factors,
        },
        bundle_path,
    )
    return out, ens_factors


def run_pair_ablation_b(
    symbol: str,
    *,
    seeds: tuple[int, ...] = DEFAULT_FINAL_SEEDS,
    processed_root: Path = DATA_PROCESSED_DIR,
    base_results_root: Path = RESULTS_DIR,
    ablation_root: Path = ABLATION_RESULTS_DIR,
    out_root: Path = QLIKE_BIAS_DIR,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Compute Naive, Gaussian, and Exact Duan Smearing QLIKE for one pair across all 3 models."""
    base_data = load_prepared_pair(symbol, processed_root=processed_root)

    # 1. HAR-D exact train residuals + strict alignment against committed HAR-D test predictions
    har = HARDModel().fit(base_data.df, base_data.train_end_indices)
    y_train_true = base_data.y_raw[base_data.train_end_indices + 1]
    har_train_preds = har.predict(base_data.df, base_data.train_end_indices)
    har_shifts = compute_bias_shifts_from_residuals(y_train_true - har_train_preds)

    har_df = pd.read_parquet(base_results_root / "har" / f"{symbol}_test_preds.parquet")
    har_hours = pd.DatetimeIndex(har_df["target_hour"])
    y_test = har_df["y_true"].to_numpy(dtype=np.float64)
    y_har = har_df["y_pred"].to_numpy(dtype=np.float64)

    base_test_hours = pd.DatetimeIndex(base_data.df["target_hour"].iloc[base_data.test_end_indices])
    if not base_test_hours.equals(har_hours):
        raise ValueError(f"{symbol} processed test hours do not match committed HAR-D parquet.")
    if not np.allclose(base_data.y_raw[base_data.test_end_indices + 1], y_test, atol=0.0):
        raise ValueError(f"{symbol} processed y_true does not match committed HAR-D parquet.")
    har_test_refit = har.predict(base_data.df, base_data.test_end_indices)
    if not (
        np.all(np.isfinite(har_test_refit))
        and np.all(np.isfinite(y_har))
        and float(np.max(np.abs(har_test_refit - y_har))) <= 1e-10
    ):
        raise RuntimeError(f"{symbol} refit HAR-D test predictions diverge from committed parquet.")

    har_ql_naive = qlike(y_test, y_har)
    har_ql_gauss = qlike(y_test, y_har + har_shifts["shift_gaussian"])
    har_ql_duan = qlike(y_test, y_har + har_shifts["shift_duan"])

    losses_har = {
        "naive": _qlike_per_sample(y_test, y_har),
        "gaussian": _qlike_per_sample(y_test, y_har + har_shifts["shift_gaussian"]),
        "duan": _qlike_per_sample(y_test, y_har + har_shifts["shift_duan"]),
    }

    pair_report: dict[str, Any] = {
        "symbol": symbol,
        "n_train": int(len(y_train_true)),
        "n_test": int(len(y_test)),
        "har": {
            "factors": har_shifts,
            "qlike_naive": har_ql_naive,
            "qlike_gaussian": har_ql_gauss,
            "qlike_duan": har_ql_duan,
            "rel_pct_gaussian_vs_naive": 100.0 * (har_ql_gauss - har_ql_naive) / har_ql_naive,
            "rel_pct_duan_vs_naive": 100.0 * (har_ql_duan - har_ql_naive) / har_ql_naive,
            "dm_duan_vs_naive": diebold_mariano(losses_har["duan"], losses_har["naive"]),
        },
    }

    # 2. Full LSTM and Residual LSTM (5 seeds + 5-seed ensemble with exact ensemble train shifts)
    for model_kind in ("full", "residual"):
        seed_records, ens_factors = _collect_seed_train_residuals(
            symbol,
            model_kind,
            base_data,
            har_hours,
            y_test,
            seeds=seeds,
            base_results_root=base_results_root,
            ablation_root=ablation_root,
            out_root=out_root,
            device=device,
        )
        final_dir = (
            base_results_root / "final" / symbol
            if model_kind == "full"
            else ablation_root / "residual" / "final" / symbol
        )

        per_seed = []
        preds_raw = []
        for s in seeds:
            rec = seed_records[s]
            seed_df = pd.read_parquet(final_dir / f"seed_{s}_test_preds.parquet")
            if not pd.DatetimeIndex(seed_df["target_hour"]).equals(har_hours):
                raise ValueError(f"{final_dir} seed {s} timestamp mismatch vs HAR-D.")
            if not np.allclose(seed_df["y_true"].to_numpy(dtype=np.float64), y_test, atol=0.0):
                raise ValueError(f"{final_dir} seed {s} y_true mismatch vs HAR-D.")
            p = seed_df["y_pred"].to_numpy(dtype=np.float64)
            preds_raw.append(p)
            q_saved = (
                qlike(y_test, p + rec["shift_gaussian_saved"])
                if rec.get("shift_gaussian_saved") is not None
                else None
            )
            per_seed.append(
                {
                    "seed": s,
                    "c_gaussian_saved": rec.get("c_gaussian_saved"),
                    "c_gaussian": rec["c_gaussian"],
                    "c_duan": rec["c_duan"],
                    "qlike_naive": qlike(y_test, p),
                    "qlike_gaussian_saved": q_saved,
                    "qlike_gaussian": qlike(y_test, p + rec["shift_gaussian"]),
                    "qlike_duan": qlike(y_test, p + rec["shift_duan"]),
                }
            )

        def _mean_std(rows: list[dict[str, Any]], key: str) -> dict[str, float] | None:
            raw_vals = [r[key] for r in rows]
            if any(v is None for v in raw_vals):
                return None
            vals = np.array(raw_vals, dtype=np.float64)
            return {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            }

        ens_naive = np.mean(np.vstack(preds_raw), axis=0)
        ens_gauss = ens_naive + ens_factors["shift_gaussian"]
        ens_duan = ens_naive + ens_factors["shift_duan"]

        l_naive = _qlike_per_sample(y_test, ens_naive)
        l_gauss = _qlike_per_sample(y_test, ens_gauss)
        l_duan = _qlike_per_sample(y_test, ens_duan)

        q_seed_naive = _mean_std(per_seed, "qlike_naive")
        q_seed_gauss_saved = _mean_std(per_seed, "qlike_gaussian_saved")
        q_seed_gauss = _mean_std(per_seed, "qlike_gaussian")
        q_seed_duan = _mean_std(per_seed, "qlike_duan")
        assert q_seed_naive is not None and q_seed_gauss is not None and q_seed_duan is not None

        pair_report[model_kind] = {
            "c_gaussian_mean": float(np.mean([r["c_gaussian"] for r in per_seed])),
            "c_duan_mean": float(np.mean([r["c_duan"] for r in per_seed])),
            "ens_factors": ens_factors,
            "seed_qlike_naive": q_seed_naive,
            "seed_qlike_gaussian_saved": q_seed_gauss_saved,
            "seed_qlike_gaussian": q_seed_gauss,
            "seed_qlike_duan": q_seed_duan,
            "rel_pct_duan_vs_naive_seed_mean": 100.0
            * (q_seed_duan["mean"] - q_seed_naive["mean"])
            / q_seed_naive["mean"],
            "ens_qlike_naive": qlike(y_test, ens_naive),
            "ens_qlike_gaussian": qlike(y_test, ens_gauss),
            "ens_qlike_duan": qlike(y_test, ens_duan),
            "dm_duan_vs_naive_ens": diebold_mariano(l_duan, l_naive),
            "dm_ens_duan_vs_har_duan": diebold_mariano(l_duan, losses_har["duan"]),
            "dm_ens_gauss_vs_har_gauss": diebold_mariano(l_gauss, losses_har["gaussian"]),
            "per_seed": per_seed,
        }

    _write_json_atomic(pair_report, out_root / f"{symbol}_qlike_bias.json")
    return pair_report


def summarize_and_plot_ablation_b(
    out_root: Path = QLIKE_BIAS_DIR,
    fig_path: Path = FIGURES_DIR / "qlike_bias_correction.png",
) -> dict[str, Any]:
    """Aggregate per-pair Ablation B JSONs into summary.json and render comparison chart."""
    summary: dict[str, Any] = {}
    for sym in PAIR_ORDER:
        p = out_root / f"{sym}_qlike_bias.json"
        if not p.exists():
            raise FileNotFoundError(f"Run pair {sym} first; missing {p}")
        summary[sym] = json.loads(p.read_text(encoding="utf-8"))
    _write_json_atomic(summary, out_root / "summary.json")

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), dpi=180)
    fig.patch.set_facecolor("white")

    models = ("HAR-D", "Full LSTM\n(5-seed mean)", "Residual LSTM\n(5-seed mean)")
    x = np.arange(len(models))
    width = 0.25

    for ax, sym in zip(axes, PAIR_ORDER, strict=True):
        s = summary[sym]
        naive_vals = [
            s["har"]["qlike_naive"],
            s["full"]["seed_qlike_naive"]["mean"],
            s["residual"]["seed_qlike_naive"]["mean"],
        ]
        gauss_vals = [
            s["har"]["qlike_gaussian"],
            s["full"]["seed_qlike_gaussian"]["mean"],
            s["residual"]["seed_qlike_gaussian"]["mean"],
        ]
        duan_vals = [
            s["har"]["qlike_duan"],
            s["full"]["seed_qlike_duan"]["mean"],
            s["residual"]["seed_qlike_duan"]["mean"],
        ]

        b1 = ax.bar(x - width, naive_vals, width, label="Naive exp(2y_hat)", color="#94a3b8")
        b2 = ax.bar(x, gauss_vals, width, label="Gaussian exp(2*MSE_tr)", color="#3b82f6")
        b3 = ax.bar(x + width, duan_vals, width, label="Duan Smearing (exact)", color="#0f766e")

        ymax = max(naive_vals + gauss_vals + duan_vals)
        ax.set_ylim(0, ymax * 1.24)
        for bars, col in ((b1, "#475569"), (b2, "#1d4ed8"), (b3, "#0f766e")):
            for rect in bars:
                v = rect.get_height()
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    v + ymax * 0.015,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    color=col,
                    fontweight="bold",
                )

        c_duan_har = s["har"]["factors"]["c_duan"]
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=8.4, fontweight="bold")
        ax.set_ylabel("2025 Test QLIKE (lower is better)" if sym == PAIR_ORDER[0] else "")
        ax.set_title(
            f"{PAIRS[sym].display_name} (Duan c_hat ~ {c_duan_har:.2f}x)",
            fontsize=10.2,
            fontweight="bold",
            pad=8,
        )
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.96),
        frameon=False,
        fontsize=8.8,
    )
    fig.suptitle(
        "Ablation B: Jensen's Inequality Bias Correction Cuts 2025 Test QLIKE Across All Models",
        fontsize=11.3,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"[ok] wrote {out_root / 'summary.json'} and {fig_path}", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ablation B: QLIKE variance-bias correction.")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--device", default="auto")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_pair = sub.add_parser("run-pair", help="Run Ablation B for one currency pair.")
    p_pair.add_argument("--pair", required=True, choices=list(PAIRS.keys()))
    sub.add_parser("summarize", help="Combine per-pair JSONs and plot comparison figure.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    if args.cmd == "run-pair":
        run_pair_ablation_b(args.pair, device=get_device(args.device))
    else:
        summarize_and_plot_ablation_b()


if __name__ == "__main__":
    main()
