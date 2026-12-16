"""Ablation C: Regime, Session, and Leverage-Effect Diagnosis (HAR-D vs Full LSTM vs Residual LSTM).

Purely read-only over committed `results/har/`, `results/final/`, `results_ablation/residual/`,
and local `data/processed/`. Tests the structural mechanism explaining why direct Full LSTM
trailed HAR-D in quiet Asian/Rollover hours while Residual LSTM (HAR-D + LSTM) beats HAR-D on
all three pairs:
  1. Trading-session breakdown (5 UTC sessions) with Diebold-Mariano p-values per session.
  2. Realized volatility regime breakdown (Calm <=p50, Mid p50-p90, Shock >p90).
  3. Prior-hour signed return R_t breakdown (Large neg <=p15, Small, Large pos >=p85) to isolate
     directional / leverage-effect gains unavailable to HAR-D.

Outputs:
  - results_ablation/regime_leverage/summary.json
  - figures/ablation_c_regime_leverage.png
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fx_vol.ablation import ABLATION_RESULTS_DIR
from fx_vol.analysis import SESSION_ORDER, _qlike_per_sample, session_label
from fx_vol.config import DATA_PROCESSED_DIR, PAIRS, REPO_ROOT, RESULTS_DIR
from fx_vol.metrics import qlike

REGIME_OUT_DIR = ABLATION_RESULTS_DIR / "regime_leverage"
FIGURES_DIR = REPO_ROOT / "figures"
PAIR_ORDER = ("EURUSD", "USDCAD", "USDJPY")


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_ensemble(
    final_dir: Path,
    har_hours: pd.DatetimeIndex,
    y_true: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    summary = json.loads((final_dir / "summary.json").read_text(encoding="utf-8"))
    preds = []
    for s in summary["seeds"]:
        df = pd.read_parquet(final_dir / f"seed_{s}_test_preds.parquet")
        if not pd.DatetimeIndex(df["target_hour"]).equals(har_hours):
            raise ValueError(f"{final_dir} seed {s} timestamp mismatch vs HAR-D.")
        if not np.allclose(df["y_true"].to_numpy(dtype=np.float64), y_true, atol=0.0):
            raise ValueError(f"{final_dir} seed {s} y_true mismatch vs HAR-D.")
        preds.append(df["y_pred"].to_numpy(dtype=np.float64))
    arr = np.vstack(preds)
    return arr, np.mean(arr, axis=0)


def diebold_mariano_masked(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    mask: np.ndarray,
    *,
    max_lag: int = 24,
) -> dict[str, float]:
    """Diebold-Mariano test on a subgroup preserving chronological spacing for Bartlett HAC.

    Zero-masks unselected timestamps on the full time series rather than slicing them out, so
    autocovariance lags `k=1..max_lag` remain true hourly lags instead of bridging multi-day gaps.
    """
    a = np.asarray(loss_a, dtype=np.float64).reshape(-1)
    b = np.asarray(loss_b, dtype=np.float64).reshape(-1)
    m = np.asarray(mask, dtype=bool).reshape(-1)
    if not (a.shape == b.shape == m.shape):
        raise ValueError("loss_a, loss_b, and mask must have identical 1D shape.")
    n_sub = int(m.sum())
    if n_sub < 2:
        raise ValueError("mask must select at least 2 observations.")
    d_sub = a[m] - b[m]
    if not np.all(np.isfinite(d_sub)):
        raise ValueError("Selected losses must be finite.")

    mean_d = float(np.mean(d_sub))
    dc = np.zeros(len(m), dtype=np.float64)
    dc[m] = d_sub - mean_d

    s = float(np.dot(dc, dc))
    lag_cap = min(max_lag, len(m) - 1)
    for k in range(1, lag_cap + 1):
        w = 1.0 - k / (lag_cap + 1.0)
        s += 2.0 * w * float(np.dot(dc[k:], dc[:-k]))

    var_mean = s / float(n_sub * n_sub)
    if mean_d == 0.0 and var_mean <= 0.0:
        return {"mean_diff": 0.0, "z_stat": 0.0, "p_value": 1.0}
    se = math.sqrt(max(var_mean, 1e-18))
    z = mean_d / se
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {"mean_diff": mean_d, "z_stat": float(z), "p_value": float(p)}


def _subgroup_stats(
    mask: np.ndarray,
    y_true: np.ndarray,
    y_har: np.ndarray,
    y_full_ens: np.ndarray,
    y_res_ens: np.ndarray,
) -> dict[str, Any]:
    se_h_full = (y_true - y_har) ** 2
    se_f_full = (y_true - y_full_ens) ** 2
    se_r_full = (y_true - y_res_ens) ** 2

    ql_h_full = _qlike_per_sample(y_true, y_har)
    ql_f_full = _qlike_per_sample(y_true, y_full_ens)
    ql_r_full = _qlike_per_sample(y_true, y_res_ens)

    hm = float(np.mean(se_h_full[mask]))
    fm = float(np.mean(se_f_full[mask]))
    rm = float(np.mean(se_r_full[mask]))

    return {
        "n": int(mask.sum()),
        "har_mse": hm,
        "full_ens_mse": fm,
        "residual_ens_mse": rm,
        "full_vs_har_pct": 100.0 * (fm - hm) / hm,
        "residual_vs_har_pct": 100.0 * (rm - hm) / hm,
        "dm_full_vs_har_mse": diebold_mariano_masked(se_f_full, se_h_full, mask),
        "dm_residual_vs_har_mse": diebold_mariano_masked(se_r_full, se_h_full, mask),
        "dm_residual_vs_full_mse": diebold_mariano_masked(se_r_full, se_f_full, mask),
        "har_qlike": qlike(y_true[mask], y_har[mask]),
        "full_ens_qlike": qlike(y_true[mask], y_full_ens[mask]),
        "residual_ens_qlike": qlike(y_true[mask], y_res_ens[mask]),
        "dm_residual_vs_har_qlike": diebold_mariano_masked(ql_r_full, ql_h_full, mask),
        "dm_full_vs_har_qlike": diebold_mariano_masked(ql_f_full, ql_h_full, mask),
    }


def compute_ablation_c(
    *,
    base_results_root: Path = RESULTS_DIR,
    ablation_root: Path = ABLATION_RESULTS_DIR,
    processed_root: Path = DATA_PROCESSED_DIR,
    out_root: Path = REGIME_OUT_DIR,
) -> dict[str, Any]:
    """Compare HAR-D, Full LSTM, and Residual LSTM across sessions, regimes, and signed returns."""
    report: dict[str, Any] = {}

    for sym in PAIR_ORDER:
        har_df = pd.read_parquet(base_results_root / "har" / f"{sym}_test_preds.parquet")
        har_hours = pd.DatetimeIndex(har_df["target_hour"])
        y_true = har_df["y_true"].to_numpy(dtype=np.float64)
        y_har = har_df["y_pred"].to_numpy(dtype=np.float64)
        taus = har_df["target_tau"].to_numpy(dtype=np.int64)

        _, y_full_ens = _load_ensemble(base_results_root / "final" / sym, har_hours, y_true)
        _, y_res_ens = _load_ensemble(
            ablation_root / "residual" / "final" / sym, har_hours, y_true
        )

        # 1. Trading sessions
        sess_arr = np.array([session_label(int(h)) for h in taus])
        by_session = {
            sname.replace("\n", " "): _subgroup_stats(
                sess_arr == sname, y_true, y_har, y_full_ens, y_res_ens
            )
            for sname in SESSION_ORDER
        }

        # 2. Volatility regimes
        q50, q90 = np.quantile(y_true, [0.50, 0.90])
        by_regime = {
            rname: _subgroup_stats(mask, y_true, y_har, y_full_ens, y_res_ens)
            for rname, mask in (
                ("Calm (<=p50)", y_true <= q50),
                ("Mid (p50-p90)", (y_true > q50) & (y_true <= q90)),
                ("Shock (>p90)", y_true > q90),
            )
        }

        # 3. Prior-hour signed return R_t (when local processed parquet exists)
        by_prior_return: dict[str, Any] | None = None
        proc_path = processed_root / f"{sym}_hourly.parquet"
        if proc_path.exists():
            proc_df = pd.read_parquet(proc_path, columns=["target_hour", "ret_1h"])
            ret_by_target = proc_df.dropna(subset=["target_hour"]).set_index("target_hour")[
                "ret_1h"
            ]
            if not har_hours.isin(ret_by_target.index).all():
                raise ValueError(f"Local {proc_path} missing target_hour rows present in HAR-D.")
            ret_prev = ret_by_target.loc[har_hours].to_numpy(dtype=np.float64)
            rq15, rq85 = np.quantile(ret_prev, [0.15, 0.85])
            by_prior_return = {
                rname: _subgroup_stats(mask, y_true, y_har, y_full_ens, y_res_ens)
                for rname, mask in (
                    ("Large neg (<=p15)", ret_prev <= rq15),
                    ("Small (p15-p85)", (ret_prev > rq15) & (ret_prev < rq85)),
                    ("Large pos (>=p85)", ret_prev >= rq85),
                )
            }

        report[sym] = {
            "n_test": int(len(y_true)),
            "by_session": by_session,
            "by_regime": by_regime,
            "by_prior_return": by_prior_return,
        }

    _write_json_atomic(report, out_root / "summary.json")
    return report


def plot_ablation_c(
    report: dict[str, Any],
    out_path: Path = FIGURES_DIR / "ablation_c_regime_leverage.png",
) -> Path:
    """Plot Full LSTM vs Residual LSTM MSE change relative to HAR-D across sessions & returns."""
    fig, axes = plt.subplots(2, 3, figsize=(14.6, 7.6), dpi=180)
    fig.patch.set_facecolor("white")

    sess_keys = [s.replace("\n", " ") for s in SESSION_ORDER]
    x_s = np.arange(len(SESSION_ORDER))
    w = 0.34

    has_ret = all(report[s]["by_prior_return"] is not None for s in PAIR_ORDER)
    ret_keys = ("Large neg (<=p15)", "Small (p15-p85)", "Large pos (>=p85)")
    ret_labels = ("Large drop\n(<=15th)", "Small move\n(15th-85th)", "Large rally\n(>=85th)")
    reg_keys = ("Calm (<=p50)", "Mid (p50-p90)", "Shock (>p90)")

    for col, sym in enumerate(PAIR_ORDER):
        # Row 0: By trading session
        ax_top = axes[0, col]
        full_s = [report[sym]["by_session"][k]["full_vs_har_pct"] for k in sess_keys]
        res_s = [report[sym]["by_session"][k]["residual_vs_har_pct"] for k in sess_keys]
        ax_top.bar(x_s - w / 2, full_s, w, label="Full LSTM (5-seed ens)", color="#3b82f6")
        ax_top.bar(
            x_s + w / 2, res_s, w, label="Residual LSTM (HAR-D + LSTM)", color="#0f766e"
        )
        ax_top.axhline(0.0, color="#1e293b", linewidth=1.1)
        ax_top.set_xticks(x_s)
        ax_top.set_xticklabels(SESSION_ORDER, fontsize=8.0)
        ax_top.set_title(
            f"{PAIRS[sym].display_name} — By Session", fontsize=10.2, fontweight="bold"
        )
        if col == 0:
            ax_top.set_ylabel("MSE change vs HAR-D (%)\n(negative = better)", fontsize=9.0)
        ax_top.grid(True, axis="y", alpha=0.25, linewidth=0.7)
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)

        # Row 1: By prior-hour signed return (or volatility regime fallback)
        ax_bot = axes[1, col]
        if has_ret:
            x_b = np.arange(len(ret_keys))
            full_b = [report[sym]["by_prior_return"][k]["full_vs_har_pct"] for k in ret_keys]
            res_b = [report[sym]["by_prior_return"][k]["residual_vs_har_pct"] for k in ret_keys]
            ax_bot.bar(x_b - w / 2, full_b, w, color="#3b82f6")
            ax_bot.bar(x_b + w / 2, res_b, w, color="#0f766e")
            ax_bot.set_xticks(x_b)
            ax_bot.set_xticklabels(ret_labels, fontsize=8.5)
            ax_bot.set_title(
                f"{PAIRS[sym].display_name} — By Prior Return $R_t$",
                fontsize=10.2,
                fontweight="bold",
            )
        else:
            x_b = np.arange(len(reg_keys))
            full_b = [report[sym]["by_regime"][k]["full_vs_har_pct"] for k in reg_keys]
            res_b = [report[sym]["by_regime"][k]["residual_vs_har_pct"] for k in reg_keys]
            ax_bot.bar(x_b - w / 2, full_b, w, color="#3b82f6")
            ax_bot.bar(x_b + w / 2, res_b, w, color="#0f766e")
            ax_bot.set_xticks(x_b)
            ax_bot.set_xticklabels(reg_keys, fontsize=8.5)
            ax_bot.set_title(
                f"{PAIRS[sym].display_name} — By Volatility Regime",
                fontsize=10.2,
                fontweight="bold",
            )
        ax_bot.axhline(0.0, color="#1e293b", linewidth=1.1)
        if col == 0:
            ax_bot.set_ylabel("MSE change vs HAR-D (%)\n(negative = better)", fontsize=9.0)
        ax_bot.grid(True, axis="y", alpha=0.25, linewidth=0.7)
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)

    subtitle = (
        "Ablation C: Residual LSTM Eliminates Quiet-Hour Rollover Losses While Keeping "
        "Active-Session & Large-Return Gains"
        if has_ret
        else (
            "Ablation C: Full LSTM vs. Residual LSTM Across Trading Sessions "
            "and Volatility Regimes"
        )
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.962),
        frameon=False,
        fontsize=9.2,
    )
    fig.suptitle(subtitle, fontsize=11.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    report = compute_ablation_c()
    fig_path = plot_ablation_c(report)
    print(f"[ok] wrote {REGIME_OUT_DIR / 'summary.json'} and {fig_path}")
    for sym in PAIR_ORDER:
        print(f"\n=== {sym} (Full LSTM vs Residual LSTM vs HAR-D, % MSE change) ===")
        for sname, vals in report[sym]["by_session"].items():
            p_r = vals["dm_residual_vs_har_mse"]["p_value"]
            print(
                f"  {sname:17s} (n={vals['n']:4d}): "
                f"Full={vals['full_vs_har_pct']:+6.2f}% | "
                f"Residual={vals['residual_vs_har_pct']:+6.2f}% (DM p={p_r:.4g})"
            )
        if report[sym]["by_prior_return"]:
            for rname, vals in report[sym]["by_prior_return"].items():
                p_r = vals["dm_residual_vs_har_mse"]["p_value"]
                print(
                    f"  {rname:17s} (n={vals['n']:4d}): "
                    f"Full={vals['full_vs_har_pct']:+6.2f}% | "
                    f"Residual={vals['residual_vs_har_pct']:+6.2f}% (DM p={p_r:.4g})"
                )


if __name__ == "__main__":
    main()
