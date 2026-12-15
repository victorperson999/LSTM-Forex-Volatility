"""Read-only subgroup analysis, Diebold-Mariano tests, case studies, and architecture diagram.

Reads committed outputs in results/har/ and results/final/ (and local data/processed/ when
available for prior-hour returns and case-study context windows). Never modifies results/har/,
results/search/, or results/final/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from fx_vol.config import DATA_PROCESSED_DIR, PAIRS, REPO_ROOT, RESULTS_DIR
from fx_vol.metrics import evaluate_predictions, qlike

FIGURES_DIR = REPO_ROOT / "figures"
ANALYSIS_OUT_DIR = RESULTS_DIR / "analysis"
PAIR_ORDER = ("EURUSD", "USDCAD", "USDJPY")
SESSION_ORDER = (
    "Asian\n(00-06)",
    "London\n(07-11)",
    "Lon-NY\n(12-15)",
    "NY-PM\n(16-19)",
    "Rollover\n(20-23)",
)


def session_label(tau: int) -> str:
    """Map UTC hour 0..23 to one of five FX trading session buckets."""
    if 0 <= tau < 7:
        return "Asian\n(00-06)"
    if 7 <= tau < 12:
        return "London\n(07-11)"
    if 12 <= tau < 16:
        return "Lon-NY\n(12-15)"
    if 16 <= tau < 20:
        return "NY-PM\n(16-19)"
    return "Rollover\n(20-23)"


def diebold_mariano(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    *,
    max_lag: int = 24,
) -> dict[str, float]:
    """Two-sided Diebold-Mariano test with Newey-West/Bartlett HAC variance.

    Negative z-stat means model A has lower mean loss than model B.
    """
    a = np.asarray(loss_a, dtype=np.float64)
    b = np.asarray(loss_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"Expected matching 1D arrays, got {a.shape} and {b.shape}.")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Non-finite loss values encountered in diebold_mariano.")
    d = a - b
    n = len(d)
    if n < 2:
        raise ValueError("Diebold-Mariano test requires at least 2 observations.")
    d_mean = float(np.mean(d))
    dc = d - d_mean
    var = float(np.dot(dc, dc) / n)
    eff_lag = min(max_lag, n - 1)
    for k in range(1, eff_lag + 1):
        w = 1.0 - k / (eff_lag + 1)
        cov = float(np.dot(dc[k:], dc[:-k]) / n)
        var += 2.0 * w * cov
    se = math.sqrt(max(var / n, 1e-18))
    z = d_mean / se
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    return {"mean_diff": d_mean, "z_stat": float(z), "p_value": float(p_val)}


def _qlike_per_sample(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    d = 2.0 * (y_true - y_pred)
    if np.any(d > 700.0):
        raise ValueError("QLIKE exponent overflow: 2 * (y_true - y_pred) > 700.")
    return np.expm1(d) - d


def _build_case_record(
    idx: int,
    target_hours: pd.DatetimeIndex,
    taus: np.ndarray,
    y_true: np.ndarray,
    y_har: np.ndarray,
    y_ens: np.ndarray,
) -> dict[str, Any]:
    return {
        "target_hour": str(target_hours[idx]),
        "target_tau": int(taus[idx]),
        "y_true": float(y_true[idx]),
        "y_har": float(y_har[idx]),
        "y_lstm_ens": float(y_ens[idx]),
        "abs_err_har": float(abs(y_true[idx] - y_har[idx])),
        "abs_err_lstm_ens": float(abs(y_true[idx] - y_ens[idx])),
    }


def compute_subgroup_analysis(
    results_root: Path = RESULTS_DIR,
    processed_root: Path = DATA_PROCESSED_DIR,
) -> dict[str, Any]:
    """Compute DM tests, session/regime/return breakdowns, and case-study records for all pairs."""
    report: dict[str, Any] = {}

    for sym in PAIR_ORDER:
        har_df = pd.read_parquet(results_root / "har" / f"{sym}_test_preds.parquet")
        fin_json = json.loads((results_root / "final" / sym / "summary.json").read_text("utf-8"))
        seeds = fin_json["seeds"]
        har_hours = pd.DatetimeIndex(har_df["target_hour"])
        y_true = har_df["y_true"].to_numpy(dtype=np.float64)

        seed_preds_list: list[np.ndarray] = []
        for s in seeds:
            s_df = pd.read_parquet(results_root / "final" / sym / f"seed_{s}_test_preds.parquet")
            if not pd.DatetimeIndex(s_df["target_hour"]).equals(har_hours):
                raise ValueError(f"{sym} seed {s} target_hour does not align with HAR-D.")
            if not np.allclose(s_df["y_true"].to_numpy(dtype=np.float64), y_true, atol=0.0):
                raise ValueError(f"{sym} seed {s} y_true does not match HAR-D.")
            seed_preds_list.append(s_df["y_pred"].to_numpy(dtype=np.float64))
        preds_5 = np.vstack(seed_preds_list)

        y_har = har_df["y_pred"].to_numpy(dtype=np.float64)
        y_ens = np.mean(preds_5, axis=0)
        taus = har_df["target_tau"].to_numpy(dtype=np.int64)
        target_hours = har_hours

        se_har = (y_true - y_har) ** 2
        se_ens = (y_true - y_ens) ** 2
        se_seed_mean = np.mean((y_true[None, :] - preds_5) ** 2, axis=0)

        ql_har_i = _qlike_per_sample(y_true, y_har)
        ql_ens_i = _qlike_per_sample(y_true, y_ens)

        sess_arr = np.array([session_label(int(h)) for h in taus])
        by_session: dict[str, dict[str, float | int]] = {}
        for sname in SESSION_ORDER:
            m = sess_arr == sname
            key = sname.replace("\n", " ")
            hm = float(np.mean(se_har[m]))
            lm1 = float(np.mean(se_seed_mean[m]))
            em = float(np.mean(se_ens[m]))
            by_session[key] = {
                "n": int(m.sum()),
                "har_mse": hm,
                "lstm_seed_mean_mse": lm1,
                "lstm_ens_mse": em,
                "delta_ens_minus_har": em - hm,
                "rel_pct_ens_vs_har": 100.0 * (em - hm) / hm,
            }

        q50, q90 = np.quantile(y_true, [0.50, 0.90])
        by_regime: dict[str, dict[str, float | int]] = {}
        for rname, m in (
            ("Calm (<=p50)", y_true <= q50),
            ("Mid (p50-p90)", (y_true > q50) & (y_true <= q90)),
            ("Shock (>p90)", y_true > q90),
        ):
            hm = float(np.mean(se_har[m]))
            em = float(np.mean(se_ens[m]))
            hq = qlike(y_true[m], y_har[m])
            eq = qlike(y_true[m], y_ens[m])
            by_regime[rname] = {
                "n": int(m.sum()),
                "har_mse": hm,
                "lstm_ens_mse": em,
                "delta_mse": em - hm,
                "har_qlike": hq,
                "lstm_ens_qlike": eq,
                "delta_qlike": eq - hq,
            }

        by_prior_return: dict[str, dict[str, float | int]] | None = None
        proc_path = processed_root / f"{sym}_hourly.parquet"
        if proc_path.exists():
            proc_df = pd.read_parquet(proc_path, columns=["target_hour", "ret_1h"])
            ret_by_target = proc_df.dropna(subset=["target_hour"]).set_index("target_hour")[
                "ret_1h"
            ]
            if not har_hours.isin(ret_by_target.index).all():
                raise ValueError(
                    f"Local {proc_path} is missing target_hour rows present in committed HAR-D."
                )
            ret_prev = ret_by_target.loc[har_hours].to_numpy(dtype=np.float64)
            rq15, rq85 = np.quantile(ret_prev, [0.15, 0.85])
            by_prior_return = {}
            for rname, m in (
                ("Large neg (<=p15)", ret_prev <= rq15),
                ("Small (p15-p85)", (ret_prev > rq15) & (ret_prev < rq85)),
                ("Large pos (>=p85)", ret_prev >= rq85),
            ):
                hm = float(np.mean(se_har[m]))
                em = float(np.mean(se_ens[m]))
                by_prior_return[rname] = {
                    "n": int(m.sum()),
                    "har_mse": hm,
                    "lstm_ens_mse": em,
                    "delta_mse": em - hm,
                    "rel_pct_ens_vs_har": 100.0 * (em - hm) / hm,
                }

        abs_err = np.abs(y_true - y_ens)
        best_i = int(np.argmin(abs_err))
        worst_i = int(np.argmax(abs_err))

        report[sym] = {
            "n_test": int(len(y_true)),
            "har_metrics": evaluate_predictions(y_true, y_har),
            "lstm_ens_metrics": evaluate_predictions(y_true, y_ens),
            "dm_ens_vs_har_mse": diebold_mariano(se_ens, se_har),
            "dm_ens_vs_har_qlike": diebold_mariano(ql_ens_i, ql_har_i),
            "by_session": by_session,
            "by_regime": by_regime,
            "by_prior_return": by_prior_return,
            "best_test_hour": _build_case_record(
                best_i, target_hours, taus, y_true, y_har, y_ens
            ),
            "worst_test_hour": _build_case_record(
                worst_i, target_hours, taus, y_true, y_har, y_ens
            ),
        }

    return report


def plot_session_and_return_breakdown(
    analysis: dict[str, Any],
    out_path: Path = FIGURES_DIR / "session_regime_breakdown.png",
) -> Path:
    """Plot LSTM ensemble vs HAR-D MSE change by trading session and prior-hour signed return."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.8), dpi=180)
    fig.patch.set_facecolor("white")

    colors = {"EURUSD": "#2563eb", "USDCAD": "#d97706", "USDJPY": "#0f766e"}
    width = 0.25

    sess_keys = [s.replace("\n", " ") for s in SESSION_ORDER]
    x1 = np.arange(len(SESSION_ORDER))
    for i, sym in enumerate(PAIR_ORDER):
        vals = [analysis[sym]["by_session"][k]["rel_pct_ens_vs_har"] for k in sess_keys]
        ax1.bar(
            x1 + (i - 1) * width,
            vals,
            width,
            label=PAIRS[sym].display_name,
            color=colors[sym],
            alpha=0.9,
        )

    ax1.axhline(0.0, color="#1e293b", linewidth=1.1)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(SESSION_ORDER, fontsize=8.8)
    ax1.set_ylabel("MSE change vs HAR-D (%)\n(negative = LSTM better)", fontsize=9.2)
    ax1.set_title(
        "A. 2025 Test MSE Change by Trading Session (UTC)",
        fontsize=10.4,
        fontweight="bold",
        pad=8,
    )
    ax1.set_ylim(-8.2, 7.6)
    ax1.grid(True, axis="y", alpha=0.25, linewidth=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.5, frameon=True, loc="upper center", ncol=3)

    has_ret = all(analysis[s]["by_prior_return"] is not None for s in PAIR_ORDER)
    if has_ret:
        ret_keys = ("Large neg (<=p15)", "Small (p15-p85)", "Large pos (>=p85)")
        ret_labels = (
            "Large drop\n(<=15th pct)",
            "Small move\n(15th-85th pct)",
            "Large rally\n(>=85th pct)",
        )
        x2 = np.arange(len(ret_keys))
        for i, sym in enumerate(PAIR_ORDER):
            vals = [analysis[sym]["by_prior_return"][k]["rel_pct_ens_vs_har"] for k in ret_keys]
            ax2.bar(
                x2 + (i - 1) * width,
                vals,
                width,
                label=PAIRS[sym].display_name,
                color=colors[sym],
                alpha=0.9,
            )
        ax2.set_xticks(x2)
        ax2.set_xticklabels(ret_labels, fontsize=9.0)
        ax2.set_title(
            r"B. 2025 Test MSE Change by Prior-Hour Return $R_t$",
            fontsize=10.4,
            fontweight="bold",
            pad=8,
        )
    else:
        reg_keys = ("Calm (<=p50)", "Mid (p50-p90)", "Shock (>p90)")
        x2 = np.arange(len(reg_keys))
        for i, sym in enumerate(PAIR_ORDER):
            vals = [
                100.0
                * analysis[sym]["by_regime"][k]["delta_mse"]
                / analysis[sym]["by_regime"][k]["har_mse"]
                for k in reg_keys
            ]
            ax2.bar(
                x2 + (i - 1) * width,
                vals,
                width,
                label=PAIRS[sym].display_name,
                color=colors[sym],
                alpha=0.9,
            )
        ax2.set_xticks(x2)
        ax2.set_xticklabels(reg_keys, fontsize=9.0)
        ax2.set_title(
            "B. 2025 Test MSE Change by Volatility Regime",
            fontsize=10.4,
            fontweight="bold",
            pad=8,
        )

    ax2.axhline(0.0, color="#1e293b", linewidth=1.1)
    ax2.set_ylabel("MSE change vs HAR-D (%)\n(negative = LSTM better)", fontsize=9.2)
    ax2.grid(True, axis="y", alpha=0.25, linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    suptitle = (
        "Where the 5-Seed LSTM Beats HAR-D: Active Western Sessions & Large Directional Moves"
        if has_ret
        else "Where the 5-Seed LSTM Beats HAR-D: Active Western Sessions & Volatility Regimes"
    )
    fig.suptitle(suptitle, fontsize=11.6, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return out_path


def plot_test_case_studies(
    analysis: dict[str, Any],
    *,
    symbol: str = "EURUSD",
    context_hours: int = 36,
    results_root: Path = RESULTS_DIR,
    processed_root: Path = DATA_PROCESSED_DIR,
    out_path: Path = FIGURES_DIR / "test_case_studies.png",
) -> Path:
    """Plot 1 successful and 1 unsuccessful 2025 test-set example with preceding context.

    Uses local data/processed/{symbol}_hourly.parquet when available, and falls back to
    committed results/har/{symbol}_test_preds.parquet on a fresh clone without data/.
    """
    proc_path = processed_root / f"{symbol}_hourly.parquet"
    if proc_path.exists():
        df = pd.read_parquet(proc_path, columns=["hour_start", "y"])
    else:
        har_df = pd.read_parquet(
            results_root / "har" / f"{symbol}_test_preds.parquet",
            columns=["target_hour", "y_true"],
        )
        df = har_df.rename(columns={"target_hour": "hour_start", "y_true": "y"})

    info = analysis[symbol]
    best = info["best_test_hour"]
    worst = info["worst_test_hour"]
    best_sess = session_label(int(best["target_tau"])).replace("\n", " ")
    worst_sess = session_label(int(worst["target_tau"])).replace("\n", " ")
    rv_ratio = math.exp(worst["y_true"] - worst["y_lstm_ens"])
    pair_name = PAIRS[symbol].display_name

    cases = [
        (
            f"Successful Forecast ({best_sess})",
            best,
            "LSTM tracks intraday volatility cycle accurately\n"
            f"(err = {best['abs_err_lstm_ens']:.4f} vs HAR-D err = {best['abs_err_har']:.4f})",
            "upper right",
        ),
        (
            f"Unsuccessful Forecast ({worst_sess})",
            worst,
            f"Abrupt shock at {int(worst['target_tau']):02d}:00 UTC "
            f"(~{rv_ratio:.1f}x jump in RV;\n"
            f"err = {worst['abs_err_lstm_ens']:.3f} vs HAR-D err = {worst['abs_err_har']:.3f})",
            "upper left",
        ),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7), dpi=180)
    fig.patch.set_facecolor("white")

    for ax, (title, case, note, leg_loc) in zip(axes, cases, strict=True):
        target_ts = pd.Timestamp(case["target_hour"])
        pos_matches = df.index[df["hour_start"] == target_ts].to_numpy()
        if len(pos_matches) == 0:
            raise ValueError(f"Target hour {target_ts} not found in processed {symbol} data.")
        t_next = int(pos_matches[0])
        start = max(0, t_next - context_hours)

        hist_y = df["y"].iloc[start:t_next].to_numpy(dtype=np.float64)
        rel_x = np.arange(-(t_next - start), 0)

        ax.plot(
            rel_x,
            hist_y,
            color="#475569",
            linewidth=1.7,
            marker="o",
            markersize=3.0,
            label="Preceding realized log RV",
        )
        ax.axvline(0, color="#94a3b8", linestyle="--", linewidth=1.0, alpha=0.8)

        ax.scatter(
            [0],
            [case["y_true"]],
            color="#111827",
            s=85,
            zorder=6,
            label=f"Actual log RV ({case['y_true']:.3f})",
        )
        ax.scatter(
            [0],
            [case["y_lstm_ens"]],
            color="#2563eb",
            marker="^",
            s=85,
            zorder=7,
            label=f"LSTM 5-seed ({case['y_lstm_ens']:.3f})",
        )
        ax.scatter(
            [0],
            [case["y_har"]],
            color="#0f766e",
            marker="s",
            s=70,
            zorder=6,
            label=f"HAR-D ({case['y_har']:.3f})",
        )

        if case["abs_err_lstm_ens"] > 0.25:
            ax.plot(
                [0, 0],
                [case["y_lstm_ens"], case["y_true"]],
                color="#dc2626",
                linewidth=2.0,
                linestyle=":",
                zorder=5,
            )

        y_min = min(float(np.min(hist_y)), case["y_true"], case["y_lstm_ens"], case["y_har"])
        y_max = max(float(np.max(hist_y)), case["y_true"], case["y_lstm_ens"], case["y_har"])
        span = max(y_max - y_min, 0.5)
        ax.set_ylim(y_min - 0.22 * span, y_max + 0.16 * span)

        ts_fmt = target_ts.strftime("%Y-%m-%d %H:%M UTC")
        ax.set_title(
            f"{PAIRS[symbol].display_name} — {title}\nTarget: {ts_fmt}",
            fontsize=10.0,
            fontweight="bold",
            pad=8,
        )
        ax.set_xlabel("Hours relative to forecast target (t + 1 = 0)", fontsize=9.2)
        ax.set_ylabel("Hourly log RV" if ax is axes[0] else "", fontsize=9.2)
        ax.text(
            0.03,
            0.04,
            note,
            transform=ax.transAxes,
            fontsize=8.1,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
            va="bottom",
            ha="left",
        )
        ax.grid(True, alpha=0.25, linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8.0, loc=leg_loc, frameon=True, framealpha=0.92)

    fig.suptitle(
        f"{pair_name} 2025 Test-Set Case Studies: One Successful and One Unsuccessful Forecast",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return out_path


def plot_model_architecture(
    out_path: Path = FIGURES_DIR / "model_architecture.png",
) -> Path:
    """Render clean vector-style LSTM architecture diagram labeling all 7 inputs and output."""
    fig, ax = plt.subplots(figsize=(13.8, 6.7), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 13.8)
    ax.set_ylim(0, 6.7)
    ax.axis("off")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        fc: str = "#eff6ff",
        ec: str = "#2563eb",
        fontsize: float = 9.0,
        bold: bool = True,
        lw: float = 1.6,
    ) -> None:
        box = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color="#0f172a",
            linespacing=1.28,
        )

    def draw_arrow(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        label: str | None = None,
        lx: float = 0.0,
        ly: float = 0.0,
        fontsize: float = 8.2,
        color: str = "#334155",
    ) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.6, "mutation_scale": 13},
        )
        if label:
            ax.text(
                (x1 + x2) / 2 + lx,
                (y1 + y2) / 2 + ly,
                label,
                ha="center",
                va="center",
                fontsize=fontsize,
                color="#334155",
            )

    ax.text(
        6.9,
        6.35,
        "Compact Sequence-to-One LSTM Architecture for Next-Hour FX Log Realized Volatility",
        ha="center",
        va="center",
        fontsize=12.4,
        fontweight="bold",
        color="#0f172a",
    )

    cell_y = 3.25
    cell_h = 0.95
    cell_w = 1.65

    draw_box(
        0.25,
        cell_y,
        1.25,
        cell_h,
        "Zero Init\n$(h_0, c_0)$\n$= (0, 0)$",
        fc="#f8fafc",
        ec="#64748b",
        fontsize=8.3,
        bold=False,
    )

    xs = [2.05, 4.35, 7.65]
    cell_labels = [
        "LSTM Cell\nStep 1\n($i = t{-}N{+}1$)",
        "LSTM Cell\nStep 2\n($i = t{-}N{+}2$)",
        "LSTM Cell\nStep $N$\n($i = t$)",
    ]
    for cx, lbl in zip(xs, cell_labels, strict=True):
        draw_box(cx, cell_y, cell_w, cell_h, lbl, fc="#dbeafe", ec="#1d4ed8", fontsize=8.8)

    mid_y = cell_y + cell_h / 2
    draw_arrow(1.54, mid_y, 2.01, mid_y)
    draw_arrow(3.74, mid_y, 4.31, mid_y, label=r"$h_1, c_1$", ly=0.26)
    draw_arrow(6.04, mid_y, 6.45, mid_y)
    ax.text(6.85, mid_y, r"$\cdots$", ha="center", va="center", fontsize=16, color="#334155")
    ax.text(
        6.85,
        mid_y + 0.42,
        r"$N$ trading hours" + "\n(12h / 24h / 48h)",
        ha="center",
        va="center",
        fontsize=8.0,
        color="#475569",
    )
    draw_arrow(7.24, mid_y, 7.61, mid_y)

    # All 7 hourly input features explicitly listed
    feat_detail = (
        r"7 Hourly Inputs $\mathbf{x}_i \in \mathbb{R}^7$:" + "\n"
        r"1. $y_i$ (log RV)*" + "\n"
        r"2-4. $\bar{y}_i^{(24)},\ \bar{y}_i^{(120)},\ \bar{y}_i^{(504)}$ (HAR averages)*" + "\n"
        r"5. $R_i$ (signed hourly log return)*" + "\n"
        r"6-7. $\sin(2\pi\tau_i/24),\ \cos(2\pi\tau_i/24)$"
    )
    draw_box(
        0.35,
        1.05,
        4.35,
        1.65,
        feat_detail,
        fc="#f0fdf4",
        ec="#0f766e",
        fontsize=8.1,
        bold=False,
    )
    draw_box(
        5.05,
        1.48,
        1.95,
        0.78,
        r"$\mathbf{x}_{t-N+2} \in \mathbb{R}^7$" + "\n(same 7 features)",
        fc="#f0fdf4",
        ec="#0f766e",
        fontsize=7.9,
        bold=False,
    )
    draw_box(
        7.50,
        1.48,
        1.95,
        0.78,
        r"$\mathbf{x}_t \in \mathbb{R}^7$" + "\n(same 7 features)",
        fc="#f0fdf4",
        ec="#0f766e",
        fontsize=7.9,
        bold=False,
    )

    draw_arrow(2.87, 2.74, 2.87, 3.21, label=r"$\mathbf{x}_{t-N+1}$", lx=0.52, color="#0f766e")
    draw_arrow(5.80, 2.30, 5.20, 3.21, color="#0f766e")
    draw_arrow(8.47, 2.30, 8.47, 3.21, color="#0f766e")

    # Output head pipeline on the right
    head_x = 10.25
    head_w = 3.25
    draw_arrow(9.34, mid_y, head_x - 0.04, mid_y, label=r"$h_t \in \mathbb{R}^{32}$", ly=0.28)

    draw_box(
        head_x,
        3.28,
        head_w,
        0.86,
        r"Dropout($p$) on final $h_t$" + "\n($p = 0.1$ EUR/USD; $0.0$ CAD/JPY)",
        fc="#fef3c7",
        ec="#d97706",
        fontsize=8.3,
    )
    draw_arrow(head_x + head_w / 2, 4.18, head_x + head_w / 2, 4.48)

    draw_box(
        head_x,
        4.52,
        head_w,
        0.72,
        r"Linear Head: $\mathbf{w}^\top \mathrm{Dropout}(h_t) + b$" + "\n(32 -> 1, no activation)",
        fc="#ede9fe",
        ec="#6d28d9",
        fontsize=8.3,
    )
    draw_arrow(head_x + head_w / 2, 5.28, head_x + head_w / 2, 5.52)

    draw_box(
        head_x,
        5.55,
        head_w,
        0.62,
        "Unstandardize -> Next-Hour log RV\n" + r"$\hat{y}_{t+1} = \hat{z}_{t+1}\sigma_y + \mu_y$",
        fc="#fee2e2",
        ec="#dc2626",
        fontsize=8.3,
    )

    # Full-width clean 2-line footer bar (fits cleanly inside border)
    footer = (
        "*Features 1-5 and target standardized using 2016-2023 training statistics only.\n"
        "Trainable parameters (hidden = 32): 1-layer LSTM = 5,281 (USD/CAD, USD/JPY);  "
        "2-layer stacked LSTM = 13,729 (EUR/USD)."
    )
    draw_box(
        0.35,
        0.12,
        13.15,
        0.64,
        footer,
        fc="#f8fafc",
        ec="#94a3b8",
        fontsize=8.0,
        bold=False,
        lw=1.1,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)
    return out_path


def main() -> None:
    analysis = compute_subgroup_analysis()
    ANALYSIS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = ANALYSIS_OUT_DIR / "subgroup_summary.json"
    summary_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    p1 = plot_session_and_return_breakdown(analysis)
    p2 = plot_test_case_studies(analysis, symbol="EURUSD")
    p3 = plot_model_architecture()
    print(f"Saved analysis summary:\n  {summary_path}")
    print(f"Saved figures:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()
