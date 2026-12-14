"""Generate clean visuals from saved HAR-D and LSTM experiment results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fx_vol.config import PAIRS, REPO_ROOT, RESULTS_DIR

FIGURES_DIR = REPO_ROOT / "figures"

PAIR_ORDER = ("EURUSD", "USDCAD", "USDJPY")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_training_curves(
    results_root: Path = RESULTS_DIR,
    out_path: Path = FIGURES_DIR / "training_curves.png",
) -> Path:
    """Plot train vs. validation MSE curves across all 5 final seeds for each pair."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=180)
    fig.patch.set_facecolor("white")

    for ax, sym in zip(axes, PAIR_ORDER, strict=True):
        har = _load_json(results_root / "har" / f"{sym}_har.json")
        fin = _load_json(results_root / "final" / sym / "summary.json")
        cfg = fin["config"]
        seeds = fin["seeds"]

        har_val_mse = har["val_metrics"]["mse"]
        best_seed_idx = min(range(len(seeds)), key=lambda i: fin["per_seed"][i]["val_mse"])

        for i, seed in enumerate(seeds):
            sdata = _load_json(results_root / "final" / sym / f"seed_{seed}.json")
            hist = sdata["history"]
            epochs = [h["epoch"] for h in hist]
            tr_mse = [h["train_mse"] for h in hist]
            va_mse = [h["val_mse"] for h in hist]
            is_best = i == best_seed_idx

            ax.plot(
                epochs,
                tr_mse,
                color="#2563eb",
                alpha=0.85 if is_best else 0.22,
                linewidth=1.9 if is_best else 1.0,
                linestyle="--",
                label="Train MSE (best seed)" if is_best else None,
            )
            ax.plot(
                epochs,
                va_mse,
                color="#dc2626",
                alpha=0.95 if is_best else 0.25,
                linewidth=2.1 if is_best else 1.0,
                label="Val MSE (best seed)" if is_best else None,
            )
            if is_best:
                be = sdata["best_epoch"]
                be_mse = hist[be - 1]["val_mse"]
                ax.scatter(
                    [be],
                    [be_mse],
                    color="#dc2626",
                    edgecolor="white",
                    s=55,
                    zorder=5,
                    label=f"Best checkpoint (ep {be})",
                )

        ax.axhline(
            har_val_mse,
            color="#0f766e",
            linestyle=":",
            linewidth=1.8,
            label=f"HAR-D val MSE ({har_val_mse:.4f})",
        )
        title = (
            f"{PAIRS[sym].display_name}\n"
            f"N={cfg['seq_len']}, h={cfg['hidden_size']}, "
            f"L={cfg['num_layers']}, drop={cfg['dropout']}"
        )
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("Epoch", fontsize=9.5)
        ax.set_ylabel("MSE on log RV" if sym == PAIR_ORDER[0] else "", fontsize=9.5)
        ax.grid(True, alpha=0.25, linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=7.6, frameon=True, framealpha=0.9, loc="upper right")

    fig.suptitle(
        "Final 5-Seed LSTM Training & Validation Curves vs. HAR-D (faint = other seeds)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return out_path


def plot_har_vs_lstm_results(
    results_root: Path = RESULTS_DIR,
    out_path: Path = FIGURES_DIR / "har_vs_lstm_results.png",
) -> Path:
    """Plot side-by-side HAR-D vs. 5-seed LSTM comparison on 2024 Val and 2025 Test."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=180)
    fig.patch.set_facecolor("white")

    labels = [PAIRS[s].display_name for s in PAIR_ORDER]
    x = np.arange(len(PAIR_ORDER))
    width = 0.34

    panels = [
        (axes[0, 0], "val", "mse", "2024 Validation — Log-RV MSE (lower is better)"),
        (axes[0, 1], "val", "qlike", "2024 Validation — QLIKE (lower is better)"),
        (axes[1, 0], "test", "mse", "2025 Test — Log-RV MSE (lower is better)"),
        (axes[1, 1], "test", "qlike", "2025 Test — QLIKE (lower is better)"),
    ]

    for ax, split, metric, title in panels:
        har_vals = []
        lstm_means = []
        lstm_stds = []
        for sym in PAIR_ORDER:
            har = _load_json(results_root / "har" / f"{sym}_har.json")
            fin = _load_json(results_root / "final" / sym / "summary.json")
            har_vals.append(har[f"{split}_metrics"][metric])
            lstm_means.append(fin[f"{split}_summary"][metric]["mean"])
            lstm_stds.append(fin[f"{split}_summary"][metric]["std"])

        b1 = ax.bar(
            x - width / 2,
            har_vals,
            width,
            label="HAR-D (OLS, 28 params)",
            color="#0f766e",
            alpha=0.88,
        )
        b2 = ax.bar(
            x + width / 2,
            lstm_means,
            width,
            yerr=lstm_stds,
            capsize=4,
            label="LSTM (5-seed mean ± std)",
            color="#2563eb",
            alpha=0.88,
            error_kw={"elinewidth": 1.2, "ecolor": "#1e293b"},
        )

        ymax = max(max(har_vals), max(m + s for m, s in zip(lstm_means, lstm_stds, strict=True)))
        ax.set_ylim(0, ymax * 1.22)

        for rect, val in zip(b1, har_vals, strict=True):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                val + ymax * 0.02,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#0f766e",
                fontweight="bold",
            )
        for rect, val, sd in zip(b2, lstm_means, lstm_stds, strict=True):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                val + sd + ymax * 0.02,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#1d4ed8",
                fontweight="bold",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=8)
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0, 0].legend(fontsize=8.5, loc="upper left", frameon=True)
    fig.suptitle(
        "HAR-D Baseline vs. Tuned Compact LSTM Across All Three FX Pairs",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return out_path


def plot_window_sensitivity(
    results_root: Path = RESULTS_DIR,
    out_path: Path = FIGURES_DIR / "window_sensitivity.png",
) -> Path:
    """Plot all 20 random-search trials per pair by input window length N and learning rate."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=180)
    fig.patch.set_facecolor("white")

    lr_styles = {
        1e-4: ("#94a3b8", "s", "lr = 1e-4"),
        3e-4: ("#f59e0b", "^", "lr = 3e-4"),
        1e-3: ("#2563eb", "o", "lr = 1e-3"),
    }
    n_positions = {12: 0, 24: 1, 48: 2, 120: 3}
    jitter_map = {1e-4: -0.14, 3e-4: 0.0, 1e-3: 0.14}

    for ax, sym in zip(axes, PAIR_ORDER, strict=True):
        har = _load_json(results_root / "har" / f"{sym}_har.json")
        search = _load_json(results_root / "search" / sym / "summary.json")
        har_val_mse = har["val_metrics"]["mse"]
        ranking = search["ranking"]

        for lr_val, (color, marker, label) in lr_styles.items():
            pts = [r for r in ranking if abs(r["config"]["lr"] - lr_val) < 1e-9]
            xs = [n_positions[r["config"]["seq_len"]] + jitter_map[lr_val] for r in pts]
            ys = [r["val_mse"] for r in pts]
            ax.scatter(
                xs,
                ys,
                color=color,
                marker=marker,
                s=58,
                alpha=0.9,
                edgecolor="white",
                linewidth=0.6,
                label=label,
                zorder=4,
            )

        best = ranking[0]
        bx = n_positions[best["config"]["seq_len"]] + jitter_map[best["config"]["lr"]]
        ax.scatter(
            [bx],
            [best["val_mse"]],
            facecolor="none",
            edgecolor="#dc2626",
            s=140,
            linewidth=2.0,
            zorder=5,
            label=f"Best (N={best['config']['seq_len']}, {best['val_mse']:.4f})",
        )

        ax.axhline(
            har_val_mse,
            color="#0f766e",
            linestyle="--",
            linewidth=1.6,
            label=f"HAR-D val ({har_val_mse:.4f})",
        )
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["12h", "24h", "48h", "120h"], fontsize=9.5)
        ax.set_xlabel("Input window length N", fontsize=9.5)
        ax.set_ylabel("2024 Validation MSE" if sym == PAIR_ORDER[0] else "", fontsize=9.5)
        ax.set_title(PAIRS[sym].display_name, fontsize=10.5, fontweight="bold", pad=8)
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=7.4, frameon=True, framealpha=0.92, loc="upper left")

    fig.suptitle(
        "20-Trial Hyperparameter Search: Effect of Input Window Length N and Learning Rate",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    p1 = plot_training_curves()
    p2 = plot_har_vs_lstm_results()
    p3 = plot_window_sensitivity()
    print(f"Saved figures:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()
