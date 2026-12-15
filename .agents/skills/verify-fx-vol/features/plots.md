# Generate figures

Plot generation reads saved JSON summaries and epoch curves from `results/` and writes training
curves, hyperparameter sensitivity plots, and HAR-D vs LSTM bar charts as PNG files.

## Sub-features

- `plots-training-curves` writes 5-seed train/val MSE curves vs HAR-D validation baseline.
- `plots-window-sensitivity` writes 20-trial search MSE by window length `N` and learning rate.
- `plots-comparison` writes 2024 validation and 2025 test MSE/QLIKE comparison bars.

## How to get to it (user POV)

- Run `uv run python -m fx_vol.plots` (writes to `figures/`), or invoke the plot functions with
  isolated output paths for verification.

## Driving it with CLI

Preconditions:

- `doctor.py` exits `0`.
- Committed `results/har/`, `results/search/`, and `results/final/` exist (no `data/` required).

- **Isolated figure generation (`plots-*`).** Run:
  `uv run python -c "from pathlib import Path; from fx_vol.plots import plot_training_curves, plot_har_vs_lstm_results, plot_window_sensitivity; d=Path('<scratch>/<run-id>/figs'); print(plot_training_curves(out_path=d/'training_curves.png')); print(plot_har_vs_lstm_results(out_path=d/'har_vs_lstm_results.png')); print(plot_window_sensitivity(out_path=d/'window_sensitivity.png'))"`
  Exit code `0` and all 3 PNG files exist with size `> 50 KB`.
- **Side-effect proof.** Verify PNG magic bytes (`\x89PNG\r\n\x1a\n`) and pixel dimensions via
  `PIL.Image`, copy one PNG and the dimension report to `<evidence>/plots_proof.txt`, and confirm
  `git status --short figures/` shows no unintended modifications to committed `figures/`.

## Gotchas

- Running `uv run python -m fx_vol.plots` directly overwrites `figures/*.png` in place; use explicit
  `out_path` arguments during verification so `git status` stays clean.
