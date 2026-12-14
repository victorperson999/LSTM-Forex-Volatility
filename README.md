# Predicting Hourly Forex Volatility with LSTMs

**CSC413 Final Project (University of Toronto)** — William Penn, Victor Jiang, Bastien Wu

This project tests whether a compact **LSTM** neural network can beat the standard **HAR-D** linear baseline at forecasting next-hour volatility for three major currency pairs: **EUR/USD**, **USD/CAD**, and **USD/JPY**.

### Start Here
- [TODO.md](TODO.md) — Open tasks for the team (analysis, figures, final README, and 8-page report)
- [TRAINING_PROCESS.md](TRAINING_PROCESS.md) — Plain-English walkthrough of how the models were trained, with charts and diagrams
- [DATA_SOURCES.md](DATA_SOURCES.md) — Where the data came from and how it was verified
- [LOGS.md](LOGS.md) — Chronological log of work completed so far

---

## Project Overview

- **Data:** 10 years of 1-minute Dukascopy bid prices (`2016–2025`), aggregated into ~53k–55k complete trading hours per pair and split chronologically (**2016–2023 train**, **2024 validation**, **2025 test**). Raw data (`data/`) is not stored in Git.
- **Model:** One compact LSTM per currency pair (~5.3k parameters for 1-layer models, ~13.7k for 2-layer), tuned across 20 configs on 2024 validation and evaluated across 5 random seeds on 2025 test.
- **Baseline:** Hourly HAR-D linear regression (28 parameters) evaluated on the exact same test hours using MSE and QLIKE (a volatility loss that penalizes underestimating risk more heavily).

---

## Current Results (2025 Test Set)

| Pair | Best LSTM | HAR-D MSE | LSTM MSE (5-seed) | HAR-D QLIKE | LSTM QLIKE (5-seed) |
|---|---|---:|---:|---:|---:|
| **EUR/USD** | 48h window, 2 layers (13.7k params) | 0.08066 | **0.07920 ± 0.00053** | 0.32053 | **0.31275 ± 0.00306** |
| **USD/CAD** | 24h window, 1 layer (5.3k params) | **0.07286** | 0.07394 ± 0.00071 | **0.29456** | 0.29994 ± 0.00614 |
| **USD/JPY** | 12h window, 1 layer (5.3k params) | **0.08294** | 0.08393 ± 0.00022 | **0.29939** | 0.30689 ± 0.00220 |

*Takeaway:* The LSTM beat HAR-D across all 5 seeds on **EUR/USD** (both 2024 validation and 2025 test) and during the turbulent 2024 validation year on **USD/JPY**, while linear HAR-D held a slight edge on **USD/CAD** and calmer 2025 **USD/JPY**. See [TRAINING_PROCESS.md](TRAINING_PROCESS.md) for learning curves and full comparisons.

---

## Quickstart

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install environment
uv sync --extra dev

# Download 2016-2025 data & preprocess (~40s total)
uv run python -m fx_vol.data.download --source hf --pairs EURUSD USDCAD USDJPY
uv run python -m fx_vol.data.preprocess --pairs EURUSD USDCAD USDJPY

# Run HAR-D baseline & regenerate charts
uv run python -m fx_vol.train har --pairs EURUSD USDCAD USDJPY
uv run python -m fx_vol.plots

# Run tests
uv run pytest -v
```

---

## Repo Structure

- `src/fx_vol/` — Data download, preprocessing, HAR-D baseline, LSTM model, training CLI, and plotting
- `tests/` — Automated pipeline tests
- `results/` — Saved HAR-D, hyperparameter search, and 5-seed test outputs
- `figures/` — Generated training curves and comparison charts
- `TODO.md`, `TRAINING_PROCESS.md`, `DATA_SOURCES.md`, `LOGS.md` — Team docs & checklists
