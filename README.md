# Predicting Hourly Forex Volatility with Compact LSTMs

CSC413 Final Project (University of Toronto) — **William Penn, Victor Jiang, Bastien Wu**

We forecast next-hour **log realized volatility** ($\log \text{RV}$) for three major FX pairs (**EUR/USD, USD/CAD, USD/JPY**) using a compact, per-pair **LSTM** benchmarked against an hourly **HAR-D** linear baseline on identical chronological splits (`2016–2023` train, `2024` val, `2025` test).

> **Teammates:** Start with [TODO.md](TODO.md) for open tasks, [TRAINING_PROCESS.md](TRAINING_PROCESS.md) for a visual plain-English walkthrough of how the models were trained, [LOGS.md](LOGS.md) for the chronological work log, and [DATA_SOURCES.md](DATA_SOURCES.md) for full data provenance.

---

## Quickstart

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/). Raw/processed data (`data/`) are **not** committed to Git.

```bash
# 1. Create virtualenv and install package + dev tools
uv sync --extra dev

# 2. Verify code & tests
uv run ruff check src tests
uv run pytest -v

# 3. Download 2016-2025 1-minute bid candles (~18s via verified HF Dukascopy mirror)
uv run python -m fx_vol.data.download --source hf --pairs EURUSD USDCAD USDJPY

# 4. Preprocess into hourly log-RV Parquet + train-only scaler/diagnostics JSON
uv run python -m fx_vol.data.preprocess --pairs EURUSD USDCAD USDJPY

# 5. Fit & evaluate hourly HAR-D baseline
uv run python -m fx_vol.train har --pairs EURUSD USDCAD USDJPY

# 6. Run 20-trial random search (train/val only) & 5-seed final test evaluation
uv run python -m fx_vol.train search --pair EURUSD --trials 20 --search-seed 413
uv run python -m fx_vol.train eval-seeds --pair EURUSD --seeds 0 1 2 3 4
```

---

## Repository Layout

```text
├── README.md                  # Project overview, quickstart, results, remaining checklist
├── TODO.md                    # Open team checklist (required tasks, stretch ablations, report)
├── TRAINING_PROCESS.md        # Visual plain-English guide to how models were trained + plots
├── LOGS.md                    # Chronological engineering & experiment log
├── DATA_SOURCES.md            # Dukascopy / HF mirror provenance & DST verification
├── figures/                   # Generated training curves, search & comparison PNGs
├── pyproject.toml             # Dependencies & build config (fx-vol)
├── src/fx_vol/
│   ├── config.py              # Pairs, split boundaries, HAR lags, Table 1 search space
│   ├── metrics.py             # log-RV MSE, numerically stable QLIKE, RMSE, MAE, R^2
│   ├── train.py               # CLI: har, search (resume-safe), eval-seeds, single
│   ├── data/
│   │   ├── download.py        # HF Dukascopy mirror (default) + direct .bi5 parser
│   │   ├── preprocess.py      # 1-min returns, 60-return/RV>0 filter, train-only scaler
│   │   └── dataset.py         # Contiguous float32 windows + locked timestamp alignment
│   └── models/
│       ├── har.py             # Hourly HAR-D OLS baseline (28 parameters)
│       └── lstm.py            # Compact LSTM + exact parameter counter
├── tests/test_pipeline.py     # Unit & integration tests (7/7 passing)
└── results/                   # Saved HAR-D, 20-trial search, and 5-seed test outputs
```

---

## Data Summary

- **Source:** Dukascopy 1-minute bid candles (`2016-01-01` to `2025-12-31` UTC) pulled from the public Hugging Face mirror [`loppy03/fx-ticks-dukascopy`](https://huggingface.co/datasets/loppy03/fx-ticks-dukascopy) and cross-verified bit-for-bit (`0.000000` max close error across 62,494 minutes) against raw Dukascopy UTC ticks in [`Henrik404/dukascopy-ticks`](https://huggingface.co/datasets/Henrik404/dukascopy-ticks). See [DATA_SOURCES.md](DATA_SOURCES.md).
- **Preprocessing:** Shift bar open time by +1 min to close-availability time (UTC), deduplicate, assert unique timestamps, validate OHLC/positivity, compute exact 1-minute log returns ($\Delta t = 60\text{s}$), retain only complete hours with **60 valid returns** and $\text{RV} > 0$, and compute $y_t = \log\sqrt{\sum r_m^2}$.
- **Chronological Split & Scaling:** Train `2016–2023`, Validation `2024`, Test `2025` (split by target hour $t+1$). Mean/std for the 5 scaled features (`y`, `y_bar_24`, `y_bar_120`, `y_bar_504`, `ret_1h`) and target `y` are fit **strictly on non-NaN `2016–2023` rows**. Target indices are locked at $t + 1 \ge 623$ ($503 + \max N$) so HAR-D and all LSTM window lengths ($N \in \{12, 24, 48, 120\}$) evaluate on **identical timestamps**.

| Pair | Retained Hours | Train Targets (mean ± std of $\log\text{RV}$) | Val Targets (2024) | Test Targets (2025) |
|---|---:|---|---|---|
| **EUR/USD** | 55,492 | 43,674 (`-7.179 ± 0.549`) | 5,488 (`-7.421 ± 0.517`) | 5,707 (`-7.134 ± 0.497`) |
| **USD/CAD** | 52,992 | 41,205 (`-7.148 ± 0.514`) | 5,339 (`-7.554 ± 0.448`) | 5,825 (`-7.462 ± 0.507`) |
| **USD/JPY** | 55,126 | 42,861 (`-7.091 ± 0.530`) | 5,794 (`-7.023 ± 0.593`) | 5,848 (`-6.925 ± 0.458`) |

---

## Model & Parameter Count

Each hourly input vector $\mathbf{x}_i \in \mathbb{R}^7$ contains `[y_i, y_bar_24, y_bar_120, y_bar_504, ret_1h, sin(2pi*tau/24), cos(2pi*tau/24)]`. The sequence $(\mathbf{x}_{t-N+1}, \dots, \mathbf{x}_t)$ passes through a compact LSTM (zero initial state), dropout on the final hidden state $\mathbf{h}_t$, and a linear head with no output activation to predict standardized $\hat{y}_{t+1}$ (converted back to log-RV scale for evaluation).

- **1-layer LSTM (`hidden=32`, USD/CAD & USD/JPY): 5,281 trainable parameters**
  - `lstm` layer 0: $4 \times (32 \times 7 + 32 \times 32 + 2 \times 32) = 896 + 4{,}096 + 128 + 128 = 5{,}248$
  - `head` linear: $32 + 1 = 33$
- **2-layer LSTM (`hidden=32`, EUR/USD): 13,729 trainable parameters**
  - `lstm` layer 0: `5,248`
  - `lstm` layer 1: $4 \times (32 \times 32 + 32 \times 32 + 2 \times 32) = 4{,}096 + 4{,}096 + 128 + 128 = 8{,}448$
  - `head` linear: `33`
- **Baseline (`HAR-D` OLS):** **28 parameters** (intercept + 4 HAR lags + 23 hour-of-day dummies).

---

## Results (2024 Validation & 2025 Test)

Hyperparameters were tuned per pair via 20 unique random-search trials (train/val only, Adam, batch size 256, grad clip 1.0, max 50 epochs, early stopping patience 5 with best-checkpoint restore), then retrained with 5 seeds (`0..4`).

| Pair | Best LSTM Config | Split | HAR-D MSE | LSTM MSE (5-seed) | HAR-D QLIKE | LSTM QLIKE (5-seed) | HAR-D $R^2$ | LSTM $R^2$ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **EUR/USD** | `N=48, h=32, L=2, drop=0.1, lr=1e-3` | Val 2024 | 0.08339 | **0.08095 ± 0.00114** | 0.32372 | **0.30828 ± 0.01062** | 0.6882 | **0.6973** |
| **EUR/USD** | `N=48, h=32, L=2, drop=0.1, lr=1e-3` | **Test 2025** | 0.08066 | **0.07920 ± 0.00053** | 0.32053 | **0.31275 ± 0.00306** | 0.6737 | **0.6796 ± 0.0022** |
| **USD/CAD** | `N=24, h=32, L=1, drop=0.0, lr=1e-3` | Val 2024 | **0.06682** | 0.06956 ± 0.00109 | **0.23613** | 0.24103 ± 0.00678 | **0.6677** | 0.6541 |
| **USD/CAD** | `N=24, h=32, L=1, drop=0.0, lr=1e-3` | **Test 2025** | **0.07286** | 0.07394 ± 0.00071 | **0.29456** | 0.29994 ± 0.00614 | **0.7170** | 0.7128 ± 0.0028 |
| **USD/JPY** | `N=12, h=32, L=1, drop=0.0, lr=1e-3` | Val 2024 | 0.11391 | **0.11117 ± 0.00137** | 0.67633 | **0.64189 ± 0.02064** | 0.6756 | **0.6834** |
| **USD/JPY** | `N=12, h=32, L=1, drop=0.0, lr=1e-3` | **Test 2025** | **0.08294** | 0.08393 ± 0.00022 | **0.29939** | 0.30689 ± 0.00220 | **0.6054** | 0.6007 ± 0.0011 |

---

## Remaining Deliverables

See [TODO.md](TODO.md) for the complete interactive checklist covering:
- Remaining required analysis & figures (subgroup/DM test, 2 test-set examples, updated architecture diagram, optional 5-min RV check)
- Stretch academic paper ablations (No-HAR / Residual LSTM, QLIKE Duan-smearing correction, regime/leverage analysis)
- Final README rubric items & 8-page NeurIPS report + TA feedback revisions
