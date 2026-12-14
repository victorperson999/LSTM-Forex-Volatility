# Project Engineering & Experiment Log

Chronological log of work completed so all teammates can see what has been built, verified, and run—and what remains.

---

## 2026-12-14 — Initial Setup, Data Acquisition, Pipeline Implementation & Full Training Sweep (Victor)

### 1. Repository & Environment Setup
- Initialized local Git repo linked to `victorperson999/LSTM-Forex-Volatility` (`main`).
- Added `.gitignore` (explicitly excluding `data/`, `.venv/`, checkpoints, and caches so no market data is ever committed) and `pyproject.toml` (`hatchling` + `uv` virtualenv with `torch 2.15`, `pandas 3.1`, `pyarrow 26`, `numpy 2.4`, `requests`, `pytest`, `ruff`).
- Defined shared project constants in `src/fx_vol/config.py` matching the proposal (3 pairs, 2016–2023 train / 2024 val / 2025 test, HAR lags 24/120/504, 7 input features, Table 1 search space, and locked minimum target index `t + 1 >= 623` so even `N=120` has zero NaN HAR-504 rows).

### 2. Data Source Discovery & Forensic Verification (`DATA_SOURCES.md`)
- **Blocker hit:** Direct requests to `datafeed.dukascopy.com` timed out on both HTTPS (443) and HTTP (80) from our local network, and `jetta.dukascopy.com` returned an AWS WAF challenge.
- **Solution:** Found a public, non-gated Hugging Face mirror of Dukascopy 1-minute bid candles: [`loppy03/fx-ticks-dukascopy`](https://huggingface.co/datasets/loppy03/fx-ticks-dukascopy) (120/120 months for `2016-01..2025-12` across `EURUSD`, `USDCAD`, `USDJPY`, plus boundary months `2015-12` and `2026-01`).
- **Critical catch & verification:** Inspecting US NFP/CPI release timestamps revealed that `loppy03`'s `minute` index stores `Europe/London - 5h` wall-clock time (NY 17:00 close following EU DST) tagged as `+00:00`. Cross-checking our UTC conversion (`naive + 5h -> tz_localize("Europe/London") -> tz_convert("UTC")`) against an independent raw Dukascopy UTC tick archive ([`Henrik404/dukascopy-ticks`](https://huggingface.co/datasets/Henrik404/dukascopy-ticks)) confirmed a **100.000% exact bid-close match (`0.000000` max diff across 62,494 minutes spanning both the March 2024 and October 2024 DST switches)**.
- **Full download:** Pulled all 10 years (`2016–2025`) for all 3 pairs (~11.0M 1-minute bid candles total) into git-ignored `data/raw/{PAIR}/{YYYY}.parquet` in **18 seconds**.
- **Data quality note for Data section:** `0` invalid candles, `0` zero-volume synthetic flats, `0` zero-RV hours across all 11.0M bars. Feb–Jul 2023 has slightly sparser bar coverage (~20k–25k bars/month vs. ~31k normally, all inside the 8-year training split; 2024 val and 2025 test have full ~371k–372k bars/year).

### 3. Pipeline Implementation, Testing & Independent Code Review
- Implemented:
  - `src/fx_vol/data/download.py` (HF mirror batch downloader + direct Dukascopy `.bi5` parser)
  - `src/fx_vol/data/preprocess.py` (close-availability UTC timestamps, exact 1-min returns, 60-return & `RV > 0` filters, raw feature Parquet + train-only scaler & full drop diagnostics in `meta.json`)
  - `src/fx_vol/data/dataset.py` (in-memory contiguous `float32` tensor windows with locked target alignment across HAR-D and all LSTM `N`)
  - `src/fx_vol/metrics.py` (`mse_log_rv`, overflow/cancellation-safe `qlike` via `mean(expm1(d) - d)`, RMSE, MAE, $R^2$)
  - `src/fx_vol/models/har.py` (28-parameter hourly HAR-D OLS)
  - `src/fx_vol/models/lstm.py` (compact LSTM with dropout on final $h_t$ per Eq. 8 + exact parameter breakdown)
  - `src/fx_vol/train.py` (CLI for `har`, train/val-only resume-safe `search`, and 5-seed `eval-seeds` with best-checkpoint restoration)
  - `tests/test_pipeline.py` (7 unit + integration tests)
- Ran an independent adversarial code review + verification pass before training; caught and fixed **8 confirmed edge-case/test issues** (nullable `pd.NA` split mask handling, month-range padding on HF latest month, empty-frame `log_ret[0]` guard, `open_time.notna()` check, `TRAIN_START_YEAR` lower bound, empty-batch concat guard, `num_trials >= 1` guard, and stronger exact-value test assertions). Re-ran `ruff check src tests` and `pytest -v` (**7/7 passed**).

### 4. Preprocessing & HAR-D Baseline
- Preprocessed all 3 pairs in 21 seconds:
  - **EUR/USD:** 55,492 valid hours (`train=43,674`, `val=5,488`, `test=5,707`) — HAR-D test MSE `0.08066`, QLIKE `0.32053`, $R^2$ `0.6737`
  - **USD/CAD:** 52,992 valid hours (`train=41,205`, `val=5,339`, `test=5,825`) — HAR-D test MSE `0.07286`, QLIKE `0.29456`, $R^2$ `0.7170`
  - **USD/JPY:** 55,126 valid hours (`train=42,861`, `val=5,794`, `test=5,848`) — HAR-D test MSE `0.08294`, QLIKE `0.29939`, $R^2$ `0.6054` (note turbulent 2024 val: MSE `0.11391`, QLIKE `0.67633`)

### 5. Full LSTM Tuning & 5-Seed Evaluation (75 Runs Total, ~69 min Parallel on 12-Core CPU)
- Ran 20 unique random-search configs (`search_seed=413`, train/val only) + 5 final seeds (`0..4`, evaluated on 2025 test) in parallel across all 3 pairs (`--threads 4` each). All 75 runs exited cleanly and saved full epoch histories + test predictions in `results/`.
- **Summary outcomes:**
  - **EUR/USD:** Best `N=48, h=32, L=2, drop=0.1, lr=1e-3` (`13,729` params). **Beat HAR-D on all 5/5 seeds** on both test MSE (`0.07920 ± 0.00053` vs `0.08066`, `-1.8%`) and test QLIKE (`0.31275 ± 0.00306` vs `0.32053`, `-2.4%`).
  - **USD/CAD:** Best `N=24, h=32, L=1, drop=0.0, lr=1e-3` (`5,281` params). Close to HAR-D but slightly behind on test MSE (`0.07394 ± 0.00071` vs `0.07286`) and test QLIKE (`0.29994 ± 0.00614` vs `0.29456`).
  - **USD/JPY:** Best `N=12, h=32, L=1, drop=0.0, lr=1e-3` (`5,281` params). **Beat HAR-D on all 5/5 seeds during the volatile 2024 validation year** (`val_mse 0.11117` vs `0.11391`; `val_qlike 0.64189` vs `0.67633`, `-5.1%`), then trailed slightly in calmer 2025 test (`0.08393 ± 0.00022` vs `0.08294`).
- **Key pattern observed:** Across all 3 pairs, `lr=1e-4` underfit within 50 epochs and `N=120` underperformed shorter windows (`N=12..48`), likely because the 24h/120h/504h HAR averages already supply long-horizon context.

---

## Next Up (Handoff for William & Bastien)
1. **Analysis & Plotting (`results/` + `data/processed/*_meta.json`):**
   - Generate training/validation loss curves from `results/final/{PAIR}/seed_*.json`.
   - Run subgroup/regime analysis on `results/final/{PAIR}/seed_*_test_preds.parquet` vs `results/har/{PAIR}_test_preds.parquet` (Asian/London/NY sessions, calm vs. high-vol quintiles, and statistical significance tests like Diebold-Mariano).
   - Pick **1 successful and 1 unsuccessful 2025 test-set example** for the README and report.
   - Optional robustness check mentioned in proposal: 5-minute returns RV comparison.
2. **Figures & Report:**
   - Update **Model Architecture Figure** to label all 7 inputs, Dropout, Linear head, and next-hour $\log\text{RV}$ output (per TA feedback).
   - Finish `README.md` (embed figures, examples, ethical considerations, final author split) and write the 8-page NeurIPS report addressing all TA proposal comments.
