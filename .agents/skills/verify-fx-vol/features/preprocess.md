# Preprocess hourly RV

Preprocessing turns raw 1-minute UTC bid candles into hourly log realized volatility Parquet files
plus train-only scaler statistics and drop diagnostics in JSON.

## Sub-features

- `preprocess-hourly` computes exact 1-minute returns, filters to 60-return hours with `RV > 0`,
  and computes HAR averages (`24`, `120`, `504`) and cyclical hour features.
- `preprocess-meta` writes train-only standardization stats and per-split summaries to
  `{PAIR}_meta.json`.

## How to get to it (user POV)

- Run `uv run python -m fx_vol.data.preprocess --pairs <PAIR> --raw-dir <RAW> --processed-dir <OUT>`.

## Driving it with CLI

Preconditions:

- `doctor.py` exits `0`.
- Raw yearly Parquet files `2016.parquet..2025.parquet` exist in `data/raw/EURUSD/` (run
  `download` first if absent; do not skip and claim verified).

- **Run preprocessing (`preprocess-hourly`, `preprocess-meta`).** Run
  `uv run python -m fx_vol.data.preprocess --pairs EURUSD --raw-dir data/raw --processed-dir <scratch>/<run-id>/processed`.
  Exit code `0` and stdout prints `[ok] EURUSD: ... valid hours`.
- **Side-effect proof.** Read back `<scratch>/<run-id>/processed/EURUSD_hourly.parquet` and
  `EURUSD_meta.json`. Confirm `y`, `y_bar_24`, `y_bar_120`, `y_bar_504`, `ret_1h`, `hour_sin`,
  `hour_cos`, `split` columns exist, final row has `split` null, and all 5 scaler entries have
  finite mean and `std > 0`. Save summary output to `<evidence>/preprocess_proof.txt`.

## Gotchas

- Passing fewer than ~623 trading hours or missing `2016..2023` rows causes `fit_train_scaler` to
  fail because `y_bar_504` requires 504 warmup hours inside the training split.
- Conflicting duplicate timestamps intentionally raise `ValueError` rather than picking a bar.
