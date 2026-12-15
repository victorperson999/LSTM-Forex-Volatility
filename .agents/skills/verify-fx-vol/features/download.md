# Download candles

Downloading fetches 1-minute Dukascopy bid candles from the verified Hugging Face mirror (or direct
`.bi5` feed), converts timestamps to true UTC, and writes atomic Parquet files.

## Sub-features

- `download-partial` fetches a bounded UTC date range into an explicit isolated `--output-dir`.
- `download-guard-raw` refuses partial date ranges that omit `--output-dir` or target `data/raw/`.
- `download-full-year` fetches full UTC calendar years into `<output-dir>/{PAIR}/{YYYY}.parquet`.

## How to get to it (user POV)

- Run `uv run python -m fx_vol.data.download` from the repository root with flags.

## Driving it with CLI

Preconditions:

- `doctor.py` exits `0`.
- Network access to `huggingface.co` is available.
- Disposable `<scratch>/<run-id>/raw_smoke` directory exists.

- **Cache guard check (`download-guard-raw`).** Run
  `uv run python -m fx_vol.data.download --source hf --pairs EURUSD --start-date 2024-01-05 --end-date 2024-01-08`.
  Exit code is non-zero and stderr states `--output-dir is required`.
- **Partial download (`download-partial`).** Run
  `uv run python -m fx_vol.data.download --source hf --pairs EURUSD --start-date 2024-01-05 --end-date 2024-01-08 --output-dir <scratch>/<run-id>/raw_smoke --workers 4`.
  Exit code `0`, stdout prints `[ok] EURUSD partial range (hf): ...`, and
  `EURUSD_2024-01-05_2024-01-08.parquet` exists.
- **Side-effect proof.** Read the Parquet file back in Python and assert columns
  `['open_time', 'open', 'high', 'low', 'close', 'volume']`, UTC timestamps strictly inside
  `2024-01-05..2024-01-08`, and `0` OHLC violations (`low <= open,close <= high`). Save the
  verification output to `<evidence>/download_proof.txt`.

## Gotchas

- Direct `--source dukascopy` (`datafeed.dukascopy.com`) times out on some ISPs and networks; use
  default `--source hf` unless testing `.bi5` parsing specifically.
- Partial downloads never skip existing files; full-year downloads skip existing `{YYYY}.parquet`
  unless `--force` is passed.
