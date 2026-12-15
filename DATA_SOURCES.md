# Data Sources & Acquisition Notes

> **Repository Policy:** Raw and processed market data (`data/`) are excluded from Git via `.gitignore`. Anyone reproducing this project can re-download the dataset directly using `uv run python -m fx_vol.data.download`.

## Primary Market Data Provider

- **Underlying Provider:** Dukascopy Bank SA (Swiss FX bank & ECN marketplace)
  - Historical Data Portal: https://www.dukascopy.com/swiss/english/marketwatch/historical/
  - Direct `.bi5` daily 1-minute bid candle feed:
    `https://datafeed.dukascopy.com/datafeed/{SYMBOL}/{YYYY}/{MM}/{DD}/BID_candles_min_1.bi5`
    *(Note: Direct connections to `datafeed.dukascopy.com` timed out from our local ISP/network and `jetta.dukascopy.com` is gated by an AWS WAF challenge, so our default downloader fetches an open, verified Hugging Face mirror of Dukascopy's 1-minute bid candles.)*

## Active Download Source (Verified Dukascopy 1-Minute Mirror)

- **Mirror Repository:** [`loppy03/fx-ticks-dukascopy`](https://huggingface.co/datasets/loppy03/fx-ticks-dukascopy) on Hugging Face Datasets (public, non-gated)
- **File Pattern:**
  ```text
  https://huggingface.co/datasets/loppy03/fx-ticks-dukascopy/resolve/main/{symbol}/1min/{YYYY}-{MM}.parquet
  ```
  - `{symbol}`: `eurusd`, `usdcad`, `usdjpy`
  - Coverage verified: **120/120 complete months** (`2016-01` through `2025-12`, plus `2015-12` and `2026-01` boundary months to avoid UTC year-boundary truncation) with zero missing files for all three pairs.
- **Columns in Source Parquet:** `open`, `high`, `low`, `close` (bid prices, `float64`), `spread_avg` (`float64`), `n` (Dukascopy tick count in that minute, `int64`).
- **Price Field Used:** Bid closing price (`close`), matching proposal Section 3.1.

## Independent Cross-Verification & Timestamp Recovery

Before downloading the full 10-year archive, we cross-checked `loppy03/fx-ticks-dukascopy` against an independent raw Dukascopy UTC tick archive ([`Henrik404/dukascopy-ticks`](https://huggingface.co/datasets/Henrik404/dukascopy-ticks)):

1. **Bid OHLC & Tick Count Fidelity:** Verified exact bit-for-bit match on EUR/USD 1-minute bid OHLC and tick counts across `2024-03` (29,786 matched minutes, **100.000%** exact close match, max diff `0.000000`) and `2024-10` (32,708 matched minutes, **100.000%** exact close match, max diff `0.000000`).
2. **Timestamp Normalization to True UTC:** The `minute` index in `loppy03/fx-ticks-dukascopy` stores FX NY-close wall-clock time following EU DST (`Europe/London - 5h`, equivalently EET/EEST `- 7h`, where Friday closes at `16:59` and Sunday opens at `17:00`) tagged as `+00:00`. Converting via:
   ```python
   london_wall = idx.tz_localize(None) + pd.Timedelta(hours=5)
   open_time_utc = london_wall.tz_localize("Europe/London").tz_convert("UTC")
   ```
   recovers exact true UTC timestamps across both spring (March) and autumn (October) DST transitions with zero NaTs (DST switches occur during weekend market closure) and `0.000000` price discrepancy against raw UTC ticks.
3. **No Synthetic Weekend Flat Bars:** Unlike raw `.bi5` feeds that sometimes carry forward `volume == 0` flats during closures, every bar in `loppy03/fx-ticks-dukascopy` has `n >= 1` real Dukascopy ticks (`0` invalid candles, `0` zero-volume candles, `0` zero-RV hours across all 11.0M bars for 2016–2025).
4. **2023 Coverage Note (Root Cause Verified):** While all 120 months (`2016-01` through `2025-12`) are present with no multi-day (>72h) outages, Feb–Jul 2023 has sparser 1-minute bar counts (~20k–25k bars/month vs. ~31k normally, yielding ~322k bars in 2023 vs. ~372k in other years). Cross-checking `EURUSD 2023-04` against `Henrik404/dukascopy-ticks` (`28,732` vs. `19,933` minutes, `8,799` missing) confirmed that `00:00–09:00 UTC` hours are 100% intact (`1,140` bars/hour) while `10:00–23:00 UTC` hours drop whole 60-minute blocks due to incomplete upstream hourly scrapes in the mirror during those 6 months. This affects only 6 months inside the 8-year training split (`41k–43.6k` valid training hours remain); 2024 validation and 2025 test both have full ~371k–372k bars/year.

## Local Storage Convention (Git-Ignored)

- Raw yearly Parquet files (`float64` bid OHLC, true UTC `open_time`): `data/raw/{SYMBOL}/{YYYY}.parquet`
- Preprocessed hourly Parquet files (raw unscaled features): `data/processed/{SYMBOL}_hourly.parquet`
- Train-only standardization stats & drop diagnostics: `data/processed/{SYMBOL}_meta.json`

## Licensing / Usage Notes

- Data is used strictly for non-commercial academic coursework (CSC413, University of Toronto) and is **never redistributed** in this repository.
- Both `--source hf` (default, `loppy03/fx-ticks-dukascopy`) and `--source dukascopy` (direct `.bi5` parser) are preserved in `src/fx_vol/data/download.py`.
