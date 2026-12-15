"""Download Dukascopy 1-minute bid candles into local yearly Parquet files.

Supported sources:
1. `hf` (default): Verified Dukascopy 1-minute bid candle mirror on Hugging Face:
   https://huggingface.co/datasets/loppy03/fx-ticks-dukascopy
   Converts the mirror's NY-close/EU-DST wall-clock timestamps (`Europe/London - 5h`)
   back to exact true UTC (verified 0.000000 max close error against raw Dukascopy
   UTC ticks in `Henrik404/dukascopy-ticks` across spring and autumn DST switches).
2. `dukascopy`: Direct Dukascopy Bank SA `.bi5` daily feed:
   https://datafeed.dukascopy.com/datafeed/{SYMBOL}/{YYYY}/{MM:02d}/{DD:02d}/BID_candles_min_1.bi5
   (0-indexed month, `lzma.FORMAT_ALONE`, big-endian `>IIIIIf` with Open, Close, Low, High).
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import lzma
import os
import random
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from fx_vol.config import (
    ALL_YEARS,
    DATA_RAW_DIR,
    DUKASCOPY_BASE_URL,
    DUKASCOPY_CANDLE_FILE,
    PAIRS,
    PairConfig,
)

HF_MIRROR_BASE_URL = "https://huggingface.co/datasets/loppy03/fx-ticks-dukascopy/resolve/main"
RECORD_STRUCT = struct.Struct(">IIIIIf")
RECORD_SIZE = RECORD_STRUCT.size  # 24 bytes
RAW_COLUMNS = ["open_time", "open", "high", "low", "close", "volume"]

_thread_local = threading.local()


def _get_session() -> requests.Session:
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": "fx-vol-academic-research/0.1"})
        _thread_local.session = session
    return session


def _empty_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open_time": pd.Series(dtype="datetime64[s, UTC]"),
            "open": pd.Series(dtype="float64"),
            "high": pd.Series(dtype="float64"),
            "low": pd.Series(dtype="float64"),
            "close": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="float64"),
        }
    )


def loppy_index_to_true_utc(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Convert loppy03/fx-ticks-dukascopy timestamps (`Europe/London - 5h`) to exact UTC."""
    naive = idx.tz_localize(None) if idx.tz is not None else idx
    london_wall = naive + pd.Timedelta(hours=5)
    localized = london_wall.tz_localize("Europe/London", ambiguous="raise", nonexistent="raise")
    return localized.tz_convert("UTC").as_unit("s")


def build_hf_month_url(symbol: str, year: int, month: int) -> str:
    """Build Hugging Face resolve URL for one monthly 1-minute Parquet file."""
    return f"{HF_MIRROR_BASE_URL}/{symbol.lower()}/1min/{year:04d}-{month:02d}.parquet"


def fetch_hf_month_candles(
    pair: PairConfig,
    year: int,
    month: int,
    *,
    max_retries: int = 5,
    timeout: tuple[float, float] = (10.0, 60.0),
) -> pd.DataFrame:
    """Download one monthly 1-minute bid candle Parquet file from the HF Dukascopy mirror."""
    url = build_hf_month_url(pair.symbol, year, month)
    session = _get_session()
    last_err: Exception | None = None

    for attempt in range(max_retries):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code == 200:
                df = pd.read_parquet(io.BytesIO(resp.content))
                if df.empty:
                    return _empty_raw_df()
                open_time = loppy_index_to_true_utc(pd.DatetimeIndex(df.index))
                return pd.DataFrame(
                    {
                        "open_time": open_time,
                        "open": df["open"].astype("float64").to_numpy(),
                        "high": df["high"].astype("float64").to_numpy(),
                        "low": df["low"].astype("float64").to_numpy(),
                        "close": df["close"].astype("float64").to_numpy(),
                        "volume": df["n"].astype("float64").to_numpy(),
                    }
                )
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = RuntimeError(f"HTTP {resp.status_code} for {url}")
            else:
                raise RuntimeError(f"Unexpected HTTP {resp.status_code} for {url}")
        except requests.RequestException as exc:
            last_err = exc

        if attempt + 1 < max_retries:
            backoff = (1.5**attempt) + random.uniform(0.1, 0.5)
            time.sleep(backoff)

    raise RuntimeError(
        f"Failed to fetch {url} after {max_retries} attempts: {last_err}"
    ) from last_err


def _months_covering_utc_range(start_date: dt.date, end_date: dt.date) -> list[tuple[int, int]]:
    """Return all (year, month) files needed to cover [start_date, end_date] in UTC.

    Includes the prior month of start_date because loppy_index_to_true_utc shifts bars
    strictly forward (+4h/+5h); bars in the following month can never precede end_date 23:59:59 UTC.
    """
    if end_date < start_date:
        raise ValueError(f"end_date ({end_date}) < start_date ({start_date})")
    start_pad = start_date - dt.timedelta(days=1)
    months: list[tuple[int, int]] = []
    y, m = start_pad.year, start_pad.month
    while (y, m) <= (end_date.year, end_date.month):
        months.append((y, m))
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1
    return months


def download_hf_date_range(
    pair: PairConfig,
    start_date: dt.date,
    end_date: dt.date,
    *,
    workers: int = 8,
    max_retries: int = 5,
) -> pd.DataFrame:
    """Download [start_date 00:00:00 UTC .. end_date 23:59:59 UTC] from HF Dukascopy mirror."""
    months = _months_covering_utc_range(start_date, end_date)
    frames: list[pd.DataFrame] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(fetch_hf_month_candles, pair, y, m, max_retries=max_retries): (y, m)
            for y, m in months
        }
        for future in as_completed(futures):
            df_m = future.result()
            if not df_m.empty:
                frames.append(df_m)

    if not frames:
        return _empty_raw_df()

    df = pd.concat(frames, ignore_index=True)
    t_start = pd.Timestamp(start_date.year, start_date.month, start_date.day, tz="UTC")
    t_end = pd.Timestamp(end_date.year, end_date.month, end_date.day, 23, 59, 59, tz="UTC")
    df = df[(df["open_time"] >= t_start) & (df["open_time"] <= t_end)]
    df = df.sort_values("open_time", kind="mergesort").reset_index(drop=True)
    return df


def build_dukascopy_url(symbol: str, day: dt.date) -> str:
    """Build the Dukascopy daily 1-minute bid candle URL (0-indexed month)."""
    month_zero_indexed = day.month - 1
    return (
        f"{DUKASCOPY_BASE_URL}/{symbol}/{day.year:04d}/"
        f"{month_zero_indexed:02d}/{day.day:02d}/{DUKASCOPY_CANDLE_FILE}"
    )


def parse_bi5_candles(payload: bytes, day: dt.date, point_scale: float) -> pd.DataFrame:
    """Decompress and unpack a Dukascopy daily BID_candles_min_1.bi5 payload.

    Returns a DataFrame with columns [open_time, open, high, low, close, volume],
    float64 prices, and UTC timestamps. Validation/drop accounting is centralized
    in preprocess.py.
    """
    if not payload:
        return _empty_raw_df()

    raw = lzma.decompress(payload, format=lzma.FORMAT_ALONE)
    if not raw:
        return _empty_raw_df()

    if len(raw) % RECORD_SIZE != 0:
        raise ValueError(
            f"Corrupt .bi5 payload for {day.isoformat()}: "
            f"{len(raw)} bytes is not a multiple of {RECORD_SIZE}"
        )

    n_records = len(raw) // RECORD_SIZE
    offsets = np.empty(n_records, dtype=np.int64)
    opens = np.empty(n_records, dtype=np.float64)
    closes = np.empty(n_records, dtype=np.float64)
    lows = np.empty(n_records, dtype=np.float64)
    highs = np.empty(n_records, dtype=np.float64)
    volumes = np.empty(n_records, dtype=np.float64)

    inv_scale = 1.0 / point_scale
    for idx, rec in enumerate(RECORD_STRUCT.iter_unpack(raw)):
        t_off, o_raw, c_raw, l_raw, h_raw, vol = rec
        offsets[idx] = t_off
        opens[idx] = o_raw * inv_scale
        closes[idx] = c_raw * inv_scale
        lows[idx] = l_raw * inv_scale
        highs[idx] = h_raw * inv_scale
        volumes[idx] = float(vol)

    day_start = pd.Timestamp(day.year, day.month, day.day, tz="UTC").as_unit("s")
    open_times = (day_start + pd.to_timedelta(offsets, unit="s")).as_unit("s")

    return pd.DataFrame(
        {
            "open_time": open_times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        }
    )


def fetch_day_candles(
    pair: PairConfig,
    day: dt.date,
    *,
    max_retries: int = 5,
    timeout: tuple[float, float] = (10.0, 30.0),
) -> pd.DataFrame:
    """Fetch and parse one UTC calendar day of 1-minute bid candles from Dukascopy .bi5."""
    url = build_dukascopy_url(pair.symbol, day)
    session = _get_session()
    last_err: Exception | None = None

    for attempt in range(max_retries):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code == 404:
                return _empty_raw_df()
            if resp.status_code == 200:
                if not resp.content:
                    return _empty_raw_df()
                return parse_bi5_candles(resp.content, day, pair.point_scale)
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = RuntimeError(f"HTTP {resp.status_code} for {url}")
            else:
                raise RuntimeError(f"Unexpected HTTP {resp.status_code} for {url}")
        except (requests.RequestException, lzma.LZMAError) as exc:
            last_err = exc

        if attempt + 1 < max_retries:
            backoff = (1.5**attempt) + random.uniform(0.1, 0.5)
            time.sleep(backoff)

    raise RuntimeError(
        f"Failed to fetch {url} after {max_retries} attempts: {last_err}"
    ) from last_err


def iter_dates(start_date: dt.date, end_date: dt.date) -> list[dt.date]:
    """Return inclusive list of calendar dates from start_date to end_date."""
    if end_date < start_date:
        raise ValueError(f"end_date ({end_date}) < start_date ({start_date})")
    n_days = (end_date - start_date).days + 1
    return [start_date + dt.timedelta(days=offset) for offset in range(n_days)]


def download_dukascopy_date_range(
    pair: PairConfig,
    start_date: dt.date,
    end_date: dt.date,
    *,
    workers: int = 8,
    max_retries: int = 5,
) -> pd.DataFrame:
    """Download all days in [start_date, end_date] concurrently from Dukascopy .bi5."""
    days = iter_dates(start_date, end_date)
    frames: list[pd.DataFrame] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(fetch_day_candles, pair, d, max_retries=max_retries): d for d in days
        }
        for future in as_completed(futures):
            df_day = future.result()
            if not df_day.empty:
                frames.append(df_day)

    if not frames:
        return _empty_raw_df()

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("open_time", kind="mergesort").reset_index(drop=True)
    return df


def _write_parquet_atomic(df: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    df.to_parquet(tmp_path, index=False, engine="pyarrow")
    os.replace(tmp_path, target_path)


def download_year(
    pair: PairConfig,
    year: int,
    *,
    source: str = "hf",
    output_root: Path = DATA_RAW_DIR,
    workers: int = 8,
    force: bool = False,
) -> Path:
    """Download a full UTC calendar year into data/raw/{PAIR}/{YYYY}.parquet atomically."""
    out_path = output_root / pair.symbol / f"{year}.parquet"
    if out_path.exists() and not force:
        print(f"[skip] {pair.symbol} {year} already exists at {out_path}")
        return out_path

    t0 = time.monotonic()
    start_date = dt.date(year, 1, 1)
    end_date = dt.date(year, 12, 31)
    if source == "hf":
        df = download_hf_date_range(pair, start_date, end_date, workers=workers)
    elif source == "dukascopy":
        df = download_dukascopy_date_range(pair, start_date, end_date, workers=workers)
    else:
        raise ValueError(f"Unknown source: {source}")

    _write_parquet_atomic(df, out_path)
    elapsed = time.monotonic() - t0
    print(f"[ok] {pair.symbol} {year} ({source}): {len(df):,} bars -> {out_path} ({elapsed:.1f}s)")
    return out_path


def download_years_hf_batch(
    pair: PairConfig,
    years: list[int],
    *,
    output_root: Path = DATA_RAW_DIR,
    workers: int = 8,
    force: bool = False,
) -> list[Path]:
    """Download multiple years from HF mirror, fetching each needed monthly Parquet once."""
    needed_years = [
        y for y in years if force or not (output_root / pair.symbol / f"{y}.parquet").exists()
    ]
    if not needed_years:
        for y in years:
            print(f"[skip] {pair.symbol} {y} already exists")
        return [output_root / pair.symbol / f"{y}.parquet" for y in years]

    t0 = time.monotonic()
    month_set: set[tuple[int, int]] = set()
    for y in needed_years:
        month_set.update(_months_covering_utc_range(dt.date(y, 1, 1), dt.date(y, 12, 31)))

    months_sorted = sorted(month_set)
    month_frames: dict[tuple[int, int], pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(fetch_hf_month_candles, pair, y, m): (y, m) for y, m in months_sorted
        }
        for future in as_completed(futures):
            ym = futures[future]
            month_frames[ym] = future.result()

    non_empty = [month_frames[ym] for ym in months_sorted if not month_frames[ym].empty]
    if non_empty:
        all_df = pd.concat(non_empty, ignore_index=True)
        all_df = all_df.sort_values("open_time", kind="mergesort").reset_index(drop=True)
    else:
        all_df = _empty_raw_df()

    paths: list[Path] = []
    for y in needed_years:
        t_start = pd.Timestamp(y, 1, 1, tz="UTC")
        t_end = pd.Timestamp(y, 12, 31, 23, 59, 59, tz="UTC")
        mask_y = (all_df["open_time"] >= t_start) & (all_df["open_time"] <= t_end)
        df_y = all_df.loc[mask_y].reset_index(drop=True)
        out_path = output_root / pair.symbol / f"{y}.parquet"
        _write_parquet_atomic(df_y, out_path)
        paths.append(out_path)
        print(f"[ok] {pair.symbol} {y} (hf): {len(df_y):,} bars -> {out_path}")

    elapsed = time.monotonic() - t0
    print(f"[done] {pair.symbol}: fetched {len(months_sorted)} monthly files in {elapsed:.1f}s")
    return [output_root / pair.symbol / f"{y}.parquet" for y in years]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Dukascopy 1-minute bid candles.")
    parser.add_argument(
        "--source",
        choices=["hf", "dukascopy"],
        default="hf",
        help="Data source: 'hf' (loppy03/fx-ticks-dukascopy mirror) or 'dukascopy' (direct .bi5).",
    )
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=list(PAIRS.keys()),
        choices=list(PAIRS.keys()),
        help="Currency pairs to download.",
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=list(ALL_YEARS),
        help="Full UTC calendar years to download (ignored if --start-date/--end-date are set).",
    )
    parser.add_argument("--start-date", type=dt.date.fromisoformat, default=None)
    parser.add_argument("--end-date", type=dt.date.fromisoformat, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output root directory. Required when using --start-date/--end-date "
            "so partial downloads cannot poison canonical data/raw/{PAIR}/{YYYY}.parquet."
        ),
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="Re-download existing yearly files.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if (args.start_date is None) != (args.end_date is None):
        raise SystemExit("Both --start-date and --end-date must be specified together.")

    if args.start_date is not None:
        if args.output_dir is None:
            raise SystemExit(
                "--output-dir is required with --start-date/--end-date to protect "
                "canonical yearly cache files in data/raw/."
            )
        if args.output_dir.resolve() == DATA_RAW_DIR.resolve():
            raise SystemExit(
                "--output-dir for partial date ranges must not point to canonical data/raw/."
            )
        for symbol in args.pairs:
            pair = PAIRS[symbol]
            if args.source == "hf":
                df = download_hf_date_range(
                    pair, args.start_date, args.end_date, workers=args.workers
                )
            else:
                df = download_dukascopy_date_range(
                    pair, args.start_date, args.end_date, workers=args.workers
                )
            fname = f"{symbol}_{args.start_date.isoformat()}_{args.end_date.isoformat()}.parquet"
            out_path = args.output_dir / fname
            _write_parquet_atomic(df, out_path)
            print(f"[ok] {symbol} partial range ({args.source}): {len(df):,} bars -> {out_path}")
        return

    output_root = args.output_dir if args.output_dir is not None else DATA_RAW_DIR
    for symbol in args.pairs:
        pair = PAIRS[symbol]
        if args.source == "hf":
            download_years_hf_batch(
                pair,
                args.years,
                output_root=output_root,
                workers=args.workers,
                force=args.force,
            )
        else:
            for year in args.years:
                download_year(
                    pair,
                    year,
                    source="dukascopy",
                    output_root=output_root,
                    workers=args.workers,
                    force=args.force,
                )


if __name__ == "__main__":
    main()
