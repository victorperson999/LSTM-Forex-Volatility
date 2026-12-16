from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = REPO_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"

# Months in feed URLs are 0-indexed (00 = January), timestamps are UTC.
DUKASCOPY_BASE_URL = "https://datafeed.dukascopy.com/datafeed"
DUKASCOPY_CANDLE_FILE = "BID_candles_min_1.bi5"


@dataclass(frozen=True)
class PairConfig:
    symbol: str
    display_name: str
    point_scale: float  # divides raw integer .bi5 prices


PAIRS: dict[str, PairConfig] = {
    "EURUSD": PairConfig(symbol="EURUSD", display_name="EUR/USD", point_scale=100_000.0),
    "USDCAD": PairConfig(symbol="USDCAD", display_name="USD/CAD", point_scale=100_000.0),
    "USDJPY": PairConfig(symbol="USDJPY", display_name="USD/JPY", point_scale=1_000.0),
}

# Inclusive years
TRAIN_START_YEAR = 2016
TRAIN_END_YEAR = 2023
VAL_YEAR = 2024
TEST_YEAR = 2025
ALL_YEARS = tuple(range(TRAIN_START_YEAR, TEST_YEAR + 1))

# In trading hours: 1 day, 1 five-day week, 21 trading days
HAR_LAGS = (24, 120, 504)
MAX_HAR_LAG = max(HAR_LAGS)

# Order matches the model's input columns
SCALED_FEATURE_COLS = (
    "y",
    "y_bar_24",
    "y_bar_120",
    "y_bar_504",
    "ret_1h",
)
CYCLICAL_FEATURE_COLS = (
    "hour_sin",
    "hour_cos",
)
FEATURE_COLS = SCALED_FEATURE_COLS + CYCLICAL_FEATURE_COLS
TARGET_COL = "y"

SEARCH_SPACE = {
    "seq_len": [12, 24, 48, 120],
    "hidden_size": [16, 32, 64],
    "num_layers": [1, 2],
    "dropout": [0.0, 0.1, 0.3],
    "lr": [1e-4, 3e-4, 1e-3],
}
MAX_SEQ_LEN = max(SEARCH_SPACE["seq_len"])  # 120

# y_bar_504 is first non-NaN at row 503; from this target on, every window is NaN-free
MIN_LOCKED_TARGET_IDX = (MAX_HAR_LAG - 1) + MAX_SEQ_LEN  # 623

DEFAULT_BATCH_SIZE = 256
DEFAULT_MAX_EPOCHS = 50
DEFAULT_EARLY_STOP_PATIENCE = 5
DEFAULT_GRAD_CLIP_NORM = 1.0
DEFAULT_NUM_SEARCH_TRIALS = 20
DEFAULT_SEARCH_SEED = 413
DEFAULT_FINAL_SEEDS = (0, 1, 2, 3, 4)
