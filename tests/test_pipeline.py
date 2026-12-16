"""Unit and integration tests for FX realized volatility pipeline."""

from __future__ import annotations

import datetime as dt
import json
import lzma
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from fx_vol.ablation import make_no_har_data, make_residual_data
from fx_vol.ablation_b import compute_bias_shifts_from_residuals, run_pair_ablation_b
from fx_vol.ablation_c import compute_ablation_c, diebold_mariano_masked, plot_ablation_c
from fx_vol.analysis import diebold_mariano
from fx_vol.config import MIN_LOCKED_TARGET_IDX, SEARCH_SPACE
from fx_vol.data.dataset import (
    VolatilityWindowDataset,
    get_locked_split_indices,
    load_prepared_pair,
)
from fx_vol.data.download import (
    RECORD_STRUCT,
    build_dukascopy_url,
    loppy_index_to_true_utc,
    parse_bi5_candles,
)
from fx_vol.data.preprocess import (
    aggregate_minutes_to_hourly,
    fit_train_scaler,
    preprocess_pair,
)
from fx_vol.metrics import evaluate_predictions, mse_log_rv, qlike
from fx_vol.models.har import HARDModel
from fx_vol.models.lstm import VolatilityLSTM, count_parameters
from fx_vol.train import LSTMConfig, sample_search_configs, train_single_lstm


def _make_synthetic_minutes(
    start_utc: str,
    n_hours: int,
    *,
    seed: int = 42,
    base_price: float = 1.1000,
) -> pd.DataFrame:
    """Generate synthetic 1-minute bid candles spanning n_hours + 1 leading minute."""
    rng = np.random.default_rng(seed)
    n_mins = n_hours * 60 + 1  # Leading minute at start_utc - 1 min enables 60 returns in hour 0
    first_ts = pd.Timestamp(start_utc, tz="UTC") - pd.Timedelta(minutes=1)
    open_times = pd.date_range(first_ts, periods=n_mins, freq="1min", tz="UTC").as_unit("s")

    # Small random walk with slight volatility clustering
    log_rets = rng.normal(0.0, 2e-4, size=n_mins)
    closes = base_price * np.exp(np.cumsum(log_rets))
    opens = np.concatenate([[base_price], closes[:-1]])
    highs = np.maximum(opens, closes) + np.abs(rng.normal(0.0, 5e-5, size=n_mins))
    lows = np.minimum(opens, closes) - np.abs(rng.normal(0.0, 5e-5, size=n_mins))
    lows = np.maximum(lows, 1e-4)
    volumes = rng.integers(1, 100, size=n_mins).astype(np.float64)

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


def test_dukascopy_url_zero_indexed_month() -> None:
    url = build_dukascopy_url("EURUSD", dt.date(2024, 5, 2))
    assert url.endswith("/EURUSD/2024/04/02/BID_candles_min_1.bi5")


def test_parse_bi5_candles_oclh_order_and_scale() -> None:
    # Pack 2 records in Dukascopy's Open, Close, Low, High order
    raw = b"".join(
        [
            RECORD_STRUCT.pack(0, 110_000, 110_020, 109_990, 110_050, 12.5),
            RECORD_STRUCT.pack(60, 110_020, 110_010, 110_000, 110_030, 8.0),
        ]
    )
    payload = lzma.compress(raw, format=lzma.FORMAT_ALONE)
    df = parse_bi5_candles(payload, dt.date(2024, 1, 5), point_scale=100_000.0)
    assert len(df) == 2
    assert df["open"].iloc[0] == pytest.approx(1.10000)
    assert df["close"].iloc[0] == pytest.approx(1.10020)
    assert df["low"].iloc[0] == pytest.approx(1.09990)
    assert df["high"].iloc[0] == pytest.approx(1.10050)
    assert df["open_time"].iloc[1] == pd.Timestamp("2024-01-05 00:01:00+00:00")

    # Empty payload returns empty frame without error
    assert parse_bi5_candles(b"", dt.date(2024, 1, 6), point_scale=100_000.0).empty

    # Corrupt byte length raises ValueError
    corrupt = lzma.compress(struct.pack(">III", 1, 2, 3), format=lzma.FORMAT_ALONE)
    with pytest.raises(ValueError, match="multiple of 24"):
        parse_bi5_candles(corrupt, dt.date(2024, 1, 5), point_scale=100_000.0)


def test_loppy_index_to_true_utc_handles_eu_dst() -> None:
    idx = pd.DatetimeIndex(
        [
            "2024-01-05 08:30:00+00:00",  # winter -> +5h = 13:30 UTC
            "2024-03-12 07:30:00+00:00",  # after US DST, before EU DST -> +5h = 12:30 UTC
            "2024-04-05 08:30:00+00:00",  # after EU DST -> +4h = 12:30 UTC
            "2024-11-01 07:30:00+00:00",  # after EU DST end -> +5h = 12:30 UTC
        ]
    )
    utc = loppy_index_to_true_utc(idx)
    expected = pd.DatetimeIndex(
        [
            "2024-01-05 13:30:00+00:00",
            "2024-03-12 12:30:00+00:00",
            "2024-04-05 12:30:00+00:00",
            "2024-11-01 12:30:00+00:00",
        ]
    ).as_unit("s")
    assert list(utc) == list(expected)


def test_preprocess_filters_incomplete_zero_rv_and_conflicts() -> None:
    raw = _make_synthetic_minutes("2024-01-02 00:00:00", n_hours=4, seed=7)
    # Hour 0: valid (60 returns)
    # Hour 1: drop 1 minute -> only 58 valid 1-min returns (missing minute breaks 2 returns)
    raw = raw[raw["open_time"] != pd.Timestamp("2024-01-02 01:30:00+00:00")].reset_index(drop=True)
    # Hour 2: make all closes constant (including prior 01:59) -> RV == 0
    h2_mask = (raw["open_time"] >= pd.Timestamp("2024-01-02 01:59:00+00:00")) & (
        raw["open_time"] <= pd.Timestamp("2024-01-02 02:59:00+00:00")
    )
    raw.loc[h2_mask, ["open", "high", "low", "close"]] = 1.12345

    # Add an exact duplicate row (should be silently deduplicated and counted)
    raw = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)

    hourly, diag = aggregate_minutes_to_hourly(raw)
    assert diag["dropped_exact_duplicates"] == 1
    assert diag["dropped_incomplete_hours"] == 1
    assert diag["dropped_zero_rv_hours"] == 1
    assert diag["retained_hours"] == 2  # Hours 0 and 3
    assert list(hourly["hour_start"]) == [
        pd.Timestamp("2024-01-02 00:00:00+00:00"),
        pd.Timestamp("2024-01-02 03:00:00+00:00"),
    ]
    # Final row has no target_hour / split, and direct in-memory split lookup works with pd.NA
    assert pd.isna(hourly["target_hour"].iloc[-1])
    assert pd.isna(hourly["split"].iloc[-1])
    assert list(get_locked_split_indices(hourly, "val", min_target_idx=1)) == [0]

    # Exact RV = sqrt(rv_sq) and y = log(rv) math verification on hour 0
    assert hourly["rv"].iloc[0] == pytest.approx(np.sqrt(hourly["rv_sq"].iloc[0]), rel=1e-12)
    assert hourly["y"].iloc[0] == pytest.approx(np.log(hourly["rv"].iloc[0]), rel=1e-12)

    # Empty DataFrame after validation must not crash
    empty_raw = raw.iloc[0:0].copy()
    empty_hourly, empty_diag = aggregate_minutes_to_hourly(empty_raw)
    assert empty_hourly.empty
    assert empty_diag["valid_candle_count"] == 0

    # Conflicting duplicate timestamp must fail loudly
    bad = raw.copy()
    conflict_row = bad.iloc[[10]].copy()
    conflict_row["close"] = conflict_row["close"] + 0.001
    conflict_row["high"] = conflict_row["high"] + 0.002
    bad = pd.concat([bad, conflict_row], ignore_index=True)
    with pytest.raises(ValueError, match="conflicting duplicate"):
        aggregate_minutes_to_hourly(bad)


def test_preprocess_5min_rv_sampling_same_hours_and_exact_rv() -> None:
    raw = _make_synthetic_minutes("2024-01-02 00:00:00", n_hours=3, seed=11)
    # Hour 1 is incomplete, so it must be dropped at every sampling interval
    raw = raw[raw["open_time"] != pd.Timestamp("2024-01-02 01:30:00+00:00")].reset_index(drop=True)

    h1, _ = aggregate_minutes_to_hourly(raw)
    h5, diag5 = aggregate_minutes_to_hourly(raw, rv_sampling_minutes=5)
    assert diag5["rv_sampling_minutes"] == 5
    assert list(h5["hour_start"]) == list(h1["hour_start"])
    np.testing.assert_allclose(h5["ret_1h"], h1["ret_1h"], rtol=1e-12)

    # Independent RV5: log close prices on the clock-aligned 5-minute grid hh:00, hh:05 .. hh+1:00
    close_by_close_time = pd.Series(
        raw["close"].to_numpy(), index=raw["open_time"] + pd.Timedelta(minutes=1)
    )
    for row in h5.itertuples():
        grid = pd.date_range(row.hour_start, periods=13, freq="5min")
        lp = np.log(close_by_close_time.loc[grid].to_numpy())
        assert row.rv_sq == pytest.approx(float(np.sum(np.diff(lp) ** 2)), rel=1e-10)
        assert row.y == pytest.approx(0.5 * np.log(row.rv_sq), rel=1e-12)

    with pytest.raises(ValueError, match="must divide 60"):
        aggregate_minutes_to_hourly(raw, rv_sampling_minutes=7)


def test_metrics_qlike_asymmetry_and_stability() -> None:
    y = np.array([-6.0, -5.5, -7.0])
    assert mse_log_rv(y, y) == pytest.approx(0.0)
    assert qlike(y, y) == pytest.approx(0.0, abs=1e-12)

    # Underestimating volatility by 0.5 in log-RV hurts more than overestimating by 0.5
    ql_under = qlike(y, y - 0.5)
    ql_over = qlike(y, y + 0.5)
    assert ql_under > ql_over > 0.0

    # Matches explicit variance ratio formula
    y_pred = np.array([-6.2, -5.3, -7.1])
    var_t = np.exp(2.0 * y)
    var_p = np.exp(2.0 * y_pred)
    expected_ql = float(np.mean(var_t / var_p - np.log(var_t / var_p) - 1.0))
    assert qlike(y, y_pred) == pytest.approx(expected_ql, rel=1e-10)

    ev = evaluate_predictions(y, y_pred)
    assert ev["n"] == 3
    assert ev["mse"] == pytest.approx(mse_log_rv(y, y_pred))


def test_lstm_shapes_and_exact_parameter_count() -> None:
    model = VolatilityLSTM(input_size=7, hidden_size=32, num_layers=1, dropout=0.1)
    x = torch.randn(16, 48, 7)
    out = model(x)
    assert out.shape == (16,)

    # Exact LSTM parameter count: 4*(H*I + H*H + 2*H) + Linear(H + 1)
    # 4*(32*7 + 32*32 + 64) + 33 = 4*(224 + 1024 + 64) + 33 = 4*1312 + 33 = 5281
    counts = count_parameters(model)
    assert counts["total"] == 5281
    assert counts["trainable"] == 5281


def test_end_to_end_multiyear_alignment_no_leakage_and_smoke_train(tmp_path: Path) -> None:
    # Build synthetic 3-year dataset spanning train (2023), val (2024), test (2025)
    # Train: 700 hours in late 2023; Val: 80 hours in early 2024; Test: 80 hours in early 2025
    df_2023 = _make_synthetic_minutes("2023-11-15 00:00:00", n_hours=700, seed=1)
    df_2024 = _make_synthetic_minutes("2024-01-02 00:00:00", n_hours=80, seed=2)
    df_2025 = _make_synthetic_minutes("2025-01-02 00:00:00", n_hours=80, seed=3)

    raw_dir = tmp_path / "raw" / "EURUSD"
    raw_dir.mkdir(parents=True)
    df_2023.to_parquet(raw_dir / "2023.parquet", index=False)
    df_2024.to_parquet(raw_dir / "2024.parquet", index=False)
    df_2025.to_parquet(raw_dir / "2025.parquet", index=False)

    proc_dir = tmp_path / "processed"
    preprocess_pair(
        "EURUSD",
        raw_root=tmp_path / "raw",
        processed_root=proc_dir,
        years=(2023, 2024, 2025),
    )

    prepared = load_prepared_pair("EURUSD", processed_root=proc_dir)
    assert len(prepared.train_end_indices) > 0
    assert len(prepared.val_end_indices) > 0
    assert len(prepared.test_end_indices) > 0

    # Verify scaler used ONLY <=2023 rows (corrupting 2024/2025 does not alter scaler)
    df_mut = prepared.df.copy()
    df_mut.loc[df_mut["hour_start"].dt.year >= 2024, "y"] = 999.0
    scaler_mut = fit_train_scaler(df_mut)
    assert scaler_mut["y"]["mean"] == pytest.approx(prepared.meta["scaler"]["y"]["mean"])
    assert scaler_mut["y"]["std"] == pytest.approx(prepared.meta["scaler"]["y"]["std"])

    # Verify locked indices start >= MIN_LOCKED_TARGET_IDX - 1 with zero NaNs for all N
    assert int(prepared.train_end_indices.min()) >= MIN_LOCKED_TARGET_IDX - 1
    for seq_len in SEARCH_SPACE["seq_len"]:
        for split_indices in (
            prepared.train_end_indices,
            prepared.val_end_indices,
            prepared.test_end_indices,
        ):
            ds = VolatilityWindowDataset(
                prepared.x_std, prepared.y_std, split_indices, seq_len=seq_len
            )
            x0, y0 = ds[0]
            t0 = int(split_indices[0])
            assert x0.shape == (seq_len, 7)
            assert torch.isfinite(x0).all()
            assert torch.isfinite(y0)
            # Exact window alignment: [t0 - seq_len + 1 .. t0] predicting t0 + 1 (no leakage)
            assert torch.equal(x0, prepared.x_std[t0 - seq_len + 1 : t0 + 1])
            assert torch.equal(y0, prepared.y_std[t0 + 1])

    # Verify HAR-D fits and predicts exact linear function of HAR features + target_tau(t+1)
    syn_df = prepared.df.copy()
    syn_df["target_y"] = (
        -1.5
        + 0.4 * syn_df["y"]
        + 0.3 * syn_df["y_bar_24"]
        + 0.2 * syn_df["y_bar_120"]
        + 0.1 * syn_df["y_bar_504"]
        + 0.05 * syn_df["target_tau"].astype("float64")
    )
    har_exact = HARDModel().fit(syn_df, prepared.train_end_indices)
    syn_preds = har_exact.predict(syn_df, prepared.test_end_indices)
    syn_true = syn_df["target_y"].iloc[prepared.test_end_indices].to_numpy(dtype=np.float64)
    assert np.allclose(syn_preds, syn_true, atol=1e-10)

    har = HARDModel().fit(prepared.df, prepared.train_end_indices)
    har_test_preds = har.predict(prepared.df, prepared.test_end_indices)
    assert har_test_preds.shape == (len(prepared.test_end_indices),)
    assert np.all(np.isfinite(har_test_preds))

    # Verify unique random search configs (no duplicates) and num_trials < 1 guard
    cfgs = sample_search_configs(num_trials=20, seed=413)
    assert len(cfgs) == 20
    assert len(set(cfgs)) == 20
    with pytest.raises(ValueError, match=">= 1"):
        sample_search_configs(num_trials=0)

    # Smoke train 3 epochs and verify best-checkpoint restoration matches history[best_epoch - 1]
    res = train_single_lstm(
        prepared,
        LSTMConfig(seq_len=12, hidden_size=16, num_layers=1, dropout=0.1, lr=1e-3, max_epochs=3),
        seed=0,
        device=torch.device("cpu"),
        eval_test=True,
        verbose=False,
    )
    assert 1 <= res["best_epoch"] <= len(res["history"])
    best_hist_mse = res["history"][res["best_epoch"] - 1]["val_mse"]
    assert res["val_metrics"]["mse"] == pytest.approx(best_hist_mse, rel=1e-7)
    assert np.isfinite(res["test_metrics"]["qlike"])
    assert len(res["_test_preds"]) == len(har_test_preds)
    # Confirm exact same target timestamps between HAR and LSTM
    locked_test = get_locked_split_indices(prepared.df, "test")
    assert np.array_equal(locked_test, prepared.test_end_indices)

    # Ablation A (No-HAR): inputs keep only [y, ret_1h, hour_sin, hour_cos]; targets untouched
    no_har = make_no_har_data(prepared)
    assert no_har.x_std.shape == (prepared.x_std.shape[0], 4)
    assert torch.equal(no_har.x_std, prepared.x_std[:, [0, 4, 5, 6]])
    assert torch.equal(no_har.y_std, prepared.y_std)
    smoke_cfg = LSTMConfig(seq_len=12, hidden_size=8, num_layers=1, dropout=0.0, max_epochs=1)
    res_nh = train_single_lstm(
        no_har, smoke_cfg, seed=0, device=torch.device("cpu"), eval_test=True, verbose=False
    )
    assert res_nh["param_count"]["by_parameter"]["lstm.weight_ih_l0"] == 4 * 8 * 4

    # Ablation A (Residual): target = y - HAR-D (train-only fit); y_hat = HAR-D + residual
    resid, har_next = make_residual_data(prepared)
    all_splits = (prepared.train_end_indices, prepared.val_end_indices, prepared.test_end_indices)
    for split_idx in all_splits:
        tgt = split_idx + 1
        assert np.allclose(har_next[tgt], har.predict(prepared.df, split_idx), atol=1e-12)
        assert np.allclose(resid.y_raw[tgt] + har_next[tgt], prepared.y_raw[tgt], atol=1e-12)
    train_std = resid.y_std[torch.as_tensor(prepared.train_end_indices + 1)].double()
    assert float(train_std.mean()) == pytest.approx(0.0, abs=1e-5)
    assert float(train_std.std(unbiased=False)) == pytest.approx(1.0, abs=1e-5)
    res_r = train_single_lstm(
        resid, smoke_cfg, seed=0, device=torch.device("cpu"), eval_test=True, verbose=False,
        return_val_preds=True,
    )
    # Residual-scale MSE equals final-scale MSE of HAR-D + residual forecast
    val_tgt = prepared.val_end_indices + 1
    final_val = res_r["_val_preds"] + har_next[val_tgt]
    assert res_r["val_metrics"]["mse"] == pytest.approx(
        mse_log_rv(prepared.y_raw[val_tgt], final_val), rel=1e-9
    )

    # return_train_preds=True evaluates restored checkpoint unshuffled on train in raw log-RV units
    res_with_train = train_single_lstm(
        prepared,
        smoke_cfg,
        seed=0,
        device=torch.device("cpu"),
        eval_test=True,
        return_train_preds=True,
        verbose=False,
    )
    res_no_train = train_single_lstm(
        prepared,
        smoke_cfg,
        seed=0,
        device=torch.device("cpu"),
        eval_test=True,
        return_train_preds=False,
        verbose=False,
    )
    y_train_true = prepared.y_raw[prepared.train_end_indices + 1]
    tr_preds = res_with_train["_train_preds"]
    assert tr_preds.shape == (len(prepared.train_end_indices),)
    assert np.all(np.isfinite(tr_preds))
    # Must be unstandardized (near log-RV mean ~ -6.5, not standardized ~0 or all-zeros)
    assert abs(float(np.mean(tr_preds)) - float(np.mean(y_train_true))) < 0.5
    assert mse_log_rv(y_train_true, tr_preds) < 0.1 * mse_log_rv(
        y_train_true, np.zeros_like(y_train_true)
    )
    np.testing.assert_array_equal(res_with_train["_test_preds"], res_no_train["_test_preds"])

    # Verify _train_preds preserves chronological (unshuffled) index alignment via 2-level wave
    step_data = prepared
    n_rows = len(prepared.y_raw)
    step_y = np.where((np.arange(n_rows) // 20) % 2 == 0, -8.0, -4.0).astype(np.float64)
    step_x = torch.zeros_like(prepared.x_std)
    step_x[:, 0] = torch.as_tensor((step_y - step_y.mean()) / step_y.std(), dtype=torch.float32)
    step_prepared = type(prepared)(
        symbol=step_data.symbol,
        df=step_data.df,
        meta=step_data.meta,
        x_std=step_x,
        y_std=torch.as_tensor((step_y - step_y.mean()) / step_y.std(), dtype=torch.float32),
        y_raw=step_y,
        target_mean=float(step_y.mean()),
        target_std=float(step_y.std()),
        train_end_indices=step_data.train_end_indices,
        val_end_indices=step_data.val_end_indices,
        test_end_indices=step_data.test_end_indices,
    )
    res_step = train_single_lstm(
        step_prepared,
        LSTMConfig(seq_len=12, hidden_size=8, num_layers=1, dropout=0.0, lr=5e-2, max_epochs=25),
        seed=0,
        device=torch.device("cpu"),
        eval_test=False,
        return_train_preds=True,
        verbose=False,
    )
    tr_step_y = step_y[step_data.train_end_indices + 1]
    tr_step_p = res_step["_train_preds"]
    low_mask = tr_step_y < -6.0
    high_mask = tr_step_y > -6.0
    assert low_mask.any() and high_mask.any()
    assert float(tr_step_p[high_mask].mean() - tr_step_p[low_mask].mean()) > 1.5

    # End-to-end smoke test of run_pair_ablation_b (2 seeds, exact ensemble shift + guards)
    ab_base = tmp_path / "ab_results"
    ab_out = tmp_path / "ab_out"
    (ab_base / "har").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "target_hour": prepared.df["target_hour"].iloc[prepared.test_end_indices],
            "target_tau": prepared.df["target_tau"].iloc[prepared.test_end_indices],
            "y_true": prepared.y_raw[prepared.test_end_indices + 1],
            "y_pred": har_test_preds,
        }
    ).to_parquet(ab_base / "har" / "EURUSD_test_preds.parquet", index=False)

    (ab_base / "search" / "EURUSD").mkdir(parents=True, exist_ok=True)
    (ab_base / "search" / "EURUSD" / "summary.json").write_text(
        json.dumps({"best_config": smoke_cfg.__dict__}), encoding="utf-8"
    )
    ab_res_root = tmp_path / "ab_res"
    seed_train_preds_full = []
    for s in (0, 1):
        r_full = train_single_lstm(
            prepared,
            smoke_cfg,
            seed=s,
            device=torch.device("cpu"),
            eval_test=True,
            return_train_preds=True,
            verbose=False,
        )
        seed_train_preds_full.append(r_full["_train_preds"])
        fdir = ab_base / "final" / "EURUSD"
        fdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "target_hour": prepared.df["target_hour"].iloc[prepared.test_end_indices],
                "y_true": prepared.y_raw[prepared.test_end_indices + 1],
                "y_pred": r_full["_test_preds"],
            }
        ).to_parquet(fdir / f"seed_{s}_test_preds.parquet", index=False)

        r_res = train_single_lstm(
            resid,
            smoke_cfg,
            seed=s,
            device=torch.device("cpu"),
            eval_test=True,
            verbose=False,
        )
        rdir = ab_res_root / "residual" / "final" / "EURUSD"
        rdir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "target_hour": prepared.df["target_hour"].iloc[prepared.test_end_indices],
                "y_true": prepared.y_raw[prepared.test_end_indices + 1],
                "y_pred": r_res["_test_preds"] + har_next[prepared.test_end_indices + 1],
            }
        ).to_parquet(rdir / f"seed_{s}_test_preds.parquet", index=False)

    rep_b = run_pair_ablation_b(
        "EURUSD",
        seeds=(0, 1),
        processed_root=proc_dir,
        base_results_root=ab_base,
        ablation_root=ab_res_root,
        out_root=ab_out,
        device=torch.device("cpu"),
    )
    expected_ens_factors = compute_bias_shifts_from_residuals(
        y_train_true - np.mean(np.vstack(seed_train_preds_full), axis=0)
    )
    assert rep_b["full"]["ens_factors"]["c_duan"] == pytest.approx(
        expected_ens_factors["c_duan"], rel=1e-12
    )
    assert rep_b["full"]["ens_factors"]["c_gaussian"] < rep_b["full"]["c_gaussian_mean"]

    # Corrupting committed HAR test predictions must fail loudly
    bad_har = pd.read_parquet(ab_base / "har" / "EURUSD_test_preds.parquet")
    bad_har["y_pred"] = bad_har["y_pred"] + 0.1
    bad_har.to_parquet(ab_base / "har" / "EURUSD_test_preds.parquet", index=False)
    with pytest.raises(RuntimeError, match="diverge"):
        run_pair_ablation_b(
            "EURUSD",
            seeds=(0, 1),
            processed_root=proc_dir,
            base_results_root=ab_base,
            ablation_root=ab_res_root,
            out_root=ab_out,
            device=torch.device("cpu"),
        )


def test_ablation_b_bias_shifts_math_and_guards() -> None:
    rng = np.random.default_rng(123)
    # Right-skewed residuals: Duan smearing E[exp(2*eps)] exceeds Gaussian exp(2*mse)
    eps = rng.standard_t(df=5, size=20_000) * 0.25
    eps = eps - eps.mean() + 0.02 * (eps > 0.5)
    stats = compute_bias_shifts_from_residuals(eps)

    expected_mse = float(np.mean(eps**2))
    expected_duan = float(np.mean(np.exp(2.0 * eps)))
    assert stats["train_mse_eval"] == pytest.approx(expected_mse, rel=1e-12)
    assert stats["c_gaussian"] == pytest.approx(np.exp(2.0 * expected_mse), rel=1e-12)
    assert stats["c_duan"] == pytest.approx(expected_duan, rel=1e-12)
    assert stats["c_duan"] > stats["c_gaussian"] > 1.0

    # Shift equivalence: exp(2 * (y_hat + shift)) == c * exp(2 * y_hat)
    y_hat = np.array([-6.5, -5.8, -7.1])
    np.testing.assert_allclose(
        np.exp(2.0 * (y_hat + stats["shift_duan"])),
        stats["c_duan"] * np.exp(2.0 * y_hat),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.exp(2.0 * (y_hat + stats["shift_gaussian"])),
        stats["c_gaussian"] * np.exp(2.0 * y_hat),
        rtol=1e-12,
    )

    with pytest.raises(ValueError, match="non-empty and finite"):
        compute_bias_shifts_from_residuals(np.array([]))
    with pytest.raises(ValueError, match="Overflow"):
        compute_bias_shifts_from_residuals(np.array([0.1, 400.0]))
    with pytest.raises(ValueError, match="Overflow"):
        compute_bias_shifts_from_residuals(np.array([20.0]))


def test_diebold_mariano_masked_preserves_gaps() -> None:
    rng = np.random.default_rng(99)
    la = rng.uniform(0.0, 1.0, size=100)
    lb = rng.uniform(0.0, 1.0, size=100)
    all_mask = np.ones(100, dtype=bool)
    dm_full = diebold_mariano(la, lb, max_lag=12)
    dm_masked = diebold_mariano_masked(la, lb, all_mask, max_lag=12)
    assert dm_masked["z_stat"] == pytest.approx(dm_full["z_stat"], rel=1e-12)
    assert dm_masked["p_value"] == pytest.approx(dm_full["p_value"], rel=1e-12)

    # Short series (len <= max_lag) matches analysis.diebold_mariano, and constant diff -> p=0
    short_la = la[:10]
    short_lb = lb[:10]
    dm_short_ref = diebold_mariano(short_la, short_lb, max_lag=24)
    dm_short_m = diebold_mariano_masked(short_la, short_lb, np.ones(10, dtype=bool), max_lag=24)
    assert dm_short_m["z_stat"] == pytest.approx(dm_short_ref["z_stat"], rel=1e-12)
    assert dm_short_m["p_value"] == pytest.approx(dm_short_ref["p_value"], rel=1e-12)

    dm_const = diebold_mariano_masked(
        np.full(10, 0.25), np.zeros(10), np.ones(10, dtype=bool), max_lag=24
    )
    assert dm_const["mean_diff"] == pytest.approx(0.25)
    assert dm_const["p_value"] == pytest.approx(0.0, abs=1e-12)

    # Sparse mask with spacing > max_lag must yield zero lag-k autocovariance (pure lag-0 SE)
    sparse_mask = np.zeros(200, dtype=bool)
    sparse_mask[::30] = True
    d = np.zeros(200)
    d[sparse_mask] = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    dm_sparse = diebold_mariano_masked(d, np.zeros(200), sparse_mask, max_lag=24)
    n_s = int(sparse_mask.sum())
    expected_se = float(np.sqrt(np.sum((d[sparse_mask] - d[sparse_mask].mean()) ** 2) / (n_s**2)))
    expected_z = float(d[sparse_mask].mean()) / expected_se
    assert dm_sparse["z_stat"] == pytest.approx(expected_z, rel=1e-12)


def test_ablation_c_fresh_clone_fallback_and_alignment_guard(tmp_path: Path) -> None:
    # Build minimal synthetic results tree without processed_root (fresh-clone mode)
    base_res = tmp_path / "results"
    ab_res = tmp_path / "results_ablation"
    hours = pd.date_range("2025-01-02 00:00:00", periods=120, freq="1h", tz="UTC")
    rng = np.random.default_rng(7)

    for sym in ("EURUSD", "USDCAD", "USDJPY"):
        y_true = -6.0 + rng.normal(0.0, 0.3, size=len(hours))
        har_pred = y_true + rng.normal(0.0, 0.25, size=len(hours))
        full_pred = y_true + rng.normal(0.0, 0.23, size=len(hours))
        res_pred = y_true + rng.normal(0.0, 0.21, size=len(hours))

        (base_res / "har").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "target_hour": hours,
                "target_tau": hours.hour,
                "y_true": y_true,
                "y_pred": har_pred,
            }
        ).to_parquet(base_res / "har" / f"{sym}_test_preds.parquet", index=False)

        for root_dir, pred in (
            (base_res / "final" / sym, full_pred),
            (ab_res / "residual" / "final" / sym, res_pred),
        ):
            root_dir.mkdir(parents=True, exist_ok=True)
            (root_dir / "summary.json").write_text('{"seeds": [0]}\n', encoding="utf-8")
            pd.DataFrame(
                {"target_hour": hours, "y_true": y_true, "y_pred": pred}
            ).to_parquet(root_dir / "seed_0_test_preds.parquet", index=False)

    out_dir = tmp_path / "out_c"
    report = compute_ablation_c(
        base_results_root=base_res,
        ablation_root=ab_res,
        processed_root=tmp_path / "nonexistent_processed",
        out_root=out_dir,
    )
    assert (out_dir / "summary.json").exists()
    assert report["EURUSD"]["by_prior_return"] is None
    assert len(report["EURUSD"]["by_session"]) == 5
    assert len(report["EURUSD"]["by_regime"]) == 3

    fig_path = plot_ablation_c(report, out_path=tmp_path / "ablation_c.png")
    assert fig_path.exists() and fig_path.stat().st_size > 1000

    # Timestamp misalignment must raise loudly
    bad_df = pd.read_parquet(ab_res / "residual" / "final" / "EURUSD" / "seed_0_test_preds.parquet")
    bad_df["target_hour"] = bad_df["target_hour"] + pd.Timedelta(hours=1)
    bad_df.to_parquet(
        ab_res / "residual" / "final" / "EURUSD" / "seed_0_test_preds.parquet", index=False
    )
    with pytest.raises(ValueError, match="timestamp mismatch"):
        compute_ablation_c(
            base_results_root=base_res,
            ablation_root=ab_res,
            processed_root=tmp_path / "nonexistent_processed",
            out_root=out_dir,
        )
