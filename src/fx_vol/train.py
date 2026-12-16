"""Training, hyperparameter search, HAR-D baseline, and 5-seed evaluation CLI."""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from fx_vol.config import (
    DATA_PROCESSED_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EARLY_STOP_PATIENCE,
    DEFAULT_FINAL_SEEDS,
    DEFAULT_GRAD_CLIP_NORM,
    DEFAULT_MAX_EPOCHS,
    DEFAULT_NUM_SEARCH_TRIALS,
    DEFAULT_SEARCH_SEED,
    PAIRS,
    RESULTS_DIR,
    SEARCH_SPACE,
)
from fx_vol.data.dataset import PreparedPairData, VolatilityWindowDataset, load_prepared_pair
from fx_vol.metrics import evaluate_predictions
from fx_vol.models.har import HARDModel
from fx_vol.models.lstm import VolatilityLSTM, count_parameters


@dataclass(frozen=True)
class LSTMConfig:
    seq_len: int = 48
    hidden_size: int = 32
    num_layers: int = 1
    dropout: float = 0.1
    lr: float = 1e-3
    batch_size: int = DEFAULT_BATCH_SIZE
    max_epochs: int = DEFAULT_MAX_EPOCHS
    patience: int = DEFAULT_EARLY_STOP_PATIENCE
    grad_clip_norm: float = DEFAULT_GRAD_CLIP_NORM


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_arg: str = "auto") -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sample_search_configs(
    num_trials: int = DEFAULT_NUM_SEARCH_TRIALS,
    seed: int = DEFAULT_SEARCH_SEED,
) -> list[LSTMConfig]:
    """Sample unique hyperparameter configs without replacement from Table 1 SEARCH_SPACE."""
    all_combos = list(
        itertools.product(
            SEARCH_SPACE["seq_len"],
            SEARCH_SPACE["hidden_size"],
            SEARCH_SPACE["num_layers"],
            SEARCH_SPACE["dropout"],
            SEARCH_SPACE["lr"],
        )
    )
    if num_trials < 1:
        raise ValueError(f"num_trials must be >= 1, got {num_trials}.")
    if num_trials > len(all_combos):
        raise ValueError(f"Requested {num_trials} unique configs, but space has {len(all_combos)}.")
    rng = random.Random(seed)
    chosen = rng.sample(all_combos, k=num_trials)
    return [
        LSTMConfig(
            seq_len=int(seq_len),
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            dropout=float(dropout),
            lr=float(lr),
        )
        for seq_len, hidden_size, num_layers, dropout, lr in chosen
    ]


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    *,
    target_mean: float,
    target_std: float,
) -> np.ndarray:
    """Predict next-hour log RV on original (unstandardized) scale."""
    model.eval()
    preds: list[np.ndarray] = []
    for x_batch, _ in loader:
        x_batch = x_batch.to(device)
        out = model(x_batch).detach().cpu().numpy().astype(np.float64)
        preds.append(out * target_std + target_mean)
    return np.concatenate(preds, axis=0)


def train_single_lstm(
    data: PreparedPairData,
    cfg: LSTMConfig,
    *,
    seed: int = 0,
    device: torch.device | None = None,
    eval_test: bool = False,
    verbose: bool = True,
    return_val_preds: bool = False,
    return_train_preds: bool = False,
) -> dict[str, Any]:
    """Train one compact LSTM on chronological train/val split with early stopping.

    Restores `copy.deepcopy(model.state_dict())` from the best validation-MSE epoch.
    Test set is NEVER touched unless `eval_test=True`. With `return_val_preds=True` or
    `return_train_preds=True`, best-epoch unshuffled eval predictions are returned under
    `_val_preds` / `_train_preds` (pop before saving to JSON).
    """
    t0 = time.monotonic()
    set_seed(seed)
    dev = device if device is not None else get_device("auto")

    train_ds = VolatilityWindowDataset(
        data.x_std, data.y_std, data.train_end_indices, seq_len=cfg.seq_len
    )
    val_ds = VolatilityWindowDataset(
        data.x_std, data.y_std, data.val_end_indices, seq_len=cfg.seq_len
    )

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        generator=gen,
    )
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0)

    y_val_true = data.y_raw[data.val_end_indices + 1]

    model = VolatilityLSTM(
        input_size=data.x_std.shape[1],
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    ).to(dev)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    criterion = nn.MSELoss()

    best_val_mse = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        running_loss_sum = 0.0
        n_seen = 0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(dev)
            y_batch = y_batch.to(dev)
            optimizer.zero_grad(set_to_none=True)
            preds = model(x_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
            optimizer.step()
            bs = int(y_batch.shape[0])
            running_loss_sum += float(loss.item()) * bs
            n_seen += bs

        train_mse_std = running_loss_sum / max(n_seen, 1)
        train_mse_raw = train_mse_std * (data.target_std**2)

        val_preds = predict_loader(
            model, val_loader, dev, target_mean=data.target_mean, target_std=data.target_std
        )
        val_metrics = evaluate_predictions(y_val_true, val_preds)
        val_mse = val_metrics["mse"]

        history.append(
            {
                "epoch": epoch,
                "train_mse_std": float(train_mse_std),
                "train_mse": float(train_mse_raw),
                "val_mse": float(val_mse),
                "val_qlike": float(val_metrics["qlike"]),
            }
        )

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                break

    if best_state is None:
        raise RuntimeError("Training completed without recording a valid best state.")
    model.load_state_dict(best_state)

    best_val_preds = predict_loader(
        model, val_loader, dev, target_mean=data.target_mean, target_std=data.target_std
    )
    final_val_metrics = evaluate_predictions(y_val_true, best_val_preds)

    result: dict[str, Any] = {
        "symbol": data.symbol,
        "seed": seed,
        "config": asdict(cfg),
        "param_count": count_parameters(model),
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "val_metrics": final_val_metrics,
        "history": history,
    }
    if return_val_preds:
        result["_val_preds"] = best_val_preds

    if return_train_preds:
        train_eval_loader = DataLoader(train_ds, batch_size=512, shuffle=False, num_workers=0)
        result["_train_preds"] = predict_loader(
            model,
            train_eval_loader,
            dev,
            target_mean=data.target_mean,
            target_std=data.target_std,
        )

    if eval_test:
        test_ds = VolatilityWindowDataset(
            data.x_std, data.y_std, data.test_end_indices, seq_len=cfg.seq_len
        )
        test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)
        y_test_true = data.y_raw[data.test_end_indices + 1]
        test_preds = predict_loader(
            model, test_loader, dev, target_mean=data.target_mean, target_std=data.target_std
        )
        result["test_metrics"] = evaluate_predictions(y_test_true, test_preds)
        result["_test_preds"] = test_preds

    if verbose:
        test_str = ""
        if eval_test:
            tm = result["test_metrics"]
            test_str = f" | test_mse={tm['mse']:.5f} test_qlike={tm['qlike']:.5f}"
        print(
            f"[{data.symbol} seed={seed} N={cfg.seq_len} h={cfg.hidden_size} "
            f"L={cfg.num_layers} drop={cfg.dropout} lr={cfg.lr}] "
            f"best_ep={best_epoch}/{len(history)} "
            f"val_mse={final_val_metrics['mse']:.5f} val_qlike={final_val_metrics['qlike']:.5f}"
            f"{test_str} ({result['elapsed_sec']:.1f}s)",
            flush=True,
        )

    return result


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_har_baseline(
    symbol: str,
    *,
    processed_root: Path = DATA_PROCESSED_DIR,
    results_root: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Fit hourly HAR-D OLS on locked train targets and evaluate on train/val/test."""
    data = load_prepared_pair(symbol, processed_root=processed_root)
    model = HARDModel().fit(data.df, data.train_end_indices)

    out: dict[str, Any] = {
        "symbol": symbol,
        "model": "HAR-D",
        "num_parameters": len(model.feature_names_),
        "coefficients": model.coefficients_dict(),
    }
    for split_name, indices in (
        ("train", data.train_end_indices),
        ("val", data.val_end_indices),
        ("test", data.test_end_indices),
    ):
        y_true = data.y_raw[indices + 1]
        y_pred = model.predict(data.df, indices)
        out[f"{split_name}_metrics"] = evaluate_predictions(y_true, y_pred)
        if split_name == "test":
            preds_df = pd.DataFrame(
                {
                    "target_hour": data.df["target_hour"].iloc[indices].to_numpy(),
                    "target_tau": data.df["target_tau"].iloc[indices].to_numpy(dtype=np.int64),
                    "y_true": y_true,
                    "y_pred": y_pred,
                }
            )
            preds_path = results_root / "har" / f"{symbol}_test_preds.parquet"
            preds_path.parent.mkdir(parents=True, exist_ok=True)
            preds_df.to_parquet(preds_path, index=False, engine="pyarrow")

    out_path = results_root / "har" / f"{symbol}_har.json"
    _write_json_atomic(out, out_path)
    vm = out["val_metrics"]
    tm = out["test_metrics"]
    print(
        f"[HAR-D {symbol}] val_mse={vm['mse']:.5f} val_qlike={vm['qlike']:.5f} | "
        f"test_mse={tm['mse']:.5f} test_qlike={tm['qlike']:.5f} (n_test={tm['n']:,})",
        flush=True,
    )
    return out


def run_search(
    symbol: str,
    *,
    num_trials: int = DEFAULT_NUM_SEARCH_TRIALS,
    search_seed: int = DEFAULT_SEARCH_SEED,
    processed_root: Path = DATA_PROCESSED_DIR,
    results_root: Path = RESULTS_DIR,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run train/val-only random search of unique configs with incremental JSON resume."""
    data = load_prepared_pair(symbol, processed_root=processed_root)
    configs = sample_search_configs(num_trials=num_trials, seed=search_seed)
    search_dir = results_root / "search" / symbol
    search_dir.mkdir(parents=True, exist_ok=True)

    trial_results: list[dict[str, Any]] = []
    for trial_idx, cfg in enumerate(configs):
        trial_path = search_dir / f"trial_{trial_idx:02d}.json"
        if trial_path.exists():
            saved = json.loads(trial_path.read_text(encoding="utf-8"))
            if saved.get("config") == asdict(cfg):
                print(
                    f"[resume] {symbol} trial {trial_idx:02d}: "
                    f"val_mse={saved['val_metrics']['mse']:.5f}",
                    flush=True,
                )
                trial_results.append(saved)
                continue

        res = train_single_lstm(
            data,
            cfg,
            seed=search_seed + trial_idx,
            device=device,
            eval_test=False,
            verbose=True,
        )
        res["trial_idx"] = trial_idx
        _write_json_atomic(res, trial_path)
        trial_results.append(res)

    ranked = sorted(trial_results, key=lambda r: r["val_metrics"]["mse"])
    summary = {
        "symbol": symbol,
        "search_seed": search_seed,
        "num_trials": num_trials,
        "best_trial_idx": ranked[0]["trial_idx"],
        "best_config": ranked[0]["config"],
        "best_val_metrics": ranked[0]["val_metrics"],
        "best_param_count": ranked[0]["param_count"],
        "ranking": [
            {
                "trial_idx": r["trial_idx"],
                "config": r["config"],
                "best_epoch": r["best_epoch"],
                "val_mse": r["val_metrics"]["mse"],
                "val_qlike": r["val_metrics"]["qlike"],
                "total_params": r["param_count"]["total"],
            }
            for r in ranked
        ],
    }
    _write_json_atomic(summary, search_dir / "summary.json")
    print(
        f"[SEARCH BEST {symbol}] trial={ranked[0]['trial_idx']:02d} "
        f"val_mse={ranked[0]['val_metrics']['mse']:.5f} "
        f"val_qlike={ranked[0]['val_metrics']['qlike']:.5f} "
        f"cfg={ranked[0]['config']}",
        flush=True,
    )
    return summary


def run_eval_seeds(
    symbol: str,
    *,
    seeds: tuple[int, ...] = DEFAULT_FINAL_SEEDS,
    processed_root: Path = DATA_PROCESSED_DIR,
    results_root: Path = RESULTS_DIR,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Retrain the best validation config with multiple random seeds and evaluate on test."""
    summary_path = results_root / "search" / symbol / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Run search first; missing {summary_path}")
    search_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cfg = LSTMConfig(**search_summary["best_config"])

    data = load_prepared_pair(symbol, processed_root=processed_root)
    final_dir = results_root / "final" / symbol
    final_dir.mkdir(parents=True, exist_ok=True)

    seed_results: list[dict[str, Any]] = []
    for seed in seeds:
        seed_path = final_dir / f"seed_{seed}.json"
        preds_path = final_dir / f"seed_{seed}_test_preds.parquet"
        if seed_path.exists() and preds_path.exists():
            saved = json.loads(seed_path.read_text(encoding="utf-8"))
            if saved.get("config") == asdict(cfg):
                print(
                    f"[resume] {symbol} final seed={seed}: "
                    f"test_mse={saved['test_metrics']['mse']:.5f} "
                    f"test_qlike={saved['test_metrics']['qlike']:.5f}",
                    flush=True,
                )
                seed_results.append(saved)
                continue

        res = train_single_lstm(data, cfg, seed=seed, device=device, eval_test=True, verbose=True)
        test_preds = res.pop("_test_preds")
        preds_df = pd.DataFrame(
            {
                "target_hour": data.df["target_hour"].iloc[data.test_end_indices].to_numpy(),
                "target_tau": data.df["target_tau"]
                .iloc[data.test_end_indices]
                .to_numpy(dtype=np.int64),
                "y_true": data.y_raw[data.test_end_indices + 1],
                "y_pred": test_preds,
            }
        )
        preds_df.to_parquet(preds_path, index=False, engine="pyarrow")
        _write_json_atomic(res, seed_path)
        seed_results.append(res)

    def _agg(split_key: str, metric_key: str) -> dict[str, float]:
        vals = np.array([r[split_key][metric_key] for r in seed_results], dtype=np.float64)
        return {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    summary = {
        "symbol": symbol,
        "config": asdict(cfg),
        "param_count": seed_results[0]["param_count"],
        "seeds": list(seeds),
        "val_summary": {
            "mse": _agg("val_metrics", "mse"),
            "qlike": _agg("val_metrics", "qlike"),
            "r2": _agg("val_metrics", "r2"),
        },
        "test_summary": {
            "mse": _agg("test_metrics", "mse"),
            "rmse": _agg("test_metrics", "rmse"),
            "mae": _agg("test_metrics", "mae"),
            "qlike": _agg("test_metrics", "qlike"),
            "r2": _agg("test_metrics", "r2"),
        },
        "per_seed": [
            {
                "seed": r["seed"],
                "best_epoch": r["best_epoch"],
                "val_mse": r["val_metrics"]["mse"],
                "val_qlike": r["val_metrics"]["qlike"],
                "test_mse": r["test_metrics"]["mse"],
                "test_qlike": r["test_metrics"]["qlike"],
                "test_r2": r["test_metrics"]["r2"],
            }
            for r in seed_results
        ],
    }
    _write_json_atomic(summary, final_dir / "summary.json")
    ts = summary["test_summary"]
    print(
        f"[FINAL 5-SEED {symbol}] test_mse={ts['mse']['mean']:.5f} +/- {ts['mse']['std']:.5f} | "
        f"test_qlike={ts['qlike']['mean']:.5f} +/- {ts['qlike']['std']:.5f} | "
        f"test_r2={ts['r2']['mean']:.4f} +/- {ts['r2']['std']:.4f}",
        flush=True,
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train HAR-D and LSTM FX volatility models.")
    parser.add_argument("--processed-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=None, help="torch.set_num_threads value.")

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_har = sub.add_parser("har", help="Fit & evaluate HAR-D OLS baseline.")
    p_har.add_argument("--pairs", nargs="+", default=list(PAIRS.keys()), choices=list(PAIRS.keys()))

    p_search = sub.add_parser("search", help="Run train/val random search for one pair.")
    p_search.add_argument("--pair", required=True, choices=list(PAIRS.keys()))
    p_search.add_argument("--trials", type=int, default=DEFAULT_NUM_SEARCH_TRIALS)
    p_search.add_argument("--search-seed", type=int, default=DEFAULT_SEARCH_SEED)

    p_eval = sub.add_parser("eval-seeds", help="Train 5 seeds of best config and evaluate on test.")
    p_eval.add_argument("--pair", required=True, choices=list(PAIRS.keys()))
    p_eval.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_FINAL_SEEDS))

    p_single = sub.add_parser("single", help="Run a single custom LSTM config (train/val only).")
    p_single.add_argument("--pair", required=True, choices=list(PAIRS.keys()))
    p_single.add_argument("--seq-len", type=int, default=48)
    p_single.add_argument("--hidden-size", type=int, default=32)
    p_single.add_argument("--num-layers", type=int, default=1)
    p_single.add_argument("--dropout", type=float, default=0.1)
    p_single.add_argument("--lr", type=float, default=1e-3)
    p_single.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    p_single.add_argument("--seed", type=int, default=0)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    dev = get_device(args.device)

    if args.cmd == "har":
        for sym in args.pairs:
            run_har_baseline(
                sym, processed_root=args.processed_dir, results_root=args.results_dir
            )
    elif args.cmd == "search":
        run_search(
            args.pair,
            num_trials=args.trials,
            search_seed=args.search_seed,
            processed_root=args.processed_dir,
            results_root=args.results_dir,
            device=dev,
        )
    elif args.cmd == "eval-seeds":
        run_eval_seeds(
            args.pair,
            seeds=tuple(args.seeds),
            processed_root=args.processed_dir,
            results_root=args.results_dir,
            device=dev,
        )
    elif args.cmd == "single":
        data = load_prepared_pair(args.pair, processed_root=args.processed_dir)
        cfg = LSTMConfig(
            seq_len=args.seq_len,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            lr=args.lr,
            max_epochs=args.max_epochs,
        )
        train_single_lstm(data, cfg, seed=args.seed, device=dev, eval_test=False, verbose=True)


if __name__ == "__main__":
    main()
