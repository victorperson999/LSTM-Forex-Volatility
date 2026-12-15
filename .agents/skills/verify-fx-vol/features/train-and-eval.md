# Train and evaluate models

Training fits the hourly HAR-D OLS baseline or compact LSTM models on locked timestamps and writes
JSON metrics, epoch curves, and test-set Parquet predictions.

## Sub-features

- `train-har` fits HAR-D OLS and writes `har/{PAIR}_har.json` and `har/{PAIR}_test_preds.parquet`.
- `train-single` trains one LSTM configuration on train/val only without touching the test set.
- `train-search` runs unique random-search configs on train/val only with incremental JSON resume.
- `train-eval-seeds` retrains the best validation config across random seeds and scores 2025 test.

## How to get to it (user POV)

- Run `uv run python -m fx_vol.train --results-dir <DIR> <har|single|search|eval-seeds> ...`.

## Driving it with CLI

Preconditions:

- `doctor.py` exits `0`.
- `data/processed/EURUSD_hourly.parquet` and `EURUSD_meta.json` exist locally.

- **HAR-D baseline (`train-har`).** Run
  `uv run python -m fx_vol.train --results-dir <scratch>/<run-id>/results har --pairs EURUSD`.
  Exit code `0`, stdout prints `[HAR-D EURUSD] val_mse=... test_mse=...`, and both
  `har/EURUSD_har.json` and `har/EURUSD_test_preds.parquet` are written inside `<scratch>`.
- **Single LSTM smoke (`train-single`).** Run
  `uv run python -m fx_vol.train --threads 4 --results-dir <scratch>/<run-id>/results single --pair EURUSD --seq-len 12 --hidden-size 16 --num-layers 1 --max-epochs 2 --seed 0`.
  Exit code `0` and stdout prints finite `val_mse` and `val_qlike` with no `test_mse`.
- **Side-effect proof.** Recompute MSE and QLIKE directly from
  `<scratch>/<run-id>/results/har/EURUSD_test_preds.parquet` and confirm agreement with
  `har/EURUSD_har.json` within `1e-12` and exact timestamp match against `data/processed/`. Copy
  JSON and verification log to `<evidence>/train_eval_proof.txt`.

## Gotchas

- Omitting `--results-dir` writes into committed `results/` and can overwrite main paper outputs.
- `eval-seeds` requires `<results-dir>/search/{PAIR}/summary.json` to exist first.
- `single` and `search` intentionally never evaluate the 2025 test set to prevent test peeking.
