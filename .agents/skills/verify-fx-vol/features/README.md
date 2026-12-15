# `fx-vol` verification map

This directory is the maintained source for verifying user-facing CLI workflows of `fx-vol`. Read
this index before driving the pipeline, then follow the matching feature file.

## Baseline preconditions

- Run `uv sync --extra dev` once so `.venv` has all dependencies installed.
- Run `uv run python .agents/skills/verify-fx-vol/scripts/doctor.py` and require exit code `0`.
- Create a unique disposable scratch directory `<scratch>/<run-id>/` and a separate durable
  evidence directory `<os-temp>/verify-fx-vol-evidence/<run-id>/`.
- Never write verification outputs into canonical `data/raw/`, `data/processed/`, or committed
  `results/`.

## Driving conventions

- Treat every CLI command and flag as literal.
- Pass explicit `--output-dir`, `--processed-dir`, or `--results-dir` pointing into
  `<scratch>/<run-id>/`.
- Read back written Parquet/JSON/PNG files independently after each command to verify side effects.
- Clean up `<scratch>/<run-id>/` after copying proof artifacts to the evidence directory.

## Proof and skip reporting

- Record command, exit code, stdout/stderr, and verified file read-back in the evidence directory.
- Report an unreachable path with the attempted command and the unmet precondition (for example,
  missing local `data/processed/` when driving `train` without running `download` + `preprocess`).
- Do not report a skipped entry point as verified through another path.

## Features

- [Download candles](./download.md) covers partial-range and full-year Dukascopy HF mirror
  downloads, UTC timestamp normalization, and cache-poisoning protection.
- [Preprocess hourly RV](./preprocess.md) covers 1-minute return filtering, 60-return/RV>0 rules,
  chronological splits, train-only scaling, and meta JSON diagnostics.
- [Train and evaluate models](./train-and-eval.md) covers HAR-D baseline, single LSTM runs,
  train/val random search, and 5-seed test evaluation with resume safety.
- [Generate figures](./plots.md) covers regenerating training curves, search sensitivity, and
  HAR-D vs LSTM comparison PNGs directly from `results/`.
