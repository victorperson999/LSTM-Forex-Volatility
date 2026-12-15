---
name: verify-fx-vol
description: >-
  Drive and verify the fx-vol CLI pipeline (download, preprocess, train/evaluate HAR-D and LSTM,
  and plot generation) in isolated scratch directories without corrupting canonical data/ or
  committed results/. Use whenever proving pipeline changes work end to end.
---

# Verify `fx-vol`

This project is a Python 3.11+ CLI pipeline (`uv run python -m fx_vol.<module>`). There is no
long-running server or web UI. Verification runs real CLI commands against isolated scratch
directories and saves durable proof artifacts outside scratch teardown.

## Launch

Install or sync the local environment once from the repository root:

```bash
uv sync --extra dev
```

Ready means `uv run python -c "import fx_vol.data, fx_vol.models, fx_vol.train, fx_vol.plots"` exits
`0` with no traceback.

## Doctor

Run this read-only check before driving any feature or whenever anything looks off:

```bash
uv run python .agents/skills/verify-fx-vol/scripts/doctor.py
```

Doctor checks:
- `fx_vol` package and `fx_vol.data` submodule import cleanly inside `.venv`.
- `git ls-files` tracks `src/fx_vol/data/*.py` and tracks zero files under `data/`.
- `uv run ruff check src tests` exits `0`.
- `uv run pytest -q` exits `0`.
- Reports whether canonical `data/raw/`, `data/processed/`, and `results/` exist locally.

## Drive

Read the maintained feature map at [features/README.md](./features/README.md) before driving a
feature, then follow the exact recipe in the matching feature file:

- [features/download.md](./features/download.md) — `fx_vol.data.download`
- [features/preprocess.md](./features/preprocess.md) — `fx_vol.data.preprocess`
- [features/train-and-eval.md](./features/train-and-eval.md) — `fx_vol.train` (`har`, `single`, `search`, `eval-seeds`)
- [features/plots.md](./features/plots.md) — `fx_vol.plots`

**Isolation rule:** Always pass isolated `--output-dir`, `--processed-dir`, or `--results-dir`
paths inside a disposable scratch directory (`<scratch>/<run-id>/`). Never point verification
writes at canonical `data/raw/`, `data/processed/`, or committed `results/`. Two verification runs
can run concurrently as long as each uses a distinct `<run-id>` directory.

## Evidence

Store durable proof artifacts outside the scratch working directory so cleanup never deletes them:

- Evidence directory: `<os-temp>/verify-fx-vol-evidence/<run-id>/`
- Every proof bundle must record:
  1. The exact command invoked, exit code, stdout, and stderr (`transcript.txt`).
  2. The feature ID and entry point driven.
  3. Independent verification of side effects (files written, byte sizes, JSON/Parquet schema and
     recomputed metrics read back from disk, not trusted from stdout alone).
- Never report a skipped feature or dry-run as end-to-end verified.

## Cleanup

Remove ONLY the disposable scratch directory (`<scratch>/<run-id>/`) after capturing evidence:

- Windows PowerShell: `Remove-Item -Recurse -Force $scratchDir`
- macOS / Linux: `rm -rf "$scratchDir"`

Never delete `<os-temp>/verify-fx-vol-evidence/<run-id>/`, canonical `data/`, or committed
`results/`. After cleanup, confirm the evidence directory and files still exist.

## Helpers

- `uv run python .agents/skills/verify-fx-vol/scripts/doctor.py` — read-only environment, git
  tracking, lint, test, and local artifact health check.
