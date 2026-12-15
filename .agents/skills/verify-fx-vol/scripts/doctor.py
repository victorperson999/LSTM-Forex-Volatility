"""Read-only environment and repository health check for fx-vol verification."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]


def _run(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    out = (proc.stdout + proc.stderr).strip()
    return proc.returncode, out


def main() -> int:
    ok = True
    print(f"[doctor] repo_root={REPO_ROOT}")

    # 1. Verify imports
    for mod in (
        "fx_vol.config",
        "fx_vol.metrics",
        "fx_vol.data.download",
        "fx_vol.data.preprocess",
        "fx_vol.data.dataset",
        "fx_vol.models.har",
        "fx_vol.models.lstm",
        "fx_vol.train",
        "fx_vol.plots",
    ):
        try:
            importlib.import_module(mod)
        except Exception as exc:
            print(f"[FAIL] import {mod}: {exc}")
            ok = False
    if ok:
        print("[PASS] all fx_vol modules import cleanly")

    # 2. Verify git tracking invariants
    rc, tracked_out = _run(["git", "ls-files"])
    if rc != 0:
        print(f"[FAIL] git ls-files failed: {tracked_out}")
        ok = False
    else:
        tracked = tracked_out.splitlines()
        data_src = [f for f in tracked if f.startswith("src/fx_vol/data/")]
        leaked_data = [f for f in tracked if f.startswith("data/")]
        if len(data_src) < 4:
            print(f"[FAIL] src/fx_vol/data/ not fully tracked: {data_src}")
            ok = False
        elif leaked_data:
            print(f"[FAIL] market data tracked under data/: {leaked_data[:5]}")
            ok = False
        else:
            print(f"[PASS] git tracks {len(data_src)} src/fx_vol/data/ files and 0 data/ files")

    # 3. Ruff lint
    rc, out = _run(["uv", "run", "ruff", "check", "src", "tests"])
    if rc == 0:
        print("[PASS] ruff check src tests")
    else:
        print(f"[FAIL] ruff check:\n{out}")
        ok = False

    # 4. Pytest
    rc, out = _run(["uv", "run", "pytest", "-q"])
    if rc == 0:
        last = out.splitlines()[-1] if out else "ok"
        print(f"[PASS] pytest -q ({last})")
    else:
        print(f"[FAIL] pytest:\n{out}")
        ok = False

    # 5. Local artifact presence (informational)
    raw_exists = (REPO_ROOT / "data" / "raw" / "EURUSD" / "2025.parquet").exists()
    proc_exists = (REPO_ROOT / "data" / "processed" / "EURUSD_hourly.parquet").exists()
    res_exists = (REPO_ROOT / "results" / "final" / "EURUSD" / "summary.json").exists()
    print(
        f"[INFO] local data/raw={raw_exists}, data/processed={proc_exists}, results={res_exists}"
    )

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
