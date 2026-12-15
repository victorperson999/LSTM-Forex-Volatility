---
name: formal-verify-temporal-invariants
description: >-
  Formally verify temporal non-leakage, window warmup/causality bounds, chronological split
  disjointness, HAR-D dummy indexing, and QLIKE asymmetry across fx_vol using Z3 SMT proofs and
  Hypothesis property checks. Use whenever editing config.py, preprocess.py, dataset.py, har.py,
  or metrics.py.
---

# Formal verification of temporal and metric invariants

## What this verifies (plain English)

In time-series volatility forecasting, the costliest bugs are silent: leaking future 2024/2025
observations into training or scaling, reading warmup `NaN` HAR rows into an LSTM window, or
misaligning HAR-D and LSTM timestamps. A single unit test only checks one fixed synthetic fixture.
This verifier checks five invariants across all valid indices (unbounded integer proofs in Z3) and
across randomized multi-year inputs directly on the real Python code (Hypothesis):

1. **P1 (Window warmup & causality, Z3 unbounded):** For every window length `N` in
   `[1, MAX_SEQ_LEN]` and every locked row `t >= MIN_LOCKED_TARGET_IDX - 1`, every index `i` in the
   window `[t - N + 1 .. t]` is `>= MAX_HAR_LAG - 1` (never touches warmup `NaN` rows) and `< t + 1`
   (never reads the target hour `t + 1`). Also verifies tightness (`MIN_LOCKED_TARGET_IDX - 1` has a
   counterexample at `N = MAX_SEQ_LEN`).
2. **P2 (Split disjointness & chronological order, Z3 unbounded):** The configured year bounds
   (`TRAIN_START_YEAR`, `TRAIN_END_YEAR`, `VAL_YEAR`, `TEST_YEAR`) partition target years into
   strictly disjoint, strictly ordered chronological sets (`train < val < test`).
3. **P3 (HAR-D hour dummy encoding, Z3 unbounded):** Mapping `tau in 1..23` to column `tau - 1`
   (with `tau == 0` absorbed into the intercept) is injective and stays within `[0, 22]`.
4. **P4 (Zero future leakage & causal windows, Hypothesis on real code):** Across randomly generated
   multi-year hourly frames (with gaps, varying volatility scales, `pd.NA` tail rows, and arbitrary
   `1e6` mutations injected into `2024`/`2025`), `fit_train_scaler` is bit-for-bit invariant to all
   `2024`/`2025` values, `get_locked_split_indices` handles `pd.NA` without crashing and excludes
   the tail row, and every `VolatilityWindowDataset` item across all `N in SEARCH_SPACE["seq_len"]`
   is strictly finite and strictly causal (`hour_start[i] < target_hour[t]`).
5. **P5 (QLIKE non-negativity & underestimation asymmetry, Hypothesis on real code):** Across
   randomized finite log-RV vectors, `qlike(y, y) == 0`, `qlike(y, y_hat) >= 0`, and underestimating
   volatility (`y - delta`) always incurs strictly higher QLIKE than overestimating (`y + delta`).

## Tool choice

- **Z3 (`z3-solver==5.5.0`)** for P1 to P3 because index bounds, split disjointness, and column
  injectivity are exact integer arithmetic properties where SMT proves universal truth with zero
  size bound (and outputs a concrete integer counterexample if broken).
- **Hypothesis (`hypothesis==6.173.3`)** for P4 and P5 because Python/NumPy/Pandas/PyTorch
  implementations have no sound whole-language static verifier; running Hypothesis directly against
  the real `fx_vol` functions catches real Pandas/NumPy/PyTorch edge cases rather than checking a
  hand-written toy model.
- Invoked via `uv run --with` with pinned versions so developers need zero edits to `pyproject.toml`.

## Coverage record & sync commit

- **Last confirmed sync commit:** `682a544` (`Fix .gitignore rule to track src/fx_vol/data modules`)
- **Covered files and symbols:**
  - `src/fx_vol/config.py`: `TRAIN_START_YEAR`, `TRAIN_END_YEAR`, `VAL_YEAR`, `TEST_YEAR`,
    `MAX_HAR_LAG`, `MAX_SEQ_LEN`, `MIN_LOCKED_TARGET_IDX`, `SEARCH_SPACE`
  - `src/fx_vol/data/preprocess.py`: `fit_train_scaler` (and split assignment rules)
  - `src/fx_vol/data/dataset.py`: `get_locked_split_indices`, `build_standardized_arrays`,
    `VolatilityWindowDataset`
  - `src/fx_vol/models/har.py`: `build_har_design_matrix` (hour-of-day dummy indexing)
  - `src/fx_vol/metrics.py`: `qlike`

Check whether covered code changed since the sync commit before trusting a pass:

```bash
git diff 682a544..HEAD -- src/fx_vol/config.py src/fx_vol/data/preprocess.py src/fx_vol/data/dataset.py src/fx_vol/models/har.py src/fx_vol/metrics.py
```

Only move the sync commit above forward after inspecting any diff in those files and confirming
`scripts/verify_invariants.py` still accurately reflects the code's actual logic.

## How to run

Single reproducible command (~3 to 5 seconds):

```bash
uv run --with z3-solver==5.5.0 --with hypothesis==6.173.3 python .agents/skills/formal-verify-temporal-invariants/scripts/verify_invariants.py
```

Exit code `0` means all 5 checks passed. Non-zero prints the exact failing property and concrete
counterexample (Z3 model or Hypothesis minimal failing input).

## Reading failures: real bug vs modeling drift

- **P1, P2, P3 (Z3) fail:** Read the printed Z3 counterexample (`t`, `N`, `i`, `year`, or `tau`).
  If `config.py` constants were intentionally changed (for example adding a new split year or
  changing `MAX_SEQ_LEN`), update both `config.py` and the matching constraint in
  `verify_invariants.py`. Otherwise it is a real index/leakage bug in `config.py`.
- **P4 or P5 (Hypothesis) fail:** Hypothesis runs directly on the real `fx_vol` functions, so any
  failure is a real runtime bug in `preprocess.py`, `dataset.py`, or `metrics.py` unless the
  property itself intentionally changed. Never weaken a property to make a failing check pass.

## Scope & what this does NOT cover

- Does **not** verify network download code (`download.py`), raw `.bi5` decompression, or
  PyTorch optimizer convergence (`train.py`).
- P4 and P5 test randomized finite inputs within Hypothesis's configured example budget (`50`
  multi-year series for P4, `200` vectors for P5), not exhaustive verification over all possible
  floating-point bit patterns or all possible raw minute-bar schedules.
- P1 to P3 prove integer arithmetic properties of the constants and indexing formulas; if a
  developer changes `dataset.py` to stop honoring `MIN_LOCKED_TARGET_IDX`, P4 catches it at runtime
  while P1 alone only reads `config.py`.
