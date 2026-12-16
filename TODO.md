# Project Task Checklist (`TODO.md`)

Shared checklist for **William Penn, Victor Jiang, and Bastien Wu**. Completed items are checked off (`[x]`); open items (`[ ]`) are ready to be claimed and worked on.

---

## Already Completed (Pipeline, Data & Core Training)

- [x] Set up repository scaffolding, `.gitignore` (excluding `data/`), `pyproject.toml`, and `uv` environment
- [x] Verify & document data sources and exact UTC timestamp recovery ([DATA_SOURCES.md](DATA_SOURCES.md))
- [x] Download 2016–2025 1-minute bid candles (~11.0M bars) for EUR/USD, USD/CAD, USD/JPY
- [x] Implement preprocessing, zero-leakage chronological splits (`2016–2023` / `2024` / `2025`), train-only scaling, and locked timestamp alignment (`t + 1 >= 623`)
- [x] Implement hourly HAR-D OLS baseline, compact LSTM + parameter counter, metrics (log-RV MSE & QLIKE), and training/search CLI
- [x] Pass verification checks (`ruff`, 7/7 `pytest`) + independent adversarial code review (8 confirmed edge cases fixed)
- [x] Run HAR-D baseline on all 3 pairs (`results/har/`)
- [x] Run 20-trial random search (train/val only) + 5-seed final LSTM evaluation on all 3 pairs — 75 runs total (`results/search/`, `results/final/`)
- [x] Generate core training curves, window-sensitivity plot, and HAR-D vs. LSTM results chart ([TRAINING_PROCESS.md](TRAINING_PROCESS.md), `figures/`)

---

## 1. Required Analysis & Figures (Before Writing Report)

- [x] **Test subgroup & regime analysis + statistical significance test** *(completed via `src/fx_vol/analysis.py` -> `results/analysis/subgroup_summary.json` and `figures/session_regime_breakdown.png`)*
  - Sliced saved 2025 test predictions by trading session (Asian, London, Lon-NY overlap, NY afternoon, Rollover), realized volatility regime (calm/mid/shock), and prior-hour signed return $R_t$, plus Diebold-Mariano (DM) tests on MSE and QLIKE.
- [x] **Extract 2 concrete 2025 test-set case studies** *(completed via `figures/test_case_studies.png` and `results/analysis/subgroup_summary.json`)*
  - EUR/USD successful (`2025-01-27 05:00 UTC`, err `0.0001` vs HAR-D `0.0347`) and unsuccessful (`2025-04-02 20:00 UTC` US tariff shock, ~15x RV jump at NY close).
- [x] **Redraw Model Architecture Figure** *(completed via `figures/model_architecture.png`)*
  - Labels all 7 input features ($y_i$, $\bar{y}_i^{(24)}$, $\bar{y}_i^{(120)}$, $\bar{y}_i^{(504)}$, $R_i$, $\sin$, $\cos$), Dropout on $h_t$, Linear head, unstandardization, next-hour $\log\text{RV}$ output ($\hat{y}_{t+1}$), and exact parameter counts. *(Still needs a descriptive, accessible caption and in-text reference when embedded into the final paper & README.)*
- [x] **Optional proposal check: 5-minute returns RV sanity check** *(completed via `preprocess --rv-sampling-minutes 5` -> `results/rv5min/` and `src/fx_vol/rv_sampling_check.py` -> `results/rv5min/comparison.json`)*
  - Recomputed hourly RV from 12 clock-aligned 5-minute returns on the identical hours, refit HAR-D, and retrained 5 seeds of each pair's tuned LSTM config. EUR/USD conclusion holds (LSTM wins 5/5 seeds on MSE `-1.8%` and QLIKE `-2.8%`; DM MSE `p = 0.007`); USD/CAD still favours HAR-D; USD/JPY flips to a slight LSTM MSE edge (`-0.8%`, 5/5 seeds, DM `p = 0.08`) but HAR-D keeps QLIKE, so it stays a statistical tie.

---

## 2. Stretch Research Goals (To Elevate Paper Quality in Discussion)

Keep the proposal's core HAR-D vs. compact LSTM table as the main result, and add these fast, targeted ablations/analyses to strengthen **Results**, **Discussion**, and **Limitations**:

- [x] **Ablation A — Feature & Residual LSTM Study** *(completed via `src/fx_vol/ablation.py` -> `results_ablation/{no_har,residual}/` and `results_ablation/comparison.json`; each pair's tuned config, same 5 seeds and test hours, no re-tuning)*
  - **No-HAR LSTM** (`[y, ret_1h, sin, cos]`): worse than the full LSTM on every pair (2025 test MSE vs. full: EUR/USD `+0.9%`, USD/CAD `+0.9%`, USD/JPY `+3.4%`; DM ensemble vs. full `p < 0.03` on MSE for all 3 pairs), so the explicit 24h/120h/504h HAR averages do help the LSTM.
  - **Residual LSTM** (`HAR-D + LSTM` on $y_{t+1} - \hat{y}^{\text{HAR}}_{t+1}$): beats HAR-D on all 3 pairs and 5/5 seeds on MSE (EUR/USD `-2.5%`, USD/CAD `-2.9%`, USD/JPY `-3.2%`; DM `p < 0.001`), and on QLIKE for USD/CAD (`-3.5%`, `p = 0.03`) and USD/JPY (`-2.4%`, `p = 0.004`); EUR/USD QLIKE ties HAR-D (`+0.02%`). It also has the lowest 2024 validation MSE on all 3 pairs, so validation-based selection would pick it too.

- [ ] **Ablation B — Jensen's Inequality / QLIKE Variance-Bias Correction** *(zero retraining for Gaussian approximation; ~5 min retraining for exact Duan smearing)*
  - Because MSE on $\log\text{RV}$ estimates $\mathbb{E}[\log\text{RV}]$, naive $\hat{\sigma}^2 = \exp(2\hat{y})$ systematically underestimates $\mathbb{E}[\text{RV}^2]$.
  - **Zero-retraining option:** Apply the Gaussian residual correction $\exp(2 \cdot \text{train\_mse})$ using `history[best_epoch - 1]["train_mse"]` already saved in `results/final/{PAIR}/seed_*.json` (and `train_metrics["mse"]` in `results/har/{PAIR}_har.json`).
  - **Exact Duan smearing option:** Retrain the 15 fast final seeds (~5 min) to record `y_hat_train` and compute $\hat{c} = \text{mean}(\exp(2(y_{\text{train}} - \hat{y}_{\text{train}})))$ (not currently saved on disk).
- [ ] **Ablation C — Regime & Leverage-Effect Write-Up** *(numbers already computed in `results/analysis/subgroup_summary.json` and `figures/session_regime_breakdown.png`)*
  - Write up how LSTM gains concentrate in active Western sessions (`Lon-NY -4.1% to -7.1%`) and after large signed hourly returns $R_t$ across all 3 pairs, while HAR-D's 23 exact hour dummies beat smooth `sin/cos` clock features during quiet Asian and Rollover hours.

---

## 3. Final Repository README Checklist (Course Rubric)

Update `README.md` so every required rubric component is complete:

- [ ] Introduction stating the deep learning model being built
- [ ] Embed updated **Model Architecture Figure** (`figures/model_architecture.png`, all 7 inputs + output clearly labeled)
- [ ] Parameter count & layer-by-layer breakdown *(exact counts live in `results/final/{PAIR}/summary.json` and `TRAINING_PROCESS.md`; copy into final submission `README.md`)*
- [ ] Embed **2 real test-set examples** (`figures/test_case_studies.png`, 1 successful + 1 unsuccessful)
- [ ] Data source, summary statistics, transformations, and chronological split justification *(full stats in `DATA_SOURCES.md` and `data/processed/*_meta.json`)*
- [ ] Embed **training curve** of the final model (`figures/training_curves.png`) + hyperparameter tuning summary (`figures/window_sensitivity.png`)
- [ ] Quantitative + qualitative results and justification for why performance is reasonable
- [ ] **Ethical Considerations** section (misuse, single-provider & shock-period limitations)
- [ ] **Authors & Work Split** section (who did what across the project)

---

## 4. Final Report Checklist (Exactly 8 Pages, NeurIPS LaTeX + References, 40 pts)

- [ ] Collect and review **all TA proposal feedback** (Pages 1–5 still needed alongside Pages 6–7)
- [ ] **Abstract** (4 pts) & **Introduction** (4 pts) — ~1.5 pages; address all proposal feedback
- [ ] **Background & Related Work** (4 pts) — ≤1 page; include any TA-suggested citations
- [ ] **Data** (4 pts) — ~1–1.5 pages; document Dukascopy via verified HF mirror, UTC recovery, 2023 coverage note, drop rates, and split summary table
- [ ] **Model Architecture** (4 pts) & **Updated Figure** (2 pts) — ~1 page; full reproducibility details + hyperparameters + parameter counts
- [ ] **Results** (4 pts) & **Discussion** (4 pts) — ~2–3 pages; HAR-D vs. 5-seed LSTM main table, subgroup/regime plots, DM test, case studies, and ablations
- [ ] **Limitations** (2 pts) & **Ethical Considerations** (2 pts) — ~0.5 page; explain where models fail (shocks, regime shifts, single-provider feed, interpretability) and concrete extensions
- [ ] **Conclusion** (2 pts) — ≤0.5 page; crisp, consistent summary
- [ ] **Writing Revision pass** (4 pts) — systematically fix *all* instances of TA-flagged issues across the entire 8-page paper:
  - Reference every figure and table in the main text
  - Write descriptive figure captions understandable by visually impaired readers
  - Briefly introduce every bulleted/numbered list before listing items
  - Proofread thoroughly for grammar, spelling, and typos
  - Verify final compiled PDF is **exact 8 pages** (excluding References)
