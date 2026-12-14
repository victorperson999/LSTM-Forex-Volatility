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

- [ ] **Test subgroup & regime analysis + statistical significance test** *(promised in proposal Abstract)*
  - Slice saved 2025 test predictions (`results/final/{PAIR}/seed_*_test_preds.parquet` vs. `results/har/{PAIR}_test_preds.parquet`) by:
    - Trading session (Asian, London, New York, London–NY overlap)
    - Volatility regime (calm vs. top-10% high-volatility shock hours)
  - Run a Diebold-Mariano (DM) test to report $p$-values for HAR-D vs. LSTM differences on MSE and QLIKE.
- [ ] **Extract 2 concrete 2025 test-set case studies** *(required for README & Discussion)*
  - Select 1 **successful** prediction and 1 **unsuccessful** prediction from the 2025 test set (plot the preceding $N$-hour context window, HAR-D vs. LSTM prediction, and actual next-hour $\log\text{RV}$, plus explain what happened in the market).
- [ ] **Redraw Model Architecture Figure** *(explicit TA deduction on proposal Page 6: 1.5/2)*
  - Create a clean vector/TikZ figure labeling **all 7 input features** ($y_i$, $\bar{y}_i^{(24)}$, $\bar{y}_i^{(120)}$, $\bar{y}_i^{(504)}$, $R_i$, $\sin$, $\cos$), the LSTM sequence, **Dropout on $h_t$**, the **Linear head**, and the **next-hour $\log\text{RV}$ output ($\hat{y}_{t+1}$)**.
  - Write a descriptive, screen-reader-accessible caption and reference the figure in the body text.
- [ ] **Optional proposal check: 5-minute returns RV sanity check** *(mentioned in proposal Section 2)*
  - Recompute hourly RV from 5-minute returns on the same dates and check whether HAR-D vs. LSTM conclusions hold.

---

## 2. Stretch Research Goals (To Elevate Paper Quality in Discussion)

Keep the proposal's core HAR-D vs. compact LSTM table as the main result, and add these fast, targeted ablations/analyses to strengthen **Results**, **Discussion**, and **Limitations**:

- [ ] **Ablation A — Feature & Residual LSTM Study** *(~5–10 min compute)*
  - Train a **No-HAR LSTM** (`[y, ret_1h, sin, cos]` only) to test whether passing explicit 24h/120h/504h HAR averages actually improves LSTM performance or whether the LSTM learns long memory on its own.
  - Train a **Residual LSTM** (`HAR-D + LSTM` predicting $y_{t+1} - \hat{y}^{\text{HAR}}_{t+1}$) to test whether letting OLS handle the linear baseline & seasonality allows the LSTM to beat HAR-D on USD/CAD and 2025 USD/JPY too.
- [ ] **Ablation B — Jensen's Inequality / QLIKE Variance-Bias Correction** *(zero retraining)*
  - Because MSE on $\log\text{RV}$ estimates $\mathbb{E}[\log\text{RV}]$, naive $\hat{\sigma}^2 = \exp(2\hat{y})$ systematically underestimates $\mathbb{E}[\text{RV}^2]$.
  - Apply a train-only Duan smearing correction ($\hat{c} = \text{mean}(\exp(2(y_{\text{train}} - \hat{y}_{\text{train}})))$) to both HAR-D and LSTM and report how much QLIKE improves (connecting directly to Patton 2011).
- [ ] **Ablation C — Regime & Leverage-Effect Diagnosis** *(zero retraining)*
  - Test whether the LSTM's gains on EUR/USD (2024 & 2025) and USD/JPY (turbulent 2024) concentrate during **volatility spikes** or **large signed hourly returns $R_i$** (asymmetry/leverage information that HAR-D discards), explaining *why* LSTM wins in high-liquidity / shock regimes while 28-parameter HAR-D excels in calm regimes.

---

## 3. Final Repository README Checklist (Course Rubric)

Update `README.md` so every required rubric component is complete:

- [ ] Introduction stating the deep learning model being built
- [ ] Embed updated **Model Architecture Figure** (with all 7 inputs + output clearly labeled)
- [ ] Parameter count & layer-by-layer breakdown *(already drafted in `README.md` — verify against final models)*
- [ ] Embed **2 real test-set examples** (1 successful, 1 unsuccessful)
- [ ] Data source, summary statistics, transformations, and chronological split justification *(already drafted — add any 5-min RV / drop-by-hour figures)*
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
