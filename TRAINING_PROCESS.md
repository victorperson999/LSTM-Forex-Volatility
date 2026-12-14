# Training Process & Results Walkthrough (Plain English)

This guide walks through **everything we actually did from raw data to final test scores**, with diagrams and charts generated directly from our experiment outputs (`results/`). It is written so any teammate can quickly understand the pipeline, explain our modeling choices, and jump straight into analysis or writing the final report.

---

## 1. The Big Picture (End-to-End Pipeline)

```mermaid
flowchart LR
    A["Dukascopy 1-Min Bid Candles\n(2016-2025, ~11M bars)\nvia HF mirror"] --> B["Exact UTC Recovery\n& Validation\n(0 invalid bars)"]
    B --> C["Hourly Log-RV Target\n60 exact 1-min returns\nRV > 0 (~53-55.5k hrs/pair)"]
    C --> D["Chronological Split\nTrain: 2016-2023\nVal: 2024 | Test: 2025"]
    D --> E["Train-Only Scaler\nLocked timestamps\n(t+1 >= 623)"]
    E --> F["HAR-D Baseline\n(28-param OLS)\nVal & Test"]
    E --> G["20-Trial Random Search\n(Train + Val ONLY)\nBest config per pair"]
    G --> H["5-Seed Final LSTM\n(Seeds 0..4)\nEvaluate on 2025 Test"]
    F --> I["Fair Comparison\nMSE & QLIKE on\nIdentical Test Hours"]
    H --> I
```

### What Happened at Each Stage (In Plain English)
1. **Data Collection (~18 seconds):** Direct downloads from Dukascopy's `.bi5` server timed out locally (and their newer API has an anti-bot wall), so we pulled the exact same Dukascopy 1-minute bid candles from a verified public Hugging Face mirror (`loppy03/fx-ticks-dukascopy`, 120/120 complete months for `EURUSD`, `USDCAD`, and `USDJPY`). We caught a 4–5 hour timezone shift in the mirror, converted every bar back to true UTC, and proved a **100.000% exact price match (`0.000000` max error)** against a second independent raw Dukascopy UTC tick dataset across 62,494 minutes.
2. **Preprocessing (~21 seconds):** For each currency pair, we shifted timestamps by +1 minute (close-availability time), computed strictly consecutive 1-minute log returns, kept only complete hours with **all 60 valid 1-minute returns** and non-zero volatility, and computed next-hour **log realized volatility** ($\log \text{RV}$). That left **55,492** valid hours for EUR/USD, **52,992** for USD/CAD, and **55,126** for USD/JPY.
3. **Zero-Leakage Chronological Split & Locking:** We split strictly by calendar year of the target hour (**2016–2023 Train**, **2024 Validation**, **2025 Test**) and fit input/target standardization means & standard deviations **using only 2016–2023 rows**. We also locked the starting target index to $t + 1 \ge 623$ ($503$ hours for the 504h HAR warm-up + $120$ hours for the longest LSTM window $N=120$) so **HAR-D and every LSTM configuration are scored on the exact same timestamps**.
4. **Baseline (`HAR-D`, <2 seconds):** We fit a 28-parameter Ordinary Least Squares regression using the last hour's $\log \text{RV}$, 1-day (24h), 1-week (120h), and 1-month (504h) rolling averages, plus 23 hour-of-day dummy variables (for Asian/London/NY session seasonality).

---

## 2. What the LSTM Actually Computes (Forward Pass)

Every hour $i$ in the input window of length $N$ is represented by **7 features**:

```mermaid
flowchart TD
    X["Hourly Input Vector x_i (7 features)\n1. y_i (log RV)\n2. y_bar_24 (1-day HAR avg)\n3. y_bar_120 (1-week HAR avg)\n4. y_bar_504 (1-month HAR avg)\n5. R_i (signed hourly log return)\n6. sin(2pi * hour / 24)\n7. cos(2pi * hour / 24)"] --> S["Sequence Window (N x 7)\n(x_{t-N+1}, ..., x_t)\nFirst 5 features standardized on train only"]
    S --> L["Compact LSTM (1 or 2 layers, hidden=32)\nStarts from zero hidden & cell state (h_0, c_0)"]
    L --> H["Final Hidden State h_t\n(shape: hidden_size)"]
    H --> D["Dropout(p)\nApplied strictly to h_t"]
    D --> P["Linear Layer (w^T h + b)\nNo output activation"]
    P --> U["Unstandardize\ny_hat_{t+1} = pred * std_y + mean_y"]
    U --> O["Predicted Next-Hour log RV\n(y_hat_{t+1})"]
```

- **Why keep it compact?** Financial volatility data is noisy—our tuned models have just **5,281 trainable parameters** (1-layer `hidden=32`, selected for USD/CAD and USD/JPY) or **13,729 trainable parameters** (2-layer `hidden=32`, selected for EUR/USD).
- **Training recipe (exact proposal spec):** Adam optimizer, MSE loss on standardized $\log \text{RV}$, batch size `256` (shuffling self-contained windows within the training split only), gradient clipping at norm `1.0`, max `50` epochs, early stopping with patience `5` on 2024 validation MSE, and **automatic restoration of the best validation-MSE checkpoint**.

---

## 3. Hyperparameter Tuning (60 Training Runs — Train & Val Only)

For each pair, we evaluated **20 unique configurations** sampled without replacement from Proposal Table 1 (`N in {12, 24, 48, 120}`, `hidden in {16, 32, 64}`, `layers in {1, 2}`, `dropout in {0, 0.1, 0.3}`, `lr in {1e-4, 3e-4, 1e-3}`). **The 2025 test set was never touched during search.**

![20-Trial Hyperparameter Search: Window Length N and Learning Rate](figures/window_sensitivity.png)

### What This Chart Shows
- **Learning rate mattered most:** Across all three pairs, `lr = 1e-4` (grey squares) consistently underfit within 50 epochs, while `lr = 1e-3` (blue circles) converged cleanly and won every pair.
- **Shorter windows beat `N = 120`:** Every currency pair picked a different optimal window—**48 hours** for EUR/USD, **24 hours** for USD/CAD, and **12 hours** for USD/JPY—and `N = 120` consistently underperformed. Why? Because the three HAR averages (`24h`, `120h`, `504h`) are already passed as input features, so giving the LSTM a 120-step sequence adds optimization noise without much new long-horizon information.

---

## 4. Final 5-Seed Training & Learning Curves (15 Training Runs)

After picking the single best validation config per pair, we retrained it from scratch across **5 random seeds (`0, 1, 2, 3, 4`)** to measure stability and then evaluated those 5 models on the untouched **2025 test set**. All 75 total runs (60 search + 15 final) ran in parallel on a 12-core CPU in **~69 minutes**.

![Final 5-Seed LSTM Training and Validation Curves vs. HAR-D](figures/training_curves.png)

### What This Chart Shows
- **Clean, stable convergence:** Loss drops sharply in the first 5–10 epochs and plateaus smoothly before early stopping triggers around epochs 17–40. All 5 seeds follow nearly identical trajectories (tight low variance across seeds).
- **Interesting market-regime shift visible right in the curves:**
  - On **USD/CAD**, 2024 validation MSE (`~0.069`) is *lower* than 2016–2023 training MSE (`~0.075`) because 2024 was calmer than the 2016–2023 training years (which included COVID-19 and oil shocks).
  - On **USD/JPY**, 2024 validation MSE (`~0.111`) is much *higher* than training MSE (`~0.090`) because 2024 had extreme Bank of Japan interventions and the August 2024 yen carry-trade unwind—and notice the LSTM beat HAR-D convincingly during that turbulent year!

---

## 5. Final Comparison: HAR-D vs. Tuned LSTM

We evaluate both models on **Log-RV MSE** (symmetric error in log space) and **QLIKE** (variance-scale loss that penalizes *underestimating* volatility much more heavily than overestimating it—crucial for risk management).

![HAR-D Baseline vs. Tuned Compact LSTM Across All Three FX Pairs](figures/har_vs_lstm_results.png)

### Plain-English Interpretation of the Results
1. **EUR/USD (most liquid FX pair):** The LSTM **beat HAR-D on all 5/5 random seeds** on both 2024 validation and 2025 test (`test MSE: 0.07920 ± 0.00053 vs. 0.08066`, `-1.8%`; `test QLIKE: 0.31275 ± 0.00306 vs. 0.32053`, `-2.4%`).
2. **USD/JPY (strong regime dependence):** During the turbulent 2024 validation year, the LSTM **beat HAR-D on all 5/5 seeds** (`val MSE: 0.11117 vs. 0.11391`; `val QLIKE: 0.64189 vs. 0.67633`, `-5.1%`). In the calmer 2025 test year, linear HAR-D edged ahead (`test MSE: 0.08294 vs. 0.08393 ± 0.00022`).
3. **USD/CAD:** Both models achieve high $R^2$ (`~0.713–0.717`), with the simple 28-parameter HAR-D slightly ahead (`test MSE: 0.07286 vs. 0.07394 ± 0.00071`).
4. **Why this is a realistic, credible scientific result:** Linear HAR-D is a notoriously strong volatility benchmark (and already captures intraday seasonality + daily/weekly/monthly persistence). Seeing a compact LSTM consistently beat HAR-D on the deepest pair (EUR/USD) and during turbulent yen shocks (2024 USD/JPY), while matching/trailing slightly in calmer or noisier regimes, aligns closely with prior financial ML literature (Zhang et al. 2024; Wang & Lu 2024; Alexandridis et al. 2024).

---

## 6. Exact Training Specification & Commands Used (Reproducibility)

For writing the **Model Architecture & Training** section of the report, every hyperparameter and training setting we ran is summarized below:

| Setting | Value Used | Where Defined |
|---|---|---|
| Loss function | MSE on standardized $\log\text{RV}$ | `src/fx_vol/train.py` |
| Optimizer | Adam (`betas=(0.9, 0.999)`) | `src/fx_vol/train.py` |
| Batch size | `256` (train windows shuffled; val/test batch `512`, unshuffled) | `src/fx_vol/config.py` |
| Gradient clipping | Global L2 norm clipped to `1.0` | `src/fx_vol/train.py` |
| Max epochs & early stopping | Max `50` epochs; stop after `5` epochs with no val MSE improvement; restore `deepcopy` of best val-MSE checkpoint | `src/fx_vol/train.py` |
| Search budget & sampling | `20` unique configs sampled without replacement (`search_seed=413`) from the 216-config Table 1 grid, ranked strictly on 2024 val MSE | `src/fx_vol/train.py` |
| Final evaluation | Best val config retrained from scratch on 5 seeds (`0, 1, 2, 3, 4`), evaluated on 2025 test set (mean ± sample std) | `src/fx_vol/train.py` |
| Hardware & runtime | 12-core CPU (`torch 2.15`), 3 pairs run in parallel with `--threads 4` each (~69 min total for all 75 LSTM runs) | `LOGS.md` |

Exact commands executed to produce everything in `results/` and `figures/`:

```bash
# 1. Download & preprocess 2016-2025 data for all 3 pairs
uv run python -m fx_vol.data.download --source hf --pairs EURUSD USDCAD USDJPY --workers 8
uv run python -m fx_vol.data.preprocess --pairs EURUSD USDCAD USDJPY

# 2. Fit & evaluate HAR-D baseline on identical locked timestamps
uv run python -m fx_vol.train har --pairs EURUSD USDCAD USDJPY

# 3. Run 20-trial search + 5-seed final evaluation (run in parallel per pair)
uv run python -m fx_vol.train --threads 4 search --pair EURUSD --trials 20 --search-seed 413
uv run python -m fx_vol.train --threads 4 eval-seeds --pair EURUSD --seeds 0 1 2 3 4
# (Same two commands repeated for USDCAD and USDJPY)

# 4. Regenerate all training & comparison figures
uv run python -m fx_vol.plots
```
