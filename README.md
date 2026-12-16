# Predicting Forex Volatility using LSTM

**CSC413 Final Project (University of Toronto)** — William Penn, Victor Jiang, Bastien Wu

> **Repo Guides:** [TRAINING_PROCESS.md](TRAINING_PROCESS.md) · [DATA_SOURCES.md](DATA_SOURCES.md) · [LOGS.md](LOGS.md) · [TODO.md](TODO.md)

---

## Introduction

We build a compact **Residual Long Short-Term Memory (Residual LSTM)** neural network to forecast next-hour **log realized volatility** ($`\log \text{RV}`$) for three major foreign exchange (FX) currency pairs: **EUR/USD**, **USD/CAD**, and **USD/JPY**. While predicting exchange-rate direction is notoriously difficult, realized volatility clusters strongly over time and follows pronounced intraday trading-session cycles. Our primary model anchors on an hourly **Heterogeneous Autoregressive model with hour-of-day dummies (HAR-D)** and trains a compact per-pair LSTM to predict nonlinear residual corrections on top of the frozen linear baseline ($`\hat{y}_{t+1} = \hat{y}^{\text{HAR}}_{t+1} + \hat{r}_{t+1}`$). We also benchmark against a standalone Direct LSTM, a No-HAR feature ablation, train-only variance-scale bias corrections for QLIKE loss, and a 5-minute RV robustness check on identical chronological splits.

---

## Model

### Architecture & Forward Pass

![Residual LSTM architecture diagram showing N unrolled LSTM steps each receiving 7 hourly input features (log RV, 24h/120h/504h HAR averages, hourly signed log return, and sin/cos hour of day), dropout and a linear head mapping the final hidden state to a predicted residual r_hat_{t+1}, and a parallel frozen linear HAR-D branch taking HAR averages and hour-of-day dummies whose forecast y_hat_{t+1}^HAR is summed with the predicted residual to produce the next-hour log RV forecast y_hat_{t+1}.](figures/residual_model_architecture.png)

*Figure 1: Forward pass of our final Residual LSTM (`src/fx_vol/models/lstm.py`, `src/fx_vol/ablation.py`). The unstandardized LSTM output predicts the residual* $`\hat{r}_{t+1} = y_{t+1} - \hat{y}^{\text{HAR}}_{t+1}`$*, which is added to the frozen HAR-D prediction to produce* $`\hat{y}_{t+1} = \hat{y}^{\text{HAR}}_{t+1} + \hat{r}_{t+1}`$*.*

The forward pass computes $`\hat{y}_{t+1}`$ in five steps:
1. **Linear HAR-D baseline (frozen):** Compute the 28-parameter OLS forecast $`\hat{y}^{\text{HAR}}_{t+1} = \beta_0 + \beta_h y_t + \beta_d \bar{y}_t^{(24)} + \beta_w \bar{y}_t^{(120)} + \beta_m \bar{y}_t^{(504)} + \delta_{\tau(t+1)}`$ fit once on the 2016–2023 training split.
2. **Input window (`N x 7`):** Slice the preceding $`N`$ valid trading hours (`N = 48` for EUR/USD, `24` for USD/CAD, `12` for USD/JPY), with the first five features ($`y_i`$, $`\bar{y}_i^{(24)}`$, $`\bar{y}_i^{(120)}`$, $`\bar{y}_i^{(504)}`$, $`R_i`$) standardized using training-split statistics and cyclical clock encodings ($`\sin`$, $`\cos`$ of $`2\pi\tau(i)/24`$) kept in `[-1, 1]`.
3. **Recurrent encoding:** Starting from zero hidden and cell states $`(h_0, c_0) = (0, 0)`$, the LSTM processes the window sequentially (`1` layer for USD/CAD and USD/JPY; `2` stacked layers for EUR/USD, hidden size `32`) and outputs the top layer's final hidden state $`h_t \in \mathbb{R}^{32}`$.
4. **Dropout & linear head:** Apply `Dropout(p)` to $`h_t`$ (`p = 0.1` for EUR/USD; `p = 0.0` for USD/CAD and USD/JPY; disabled at evaluation) and project linearly via $`\mathbf{w}^\top \mathrm{Dropout}(h_t) + b`$ with no output activation because residuals and $`\log \text{RV}`$ are unconstrained real values.
5. **Unstandardize & add residual:** Unstandardize the predicted residual back to $`\log \text{RV}`$ units using training-split residual statistics and add it to the frozen baseline: $`\hat{y}_{t+1} = \hat{y}^{\text{HAR}}_{t+1} + \hat{r}_{t+1}`$.

### Parameter Count

All trainable neural parameters come from the four LSTM gates (input, forget, cell candidate, output) plus the final linear head, combined with the 28 frozen HAR-D OLS coefficients:

| Model Configuration | Pairs Used | Parameter Breakdown | Trainable LSTM Params | Frozen HAR-D Params | Total Params |
|---|---|---|---:|---:|---:|
| **1-layer Residual LSTM (`h=32`)** | USD/CAD, USD/JPY | LSTM layer 0: $4 \times (32 \times 7 + 32 \times 32 + 2 \times 32) = 5{,}248$<br>Linear head (`32 -> 1`): $32 + 1 = 33$ | **5,281** | 28 | **5,309** |
| **2-layer Residual LSTM (`h=32`)** | EUR/USD | LSTM layer 0: $5{,}248$<br>LSTM layer 1: $4 \times (32 \times 32 + 32 \times 32 + 2 \times 32) = 8{,}448$<br>Linear head (`32 -> 1`): $33$ | **13,729** | 28 | **13,757** |
| **HAR-D OLS Baseline** | All 3 pairs | Intercept ($`1`$) + 4 HAR lags ($`y_t, \bar{y}^{(24)}, \bar{y}^{(120)}, \bar{y}^{(504)}`$) + 23 hour-of-day dummies | — | 28 | **28** |

### Two Actual Test-Set Examples (One Successful, One Unsuccessful)

![Two EUR/USD 2025 test-set case studies plotted alongside their preceding 36 hours of realized log RV: on the left, a successful forecast on 2025-01-27 05:00 UTC during calm Asian trading; on the right, an unsuccessful forecast on 2025-04-02 20:00 UTC during an abrupt US tariff announcement shock where realized volatility jumped roughly 15x and both neural and linear models severely underestimated the spike.](figures/test_case_studies.png)

*Figure 2: Two EUR/USD 2025 test-set forecasts (`results/analysis/subgroup_summary.json` and `results_ablation/residual/final/EURUSD/`).*

- **Successful example (`EUR/USD`, `2025-01-27 05:00 UTC` — Asian session):** Actual $\log\text{RV} = -7.3796$. Both neural models beat HAR-D (`-7.4143`, error `0.0347`): the 5-seed Residual LSTM predicts `-7.4101` (error `0.0305`) and the 5-seed Direct LSTM predicts `-7.3797` (error `0.0001`). Even more strikingly for the Residual LSTM, on `2025-04-23 04:00 UTC` (actual `-6.8621`), the Residual LSTM ensemble predicts **`-6.8623`** (absolute error **`0.0002`**) vs. HAR-D's `-6.9568` (error `0.0947`). During normal intraday cycling and post-move adjustments, the LSTM closely tracks both diurnal levels and recent momentum.
- **Unsuccessful example (`EUR/USD`, `2025-04-02 20:00 UTC` — NY close rollover):** Actual $\log\text{RV} = -4.8031$; Residual LSTM ensemble $= -7.5269$ (error `2.724`); Direct LSTM ensemble $= -7.4988$ (error `2.696`); HAR-D $= -7.4796$ (error `2.677`). This hour coincided with the unscheduled U.S. reciprocal tariff announcement during thin rollover liquidity, causing realized volatility to jump **~15×** in a single hour. Because all models rely solely on historical price data, none can anticipate unscheduled exogenous policy shocks (this exact hour was also USD/JPY's worst test error).

---

## Data

### Source

We use 10 years (`2016-01-01` to `2025-12-31` UTC) of 1-minute **Dukascopy Bank SA** bid-price candles (bid closing price) for EUR/USD, USD/CAD, and USD/JPY (~11.0 million raw bars total). Because direct requests to Dukascopy's legacy feed timed out locally and its newer endpoint sits behind an AWS WAF challenge, our downloader retrieves the verified public Hugging Face mirror [`loppy03/fx-ticks-dukascopy`](https://huggingface.co/datasets/loppy03/fx-ticks-dukascopy) (120/120 complete months per pair), converts its `Europe/London - 5h` wall-clock index back to exact UTC, and cross-checks against an independent raw Dukascopy UTC tick archive ([`Henrik404/dukascopy-ticks`](https://huggingface.co/datasets/Henrik404/dukascopy-ticks)), confirming a **`0.000000` maximum bid-close discrepancy across 62,494 minutes** spanning both spring and autumn DST transitions. Raw and processed data (`data/`) are excluded from Git via `.gitignore`; see [DATA_SOURCES.md](DATA_SOURCES.md) for full provenance details.

### Summary Statistics

| Pair | Raw 1-Min Bars | Retained Complete Hours | Dropped Incomplete Hours | Locked Train `2016–2023` ($n$, mean $\pm$ std of $y$) | Locked Val `2024` ($n$, mean $\pm$ std) | Locked Test `2025` ($n$, mean $\pm$ std) |
|---|---:|---:|---:|---|---|---|
| **EUR/USD** | 3,670,904 | 55,492 | 5,944 | 43,674 (`-7.18 ± 0.55`) | 5,488 (`-7.42 ± 0.52`) | 5,707 (`-7.13 ± 0.50`) |
| **USD/CAD** | 3,653,226 | 52,992 | 8,424 | 41,205 (`-7.15 ± 0.51`) | 5,339 (`-7.55 ± 0.45`) | 5,825 (`-7.46 ± 0.51`) |
| **USD/JPY** | 3,668,621 | 55,126 | 6,289 | 42,861 (`-7.10 ± 0.53`) | 5,794 (`-7.02 ± 0.59`) | 5,848 (`-6.93 ± 0.46`) |

Across all 11.0M bars, preprocessing recorded `0` invalid OHLC candles, `0` conflicting timestamps, and `0` zero-RV hours (`9.7%–13.7%` incomplete `<60`-return hours dropped, mostly around weekend reopenings and thin rollover hours).

### Data Transformations

1. **UTC close-availability alignment:** Shift each 1-minute candle open timestamp forward by 1 minute to its close-availability time, sort chronologically in UTC, drop exact duplicates, and verify strictly positive OHLC prices.
2. **Realized volatility target:** Compute 1-minute log returns $`r_m = \log P_m - \log P_{m-1}`$ strictly where $`\Delta t = 60\text{s}`$ (no price interpolation across gaps or closures). Retain only complete hours with **exactly 60 valid returns** and $`\mathrm{RV}_h = \sqrt{\sum r_m^2} > 0`$, setting $`y_h = \log \mathrm{RV}_h`$.
3. **Feature engineering (`7` features per hour):** $`y_i`$, rolling valid-hour HAR averages over `24h` (1 day), `120h` (5 trading days), and `504h` (21 trading days), hourly signed log return $`R_i = \sum r_m`$, and cyclical hour-of-day encodings $`\sin(2\pi\tau_i/24)`$, $`\cos(2\pi\tau_i/24)`$.
4. **Train-only standardization (no augmentation):** Fit mean and standard deviation strictly on non-NaN `2016–2023` training rows (and separately on training residuals for the Residual LSTM). No data augmentation is applied because injecting synthetic noise or distorting timestamps would corrupt realized variance.

### Train / Validation / Test Split

Randomly splitting financial time series places future volatility regimes into training (look-ahead bias). We therefore use a strict **chronological split** by target hour $t + 1$:
- **Training set (~80%):** `2016–2023`
- **Validation set (~10%):** `2024` (early stopping and hyperparameter selection)
- **Test set (~10%):** `2025` (held out strictly for final evaluation)

Because the 504-hour monthly HAR average requires 503 warm-up hours and the longest searched window is $N = 120$, we lock the first evaluated target index to $t + 1 \ge 623$ ($503 + 120$). This guarantees zero `NaN` window reads and ensures HAR-D and every LSTM variant/window length are evaluated on the exact same target hours.

---

## Training

### Training Curves

![Three-panel chart of training and 2024 validation MSE curves across all 5 random seeds for EUR/USD, USD/CAD, and USD/JPY, with dotted green horizontal lines marking the HAR-D validation MSE baseline and red dots marking each best checkpoint epoch.](figures/training_curves.png)

*Figure 3: Five-seed training and 2024 validation MSE trajectories (`results/final/{PAIR}/seed_*.json`). Loss drops rapidly in the first 10 epochs and converges tightly across seeds before early stopping restores the best validation-MSE checkpoint.*

All LSTMs are trained with Adam, MSE loss on standardized targets, batch size `256` (shuffling self-contained lookback windows strictly within the training split), gradient clipping at norm `1.0`, and up to `50` epochs with early stopping after `5` epochs without validation-MSE improvement. For the Residual LSTM (`results_ablation/residual/`), the same training loop minimizes MSE on standardized HAR-D residuals $`y_{t+1} - \hat{y}^{\text{HAR}}_{t+1}`$, achieving lower 2024 validation MSE than both HAR-D and the Direct LSTM on all three pairs.

### Hyperparameter Tuning

![Three-panel scatter plot showing 2024 validation MSE across all 20 random-search trials per currency pair grouped by input window length N (12h, 24h, 48h, 120h) and colored by learning rate (1e-4, 3e-4, 1e-3), compared against the dashed HAR-D validation baseline.](figures/window_sensitivity.png)

*Figure 4: 20-trial random search sensitivity across input window length $N$ and learning rate (`results/search/{PAIR}/summary.json`).*

For each currency pair independently, we ran a **20-trial random search** without replacement (`search_seed = 413`) over the 216-configuration grid (`N ∈ {12, 24, 48, 120}`, `hidden ∈ {16, 32, 64}`, `layers ∈ {1, 2}`, `dropout ∈ {0.0, 0.1, 0.3}`, `lr ∈ {1e-4, 3e-4, 1e-3}`), selecting strictly by 2024 validation MSE of the Direct LSTM and reusing the selected configuration for the Residual LSTM and No-HAR ablation without re-tuning:
- **EUR/USD:** `N = 48, hidden = 32, layers = 2, dropout = 0.1, lr = 1e-3` (`13,729` LSTM params)
- **USD/CAD:** `N = 24, hidden = 32, layers = 1, dropout = 0.0, lr = 1e-3` (`5,281` LSTM params)
- **USD/JPY:** `N = 12, hidden = 32, layers = 1, dropout = 0.0, lr = 1e-3` (`5,281` LSTM params)

Each chosen configuration was retrained across **5 random seeds (`0..4`)** to report 5-seed mean ± std and 5-seed ensemble predictions.

---

## Results

### Quantitative Evaluation Measures

All models are evaluated on identical 2025 test hours using three complementary metrics:
1. **MSE on $\log \text{RV}$:** Symmetric squared error directly matching the training objective.
2. **QLIKE (Quasi-Likelihood) loss** on variance forecasts $`\hat{\sigma}_t^2 = \exp(2\hat{y}_t)`$:

```math
\text{QLIKE} = \frac{1}{T}\sum_{t=1}^{T}\left(\frac{\sigma_t^2}{\hat{\sigma}_t^2} - \log\frac{\sigma_t^2}{\hat{\sigma}_t^2} - 1\right)
```

   QLIKE is robust to noisy realized volatility proxies and penalizes **underestimating** volatility more heavily than overestimating it, reflecting risk-management costs.
3. **Out-of-sample $R^2$ on $\log \text{RV}$:** Measures fraction of log-volatility variance explained.

Statistical significance of 5-seed ensemble differences against HAR-D is tested with two-sided **Diebold–Mariano (DM)** tests using 24-lag Bartlett HAC standard errors (and zero-masked chronological HAC for subgroup slices).

### Quantitative & Qualitative Results

#### Main Comparison & Feature Ablations (2024 Validation & 2025 Test)

| Pair | Model | Val MSE | Test MSE (5-seed) | Ens. MSE (DM $p$ vs HAR-D) | Test QLIKE (5-seed, naive) | Test $R^2$ |
|---|---|---:|---:|---:|---:|---:|
| **EUR/USD** (`n=5,707`) | HAR-D | 0.0834 | 0.0807 | — | 0.3205 | 0.674 |
| | **Residual LSTM** | **0.0785** | **0.0787 ± 0.0007** (`-2.50%`, 5/5) | **0.0776** (`p = 2.0e-5`) | 0.3206 ± 0.0062 | **0.682** |
| | Direct LSTM | 0.0809 | 0.0792 ± 0.0005 (`-1.81%`, 5/5) | 0.0782 (`p = 0.0026`) | **0.3128 ± 0.0031** | 0.680 |
| | No-HAR LSTM | 0.0813 | 0.0799 ± 0.0007 (`-0.92%`, 5/5) | 0.0789 (`p = 0.027`) | 0.3240 ± 0.0064 | 0.677 |
| **USD/CAD** (`n=5,825`) | HAR-D | 0.0668 | 0.0729 | — | 0.2946 | 0.717 |
| | **Residual LSTM** | **0.0654** | **0.0708 ± 0.0006** (`-2.88%`, 5/5) | **0.0706** (`p = 3.7e-5`) | **0.2843 ± 0.0065** | **0.725** |
| | Direct LSTM | 0.0696 | 0.0739 ± 0.0007 (`+1.48%`, 0/5) | 0.0727 (`p = 0.86`) | 0.2999 ± 0.0061 | 0.713 |
| | No-HAR LSTM | 0.0701 | 0.0746 ± 0.0008 (`+2.42%`, 0/5) | 0.0736 (`p = 0.41`) | 0.2968 ± 0.0037 | 0.710 |
| **USD/JPY** (`n=5,848`) | HAR-D | 0.1139 | 0.0829 | — | 0.2994 | 0.605 |
| | **Residual LSTM** | **0.1074** | **0.0803 ± 0.0005** (`-3.18%`, 5/5) | **0.0798** (`p = 3.3e-9`) | **0.2922 ± 0.0025** | **0.618** |
| | Direct LSTM | 0.1112 | 0.0839 ± 0.0002 (`+1.19%`, 0/5) | 0.0830 (`p = 0.98`) | 0.3069 ± 0.0022 | 0.601 |
| | No-HAR LSTM | 0.1130 | 0.0868 ± 0.0008 (`+4.63%`, 0/5) | 0.0860 (`p = 1.4e-4`) | 0.3290 ± 0.0064 | 0.587 |

#### Subgroup Diagnosis (Sessions & Prior-Hour Returns)

![Six-panel bar chart comparing percentage 2025 test MSE change versus HAR-D for the 5-seed Direct LSTM (blue) and Residual LSTM (teal) ensembles across EUR/USD, USD/CAD, and USD/JPY. Top row by five UTC trading sessions shows Direct LSTM losing in quiet Asian and Rollover hours while Residual LSTM beats HAR-D in all 15 session cells. Bottom row by prior-hour signed return buckets shows Residual LSTM beating HAR-D in all 9 buckets, especially after large drops and rallies.](figures/ablation_c_regime_leverage.png)

*Figure 5: Subgroup MSE change vs. HAR-D across UTC sessions and prior-hour signed return $R_t$ buckets (`results_ablation/regime_leverage/summary.json`).*

- **Direct LSTM vs. Residual LSTM:** The Direct LSTM beats HAR-D during active London–NY overlap hours (`-4.1%` to `-7.1%`) on all pairs, but loses during quiet Asian (`00–06 UTC`, `+1.8%` to `+4.8%`) and Rollover (`20–23 UTC`, `+3.5%` to `+6.0%`) hours. The Residual LSTM eliminates every quiet-hour loss, beating HAR-D in **all 15/15 session cells** and **all 9/9 prior-return buckets** (up to `-6.9%` after large USD/JPY drops, `p = 0.0049`).
- **Explicit HAR features help:** Dropping the 24h/120h/504h HAR averages (No-HAR LSTM) worsens MSE relative to the Direct LSTM on every pair (ensemble DM `p < 0.03`).

#### QLIKE Variance-Bias Correction (Jensen's Inequality)

![Three-panel bar chart comparing 2025 test QLIKE across EUR/USD, USD/CAD, and USD/JPY for HAR-D, 5-seed Direct LSTM, and 5-seed Residual LSTM under naive exp(2y_hat) (gray), train-only Gaussian correction (blue), and exact train-only Duan smearing (teal). Exact Duan smearing cuts QLIKE by 11.8% to 13.6% across every model and pair, with Residual LSTM plus Duan smearing beating HAR-D plus Duan smearing on all three pairs.](figures/qlike_bias_correction.png)

*Figure 6: Train-only variance-scale bias correction on 2025 test QLIKE (`results_ablation/qlike_bias/summary.json`).*

- Because MSE on $`\log \text{RV}`$ estimates $`\mathbb{E}[\log \text{RV}]`$, naive $`\exp(2\hat{y})`$ systematically underestimates $`\mathbb{E}[\text{RV}^2]`$ by Jensen's inequality. Applying strictly train-only **Duan smearing** ($`\hat{c}_{\text{Duan}} \approx 1.23\times\text{--}1.35\times`$, consistently exceeding Gaussian $`\exp(2\,\text{MSE}_{\text{train}}) \approx 1.16\times\text{--}1.20\times`$ due to heavy-tailed residuals) cuts 2025 test QLIKE by **11.8%–13.6%** across every model and pair (all DM `p < 6e-4`) without changing MSE. After Duan smearing, Residual LSTM beats HAR-D on QLIKE on **all three pairs** (EUR/USD `0.2771` vs `0.2790`, ens `0.2752`; USD/CAD `0.2495` vs `0.2588`, ens `0.2490` `p = 0.014`; USD/JPY `0.2576` vs `0.2600`, ens `0.2566`).

#### Five-Minute RV Robustness Check
Recomputing hourly RV from 12 clock-aligned 5-minute returns on the identical hours (`results/rv5min/comparison.json`) increases baseline MSE across all pairs due to coarser sampling, but preserves the qualitative Direct LSTM ranking: it still wins on EUR/USD (`-1.82%` MSE, 5/5 seeds, DM `p = 0.0074`; `-2.76%` QLIKE), trails on USD/CAD (`+0.70%` MSE, `p = 0.52`), and slightly edges HAR-D on USD/JPY MSE (`-0.79%`, `p = 0.080`) while trailing on QLIKE (`+1.24%`).

### Justification That Performance Is Reasonable

1. **Consistent, statistically significant gains over a strong linear benchmark:** HAR-D already encodes multi-horizon persistence plus 23 exact hour-of-day dummies in just 28 parameters, reducing test MSE by ~37%–41% vs. last-hour persistence (`R^2` `0.61–0.72`). Beating HAR-D by `2.50%–3.18%` MSE across all 3 pairs and all 5/5 seeds (`p <= 3.7e-5`)—while also winning 2024 validation MSE on every pair—is strong evidence that the Residual LSTM learns genuine nonlinear structure.
2. **Clear structural explanation for why Residual LSTM beats Direct LSTM:** Smooth `sin`/`cos` clock inputs blur sharp intraday liquidity transitions at quiet Asian and NY rollover hours, whereas HAR-D's 23 exact hour dummies nail those steps. Anchoring on HAR-D lets the compact LSTM focus its parameters on asymmetric directional shocks ($R_t$) and nonlinear residual dynamics.
3. **Bias correction explains QLIKE behavior:** The `11.8%–13.6%` QLIKE reduction from Duan smearing is roughly **4× larger** than the gap between model architectures—demonstrating that properly inverting the log-RV transform is critical for asymmetric variance losses. Modest absolute $R^2$ lifts (`+0.008–0.013`) match prior intraday FX and equity volatility literature.

---

## Ethical Considerations & Limitations

- **Financial misuse & risk underestimation:** Volatility forecasts estimate expected *magnitude* of price moves rather than direction, so they are not standalone trading signals. However, practitioners use volatility forecasts for derivative pricing, position sizing, and portfolio hedging; underestimating future volatility can induce excessive leverage and severe financial losses for traders and clients.
- **Unscheduled exogenous shocks & interpretability:** Backward-looking price models cannot foresee sudden policy or geopolitical announcements—as seen in the `2025-04-02 20:00 UTC` U.S. tariff shock (~15× RV jump). Neural residuals are also less transparent than linear HAR-D coefficients, making it harder for practitioners to diagnose when to distrust forecasts during unusual regimes.
- **Regime non-stationarity, single-feed data, and scope:** Models and Duan smearing constants were fit once on `2016–2023` and kept frozen through `2024–2025` (despite large regime shifts such as turbulent 2024 vs. calmer 2025 USD/JPY). Data comes from a single broker's bid-only feed (Dukascopy), excludes cross-pair spillovers and bid–ask spreads, and covers three liquid USD majors; results should not be assumed to generalize to illiquid currencies or translate automatically into trading profits.

---

## Authors

- **William Penn:** Data pipeline verification, 5-minute RV robustness check, Ablation A (Residual & No-HAR LSTMs), model architecture diagram & final report writing/editing.
- **Victor Jiang:** Repository setup, Dukascopy mirror downloader & UTC verification, PyTorch windowed dataset, compact LSTM training/search pipeline, Ablation B (QLIKE bias correction) & Ablation C (regime/leverage diagnosis), verification tooling, and Results/Discussion/Limitations writing.
- **Bastien Wu:** HAR-D baseline specification, evaluation metrics (MSE/QLIKE), project framing, Background & Data sections, and final report writing/editing.

---

## Reproducing the Code

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/). Raw data (`data/`) is not committed to Git.

```bash
# Install dependencies
uv sync --extra dev

# Download 2016-2025 1-min bid candles & preprocess
uv run python -m fx_vol.data.download --source hf --pairs EURUSD USDCAD USDJPY
uv run python -m fx_vol.data.preprocess --pairs EURUSD USDCAD USDJPY

# Run HAR-D baseline, 20-trial LSTM search, and 5-seed evaluation
uv run python -m fx_vol.train har --pairs EURUSD USDCAD USDJPY
uv run python -m fx_vol.train search --pair EURUSD --trials 20 --search-seed 413
uv run python -m fx_vol.train eval-seeds --pair EURUSD --seeds 0 1 2 3 4

# Run Ablation A (No-HAR + Residual LSTM), Ablation B (Duan QLIKE bias), Ablation C, and 5-min RV check
uv run python -m fx_vol.ablation --variant residual --pair EURUSD
uv run python -m fx_vol.ablation --variant no_har --pair EURUSD
uv run python -m fx_vol.ablation_b run-pair --pair EURUSD
uv run python -m fx_vol.ablation_b summarize
uv run python -m fx_vol.ablation_c

# Regenerate core figures & run full test suite
uv run python -m fx_vol.plots
uv run python -m fx_vol.analysis
uv run pytest -v
```
