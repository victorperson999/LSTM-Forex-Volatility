# Predicting Hourly Forex Volatility with Compact LSTMs

**CSC413 Final Project (University of Toronto)** — William Penn, Victor Jiang, Bastien Wu

> **Teammates & Repo Docs:** [TODO.md](TODO.md) (open tasks) · [TRAINING_PROCESS.md](TRAINING_PROCESS.md) (detailed training guide) · [DATA_SOURCES.md](DATA_SOURCES.md) (data provenance) · [LOGS.md](LOGS.md) (work log)

---

## Introduction

We build a compact **Long Short-Term Memory (LSTM)** neural network to forecast next-hour **log realized volatility** ($\log \text{RV}$) for three major foreign exchange (FX) currency pairs: **EUR/USD**, **USD/CAD**, and **USD/JPY**. Predicting exchange rate direction is notoriously difficult, whereas volatility clusters over time and follows strong intraday trading-session cycles. We train one compact LSTM per currency pair and benchmark it directly against the standard hourly **Heterogeneous Autoregressive with hour-of-day dummies (HAR-D)** linear model on identical chronological splits.

---

## Model

### Architecture & Forward Pass

![Compact sequence-to-one LSTM architecture diagram showing zero initial state, N unrolled hourly steps each taking all 7 input features (log RV, 24h/120h/504h HAR averages, hourly log return, and sin/cos hour of day), dropout on the final hidden state h_t, a linear projection from 32 units to 1 scalar with no activation, and train-only unstandardization to output the next-hour log RV forecast.](figures/model_architecture.png)

*Figure 1: Forward pass of our sequence-to-one compact LSTM (`src/fx_vol/models/lstm.py`). Each hourly step receives all 7 input features, starting from zero hidden and cell states. After reading $N$ trading hours, dropout is applied strictly to the top-layer final hidden state $h_t$, followed by a linear head with no output activation. At evaluation time, the standardized output is unstandardized back to the original $\log\text{RV}$ scale using training-set statistics.*

In plain terms, the forward pass runs in four steps:
1. **Input window (`N x 7`):** Slice the previous $N$ valid trading hours (`N = 48` for EUR/USD, `24` for USD/CAD, `12` for USD/JPY), with the first 5 features standardized using 2016–2023 training statistics and the 2 cyclical clock features kept in `[-1, 1]`.
2. **Recurrent encoding:** Starting from zero hidden and cell states $(h_0, c_0) = (0, 0)$, the LSTM reads the window hour by hour (1 layer for USD/CAD and USD/JPY; 2 stacked layers for EUR/USD, hidden size `32`) and extracts only the top layer's final hidden state $h_t \in \mathbb{R}^{32}$.
3. **Dropout & Linear head:** Apply `Dropout(p)` to $h_t$ during training (`p = 0.1` for EUR/USD; `p = 0.0` for USD/CAD and USD/JPY; disabled at evaluation) and project linearly via $\mathbf{w}^\top \mathrm{Dropout}(h_t) + b$ with no output activation because $\log \text{RV}$ can take any real value.
4. **Unstandardize:** Convert the standardized prediction back to original $\log \text{RV}$ units ($\hat{y}_{t+1} = \hat{z}_{t+1}\sigma_y + \mu_y$) before computing evaluation metrics.

### Parameter Count

Every trainable parameter comes from the four LSTM gates (input, forget, cell candidate, output) plus the final linear projection:

| Model Configuration | Pairs Used | Layer-by-Layer Breakdown | Total Trainable Parameters |
|---|---|---|---:|
| **1-layer LSTM (`h=32`)** | USD/CAD, USD/JPY | LSTM layer 0: $4 \times (32 \times 7 + 32 \times 32 + 2 \times 32) = 5{,}248$<br>Linear head (`32 -> 1`): $32 + 1 = 33$ | **5,281** |
| **2-layer LSTM (`h=32`)** | EUR/USD | LSTM layer 0: $5{,}248$<br>LSTM layer 1: $4 \times (32 \times 32 + 32 \times 32 + 2 \times 32) = 8{,}448$<br>Linear head (`32 -> 1`): $33$ | **13,729** |
| **HAR-D OLS Baseline** | All 3 pairs | Intercept ($1$) + 4 HAR lags ($y_t, \bar{y}^{(24)}, \bar{y}^{(120)}, \bar{y}^{(504)}$) + 23 hour-of-day dummies | **28** |

### Test-Set Examples (One Successful, One Unsuccessful)

![Two EUR/USD 2025 test-set case studies plotted alongside their preceding 36 hours of realized log RV: on the left, a successful calm-session forecast on 2025-01-27 05:00 UTC where the LSTM error is 0.0001; on the right, an unsuccessful forecast on 2025-04-02 20:00 UTC during an abrupt US tariff announcement shock where realized volatility jumped roughly 15x and both LSTM and HAR-D severely underestimated the spike.](figures/test_case_studies.png)

*Figure 2: Two real EUR/USD forecasts from the untouched 2025 test set (`results/analysis/subgroup_summary.json`).*

- **Successful example (`EUR/USD`, `2025-01-27 05:00 UTC` — Asian session):** Actual $\log\text{RV} = -7.3796$; 5-seed LSTM forecast $= -7.3797$ (absolute error `0.0001`); HAR-D forecast $= -7.4143$ (absolute error `0.0347`). During normal intraday cycling, the LSTM accurately tracks both the recent volatility trajectory and the quiet session level.
- **Unsuccessful example (`EUR/USD`, `2025-04-02 20:00 UTC` — NY close rollover):** Actual $\log\text{RV} = -4.8031$; 5-seed LSTM forecast $= -7.4988$ (absolute error `2.696`); HAR-D forecast $= -7.4796$ (absolute error `2.676`). This hour coincided with the unscheduled US reciprocal tariff announcement right at the normally quiet `20:00 UTC` close, causing realized volatility to jump **~14.8×** in a single hour. Because both models use only historical price data, neither can anticipate exogenous policy shocks (the exact same `2025-04-02 20:00 UTC` hour was also USD/JPY's worst test error).

---

## Data

### Source

We use 10 years (`2016-01-01` to `2025-12-31` UTC) of 1-minute **Dukascopy Bank SA** bid-price candles (bid closing price) for EUR/USD, USD/CAD, and USD/JPY. Because direct requests to `datafeed.dukascopy.com` timed out locally and Dukascopy's newer endpoint sits behind an AWS WAF challenge, our downloader pulls the verified public Hugging Face mirror [`loppy03/fx-ticks-dukascopy`](https://huggingface.co/datasets/loppy03/fx-ticks-dukascopy) (120/120 complete months per pair, ~11.0M bars total). We converted its `Europe/London - 5h` wall-clock timestamps back to exact UTC and cross-checked against an independent raw Dukascopy UTC tick archive ([`Henrik404/dukascopy-ticks`](https://huggingface.co/datasets/Henrik404/dukascopy-ticks)), verifying a **100.000% exact bid-close match (`0.000000` max error across 62,494 minutes spanning both spring and autumn DST switches)**. Raw and processed market data (`data/`) are excluded from Git via `.gitignore`; full provenance details are in [DATA_SOURCES.md](DATA_SOURCES.md).

*Coverage note:* Feb–Jul 2023 has sparser afternoon bar counts in the mirror (`10:00–23:00 UTC` missing hourly blocks, yielding ~322k bars in 2023 vs. ~372k in other years). This sits strictly inside the 8-year training split; 2024 validation and 2025 test have full coverage (~371k–372k bars/year).

### Summary Statistics

| Pair | Raw 1-Min Bars | Retained Complete Hours | Train 2016–2023 Targets (`mean ± std` of $\log\text{RV}$) | Val 2024 Targets | Test 2025 Targets |
|---|---:|---:|---|---|---|
| **EUR/USD** | 3,670,904 | 55,492 | 43,674 (`-7.179 ± 0.549`) | 5,488 (`-7.421 ± 0.517`) | 5,707 (`-7.134 ± 0.497`) |
| **USD/CAD** | 3,653,226 | 52,992 | 41,205 (`-7.148 ± 0.514`) | 5,339 (`-7.554 ± 0.448`) | 5,825 (`-7.462 ± 0.507`) |
| **USD/JPY** | 3,668,621 | 55,126 | 42,861 (`-7.091 ± 0.530`) | 5,794 (`-7.023 ± 0.593`) | 5,848 (`-6.925 ± 0.458`) |

Across all 11.0M bars, preprocessing recorded `0` invalid OHLC candles, `0` zero-volume flat bars, and `0` zero-RV hours (`5,944` to `8,424` incomplete `<60`-return hours dropped per pair).

### Data Transformations

1. **Close-availability alignment & validation:** Shift candle open times by +1 minute (close-availability time in UTC), sort, drop exact duplicates, assert unique timestamps, and verify OHLC ordering and positivity.
2. **Realized volatility target:** Compute exact 1-minute log returns $r_m = \log P_m - \log P_{m-1}$ strictly where $\Delta t = 60\text{s}$ (no price interpolation). Keep only complete hours with **exactly 60 valid returns** and $v_h = \sum r_m^2 > 0$, then compute $y_h = \log\sqrt{v_h}$.
3. **Feature engineering (7 features per hour):** $y_i$, rolling valid-hour HAR averages over 24h (1 day), 120h (1 week), and 504h (1 month), signed hourly log return $R_i = \sum r_m$, and cyclical hour-of-day $\sin(2\pi\tau_i/24), \cos(2\pi\tau_i/24)$.
4. **Train-only standardization (no augmentation):** Standardize the first 5 features and target $y$ using mean and standard deviation fit **strictly on non-NaN 2016–2023 training rows**. We intentionally use no data augmentation because adding synthetic noise or warping timestamps would distort realized variance.

### Train / Validation / Test Split

Random splitting in financial time series leaks future volatility regimes and macro shocks into training. We therefore use a strict **chronological split** by target hour $t+1$:
- **Training set (~80%):** `2016–2023`
- **Validation set (~10%):** `2024` (used for early stopping and hyperparameter selection)
- **Test set (~10%):** `2025` (held out strictly for final evaluation)

Because the 504-hour monthly HAR average requires 503 warmup hours and the longest LSTM window is $N = 120$, we lock the first evaluated target index to $t + 1 \ge 623$ ($503 + 120$). This guarantees zero `NaN` window reads and ensures HAR-D and every LSTM window length (`12, 24, 48, 120`) are trained and evaluated on the **exact same target hours**.

---

## Training

### Final Model Training Curves

![Three-panel chart of training and validation MSE curves across all 5 final random seeds for EUR/USD, USD/CAD, and USD/JPY, with dotted green horizontal lines marking the HAR-D validation MSE baseline and red dots marking each best checkpoint epoch.](figures/training_curves.png)

*Figure 3: Final 5-seed training and 2024 validation MSE curves (`results/final/{PAIR}/seed_*.json`). Loss drops smoothly over the first 10 epochs and converges tightly across all 5 seeds before early stopping triggers (patience `5`, restoring the exact best validation-MSE checkpoint).*

All models were trained with Adam, MSE loss on standardized $\log\text{RV}$, batch size `256` (shuffling self-contained windows within the training split only), gradient clipping at norm `1.0`, and max `50` epochs. Notably, on USD/CAD 2024 validation MSE is lower than 2016–2023 training MSE because 2024 was calmer than prior COVID/oil shock years, whereas on USD/JPY 2024 validation MSE is higher due to Bank of Japan interventions and the August 2024 yen carry-trade unwind.

### Hyperparameter Tuning

![Three-panel scatter plot showing 2024 validation MSE across all 20 random-search trials per currency pair grouped by input window length N (12h, 24h, 48h, 120h) and colored by learning rate (1e-4, 3e-4, 1e-3), compared against the dashed HAR-D validation baseline.](figures/window_sensitivity.png)

*Figure 4: 20-trial random search sensitivity across input window length $N$ and learning rate (`results/search/{PAIR}/summary.json`).*

For each currency pair separately, we sampled **20 unique configurations without replacement** (`search_seed = 413`) from the 216-configuration grid in Proposal Table 1:
- Input length $N \in \{12, 24, 48, 120\}$ hours
- Hidden size $\in \{16, 32, 64\}$
- LSTM layers $\in \{1, 2\}$
- Dropout rate $\in \{0.0, 0.1, 0.3\}$
- Learning rate $\in \{10^{-4}, 3 \times 10^{-4}, 10^{-3}\}$

Configurations were ranked strictly by **2024 validation MSE** without touching the 2025 test set. Across all three pairs, `lr = 1e-4` consistently underfit within 50 epochs while `lr = 1e-3` won every pair, and shorter windows (`12h–48h`) outperformed `120h` because the three HAR averages already supply long-horizon memory. The best configuration per pair was retrained across **5 random seeds (`0..4`)** to report mean ± standard deviation on 2025 test:
- **EUR/USD:** `N=48, hidden=32, layers=2, dropout=0.1, lr=1e-3`
- **USD/CAD:** `N=24, hidden=32, layers=1, dropout=0.0, lr=1e-3`
- **USD/JPY:** `N=12, hidden=32, layers=1, dropout=0.0, lr=1e-3`

---

## Results

### Quantitative Evaluation Measures

We evaluate all forecasts on the untouched 2025 test set (and 2024 validation) using two complementary metrics on identical target hours:
1. **MSE on $\log \text{RV}$:** Symmetric squared error directly matching the training objective.
2. **QLIKE (Quasi-Likelihood) loss** on variance ($\sigma_t^2 = \exp(2y_t)$, $\hat{\sigma}_t^2 = \exp(2\hat{y}_t)$):
   $$\text{QLIKE} = \frac{1}{T}\sum_{t=1}^{T}\left(\frac{\sigma_t^2}{\hat{\sigma}_t^2} - \log\frac{\sigma_t^2}{\hat{\sigma}_t^2} - 1\right)$$
   QLIKE is robust to noisy volatility proxies and penalizes **underestimating** volatility much more heavily than overestimating it, matching real risk-management costs.

### Quantitative & Qualitative Results

| Pair (`n` test) | Persistence MSE | HAR-D Test MSE | LSTM 5-Seed Mean MSE | LSTM 5-Seed Ens MSE | HAR-D Test QLIKE | LSTM 5-Seed Mean QLIKE | DM Test (Ens vs HAR-D MSE) |
|---|---:|---:|---:|---:|---:|---:|---|
| **EUR/USD** (`5,707`) | 0.12526 | 0.08066 | **0.07920 ± 0.00053** | **0.07817** | 0.32053 | **0.31275 ± 0.00306** | `z = -3.02`, **`p = 0.0026`** |
| **USD/CAD** (`5,825`) | 0.12262 | **0.07286** | 0.07394 ± 0.00071 | **0.07273** | **0.29456** | 0.29994 ± 0.00614 | `z = -0.17`, `p = 0.862` |
| **USD/JPY** (`5,848`) | 0.13661 | **0.08294** | 0.08393 ± 0.00022 | 0.08296 | **0.29939** | 0.30689 ± 0.00220 | `z = +0.02`, `p = 0.981` |

*(On turbulent 2024 validation, LSTM also beat HAR-D across all 5/5 seeds on both **EUR/USD** [`0.08095` vs `0.08339` MSE; `0.30828` vs `0.32372` QLIKE] and **USD/JPY** [`0.11117` vs `0.11391` MSE; `0.64189` vs `0.67633` QLIKE, -5.1%].)*

![Four-panel bar chart comparing HAR-D and 5-seed LSTM mean plus/minus std on 2024 validation and 2025 test MSE and QLIKE across EUR/USD, USD/CAD, and USD/JPY.](figures/har_vs_lstm_results.png)

*Figure 5: Overall HAR-D vs. tuned compact LSTM performance across 2024 validation and 2025 test.*

![Two-panel bar chart showing percentage 2025 test MSE change of the 5-seed LSTM relative to HAR-D (negative means LSTM is better): Panel A by UTC trading session shows LSTM winning across all three pairs during London, London-NY overlap (-4.1% to -7.1%), and NY afternoon while losing during quiet Asian and Rollover hours; Panel B by prior-hour signed return shows LSTM winning across all three pairs after large drops and large rallies.](figures/session_regime_breakdown.png)

*Figure 6: Subgroup analysis on 2025 test predictions (`results/analysis/subgroup_summary.json`).*

**Qualitative takeaways:**
- **EUR/USD (most liquid FX pair):** LSTM beats HAR-D on **all 5/5 seeds** on both test MSE (`-1.8%`) and test QLIKE (`-2.4%`), and the 5-seed ensemble beats HAR-D with strong statistical significance (`p = 0.0026`).
- **Clear session & directional structure across all 3 pairs:** Slicing 2025 test errors reveals that the LSTM consistently beats HAR-D on **all three pairs** during active Western trading hours—especially the **London–NY overlap (`12–15 UTC`, `-4.1%` to `-7.1%` MSE)**—and right after **large directional price moves ($R_t$ in the top/bottom 15%)**, which HAR-D ignores.
- **Why HAR-D edges ahead overall on USD/CAD and calm 2025 USD/JPY:** HAR-D wins during quiet **Asian (`00–06 UTC`)** and **Rollover (`20–23 UTC`)** hours.

### Justification That Performance Is Reasonable

1. **Strong forecasting skill over naive benchmarks:** Both models cut 2025 test MSE by **37% to 41%** compared to naive last-hour persistence (`0.123–0.137`) and by **65% to 79%** compared to constant-mean forecasting, achieving out-of-sample $R^2$ of `0.60–0.72` with well-calibrated slopes (`0.956` EUR/USD, `0.978` USD/CAD, `1.001` USD/JPY).
2. **HAR-D is a notoriously strong baseline:** Linear HAR-D already encodes daily/weekly/monthly persistence plus 23 exact hour-of-day dummies in just 28 parameters. Narrow margins—and pair/regime-dependent wins—match prior volatility forecasting literature (Zhang et al. 2024; Wang & Lu 2024; Alexandridis et al. 2024).
3. **Concrete explanation for the gap on USD/CAD & 2025 USD/JPY:** Two measurable mechanisms explain why single-seed LSTM slightly trailed HAR-D overall on those two pairs:
   - **Single-seed optimization variance:** Averaging the 5 seeds removes `~0.001` MSE across every pair, erasing the entire overall gap on USD/CAD (`0.07273` vs `0.07286`, `p = 0.86`) and USD/JPY (`0.08296` vs `0.08294`, `p = 0.98`).
   - **Clock representation at quiet rollover:** HAR-D has 23 exact one-hot hour dummies that fit abrupt step drops at `20:00–22:00 UTC` NY rollover effortlessly, whereas the LSTM receives only smooth `sin`/`cos` waves.

---

## Ethical Considerations & Limitations

- **Financial misuse & risk underestimation:** Volatility forecasts measure expected *magnitude* of price movement, not direction, so they are not standalone trading signals. However, practitioners use volatility estimates for position sizing, hedging, and derivative pricing. Underestimating future volatility—especially during sudden shocks—can cause traders or institutions to take excessive leverage, exposing themselves and clients to severe financial losses.
- **Shock-period unreliability & interpretability:** Average test metrics mask sharp failures during unscheduled macro or geopolitical events (as illustrated by the `2025-04-02` tariff shock in Figure 2), precisely when reliable risk estimates matter most. Because an LSTM is less transparent than a 28-parameter linear HAR model, users have a harder time diagnosing when to distrust its output.
- **Data & scope limitations:** Because spot FX is decentralized, a single provider's bid feed (Dukascopy) does not represent every venue's quotes, and our results cover only three highly liquid major pairs—they should not be assumed to generalize to emerging-market or illiquid currencies. Additionally, the mirror had sparser afternoon coverage in Feb–Jul 2023 inside the training split, and raw data is never redistributed in this repository.

---

## Authors

- **William Penn:** Data pipeline design, Dukascopy/mirror data validation and preprocessing audit, Data section summary statistics, and report writing/editing.
- **Victor Jiang:** Repository setup, downloader & UTC verification, PyTorch windowed dataset, compact LSTM architecture, training loop, 20-trial hyperparameter search, 5-seed evaluation, subgroup/DM analysis & figures, and verification tooling.
- **Bastien Wu:** HAR-D baseline specification, evaluation metric design (MSE and QLIKE), test-set interpretation/discussion analysis, and report writing/editing.

*(Work split reflects planned and completed contributions; teammates will update final exact writing/analysis roles before final report submission.)*

---

## Reproducing the Code

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/). Raw data (`data/`) is not committed to Git.

```bash
# Install environment
uv sync --extra dev

# Download 2016-2025 1-min bid candles & preprocess (~40s total)
uv run python -m fx_vol.data.download --source hf --pairs EURUSD USDCAD USDJPY
uv run python -m fx_vol.data.preprocess --pairs EURUSD USDCAD USDJPY

# Run HAR-D baseline, 20-trial LSTM search, and 5-seed test evaluation
uv run python -m fx_vol.train har --pairs EURUSD USDCAD USDJPY
uv run python -m fx_vol.train search --pair EURUSD --trials 20 --search-seed 413
uv run python -m fx_vol.train eval-seeds --pair EURUSD --seeds 0 1 2 3 4

# Regenerate all figures & run tests
uv run python -m fx_vol.plots
uv run python -m fx_vol.analysis
uv run pytest -v
```
