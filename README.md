# Forex LSTM Replication — Yıldırım, Toroslu & Fiore (2021)

> **Unofficial replication and extension** of **Yıldırım, D. C., Toroslu, I. H., & Fiore, U. (2021), "Forecasting directional movement of Forex data using LSTM with technical and macroeconomic indicators", *Financial Innovation* 7:1** ([paper PDF](Forex%20LSTM.pdf)).

## Overview & Key Takeaway

The original paper trains two LSTM deep learning models on daily EUR/USD data—one using **macroeconomic indicators** (inflation, interest rates, S&P 500, DAX) and one using **technical price-chart indicators** (moving averages, RSI, MACD, Bollinger Bands, CCI)—and combines them with a rule-based hybrid layer to predict whether EUR/USD will rise, fall, or stay flat **1, 3, or 5 days ahead**. The authors report an average **73.6% (`68.3%–79.4%`) `profit_accuracy`** across horizons and conclude the hybrid model can support profitable FX trading.

This repository replicates the study in **Python / TensorFlow**, then extends it with cleaner feature engineering, multi-seed ensembling, and a leak-free, cost-adjusted trading simulation over 2006–2023. **Bottom line:** we found **no reliable trading or profit edge** after costs, and strong evidence that the paper's headline numbers were likely driven by a lenient scoring metric (`profit_accuracy`) combined with single-seed variance on low-trade configurations.

## Setup & Data

Install dependencies:

```bash
pip install -r requirements.txt
```

The original Bloomberg Terminal CSV exports used to generate the pre-logged `results/` are **not included** in this repository due to Bloomberg data licensing restrictions (`data/` is git-ignored).

> **Note on reproducibility:** The pre-logged numbers in `results/` (and the tables below) were produced on Bloomberg Terminal exports. Re-running on the free public equivalents fetched by `scripts/fetch_public_data.py` may differ slightly due to differences in holiday calendars, FX fixing conventions, and monthly vs. daily macro series.

### Fetching free public data

Run the bundled data script to download free public equivalents (EUR/USD OHLC, S&P 500, and DAX from Yahoo Finance; Fed Funds, US CPI, EU HICP, German 10Y yield, and pre-2004 EUR/USD backfill from FRED; Euro Area 10Y yield from the ECB Data Portal), compute all technical indicators locally, and write the CSVs into `data/`:

```bash
python3 scripts/fetch_public_data.py
```

This creates the three files expected by [`forex_lstm/data.py`](forex_lstm/data.py):

| File | Date range | Used by |
|---|---|---|
| `data/training/EURUSD_ME_1Jan13_1Jan18.csv` | Jan 2013 – Jan 2018 | `run_experiments.py`, `run_improved.py` |
| `data/training/EURUSD_TE_1970_Sep2023.csv` | 1999 – Sep 2023 | `run_experiments.py`, `run_improved.py`, `run_afml.py` |
| `data/predicting/EURUSD_ME_1May23_4Sep23.csv` | May 2023 – Sep 2023 | Out-of-sample evaluation (`run_experiments.py`, `run_improved.py`) |

**Canonical CSV schema** (accepted directly by [`forex_lstm/data.py`](forex_lstm/data.py), with `YYYY-MM-DD` dates; original Bloomberg Terminal column headers and `DD/MM/YYYY` dates are also still accepted as a fallback):

- **Macroeconomic (`ME`) CSVs:** `Date`, `Close`, `InflationEU`, `InflationUS`, `InterestEU`, `InterestGER`, `FedFunds`, `SP500`, `DAX`.
- **Technical (`TE`) CSV:** `Date`, `Close`, `Open`, `High`, `Low`, `MA10`, `MACD`, `ROC2`, `Mom4`, `RSI10`, `BB_upper`, `BB_middle`, `BB_lower`, `CCI20` (plus optional `pctB`, `bollW`, which are derived from the Bollinger bands if omitted).

## Pipeline

```bash
python3 run_experiments.py     # paper replication grid -> results/*.csv
python3 run_improved.py        # stationary/ensembled v2/v3 variants
python3 run_afml.py            # AFML triple-barrier walk-forward evaluation
```

- `forex_lstm/data.py` — loads/merges the ME and TE CSVs on trading days,
  implements the paper's Algorithm 1 (histogram upper bound) and
  Algorithm 2 (entropy-maximizing threshold) for 3-class labeling
  (no_action / decrease / increase), and builds sliding windows.
- `forex_lstm/model.py` — the LSTM classifier, the paper's
  `profit_accuracy` metric, and the rule-based hybrid decision layer.
- `run_experiments.py` — full grid: horizons {1, 3, 5} days ahead,
  ME / TI / ME+TI baselines at {50, 100, 150, 200} epochs, the 4×4 hybrid
  epoch grid (paper Tables 7/11/15), and out-of-sample evaluation on
  May–Sep 2023.

## Faithful to the paper

- Feature sets (paper Table 1 + technical indicator list).
- Entropy-threshold labeling; our thresholds 0.00211 / 0.00390 / 0.00540
  vs the paper's 0.0023 / 0.0040 / 0.0055 (we have 1305 trading days
  2013–2018 vs their 1234 — different holiday calendar).
- 80/20 chronological split, no shuffling of the timeline.
- `profit_accuracy`: only predicted inc/dec count as transactions; a trade
  whose true class is no_action still counts as correct when the
  sub-threshold move went in the predicted direction.
- Hybrid rules: any no_action → no trade; agreement → trade; disagreement →
  higher softmax confidence wins (tie favors ME or TI per variant).

## Choices the paper does not specify

These are the usual reason replications fail — the paper never states them:

| Choice | Ours |
|---|---|
| Lookback window | 10 days |
| Architecture | LSTM(64) → Dropout(0.2) → Dense(3, softmax) |
| Optimizer / loss | Adam(1e-3), sparse categorical cross-entropy |
| Batch size | 32 |
| Scaling | MinMax fitted on the training split only |
| Seed | 42, 43, 44 (3 seeds per cell; the paper reports a single run) |

## Findings

### 1. Direct Paper Replication (`run_experiments.py`, 3 seeds)

**Metric shown below:** Mean **`profit_accuracy` (%)** on the 2017–2018 test split, averaged across the 4×4 training-epoch grid and 3 random seeds, for **1-day-, 3-day-, and 5-day-ahead** EUR/USD directional forecasts.

> **What is `profit_accuracy`?** Rather than standard 3-class accuracy, the paper scores *only* days where the model chooses to place a trade (`increase` or `decrease`), excluding `no_action` days from the denominator—and counts a trade as correct even when the actual move is tiny (true class `no_action`), as long as it moved in the predicted direction.

| Model / Variant | 1-day-ahead `profit_accuracy` | 3-day-ahead `profit_accuracy` | 5-day-ahead `profit_accuracy` |
|---|---|---|---|
| Paper hybrid (reported, Table 20) | 73.09% | 68.31% | 79.42% |
| Ours: hybrid (paper's confidence rule) | 50.0% | 57.6% | 55.7% |
| Ours: hybrid (agreement-only) | 49.5% | 60.5% | 66.2% |
| Ours: best single baseline (`ME-LSTM`, macro) | 54.6% | 57.6% | 63.8% |

**What this means:**
- **The 70–80% headline does not hold up on average.** Single-model baselines (`ME-LSTM` for macroeconomic features, `TI-LSTM` for technical features) match the paper's Table 20 closely, but the hybrid model averages roughly **50–66%** rather than **68–79%**.
- **Why single runs can look deceptively strong:** Individual cells in the 4×4 epoch grid *do* reach **90–100% `profit_accuracy`**, but only on **6–14 trades**—mirroring the paper's own 100%-accuracy cells with 8 transactions. Averaging 16 single-run cells is consistent with selection noise and lucky random seeds on low-trade cells rather than a repeatable signal.
- **Out-of-sample (May–Sep 2023):** Hybrid `profit_accuracy` sits at **43–57%**, showing no reliable edge.

### 2. Improved Stationary & Ensembled Models (`run_improved.py`, 5 seeds)

To test whether fixing the original setup's modelling flaws reveals a real edge, we built an improved pipeline (`v2/v3`):
- **Stationary features** (multi-scale log returns, rate differences/differentials, bounded oscillators, `%B`/`BollW`) so 2023 interest-rate and equity regimes remain in-distribution rather than extrapolating raw MinMax-scaled levels.
- **No threshold lookahead:** label thresholds computed on the training split only.
- **Longer technical history:** `TI` model additionally trained on full euro-era history (`1999+`, ~4,700 trading days).
- **Regularisation & ensembling:** early stopping on a chronological validation slice, class weights, a validation-tuned confidence filter, and **5-seed deep ensembling** (averaging predicted probabilities across seeds and models to smooth out random initialisation luck).

**Outcome** (full numbers in `results/improved_seeds.csv` and `results/improved_ensembles.csv`; raw softmax outputs in `results/v3_probs_h*.npz`):

- **No robust test-period edge:** Stationary features fix the 2023 scaling breakdown, but **2017 test-period `profit_accuracy` does not robustly exceed ~50–60% under any configuration** once lookahead and selection effects are removed.
- **Random seed variance dominates:** Identical configurations swing from **40% to 70% `profit_accuracy`** depending solely on the random seed. Ensembling averages out that variance and converges to **~50%**—consistent with no underlying edge.
- **Apparent 2023 out-of-sample wins are trend coincidence, not skill:** At the 5-day horizon, the macro ensemble reached 63–71% on May–Sep 2023 only because it predicted "decrease" on **46 of 57 trades** during a window where 58% of 5-day EUR/USD moves happened to be down.

**Conclusion:** With daily data and these feature sets, we find no reproducible directional edge in EUR/USD—consistent with the replication finding that the paper's 68–79% figures were likely driven by `profit_accuracy` metric inflation and single-run variance on low-trade cells.

### 3. Cost-Aware Walk-Forward Trading Simulation (`run_afml.py`, 2006–2023)

As a final reality check on whether technical indicators can generate actual trading profits after costs, we applied **Marcos López de Prado's** *Advances in Financial Machine Learning* (AFML) framework (`forex_lstm/afml.py`) to the full 1999–2023 technical history:
- **Realistic trade exits (triple-barrier labels):** each trade exits at a profit target or stop-loss of ±1 daily volatility, or after a 5-day time limit.
- **Leak-free evaluation:** purged expanding walk-forward across **nine 2-year test folds (2006–2023)** with a 5-day embargo and sample-uniqueness weights so training labels never overlap test trades.
- **Cost-aware sequential backtest:** non-overlapping trades with a **1 bp (0.01%)** round-trip transaction cost. All strategies were fixed a priori with no test-set tuning.

**Results across 1,291 non-overlapping trades (2006–2023):**

| Strategy | Win Rate (`hit%`) | Net Return (`bps/trade`) | Annualised Sharpe | Statistical Confidence (`PSR`) |
|---|---|---|---|---|
| Always long (buy-and-hold benchmark) | 50.3% | +1.1 | 0.10 | 67% |
| 20-day momentum (simple trend baseline) | 50.8% | +1.9 | 0.18 | 77% |
| Random Forest direction (ML model) | 48.1% | −4.8 | **−0.46** | 3% |
| Random Forest direction, confidence-filtered | 50.2% | −0.9 | −0.07 | 38% |
| Meta-labeled momentum (ML trade filter) | 50.0% | +0.3 | 0.02 | 54% |

*Legend: `bps/trade` = average net return per trade in basis points (1 bp = 0.01%) after 1 bp round-trip cost; `Annualised Sharpe` = risk-adjusted return (0 = no edge); `PSR` (Probabilistic Sharpe Ratio) = statistical probability that the true Sharpe ratio is above zero (typically want ≥95% to distinguish skill from noise).*

**What this means:**
- The ML direction model **loses money after costs** (−4.8 bps/trade, negative in 6 of 9 two-year folds).
- Simple 20-day momentum's mild positive return comes mainly from pre-2016 folds and is not statistically distinguishable from zero (`PSR 77%`, well below 95%).
- Adding an ML meta-labeling filter cannot rescue a primary signal that has no reliable edge (`+0.3 bps/trade`, `PSR 54%`).
- Overall, this provides a leak-free, cost-aware confirmation of the LSTM replication: daily EUR/USD direction is not reliably predictable from these technical features over 2006–2023.

## Known caveats

- The paper's headline 70–80% numbers are **profit_accuracy**, not plain
  accuracy: no_action predictions are excluded from the denominator and
  direction-correct sub-threshold trades count as wins. Expect plain 3-class
  accuracy to sit near 33–40% even when profit_accuracy is high.
- The threshold is computed over the full dataset (train+test), as the
  paper does (Table 3) — a mild form of lookahead inherited from the paper.
- The 2023 out-of-sample period is far outside the 2013–2018 feature ranges
  (Fed funds 4.8+ vs ≤1.4 in training; S&P 500 ~4100 vs ≤2870), so the
  MinMax-scaled macro inputs are extrapolated; treat the ME/hybrid 2023
  numbers accordingly.

## Citation

If you reference the original paper:

```bibtex
@article{yildirim2021forecasting,
  title={Forecasting directional movement of Forex data using LSTM with technical and macroeconomic indicators},
  author={Y{\i}ld{\i}r{\i}m, Deniz Can and Toroslu, Ismail Hakk{\i} and Fiore, Ugo},
  journal={Financial Innovation},
  volume={7},
  number={1},
  pages={1},
  year={2021},
  publisher={Springer}
}
```

## Disclaimer

This repository is for research and educational purposes only and does not constitute financial or investment advice.
