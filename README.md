# Forex LSTM Replication — Yıldırım, Toroslu & Fiore (2021)

> **Unofficial replication and extension** of **Yıldırım, D. C., Toroslu, I. H., & Fiore, U. (2021), "Forecasting directional movement of Forex data using LSTM with technical and macroeconomic indicators", *Financial Innovation* 7:1** ([paper PDF](Forex%20LSTM.pdf)).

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
| Seed | 42 (single run per cell, like the paper) |

## Findings (3 seeds, June 2026 run)

| | 1-day | 3-day | 5-day |
|---|---|---|---|
| Paper hybrid | 73.09% | 68.31% | 79.42% |
| Ours: hybrid (paper's prob rule) | 50.0% | 57.6% | 55.7% |
| Ours: hybrid (agreement-only) | 49.5% | 60.5% | 66.2% |
| Ours: best baseline (ME-LSTM) | 54.6% | 57.6% | 63.8% |

Baselines match the paper's Table 20 closely; the hybrid's 70–80% headline
does not reproduce as a robust average. Individual grid cells do reach
90–100% profit_accuracy — but only with 6–14 trades, mirroring the paper's
own 100%-accuracy cells with 8 transactions. The paper's averages over 16
single-run cells are consistent with selection noise on low-trade cells.
Out-of-sample May–Sep 2023: 43–57%, no reliable edge.

## Improved models (v2/v3, `run_improved.py`)

Changes over the replication: stationary features (multi-scale log returns,
rate diffs/differentials, bounded oscillators, `%B`/`BollW`), train-only
label threshold (no lookahead), TI model trained on euro-era history
(1999+, ~4,700 days), early stopping on a chronological validation slice,
class weights, validation-tuned confidence filter, and deep ensembling
(softmax averaged over 5 seeds per model and across models).

Outcome (full numbers in `results/improved_seeds.csv` /
`improved_ensembles.csv`, raw softmax in `results/v3_probs_h*.npz`):

- Stationary features fix the out-of-regime scaling problem — 2023 inputs
  are in-distribution — but **test-period (2017) profit_accuracy does not
  robustly exceed ~50–60% under any configuration** once lookahead and
  selection effects are removed.
- Seed variance dominates: identical configs swing 40→70% profit_accuracy
  across seeds. Ensembling reduces the variance but converges to ~50%,
  i.e. the average configuration has no edge.
- Apparent OOS wins (e.g. 63–71% on May–Sep 2023 at the 5-day horizon)
  are directional bias coinciding with the EUR/USD downtrend: the ME
  ensemble predicted "decrease" in 46 of 57 trades in a period where 58%
  of 5-day moves were down. Not skill.

**Conclusion:** with daily data and these feature sets, there is no
reproducible directional edge in EUR/USD — consistent with the replication
finding that the paper's 70–80% figures are metric inflation plus
single-run noise on low-trade cells.

## AFML evaluation (`run_afml.py`)

Lopez de Prado's methodology applied to the full 1999–2023 technical
history (`forex_lstm/afml.py`): triple-barrier labels (±1 daily vol,
5-day vertical barrier), sample-uniqueness weights, purged expanding
walk-forward (nine 2-year test folds 2006–2023, 5-day embargo), and a
sequential cost-aware backtest (1bp round trip) with Sharpe and
Probabilistic Sharpe Ratio. Strategies fixed a priori, no test-set tuning.

Results over 1,291 non-overlapping trades:

| strategy | hit% | bps/trade | ann. Sharpe | PSR |
|---|---|---|---|---|
| Always long | 50.3 | +1.1 | 0.10 | 67% |
| 20-day momentum (primary) | 50.8 | +1.9 | 0.18 | 77% |
| RF direction | 48.1 | −4.8 | **−0.46** | 3% |
| RF direction, confidence-filtered | 50.2 | −0.9 | −0.07 | 38% |
| Meta-labeled momentum | 50.0 | +0.3 | 0.02 | 54% |

The ML direction model *destroys* value after costs (negative in 6 of 9
folds); momentum's mild positive comes from pre-2016 folds and is not
statistically distinguishable from zero (PSR 77% < the ~95% one would
want). Meta-labeling cannot rescue a primary signal that has no edge.
This is the cost-aware, leak-free confirmation of the replication
finding: daily EUR/USD direction is not predictable from technical
features over 2006–2023.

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
