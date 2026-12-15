"""AFML-style evaluation of EUR/USD direction prediction.

Applies Lopez de Prado's methodology to the full 1999-2023 technical
history (the macro series has a 2018-2023 gap, so this uses TI data):

  - triple-barrier labels: profit-take/stop-loss at +/-1 daily vol,
    vertical barrier at 5 days
  - sample-uniqueness weights for overlapping labels
  - purged expanding walk-forward: nine 2-year test folds (2006-2023),
    5-day embargo, training labels never overlap the test period
  - cost-aware sequential backtest (1bp round trip), Sharpe + PSR

Two strategies, fixed a priori (no tuning on test data):
  1. DIRECTION: random forest predicts the barrier label's sign; trades
     when flat, optionally only above a confidence margin.
  2. META: primary signal = 20-day momentum sign; a random forest
     meta-model predicts whether that signal will clear costs
     (AFML meta-labeling) and filters the trades.

Baselines: always-long, and the unfiltered primary momentum signal.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from forex_lstm import afml
from forex_lstm import data as D
from forex_lstm import features as F

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
COST = 1e-4          # ~1 pip round trip on EUR/USD
EMBARGO = 5
SEED = 42

RF_PARAMS = dict(n_estimators=500, min_samples_leaf=50, max_features="sqrt",
                 class_weight="balanced_subsample", random_state=SEED,
                 n_jobs=-1)

FEATURES = F.TI_FEATURES_V2 + ["ret_5d", "ret_20d", "vol"]


def build_frame():
    fe = F.build_ti_features(D.load_ti_history("1999-01-01", "2023-09-05"))
    close = fe["Close"].values
    fe["ret_5d"] = np.log(fe["Close"] / fe["Close"].shift(5))
    fe["ret_20d"] = np.log(fe["Close"] / fe["Close"].shift(20))
    fe["vol"] = afml.daily_vol(close)
    fe = fe.dropna().reset_index(drop=True)
    return fe


def fold_bounds(fe, first_year=2006, last_year=2023, step=2):
    years = fe.Date.dt.year.values
    bounds = []
    for y in range(first_year, last_year + 1, step):
        idx = np.flatnonzero((years >= y) & (years <= y + step - 1))
        if len(idx):
            bounds.append((idx[0], idx[-1] + 1))
    return bounds


def run_strategy(name, fe, t1, bret, folds, sides, takes):
    """Backtest one strategy across all folds. `sides`/`takes` are lists of
    per-fold arrays aligned with each fold's test indices."""
    all_rets, all_holds, fold_rows = [], [], []
    for (tr, te), side, take in zip(folds, sides, takes):
        rets, holds = afml.event_backtest(te, take, side, bret, t1, cost=COST)
        all_rets.append(rets)
        all_holds.append(holds)
        st = afml.backtest_stats(rets, holds, n_years=2)
        fold_rows.append(dict(strategy=name,
                              fold=fe.Date.iloc[te[0]].year, **st))
    rets = np.concatenate(all_rets)
    holds = np.concatenate(all_holds)
    n_years = (fe.Date.iloc[folds[-1][1][-1]]
               - fe.Date.iloc[folds[0][1][0]]).days / 365.25
    total = afml.backtest_stats(rets, holds, n_years)
    return total, fold_rows


def main():
    fe = build_frame()
    close = fe["Close"].values
    n = len(fe)
    label, t1, bret = afml.triple_barrier(close, fe["vol"].values,
                                          pt=1.0, sl=1.0, max_h=5)
    labeled = t1 >= 0
    print(f"{n} days {fe.Date.min().date()}..{fe.Date.max().date()} | "
          f"labeled {labeled.sum()} | label dist "
          f"{dict(zip(*np.unique(label[labeled], return_counts=True)))}")

    X = fe[FEATURES].values
    bounds = fold_bounds(fe)
    folds = list(afml.purged_walk_forward(n, t1, bounds, embargo=EMBARGO))
    for (tr, te), (ts, te_end) in zip(folds, bounds):
        y0, y1 = fe.Date.iloc[ts].year, fe.Date.iloc[te_end - 1].year
        print(f"fold {y0}-{y1}: train {len(tr)} test {len(te)}")

    # fitted models cached per fold for the two ML strategies
    rf_dir, rf_meta, mom_side = {}, {}, np.sign(fe["ret_20d"].values).astype(int)
    mom_side[mom_side == 0] = 1
    meta_y = (mom_side * bret - COST > 0).astype(int)

    for k, (tr, te) in enumerate(folds):
        w = afml.uniqueness_weights(tr, t1, n)
        m = RandomForestClassifier(**RF_PARAMS)
        m.fit(X[tr], (label[tr] > 0).astype(int), sample_weight=w)
        rf_dir[k] = m.predict_proba(X[te])[:, 1]
        mm = RandomForestClassifier(**RF_PARAMS)
        mm.fit(np.column_stack([X[tr], mom_side[tr]]), meta_y[tr],
               sample_weight=w)
        rf_meta[k] = mm.predict_proba(np.column_stack([X[te], mom_side[te]]))[:, 1]
        print(f"fold {k} trained", flush=True)

    tests = [te for _, te in folds]
    strategies = {
        "ALWAYS_LONG": (
            [np.ones(len(te), dtype=int) for te in tests],
            [np.ones(len(te), dtype=bool) for te in tests]),
        "MOMENTUM(primary)": (
            [mom_side[te] for te in tests],
            [np.ones(len(te), dtype=bool) for te in tests]),
        "RF_DIRECTION": (
            [np.where(rf_dir[k] > 0.5, 1, -1) for k in range(len(tests))],
            [np.ones(len(te), dtype=bool) for te in tests]),
        "RF_DIRECTION(conf)": (
            [np.where(rf_dir[k] > 0.5, 1, -1) for k in range(len(tests))],
            [np.abs(rf_dir[k] - 0.5) > 0.05 for k in range(len(tests))]),
        "META(momentum)": (
            [mom_side[te] for te in tests],
            [rf_meta[k] > 0.5 for k in range(len(tests))]),
    }

    all_rows = []
    print(f"\n{'strategy':20s} {'trades':>7s} {'hit%':>6s} {'bps/tr':>7s} "
          f"{'Sharpe':>7s} {'PSR%':>6s}")
    for name, (sides, takes) in strategies.items():
        total, rows = run_strategy(name, fe, t1, bret, folds, sides, takes)
        all_rows += rows
        print(f"{name:20s} {total['trades']:7d} {total['hit']:6.1f} "
              f"{total['bps']:7.2f} {total['sharpe']:7.2f} {total['psr']:6.1f}")

    pd.DataFrame(all_rows).to_csv(f"{RESULTS_DIR}/afml_folds.csv", index=False)
    print(f"\nper-fold detail -> results/afml_folds.csv")


if __name__ == "__main__":
    main()
