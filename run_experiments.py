"""Replication of Yildirim, Toroslu & Fiore (2021), Financ Innov 7:1.

For each horizon (1, 3, 5 days ahead) and each seed:
  - label the 2013-2018 EUR/USD data with the entropy-based threshold
  - train ME-LSTM, TI-LSTM and ME_TI-LSTM for 50/100/150/200 epochs
    (80/20 chronological split)
  - report baseline profit_accuracy and the 4x4 hybrid epoch grid
    (paper Tables 7/11/15) under four disagreement-resolution modes
  - apply the trained models to the out-of-sample May-Sep 2023 data

Outputs: results/baselines.csv, results/hybrid.csv, results/oos_2023.csv,
results/probs_h{h}_seed{s}.npz (raw softmax outputs for offline analysis).
"""

import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from forex_lstm import data as D
from forex_lstm import model as M

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ITERATIONS = [50, 100, 150, 200]
HORIZONS = [1, 3, 5]
SEEDS = [42, 43, 44]
HYBRID_MODES = ["prob", "me", "ti", "agree"]
PAPER_HYBRID = {1: 73.09, 3: 68.31, 5: 79.42}


def prepare(df, feature_cols, horizon, threshold=None, scaler=None):
    """Scale features, label, and window one dataset."""
    labels, diffs, threshold = D.label_dataset(df["Close"].values, horizon, threshold)
    feats = df[feature_cols].values[: len(labels)]
    if scaler is None:
        scaler = MinMaxScaler().fit(feats)
    X, y, d = D.make_windows(scaler.transform(feats), labels, diffs, M.WINDOW)
    return X, y, d, threshold, scaler


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = D.load_main_dataset()
    df23 = D.load_2023_dataset()
    print(f"main dataset: {len(df)} trading days "
          f"({df.Date.min().date()} .. {df.Date.max().date()})")
    print(f"2023 dataset: {len(df23)} trading days "
          f"({df23.Date.min().date()} .. {df23.Date.max().date()})")

    baseline_rows, hybrid_rows, oos_rows = [], [], []

    for horizon in HORIZONS:
        # thresholds are computed on the full main dataset, as in the paper
        _, _, tau = D.label_dataset(df["Close"].values, horizon)
        print(f"\n=== horizon {horizon}d  threshold {tau:.5f} ===", flush=True)

        sets = {}
        for name, cols in [("ME", D.ME_FEATURES), ("TI", D.TI_FEATURES),
                           ("ME_TI", D.ME_FEATURES + D.TI_FEATURES[1:])]:
            X, y, d, _, scaler = prepare(df, cols, horizon, threshold=tau)
            n_train = int(len(X) * 0.8)
            X23, y23, d23, _, _ = prepare(df23, cols, horizon, threshold=tau,
                                          scaler=scaler)
            sets[name] = dict(X_train=X[:n_train], y_train=y[:n_train],
                              X_test=X[n_train:], y_test=y[n_train:],
                              d_test=d[n_train:], X23=X23, y23=y23, d23=d23)

        n_test = len(sets["ME"]["y_test"])
        n_23 = len(sets["ME"]["y23"])
        print(f"train {len(sets['ME']['y_train'])} / test {n_test} / oos23 {n_23}")

        for seed in SEEDS:
            t0 = time.time()
            probs = {}  # (name, epochs) -> (test_probs, oos_probs)
            for name in sets:
                s = sets[name]
                for ep in ITERATIONS:
                    mdl = M.train_model(s["X_train"], s["y_train"], ep, seed=seed)
                    probs[(name, ep)] = (mdl.predict(s["X_test"], verbose=0),
                                         mdl.predict(s["X23"], verbose=0))
                    acc, ntr = M.profit_accuracy(probs[(name, ep)][0].argmax(1),
                                                 s["y_test"], s["d_test"])
                    baseline_rows.append(dict(horizon=horizon, seed=seed,
                                              model=name, epochs=ep,
                                              profit_accuracy=acc,
                                              transactions=ntr,
                                              test_size=n_test))

            np.savez_compressed(
                f"{RESULTS_DIR}/probs_h{horizon}_seed{seed}.npz",
                y_test=sets["ME"]["y_test"], d_test=sets["ME"]["d_test"],
                y23=sets["ME"]["y23"], d23=sets["ME"]["d23"],
                **{f"{name}_{ep}_{split}": probs[(name, ep)][i]
                   for name in sets for ep in ITERATIONS
                   for i, split in enumerate(["test", "oos"])})

            for ep_me in ITERATIONS:
                for ep_ti in ITERATIONS:
                    pm_t, pm_o = probs[("ME", ep_me)]
                    pt_t, pt_o = probs[("TI", ep_ti)]
                    row = dict(horizon=horizon, seed=seed,
                               ep_me=ep_me, ep_ti=ep_ti)
                    row23 = dict(row)
                    for mode in HYBRID_MODES:
                        dec = M.hybrid_decisions(pm_t, pt_t, mode=mode)
                        acc, ntr = M.profit_accuracy(dec, sets["ME"]["y_test"],
                                                     sets["ME"]["d_test"])
                        row[f"acc_{mode}"], row[f"trades_{mode}"] = acc, ntr
                        dec23 = M.hybrid_decisions(pm_o, pt_o, mode=mode)
                        acc23, ntr23 = M.profit_accuracy(dec23, sets["ME"]["y23"],
                                                         sets["ME"]["d23"])
                        row23[f"acc_{mode}"], row23[f"trades_{mode}"] = acc23, ntr23
                    hybrid_rows.append(row)
                    oos_rows.append(row23)
            print(f"  seed {seed} done in {time.time() - t0:.0f}s", flush=True)

    bl = pd.DataFrame(baseline_rows)
    hy = pd.DataFrame(hybrid_rows)
    oos = pd.DataFrame(oos_rows)
    bl.to_csv(f"{RESULTS_DIR}/baselines.csv", index=False)
    hy.to_csv(f"{RESULTS_DIR}/hybrid.csv", index=False)
    oos.to_csv(f"{RESULTS_DIR}/oos_2023.csv", index=False)

    print("\n================ SUMMARY (cf. paper Table 20) ================")
    for horizon in HORIZONS:
        print(f"\nhorizon {horizon} day(s) ahead   "
              f"(paper hybrid: {PAPER_HYBRID[horizon]:.2f}%)")
        b = bl[bl.horizon == horizon]
        for name in ["ME", "TI", "ME_TI"]:
            g = b[b.model == name]
            print(f"  {name:6s} LSTM     acc {g.profit_accuracy.mean():6.2f}% "
                  f"(+/-{g.profit_accuracy.std():5.2f})   "
                  f"trades {g.transactions.mean():6.1f}/{g.test_size.iloc[0]}")
        h = hy[hy.horizon == horizon]
        o = oos[oos.horizon == horizon]
        for mode in HYBRID_MODES:
            print(f"  Hybrid[{mode:5s}]  acc {h[f'acc_{mode}'].mean():6.2f}% "
                  f"(+/-{h[f'acc_{mode}'].std():5.2f})   "
                  f"trades {h[f'trades_{mode}'].mean():6.1f}   |   "
                  f"oos23 {o[f'acc_{mode}'].mean():6.2f}% "
                  f"trades {o[f'trades_{mode}'].mean():5.1f}")


if __name__ == "__main__":
    main()
