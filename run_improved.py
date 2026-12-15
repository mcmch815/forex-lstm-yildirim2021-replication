"""Improved (v2/v3) EUR/USD direction model.

Changes vs the paper replication (run_experiments.py):
  - stationary features (returns at 1/5/20-day scales, rate diffs and
    differentials, bounded oscillators) instead of raw levels
  - label threshold computed on the training split only (no lookahead)
  - TI model additionally trained on euro-era history (1999+)
  - early stopping on a chronological validation slice; class weights
  - deep ensembling: softmax averaged over 5 seeds per model, and across
    models (ME + TI + TI_long) for the final decision
  - validation-tuned confidence filter: low-confidence trades -> no_action

Splits (chronological): fit | val (last 15% of train) | test (last 20%),
plus out-of-sample May-Sep 2023. TI_long trains only on dates before the
validation start, so confidence tuning is never in-sample for any model.
Same test windows and metric as v1, so results are directly comparable.
"""

import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from forex_lstm import data as D
from forex_lstm import features as F
from forex_lstm import model as M

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
HORIZONS = [1, 3, 5]
SEEDS = [42, 43, 44, 45, 46]
MODELS = ["ME", "TI", "TI_long"]

# v1 (paper replication) 3-seed mean profit_accuracy, for the comparison table
V1_RESULTS = {
    1: {"ME": 54.55, "TI": 47.14, "hybrid_agree": 49.49, "paper": 73.09},
    3: {"ME": 57.55, "TI": 53.15, "hybrid_agree": 60.53, "paper": 68.31},
    5: {"ME": 63.77, "TI": 45.90, "hybrid_agree": 66.18, "paper": 79.42},
}


def label_with_threshold(close, horizon, tau):
    diffs = close[horizon:] - close[:-horizon]
    labels = np.full(len(diffs), D.NOACT, dtype=int)
    labels[diffs > tau] = D.INC
    labels[diffs < -tau] = D.DEC
    return labels, diffs


def windows_for(fe, cols, horizon, tau, scaler):
    labels, diffs = label_with_threshold(fe["Close"].values, horizon, tau)
    feats = scaler.transform(fe[cols].values[: len(labels)])
    return D.make_windows(feats, labels, diffs, M.WINDOW)


def eval_probs(probs, y, d, conf):
    return M.profit_accuracy(M.apply_confidence(probs, conf), y, d)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fe_me = F.build_me_features(D.load_main_dataset())
    fe_ti = F.build_ti_features(D.load_main_dataset())
    common = np.intersect1d(fe_me.Date.values, fe_ti.Date.values)
    fe_me = fe_me[fe_me.Date.isin(common)].reset_index(drop=True)
    fe_ti = fe_ti[fe_ti.Date.isin(common)].reset_index(drop=True)

    fe_long = F.build_ti_features(D.load_ti_history("1999-01-01", "2018-01-01"))
    df23 = D.load_2023_dataset()
    fe23_me, fe23_ti = F.build_me_features(df23), F.build_ti_features(df23)
    common23 = np.intersect1d(fe23_me.Date.values, fe23_ti.Date.values)
    fe23_me = fe23_me[fe23_me.Date.isin(common23)].reset_index(drop=True)
    fe23_ti = fe23_ti[fe23_ti.Date.isin(common23)].reset_index(drop=True)

    print(f"main: {len(fe_me)} days | TI history: {len(fe_long)} days | "
          f"oos23: {len(fe23_me)} days")

    seed_rows, ens_rows = [], []
    for horizon in HORIZONS:
        close = fe_me["Close"].values
        diffs_all = close[horizon:] - close[:-horizon]
        n_samples = len(diffs_all) - (M.WINDOW - 1)
        n_train = int(n_samples * 0.8)
        n_fit = int(n_train * 0.85)
        cut = M.WINDOW - 1 + n_train            # label index where test begins
        val_start = fe_me.Date.iloc[M.WINDOW - 1 + n_fit]
        test_start = fe_me.Date.iloc[cut]
        tau = D.find_threshold(diffs_all[:cut])
        print(f"\n=== horizon {horizon}d  tau={tau:.5f}  val from "
              f"{val_start.date()}, test from {test_start.date()} ===", flush=True)

        # ---- per-model data prep (scalers fitted on pre-test rows only)
        prep = {}
        for name, fe, fe23, cols, fe_fit in [
            ("ME", fe_me, fe23_me, F.ME_FEATURES_V2, fe_me.iloc[:cut]),
            ("TI", fe_ti, fe23_ti, F.TI_FEATURES_V2, fe_ti.iloc[:cut]),
            ("TI_long", fe_ti, fe23_ti, F.TI_FEATURES_V2,
             fe_long[fe_long.Date < val_start]),
        ]:
            scaler = StandardScaler().fit(fe_fit[cols].values)
            X, y, d = windows_for(fe, cols, horizon, tau, scaler)
            if name == "TI_long":
                close_tr = fe_fit["Close"].values
                tau_long = D.find_threshold(close_tr[horizon:] - close_tr[:-horizon])
                lab, dif = label_with_threshold(close_tr, horizon, tau_long)
                Xf, yf, _ = D.make_windows(
                    scaler.transform(fe_fit[cols].values[: len(lab)]),
                    lab, dif, M.WINDOW)
            else:
                Xf, yf = X[:n_fit], y[:n_fit]
            X23, y23, d23 = windows_for(fe23, cols, horizon, tau, scaler)
            prep[name] = dict(
                Xf=Xf, yf=yf,
                Xv=X[n_fit:n_train], yv=y[n_fit:n_train], dv=d[n_fit:n_train],
                Xte=X[n_train:], yte=y[n_train:], dte=d[n_train:],
                X23=X23, y23=y23, d23=d23)
        ref = prep["ME"]
        print(f"fit ME {len(prep['ME']['yf'])} / TI_long {len(prep['TI_long']['yf'])}"
              f" / val {len(ref['yv'])} / test {len(ref['yte'])}"
              f" / oos23 {len(ref['y23'])}")

        # ---- train all seeds, collect probabilities
        probs = {n: {s: {} for s in SEEDS} for n in MODELS}
        for seed in SEEDS:
            t0 = time.time()
            for name in MODELS:
                s = prep[name]
                mdl = M.train_model_v2(s["Xf"], s["yf"], s["Xv"], s["yv"],
                                       seed=seed)
                for split, Xs in [("val", s["Xv"]), ("test", s["Xte"]),
                                  ("oos", s["X23"])]:
                    probs[name][seed][split] = mdl.predict(Xs, verbose=0)
                conf = M.tune_confidence(probs[name][seed]["val"],
                                         s["yv"], s["dv"])
                acc, ntr = eval_probs(probs[name][seed]["test"],
                                      s["yte"], s["dte"], conf)
                a23, n23 = eval_probs(probs[name][seed]["oos"],
                                      s["y23"], s["d23"], conf)
                seed_rows.append(dict(horizon=horizon, seed=seed, model=name,
                                      conf=conf, acc=acc, trades=ntr,
                                      acc23=a23, trades23=n23))
            print(f"  seed {seed} done ({time.time() - t0:.0f}s)", flush=True)

        np.savez_compressed(
            f"{RESULTS_DIR}/v3_probs_h{horizon}.npz",
            yv=ref["yv"], dv=ref["dv"], yte=ref["yte"], dte=ref["dte"],
            y23=ref["y23"], d23=ref["d23"],
            **{f"{n}_{s}_{sp}": probs[n][s][sp]
               for n in MODELS for s in SEEDS for sp in ["val", "test", "oos"]})

        # ---- ensembles: average softmax over seeds, then over models
        ens = {n: {sp: np.mean([probs[n][s][sp] for s in SEEDS], axis=0)
                   for sp in ["val", "test", "oos"]} for n in MODELS}
        ens["ALL"] = {sp: np.mean([ens[n][sp] for n in MODELS], axis=0)
                      for sp in ["val", "test", "oos"]}
        for name, e in ens.items():
            conf = M.tune_confidence(e["val"], ref["yv"], ref["dv"])
            acc, ntr = eval_probs(e["test"], ref["yte"], ref["dte"], conf)
            a23, n23 = eval_probs(e["oos"], ref["y23"], ref["d23"], conf)
            ens_rows.append(dict(horizon=horizon, model=name, conf=conf,
                                 acc=acc, trades=ntr, acc23=a23, trades23=n23))

    sr = pd.DataFrame(seed_rows)
    er = pd.DataFrame(ens_rows)
    sr.to_csv(f"{RESULTS_DIR}/improved_seeds.csv", index=False)
    er.to_csv(f"{RESULTS_DIR}/improved_ensembles.csv", index=False)

    print("\n========== V3 SUMMARY ==========")
    for horizon in HORIZONS:
        v1 = V1_RESULTS[horizon]
        print(f"\nhorizon {horizon}d   [v1: ME {v1['ME']}%, TI {v1['TI']}%, "
              f"hybrid {v1['hybrid_agree']}%, paper {v1['paper']}%]")
        g = sr[sr.horizon == horizon]
        for name in MODELS:
            m = g[g.model == name]
            print(f"  {name:8s} single-seed  test {m.acc.mean():6.2f}% "
                  f"(+/-{m.acc.std():5.2f}) trades {m.trades.mean():6.1f}   "
                  f"oos23 {m.acc23.mean():6.2f}% trades {m.trades23.mean():5.1f}")
        for _, r in er[er.horizon == horizon].iterrows():
            print(f"  {r['model']:8s} ENSEMBLE     test {r.acc:6.2f}%        "
                  f"trades {r.trades:6.1f}   "
                  f"oos23 {r.acc23:6.2f}% trades {r.trades23:5.1f}  "
                  f"(conf {r.conf:.2f})")


if __name__ == "__main__":
    main()
