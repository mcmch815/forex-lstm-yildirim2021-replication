"""Data loading, labeling and windowing for the Yildirim et al. (2021) replication.

The paper (Financ Innov 7:1) uses two feature sets for EUR/USD direction
prediction:
  ME (macroeconomic): close + EU/US inflation, EU/German 10y rates,
      Fed funds rate, S&P 500 close, DAX close (Table 1).
  TI (technical):     close + MA(10), MACD(12,26), ROC(2), Momentum(4),
      RSI(10), Bollinger bands(20), CCI(20).

Labels are 3-class (increase / decrease / no_action) using a threshold that
maximizes class entropy, with the search space bounded by a histogram-based
upper bound (Algorithms 1 and 2 in the paper).
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = str(Path(__file__).resolve().parent.parent / "data")

# class ids follow the paper: 0 = no_action, 1 = decrease, 2 = increase
NOACT, DEC, INC = 0, 1, 2

ME_FEATURES = [
    "Close", "Open", "High", "Low",
    "InflationEU", "InflationUS", "InterestEU", "InterestGER",
    "FedFunds", "SP500", "DAX",
]
TI_FEATURES = [
    "Close", "MA10", "MACD", "ROC2", "Mom4", "RSI10",
    "BB_upper", "BB_middle", "BB_lower", "CCI20",
]

# Canonical column names expected by the pipeline (and produced by
# scripts/fetch_public_data.py). Legacy Bloomberg Terminal export headers
# below are still accepted as a fallback.
ME_CANONICAL_COLUMNS = [
    "Date", "Close",
    "InflationEU", "InflationUS", "InterestEU", "InterestGER",
    "FedFunds", "SP500", "DAX",
]
TE_CANONICAL_COLUMNS = [
    "Date", "Close", "Open", "High", "Low",
    "MA10", "MACD", "ROC2", "Mom4", "RSI10",
    "BB_upper", "BB_middle", "BB_lower", "CCI20",
    "pctB", "bollW",
]

_ME_RENAME = {
    "Last Price": "Close",
    "ECCPEMUM Index": "InflationEU",
    "CPI CHNG Index": "InflationUS",
    "EUSRA10Y Index": "InterestEU",
    "GDBR10 Index": "InterestGER",
    "FEDL01 Index": "FedFunds",
    "SPX Index": "SP500",
    "DAX Index": "DAX",
}
_TE_RENAME = {
    "Last Price": "Close",
    "Moving Average 10 Day": "MA10",
    "Open Price": "Open",
    "High Price": "High",
    "Low Price": "Low",
    "UBB(2)": "BB_upper",
    "BollMA (20)": "BB_middle",
    "LBB(2)": "BB_lower",
    "MACD(12,26)": "MACD",
    "ROC (2) (EURUSD BGN)": "ROC2",
    "Mom(4)": "Mom4",
    "RSI (10) (EURUSD BGN)": "RSI10",
    "CMCI(20) (EURUSD BGN)": "CCI20",
    "%B (EURUSD BGN)": "pctB",
    "BollW (EURUSD BGN)": "bollW",
}


def _normalize_columns(df, rename_map):
    """Accept canonical column names directly; fall back to Bloomberg headers."""
    applicable = {
        src: dst
        for src, dst in rename_map.items()
        if src in df.columns and dst not in df.columns
    }
    return df.rename(columns=applicable) if applicable else df


def _read(path, rename_map=None, required=None):
    df = pd.read_csv(path)
    if rename_map:
        df = _normalize_columns(df, rename_map)
    if required:
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")
    try:
        df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")
    except ValueError:
        df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
    return df.sort_values("Date").reset_index(drop=True)


_ME_REQUIRED = [
    "Date", "InflationEU", "InflationUS", "InterestEU", "InterestGER",
    "FedFunds", "SP500", "DAX",
]
_TE_REQUIRED = [
    "Date", "Close", "Open", "High", "Low",
    "MA10", "MACD", "ROC2", "Mom4", "RSI10",
    "BB_upper", "BB_middle", "BB_lower", "CCI20",
]


def load_main_dataset(start="2013-01-01", end="2018-01-01"):
    """Merged ME + TI frame on trading days, Jan 2013 - Jan 2018 by default.

    The ME file may carry weekend/holiday rows with repeated values; the TE
    file only has trading days, so an inner join keeps trading days only.
    EUR/USD OHLC for the ME feature set (per the paper's Table 1) is taken
    from the TE file.
    """
    me = _read(f"{DATA_DIR}/training/EURUSD_ME_1Jan13_1Jan18.csv",
               rename_map=_ME_RENAME, required=_ME_REQUIRED)
    te = _read(f"{DATA_DIR}/training/EURUSD_TE_1970_Sep2023.csv",
               rename_map=_TE_RENAME, required=_TE_REQUIRED)
    te = te[(te.Date >= start) & (te.Date <= end)]
    df = pd.merge(me.drop(columns=["Close"], errors="ignore"), te, on="Date")
    return df.reset_index(drop=True)


def load_ti_history(start="1999-01-01", end="2018-01-01"):
    """Technical-indicator frame only (no macro), euro era by default.

    The TE file reaches back to 1975 (or 1999+ for public data), which lets
    the technical model train on far more data than the 2013-2018 macro
    window allows.
    """
    te = _read(f"{DATA_DIR}/training/EURUSD_TE_1970_Sep2023.csv",
               rename_map=_TE_RENAME, required=_TE_REQUIRED)
    te = te[(te.Date >= start) & (te.Date <= end)]
    return te.reset_index(drop=True)


def load_2023_dataset():
    """Out-of-sample May-Sep 2023 frame built the same way."""
    me = _read(f"{DATA_DIR}/predicting/EURUSD_ME_1May23_4Sep23.csv",
               rename_map=_ME_RENAME, required=_ME_REQUIRED)
    te = _read(f"{DATA_DIR}/training/EURUSD_TE_1970_Sep2023.csv",
               rename_map=_TE_RENAME, required=_TE_REQUIRED)
    df = pd.merge(me.drop(columns=["Close"], errors="ignore"), te, on="Date")
    return df.reset_index(drop=True)


def threshold_upper_bound(abs_diffs, coverage=0.85, n_bins=10):
    """Algorithm 1: histogram-based upper bound for the threshold search."""
    counts, edges = np.histogram(abs_diffs, bins=n_bins, range=(0.0, abs_diffs.max()))
    order = np.argsort(counts)[::-1]
    total, acc, upper = len(abs_diffs), 0, 0.0
    for b in order:
        acc += counts[b]
        upper = max(upper, edges[b + 1])
        if acc >= coverage * total:
            break
    return upper


def find_threshold(diffs, step=0.00001):
    """Algorithm 2: threshold in [0, upper_bound] maximizing class entropy."""
    upper = threshold_upper_bound(np.abs(diffs))
    best_tau, best_entropy = 0.0, -1.0
    tau = 0.0
    n = len(diffs)
    while tau <= upper:
        n_inc = np.sum(diffs > tau)
        n_dec = np.sum(diffs < -tau)
        p = np.array([n - n_inc - n_dec, n_dec, n_inc]) / n
        p = p[p > 0]
        entropy = -np.sum(p * np.log(p))
        if entropy > best_entropy:
            best_entropy, best_tau = entropy, tau
        tau += step
    return best_tau


def label_dataset(close, horizon, threshold=None):
    """Signed h-day-ahead differences and 3-class labels for each day t.

    Returns (labels, diffs, threshold); the last `horizon` rows have no
    label and are excluded by the caller via the returned length.
    """
    close = np.asarray(close, dtype=float)
    diffs = close[horizon:] - close[:-horizon]
    if threshold is None:
        threshold = find_threshold(diffs)
    labels = np.full(len(diffs), NOACT, dtype=int)
    labels[diffs > threshold] = INC
    labels[diffs < -threshold] = DEC
    return labels, diffs, threshold


def make_windows(features, labels, diffs, window):
    """Sliding windows: X[i] = features[t-window+1 .. t], y[i] = label at t."""
    n = len(labels)  # labeled rows (already shortened by horizon)
    X, y, d = [], [], []
    for t in range(window - 1, n):
        X.append(features[t - window + 1: t + 1])
        y.append(labels[t])
        d.append(diffs[t])
    return np.asarray(X, dtype=np.float32), np.asarray(y), np.asarray(d)
