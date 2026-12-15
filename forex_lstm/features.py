"""Stationary feature engineering (v2) for the improved model.

The replication (v1) feeds raw levels (close, S&P 500, DAX, rate levels,
Bollinger band prices) through a MinMax scaler, which extrapolates badly
out of sample (e.g. Fed funds 4.8 in 2023 vs <= 1.4 in training). Here
every feature is a return, difference, differential or bounded oscillator,
so the distributions are comparable across regimes.
"""

import numpy as np
import pandas as pd

ME_FEATURES_V2 = [
    "ret_1d", "ret_5d", "ret_20d",
    "InflationEU", "InflationUS", "infl_diff",
    "rate_diff_eu_us", "d_InterestEU", "d_InterestGER", "d_FedFunds",
    "ret_sp500", "ret_dax", "ret20_sp500", "ret20_dax",
]

TI_FEATURES_V2 = [
    "ret_1d", "ma10_dist", "macd_rel", "roc2", "mom4_rel",
    "rsi10", "pctB", "bollW", "cci20", "range_rel",
]


def build_me_features(df):
    """Stationary macro features. Drops warm-up rows with NaNs."""
    out = pd.DataFrame({"Date": df["Date"], "Close": df["Close"]})
    close = df["Close"]
    out["ret_1d"] = np.log(close / close.shift(1))
    out["ret_5d"] = np.log(close / close.shift(5))
    out["InflationEU"] = df["InflationEU"]
    out["InflationUS"] = df["InflationUS"]
    out["infl_diff"] = df["InflationEU"] - df["InflationUS"]
    out["rate_diff_eu_us"] = df["InterestEU"] - df["FedFunds"]
    out["d_InterestEU"] = df["InterestEU"].diff()
    out["d_InterestGER"] = df["InterestGER"].diff()
    out["d_FedFunds"] = df["FedFunds"].diff()
    out["ret_20d"] = np.log(close / close.shift(20))
    out["ret_sp500"] = np.log(df["SP500"] / df["SP500"].shift(1))
    out["ret_dax"] = np.log(df["DAX"] / df["DAX"].shift(1))
    out["ret20_sp500"] = np.log(df["SP500"] / df["SP500"].shift(20))
    out["ret20_dax"] = np.log(df["DAX"] / df["DAX"].shift(20))
    return out.dropna().reset_index(drop=True)


def build_ti_features(df):
    """Stationary technical features; oscillators rescaled to ~[0, 1]."""
    out = pd.DataFrame({"Date": df["Date"], "Close": df["Close"]})
    close = df["Close"]
    out["ret_1d"] = np.log(close / close.shift(1))
    out["ma10_dist"] = (close - df["MA10"]) / close
    out["macd_rel"] = df["MACD"] / close
    out["roc2"] = df["ROC2"] / 100.0
    out["mom4_rel"] = df["Mom4"] / close
    out["rsi10"] = df["RSI10"] / 100.0
    if "pctB" in df.columns:
        out["pctB"] = df["pctB"]
    elif "%B (EURUSD BGN)" in df.columns:
        out["pctB"] = df["%B (EURUSD BGN)"]
    else:
        out["pctB"] = (close - df["BB_lower"]) / (df["BB_upper"] - df["BB_lower"])

    if "bollW" in df.columns:
        out["bollW"] = df["bollW"]
    elif "BollW (EURUSD BGN)" in df.columns:
        out["bollW"] = df["BollW (EURUSD BGN)"]
    else:
        out["bollW"] = (df["BB_upper"] - df["BB_lower"]) / df["BB_middle"]
    out["cci20"] = df["CCI20"] / 200.0
    out["range_rel"] = (df["High"] - df["Low"]) / close
    return out.dropna().reset_index(drop=True)
