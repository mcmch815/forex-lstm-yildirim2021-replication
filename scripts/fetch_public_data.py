"""Fetch free public equivalents of the Yildirim et al. (2021) datasets.

Downloads daily market series from Yahoo Finance and macroeconomic series from
FRED and the ECB Data Portal, computes the paper's technical indicators locally,
and writes canonical CSVs into ``data/`` matching the paths expected by
``forex_lstm/data.py``:

  - data/training/EURUSD_TE_1970_Sep2023.csv   (1999-01 .. 2023-09)
  - data/training/EURUSD_ME_1Jan13_1Jan18.csv (2013-01-01 .. 2018-01-01)
  - data/predicting/EURUSD_ME_1May23_4Sep23.csv (2023-05-01 .. 2023-09-04)

Sources:
  - EUR/USD OHLC : Yahoo Finance (EURUSD=X, 2003-12+) backfilled 1999-01..2003-11
                   with FRED DEXUSEU daily noon buying rate
  - S&P 500      : Yahoo Finance (^GSPC)
  - DAX          : Yahoo Finance (^GDAXI)
  - Fed Funds    : FRED DFF (Effective Federal Funds Rate, daily, %)
  - US Inflation : FRED CPIAUCSL (US CPI-U, monthly MoM % change)
  - EU Inflation : FRED CP0000EZ19M086NEST (Euro Area HICP, monthly MoM % change)
  - EU 10Y Yield : ECB Data Portal YC/B.U2.EUR.4F.G_N_C.SV_C_YM.SR_10Y (daily, %)
                   with fallback to FRED IRLTLT01EZM156N (monthly, %)
  - GER 10Y Yield: FRED IRLTLT01DEM156N (Germany 10Y govt bond yield, monthly, %)

Usage:
    python3 scripts/fetch_public_data.py
"""

import argparse
import io
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"


def _get(url, timeout=30, retries=3):
    """HTTP GET with simple exponential backoff."""
    headers = {"User-Agent": USER_AGENT}
    last_err = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}") from last_err


def _to_unix(date_str):
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def fetch_yahoo_ohlc(symbol, start, end):
    """Fetch daily OHLC from Yahoo Finance v8 chart API."""
    p1 = _to_unix(start)
    p2 = _to_unix(end) + 86400
    encoded = requests.utils.quote(symbol, safe="=")
    last_err = None
    data = None
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        url = (
            f"https://{host}/v8/finance/chart/{encoded}"
            f"?period1={p1}&period2={p2}&interval=1d"
        )
        try:
            data = _get(url).json()
            break
        except Exception as exc:
            last_err = exc
            time.sleep(1.0)
    if data is None:
        raise RuntimeError(f"Failed to fetch Yahoo Finance {symbol}: {last_err}") from last_err
    result = data["chart"]["result"][0]
    ts = result["timestamp"]
    quote = result["indicators"]["quote"][0]

    dates = pd.to_datetime(ts, unit="s", utc=True).tz_convert(None).normalize()
    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": quote["open"],
            "High": quote["high"],
            "Low": quote["low"],
            "Close": quote["close"],
        }
    )
    df = df.dropna(subset=["Close"])
    df = df[df["Close"] > 0]
    for col in ("Open", "High", "Low"):
        bad = df[col].isna() | (df[col] <= 0)
        df.loc[bad, col] = df.loc[bad, "Close"]
    df["High"] = df[["High", "Open", "Close"]].max(axis=1)
    df["Low"] = df[["Low", "Open", "Close"]].min(axis=1)
    df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
    return df.reset_index(drop=True)


def fetch_fred_series(series_id, start, end):
    """Fetch a single series from FRED's public CSV endpoint."""
    url = (
        f"https://fred.stlouisfed.org/graph/fredgraph.csv"
        f"?id={series_id}&cosd={start}&coed={end}"
    )
    resp = _get(url)
    df = pd.read_csv(io.StringIO(resp.text))
    date_col, val_col = df.columns[0], df.columns[1]
    s = pd.Series(
        pd.to_numeric(df[val_col], errors="coerce").values,
        index=pd.to_datetime(df[date_col]),
        name=series_id,
    )
    return s.dropna().sort_index()


def fetch_ecb_eu_10y(start, end):
    """Fetch daily Euro Area 10Y government bond spot yield from ECB Data Portal."""
    url = (
        "https://data-api.ecb.europa.eu/service/data/"
        "YC/B.U2.EUR.4F.G_N_C.SV_C_YM.SR_10Y"
        f"?format=csvdata&startPeriod={start}&endPeriod={end}"
    )
    resp = _get(url)
    df = pd.read_csv(io.StringIO(resp.text))
    s = pd.Series(
        pd.to_numeric(df["OBS_VALUE"], errors="coerce").values,
        index=pd.to_datetime(df["TIME_PERIOD"]),
        name="InterestEU",
    )
    return s.dropna().sort_index()


def fetch_eurusd_history(start="1999-01-01", end="2023-09-10"):
    """Daily EUR/USD OHLC from Yahoo Finance, backfilled & sanitized via FRED DEXUSEU.

    Yahoo Finance's ``EURUSD=X`` history starts in Dec 2003 and contains a handful
    of well-known corrupted 2008 bars (5-15% single-day date-swap spikes). We fetch
    FRED's official ``DEXUSEU`` series over the full range to backfill 1999-2003
    and repair any Yahoo bar deviating by >3% from ``DEXUSEU``.
    """
    print("Fetching EUR/USD OHLC (Yahoo Finance EURUSD=X)...")
    yf_df = fetch_yahoo_ohlc("EURUSD=X", start, end)
    first_yf = yf_df["Date"].min()

    print("Fetching FRED DEXUSEU for 1999-2003 backfill and outlier check...")
    fred = fetch_fred_series("DEXUSEU", start, end)
    fred_daily = fred.reindex(pd.date_range(start, end, freq="D")).ffill()

    # Repair corrupted Yahoo ticks that deviate >3% from official FRED DEXUSEU.
    ref = fred_daily.reindex(yf_df["Date"]).values
    rel_err = np.abs(yf_df["Close"].values - ref) / ref
    bad = np.isfinite(rel_err) & (rel_err > 0.03)
    if bad.any():
        print(f"  Repaired {int(bad.sum())} corrupted Yahoo EURUSD=X bar(s) using FRED DEXUSEU.")
        for col in ("Open", "High", "Low", "Close"):
            yf_df.loc[bad, col] = ref[bad]

    if first_yf > pd.Timestamp(start) + pd.Timedelta(days=10):
        fx_pre = fred[fred.index < first_yf]
        backfill = pd.DataFrame(
            {
                "Date": fx_pre.index,
                "Open": fx_pre.values,
                "High": fx_pre.values,
                "Low": fx_pre.values,
                "Close": fx_pre.values,
            }
        )
        df = pd.concat([backfill, yf_df], ignore_index=True)
    else:
        df = yf_df

    df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date")
    return df.reset_index(drop=True)


def compute_technical_indicators(ohlc):
    """Compute technical indicators matching Yildirim et al. (2021) and features.py.

    Indicators:
      - MA10        : 10-day simple moving average of Close
      - MACD        : EMA(12) - EMA(26) of Close
      - ROC2        : 2-day percentage rate of change, ((C_t - C_{t-2}) / C_{t-2}) * 100
      - Mom4        : 4-day momentum, C_t - C_{t-4}
      - RSI10       : 10-day Wilder's RSI in [0, 100]
      - BB_middle   : 20-day SMA of Close
      - BB_upper    : BB_middle + 2 * std(20)
      - BB_lower    : BB_middle - 2 * std(20)
      - pctB        : (Close - BB_lower) / (BB_upper - BB_lower)
      - bollW       : (BB_upper - BB_lower) / BB_middle
      - CCI20       : 20-day Commodity Channel Index on typical price (H+L+C)/3
    """
    df = ohlc.copy()
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)

    df["MA10"] = close.rolling(10).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26

    df["ROC2"] = ((close - close.shift(2)) / close.shift(2)) * 100.0
    df["Mom4"] = close - close.shift(4)

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 10.0, min_periods=10, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 10.0, min_periods=10, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss == 0 and avg_gain > 0 (after warmup), RSI is 100; if both 0, 50.
    zero_loss = (avg_loss == 0.0) & avg_gain.notna()
    rsi = rsi.mask(zero_loss & (avg_gain > 0.0), 100.0)
    rsi = rsi.mask(zero_loss & (avg_gain == 0.0), 50.0)
    df["RSI10"] = rsi

    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std(ddof=0)
    bb_up = bb_mid + 2.0 * bb_std
    bb_lo = bb_mid - 2.0 * bb_std
    df["BB_upper"] = bb_up
    df["BB_middle"] = bb_mid
    df["BB_lower"] = bb_lo

    band_span = (bb_up - bb_lo).replace(0.0, np.nan)
    df["pctB"] = (close - bb_lo) / band_span
    df["bollW"] = (bb_up - bb_lo) / bb_mid

    tp = (high + low + close) / 3.0
    sma_tp = tp.rolling(20).mean()
    mad_tp = tp.rolling(20).apply(
        lambda x: np.mean(np.abs(x - x.mean())), raw=True
    )
    df["CCI20"] = (tp - sma_tp) / (0.015 * mad_tp.replace(0.0, np.nan))

    cols = [
        "Date", "Close", "Open", "High", "Low",
        "MA10", "MACD", "ROC2", "Mom4", "RSI10",
        "BB_upper", "BB_middle", "BB_lower", "CCI20",
        "pctB", "bollW",
    ]
    return df[cols].dropna().reset_index(drop=True)


def fetch_macro_frame(eurusd_dates, eurusd_close, start="2012-01-01", end="2023-09-10"):
    """Fetch macro series and align them to EUR/USD trading days via forward-fill."""
    # Fetch slightly earlier so monthly pct_change() and initial forward-fill have no NaNs.
    macro_start = "2011-10-01"

    print("Fetching S&P 500 (^GSPC) and DAX (^GDAXI) from Yahoo Finance...")
    spx = fetch_yahoo_ohlc("^GSPC", macro_start, end).set_index("Date")["Close"]
    dax = fetch_yahoo_ohlc("^GDAXI", macro_start, end).set_index("Date")["Close"]

    print("Fetching Fed Funds, US CPI, EU CPI, and German 10Y yield from FRED...")
    fed_funds = fetch_fred_series("DFF", macro_start, end)
    us_cpi = fetch_fred_series("CPIAUCSL", macro_start, end).pct_change() * 100.0
    eu_cpi = fetch_fred_series("CP0000EZ19M086NEST", macro_start, end).pct_change() * 100.0
    ger_10y = fetch_fred_series("IRLTLT01DEM156N", macro_start, end)

    print("Fetching Euro Area 10Y yield from ECB Data Portal...")
    try:
        eu_10y = fetch_ecb_eu_10y(macro_start, end)
    except Exception as exc:
        print(f"  ECB fetch failed ({exc}); falling back to FRED IRLTLT01EZM156N...")
        eu_10y = fetch_fred_series("IRLTLT01EZM156N", macro_start, end)

    idx = pd.DatetimeIndex(eurusd_dates)
    full_calendar = pd.date_range(macro_start, end, freq="D")

    def _align(series):
        return series.reindex(full_calendar).ffill().reindex(idx)

    me = pd.DataFrame(
        {
            "Date": idx,
            "Close": eurusd_close.values,
            "InflationEU": _align(eu_cpi.dropna()).values,
            "InflationUS": _align(us_cpi.dropna()).values,
            "InterestEU": _align(eu_10y).values,
            "InterestGER": _align(ger_10y).values,
            "FedFunds": _align(fed_funds).values,
            "SP500": _align(spx).values,
            "DAX": _align(dax).values,
        }
    )
    me = me[(me["Date"] >= start) & (me["Date"] <= end)]
    return me.dropna().reset_index(drop=True)


def _write_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(path, index=False)
    print(f"Wrote {len(out):5d} rows -> {path} ({out['Date'].iloc[0]} .. {out['Date'].iloc[-1]})")


def main():
    parser = argparse.ArgumentParser(
        description="Fetch free public EUR/USD technical & macroeconomic CSVs into data/."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Target data directory (default: <repo>/data)",
    )
    args = parser.parse_args()

    ohlc = fetch_eurusd_history(start="1999-01-01", end="2023-09-10")
    te = compute_technical_indicators(ohlc)

    me_all = fetch_macro_frame(
        te["Date"], te["Close"], start="2013-01-01", end="2023-09-04"
    )
    me_train = me_all[(me_all["Date"] >= "2013-01-01") & (me_all["Date"] <= "2018-01-01")]
    me_2023 = me_all[(me_all["Date"] >= "2023-05-01") & (me_all["Date"] <= "2023-09-04")]

    _write_csv(te, args.out_dir / "training" / "EURUSD_TE_1970_Sep2023.csv")
    _write_csv(me_train, args.out_dir / "training" / "EURUSD_ME_1Jan13_1Jan18.csv")
    _write_csv(me_2023, args.out_dir / "predicting" / "EURUSD_ME_1May23_4Sep23.csv")


if __name__ == "__main__":
    main()
