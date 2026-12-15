"""Lopez de Prado (Advances in Financial Machine Learning) toolkit:
triple-barrier labeling, sample-uniqueness weights, purged walk-forward
splits, and a cost-aware event-driven backtest with PSR.
"""

import numpy as np
from scipy.stats import norm, skew, kurtosis

TRADING_DAYS = 252


def daily_vol(close, span=50):
    """EWMA estimate of daily return volatility (AFML 3.1)."""
    ret = np.diff(close) / close[:-1]
    out = np.full(len(close), np.nan)
    var, alpha = np.nan, 2.0 / (span + 1)
    mean = 0.0
    for i, r in enumerate(ret):
        if np.isnan(var):
            var, mean = r * r, r
        else:
            mean = (1 - alpha) * mean + alpha * r
            var = (1 - alpha) * var + alpha * (r - mean) ** 2
        out[i + 1] = np.sqrt(var)
    return out


def triple_barrier(close, vol, pt=1.0, sl=1.0, max_h=5):
    """Triple-barrier labels (AFML 3.4).

    For each t: profit-take at +pt*vol[t], stop-loss at -sl*vol[t],
    vertical barrier at t+max_h. Returns (label, t1, bret) where label is
    +1/-1 for the first horizontal barrier touched (sign of the return at
    the vertical barrier otherwise), t1 the exit index, and bret the
    realized return of a long position over [t, t1]. Rows that cannot be
    labeled (warm-up vol, end of sample) have t1 = -1.
    """
    n = len(close)
    label = np.zeros(n, dtype=int)
    t1 = np.full(n, -1, dtype=int)
    bret = np.full(n, np.nan)
    for t in range(n - 1):
        if np.isnan(vol[t]) or vol[t] <= 0 or t + max_h >= n:
            continue
        path = close[t + 1: t + max_h + 1] / close[t] - 1.0
        up = np.flatnonzero(path >= pt * vol[t])
        dn = np.flatnonzero(path <= -sl * vol[t])
        first_up = up[0] if len(up) else max_h + 1
        first_dn = dn[0] if len(dn) else max_h + 1
        if first_up < first_dn:
            hit, lab = first_up, 1
        elif first_dn < first_up:
            hit, lab = first_dn, -1
        else:  # vertical barrier
            hit, lab = max_h - 1, int(np.sign(path[-1])) or 1
        t1[t] = t + 1 + hit
        bret[t] = path[hit]
        label[t] = lab
    return label, t1, bret


def uniqueness_weights(idx, t1, n):
    """Average-uniqueness sample weights for overlapping labels (AFML 4.5)."""
    conc = np.zeros(n)
    for i in idx:
        conc[i: t1[i] + 1] += 1
    w = np.array([np.mean(1.0 / conc[i: t1[i] + 1]) for i in idx])
    return w / w.mean()


def purged_walk_forward(n, t1, test_bounds, embargo=5):
    """Expanding walk-forward with purging (AFML 7).

    test_bounds: list of (start, end) index pairs. Training set for each
    fold = all labeled samples whose label window ends before the test
    start minus the embargo, so no label overlaps the test period.
    """
    for ts, te in test_bounds:
        train = np.flatnonzero((t1 >= 0) & (t1 < ts - embargo))
        test = np.flatnonzero((t1 >= 0) & (np.arange(n) >= ts)
                              & (np.arange(n) < te))
        yield train, test


def event_backtest(idx, take, side, bret, t1, cost=1e-4):
    """Sequential non-overlapping trades: when flat and take[i] is True,
    enter with side[i] at day idx[i], hold to the barrier exit t1, pay a
    round-trip cost. Returns per-trade net returns and holding periods.
    `take`/`side` are aligned with `idx`; `bret`/`t1` are global arrays."""
    rets, holds = [], []
    next_free = -1
    for i, t in enumerate(idx):
        if t < next_free or not take[i]:
            continue
        rets.append(side[i] * bret[t] - cost)
        holds.append(t1[t] - t)
        next_free = t1[t] + 1
    return np.array(rets), np.array(holds)


def backtest_stats(rets, holds, n_years):
    """Hit rate, bps/trade, annualized Sharpe, PSR vs zero (AFML 14)."""
    if len(rets) < 2:
        return dict(trades=len(rets), hit=np.nan, bps=np.nan,
                    sharpe=np.nan, psr=np.nan, tpy=np.nan)
    sr = rets.mean() / rets.std(ddof=1)
    tpy = len(rets) / n_years
    g3, g4 = skew(rets), kurtosis(rets, fisher=False)
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    psr = norm.cdf(np.sqrt(len(rets) - 1) * sr / denom)
    return dict(trades=len(rets), hit=(rets > 0).mean() * 100,
                bps=rets.mean() * 1e4, sharpe=sr * np.sqrt(tpy),
                psr=psr * 100, tpy=tpy)
