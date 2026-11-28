"""Range-based realized volatility estimators and HAR building blocks.

All daily variances are in *daily* units; helpers annualize with 252 days.
With only end-of-day data we can't compute intraday realized variance, so
each day's variance is estimated from its OHLC bar:

    v_t = overnight_t**2 + RS_t
    overnight_t = ln(O_t / C_{t-1})
    RS_t        = ln(H/C)·ln(H/O) + ln(L/C)·ln(L/O)      (Rogers-Satchell)

This is the one-day building block of the Yang-Zhang estimator. It is
drift-robust and includes the overnight gap, which matters for Nifty because
a lot of the move happens overnight (US session, global news).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANN = 252
FLOOR = 1e-10


def _logs(df: pd.DataFrame):
    o, h, l, c = (np.log(df[k]) for k in ("open", "high", "low", "close"))
    return o, h, l, c


def parkinson_var(df: pd.DataFrame) -> pd.Series:
    _, h, l, _ = _logs(df)
    return ((h - l) ** 2) / (4 * np.log(2))


def garman_klass_var(df: pd.DataFrame) -> pd.Series:
    o, h, l, c = _logs(df)
    return 0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2


def rogers_satchell_var(df: pd.DataFrame) -> pd.Series:
    o, h, l, c = _logs(df)
    return (h - c) * (h - o) + (l - c) * (l - o)


def overnight_ret(df: pd.DataFrame) -> pd.Series:
    return np.log(df["open"] / df["close"].shift(1))


def close_ret(df: pd.DataFrame) -> pd.Series:
    return np.log(df["close"] / df["close"].shift(1))


def daily_var(df: pd.DataFrame) -> pd.Series:
    """One-day variance proxy: overnight gap squared + Rogers-Satchell intraday."""
    v = overnight_ret(df) ** 2 + rogers_satchell_var(df)
    return v.clip(lower=FLOOR)


def yang_zhang_vol(df: pd.DataFrame, window: int) -> pd.Series:
    """Rolling Yang-Zhang (2000) annualized volatility."""
    o, h, l, c = _logs(df)
    on = o - c.shift(1)            # overnight
    oc = c - o                     # open-to-close
    rs = rogers_satchell_var(df)
    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    var = (on.rolling(window).var() + k * oc.rolling(window).var()
           + (1 - k) * rs.rolling(window).mean())
    return np.sqrt(ANN * var)


def ann_vol(var_mean: pd.Series) -> pd.Series:
    return np.sqrt(ANN * var_mean)


def har_components(v: pd.Series) -> pd.DataFrame:
    """Daily, weekly (5d) and monthly (22d) realized vol, annualized, known at t."""
    return pd.DataFrame({
        "rv_d": ann_vol(v),
        "rv_w": ann_vol(v.rolling(5).mean()),
        "rv_m": ann_vol(v.rolling(22).mean()),
    })


def forward_rv(v: pd.Series, h: int) -> pd.Series:
    """Annualized realized vol over days t+1..t+h (the forecast TARGET at time t)."""
    fwd_mean = v[::-1].rolling(h).mean()[::-1].shift(-1)
    return ann_vol(fwd_mean)


def forward_cc_vol(close: pd.Series, h: int) -> pd.Series:
    """Close-to-close realized vol over t+1..t+h (root mean square, no demeaning)."""
    r2 = np.log(close / close.shift(1)) ** 2
    return ann_vol(r2[::-1].rolling(h).mean()[::-1].shift(-1))
