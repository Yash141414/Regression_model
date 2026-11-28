"""Merge index, VIX, macro and option-chain data into one daily feature table.

Rule: every feature in row t uses only information available at the
close of day t. Targets (prefixed y_) describe days t+1..t+h.

Usage:  python -m src.features.build
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config, path
from src.data.fetch_index import load
from src.features import volatility as vol

VOL_FEATURES_BASE = ["log_rv_d", "log_rv_w", "log_rv_m"]
# Note: the variance risk premium (vrp = log_vix - log_rv_m) is an exact linear
# combination of two regressors, so it is kept for analysis but left out of the
# regressions. The model learns the VRP effect through the log_vix and log_rv_m
# coefficients.
VOL_FEATURES_EXT = VOL_FEATURES_BASE + [
    "log_vix", "d_log_vix", "neg_ret_d", "neg_ret_w", "abs_gap", "event_next_h",
]
VOL_FEATURES_CHAIN = VOL_FEATURES_EXT + [
    "log_iv_h", "term_slope", "skew_1", "pcr_oi", "days_to_expiry",
]
DIR_FEATURES = [
    "mom_5", "mom_20", "ma20_dist", "ma50_dist", "rsi_14", "d5_log_vix",
    "spx_ret_lag", "usdinr_ret_lag", "brent_ret_lag",
]
DIR_FEATURES_CHAIN = DIR_FEATURES + ["pcr_oi", "pcr_chg", "maxpain_dist", "skew_1"]


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def lagged_foreign_return(name: str, india_dates: pd.DatetimeIndex) -> pd.Series:
    """Latest foreign-market daily return from a session that closed *before* India's close.

    US/London sessions on date t close after NSE's 15:30 IST close, so on India
    date t we may only use foreign returns dated t-1 or earlier.
    """
    s = load(name)["close"]
    ret = np.log(s / s.shift(1)).dropna().rename("ret").reset_index()
    left = pd.DataFrame({"date": india_dates})
    m = pd.merge_asof(left, ret, on="date", allow_exact_matches=False)
    return m.set_index("date")["ret"]


def event_flags(dates: pd.DatetimeIndex, h: int) -> pd.Series:
    """1 if a scheduled event falls after day t and on or before day t+h (trading days)."""
    p = path("events")
    if not p.exists():
        return pd.Series(0, index=dates)
    ev = pd.to_datetime(pd.read_csv(p)["date"]).values
    end = pd.Series(dates, index=dates).shift(-h)
    # For the last h rows the future trading dates are unknown: approximate with calendar days.
    end = end.fillna(pd.Series(dates + pd.Timedelta(days=int(h * 7 / 5) + 1), index=dates))
    flags = [int(((ev > np.datetime64(t)) & (ev <= np.datetime64(e))).any())
             for t, e in zip(dates, end)]
    return pd.Series(flags, index=dates)


def build(include_chain: bool = True) -> pd.DataFrame:
    cfg = load_config()
    h = cfg["model"]["horizon"]
    nifty = load("nifty")
    vix = load("vix")["close"].reindex(nifty.index).ffill()

    v = vol.daily_var(nifty)
    r = vol.close_ret(nifty)
    f = vol.har_components(v)
    f["log_rv_d"], f["log_rv_w"], f["log_rv_m"] = (np.log(f[c]) for c in ("rv_d", "rv_w", "rv_m"))
    f["yz_22"] = vol.yang_zhang_vol(nifty, 22)
    f["close"] = nifty["close"]
    f["ret"] = r

    f["vix"] = vix / 100
    f["log_vix"] = np.log(f["vix"])
    f["d_log_vix"] = f["log_vix"].diff()
    f["d5_log_vix"] = f["log_vix"].diff(5)
    f["vrp"] = f["log_vix"] - f["log_rv_m"]
    f["neg_ret_d"] = r.clip(upper=0)
    f["neg_ret_w"] = r.clip(upper=0).rolling(5).sum()
    f["abs_gap"] = vol.overnight_ret(nifty).abs()
    f["event_next_h"] = event_flags(nifty.index, h)

    c = nifty["close"]
    f["mom_5"] = np.log(c / c.shift(5))
    f["mom_20"] = np.log(c / c.shift(20))
    f["ma20_dist"] = c / c.rolling(20).mean() - 1
    f["ma50_dist"] = c / c.rolling(50).mean() - 1
    f["rsi_14"] = (rsi(c) - 50) / 50
    for name in ("spx", "usdinr", "brent"):
        f[f"{name}_ret_lag"] = lagged_foreign_return(name, nifty.index)

    # ---- targets --------------------------------------------------------
    f["y_rv"] = vol.forward_rv(v, h)
    f["y_log_rv"] = np.log(f["y_rv"])
    f["y_cc_vol"] = vol.forward_cc_vol(c, h)
    f["y_ret"] = np.log(c.shift(-h) / c)
    f["y_up"] = (f["y_ret"] > 0).astype(float).where(f["y_ret"].notna())

    if include_chain:
        from src.features.options import load_chain_features
        cf = load_chain_features()
        f = f.join(cf, how="left")
        f["log_iv_h"] = np.log(f["iv_cm_h"])

    f.index.name = "date"
    f.to_pickle(path("processed") / "features.pkl")
    return f


def load_features() -> pd.DataFrame:
    p = path("processed") / "features.pkl"
    return pd.read_pickle(p) if p.exists() else build()


if __name__ == "__main__":
    df = build()
    print(df.tail(3).T.to_string())
