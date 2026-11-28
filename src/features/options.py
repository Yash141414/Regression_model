"""Option-chain features from the daily NIFTY bhavcopy.

Time to expiry is measured in TRADING years (business days / 252), so implied
vols are in the same units as the realized-vol forecasts and can be compared
directly. This drops the weekend effect that calendar time adds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config, path
from src.strategy.pricing import implied_vol

ANN = 252


def t_years(d: pd.Timestamp, expiry: pd.Timestamp) -> float:
    return np.busday_count(d.date(), expiry.date()) / ANN


def parity_forward(opt: pd.DataFrame, T: float, r: float) -> tuple[float, float]:
    """Forward from put-call parity at the strike where |C - P| is smallest.

    Returns (forward, strike used). `opt` holds one expiry on one date.
    """
    piv = opt.pivot_table(index="strike", columns="opt_type", values="price", aggfunc="first")
    traded = opt[opt["contracts"] > 0].groupby("strike")["opt_type"].nunique()
    piv = piv.loc[piv.index.intersection(traded[traded == 2].index)]
    piv = piv.dropna(subset=[c for c in ("CE", "PE") if c in piv.columns])
    if piv.empty or "CE" not in piv or "PE" not in piv:
        return float("nan"), float("nan")
    k = (piv["CE"] - piv["PE"]).abs().idxmin()
    return float(k + (piv.at[k, "CE"] - piv.at[k, "PE"]) * np.exp(r * T)), float(k)


def _iv_at(opt: pd.DataFrame, F: float, T: float, r: float, K: float, cp: str) -> float:
    row = opt[(opt["strike"] == K) & (opt["opt_type"] == cp)]
    if row.empty:
        return float("nan")
    return implied_vol(float(row["price"].iloc[0]), F, K, T, r, cp)


def nearest_strike(opt: pd.DataFrame, x: float) -> float:
    strikes = opt["strike"].unique()
    return float(strikes[np.abs(strikes - x).argmin()])


def atm_iv(opt: pd.DataFrame, F: float, T: float, r: float) -> float:
    """Mean of call and put IV at the strike nearest the forward."""
    K = nearest_strike(opt, F)
    ivs = [_iv_at(opt, F, T, r, K, cp) for cp in ("CE", "PE")]
    ivs = [v for v in ivs if np.isfinite(v)]
    return float(np.mean(ivs)) if ivs else float("nan")


def skew(opt: pd.DataFrame, F: float, T: float, r: float, iv: float) -> float:
    """Put IV at the -1 sigma strike minus call IV at the +1 sigma strike."""
    if not np.isfinite(iv):
        return float("nan")
    m = iv * np.sqrt(T)
    kp, kc = nearest_strike(opt, F * np.exp(-m)), nearest_strike(opt, F * np.exp(m))
    return _iv_at(opt, F, T, r, kp, "PE") - _iv_at(opt, F, T, r, kc, "CE")


def max_pain(opt: pd.DataFrame) -> float:
    oi = opt.pivot_table(index="strike", columns="opt_type", values="oi", aggfunc="sum").fillna(0)
    if "CE" not in oi or "PE" not in oi:
        return float("nan")
    K = oi.index.values
    pain = [(oi["CE"].values * np.maximum(s - K, 0)).sum()
            + (oi["PE"].values * np.maximum(K - s, 0)).sum() for s in K]
    return float(K[int(np.argmin(pain))])


def cm_iv(points: list[tuple[float, float]], target_T: float) -> float:
    """Constant-maturity IV by linear interpolation in total variance.

    Flat-extrapolates IV outside the observed maturities.
    """
    pts = sorted((T, iv) for T, iv in points if np.isfinite(iv) and T > 0)
    if not pts:
        return float("nan")
    if target_T <= pts[0][0]:
        return pts[0][1]
    if target_T >= pts[-1][0]:
        return pts[-1][1]
    for (T1, v1), (T2, v2) in zip(pts, pts[1:]):
        if T1 <= target_T <= T2:
            w = v1 ** 2 * T1 + (v2 ** 2 * T2 - v1 ** 2 * T1) * (target_T - T1) / (T2 - T1)
            return float(np.sqrt(w / target_T))
    return float("nan")


def day_features(day: pd.DataFrame, r: float, min_dte: int, horizon: int) -> dict:
    d = day["date"].iloc[0]
    opts = day[day["instrument"] == "OPT"]
    futs = day[day["instrument"] == "FUT"].sort_values("expiry")
    expiries = sorted(e for e in opts["expiry"].unique() if e >= d)
    out = {"date": d,
           "days_to_expiry": (expiries[0] - d).days if expiries else np.nan,
           "lot": day["lot"].dropna().iloc[0] if day["lot"].notna().any() else np.nan,
           "fut_close": float(futs["price"].iloc[0]) if len(futs) else np.nan}

    usable = [e for e in expiries if (e - d).days >= min_dte][:3]
    term = []
    for i, e in enumerate(usable):
        o = opts[opts["expiry"] == e]
        T = t_years(d, e)
        F, _ = parity_forward(o, T, r)
        if not np.isfinite(F):
            continue
        iv = atm_iv(o, F, T, r)
        term.append((T, iv))
        if i == 0:
            K = nearest_strike(o, F)
            straddle = o[o["strike"] == K]["price"].sum()
            ce_oi = o.loc[o["opt_type"] == "CE", "oi"].sum()
            pe_oi = o.loc[o["opt_type"] == "PE", "oi"].sum()
            mp = max_pain(o)
            out.update({
                "expiry_1": e, "T_1": T, "fwd_1": F, "iv_1": iv,
                "skew_1": skew(o, F, T, r, iv),
                "straddle_pct": straddle / F,
                "pcr_oi": pe_oi / ce_oi if ce_oi > 0 else np.nan,
                "pcr_chg": (o.loc[o["opt_type"] == "PE", "chg_oi"].sum()
                            - o.loc[o["opt_type"] == "CE", "chg_oi"].sum()) / max(ce_oi + pe_oi, 1),
                "maxpain_dist": mp / F - 1 if np.isfinite(mp) else np.nan,
            })
        elif i == 1:
            out.update({"expiry_2": e, "T_2": T, "iv_2": iv})
    out["iv_cm_h"] = cm_iv(term, horizon / ANN)    # IV matched to the forecast horizon
    out["iv_cm_22"] = cm_iv(term, 22 / ANN)        # ~1 month
    if "iv_1" in out and "iv_2" in out:
        out["term_slope"] = out["iv_2"] - out["iv_1"]
    return out


def build_chain_features(chain: pd.DataFrame, existing: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compute per-day chain features. Only dates missing from `existing` are computed."""
    cfg = load_config()
    r, min_dte = cfg["options"]["risk_free"], cfg["options"]["min_dte_days"]
    h = cfg["model"]["horizon"]
    done = set(existing.index) if existing is not None else set()
    rows = [day_features(g, r, min_dte, h)
            for d, g in chain.groupby("date", sort=True) if d not in done]
    feats = pd.DataFrame(rows).set_index("date") if rows else None
    if existing is not None:
        feats = existing if feats is None else pd.concat([existing, feats])
    feats = feats.sort_index()
    feats.to_pickle(path("processed") / "chain_features.pkl")
    return feats


def update_chain_features() -> pd.DataFrame:
    """Incremental refresh used by the daily live script."""
    from src.data.build_chain import build
    p = path("processed") / "chain_features.pkl"
    existing = pd.read_pickle(p) if p.exists() else None
    return build_chain_features(build(), existing)


def load_chain_features(rebuild: bool = False) -> pd.DataFrame:
    p = path("processed") / "chain_features.pkl"
    if p.exists() and not rebuild:
        return pd.read_pickle(p)
    from src.data.build_chain import load_chain
    return build_chain_features(load_chain())
