"""Black-76 pricing, Greeks and implied volatility for European index options.

Nifty options are European and cash-settled. We price them off the forward
(F, recovered from put-call parity or the future) so dividends and carry are
already in F.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _d1d2(F, K, T, sigma):
    sqt = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / sqt
    return d1, d1 - sqt


def black76(F, K, T, sigma, r, cp: str):
    """Price of a call ('CE') or put ('PE')."""
    if T <= 0 or sigma <= 0:
        intrinsic = max(F - K, 0.0) if cp == "CE" else max(K - F, 0.0)
        return math.exp(-r * max(T, 0)) * intrinsic
    d1, d2 = _d1d2(F, K, T, sigma)
    df = math.exp(-r * T)
    if cp == "CE":
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def vega(F, K, T, sigma, r):
    d1, _ = _d1d2(F, K, T, sigma)
    return math.exp(-r * T) * F * norm.pdf(d1) * math.sqrt(T)


def delta(F, K, T, sigma, r, cp: str):
    d1, _ = _d1d2(F, K, T, sigma)
    df = math.exp(-r * T)
    return df * norm.cdf(d1) if cp == "CE" else -df * norm.cdf(-d1)


def implied_vol(price, F, K, T, r, cp: str, lo=1e-4, hi=5.0) -> float:
    """Implied vol by Brent's method; NaN if the price violates no-arbitrage bounds."""
    if not (price > 0 and T > 0 and F > 0 and K > 0):
        return float("nan")
    df = math.exp(-r * T)
    intrinsic = df * (max(F - K, 0.0) if cp == "CE" else max(K - F, 0.0))
    upper = df * (F if cp == "CE" else K)
    if price <= intrinsic + 1e-8 or price >= upper:
        return float("nan")
    f = lambda s: black76(F, K, T, s, r, cp) - price
    try:
        return brentq(f, lo, hi, xtol=1e-7, maxiter=200)
    except ValueError:
        return float("nan")


def payoff(S, K, cp: str):
    return max(S - K, 0.0) if cp == "CE" else max(K - S, 0.0)
