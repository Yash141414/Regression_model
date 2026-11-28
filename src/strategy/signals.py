"""Turn model forecasts into an option structure.

    edge = IV / sigma_hat - 1
      edge >  edge_short  -> options rich  -> sell premium (iron condor, defined risk)
      edge <  edge_long   -> options cheap -> buy ATM straddle (long gamma)
      otherwise           -> no trade

Strikes come from OUR forecast move, not the market's:
    short strikes at F * exp(+/- short_k * sigma_hat * sqrt(T))
    long wings    at F * exp(+/- wing_k  * sigma_hat * sqrt(T))

Optional direction tilt (Model B): when P(up) > tilt_prob, keep only the put
side (bull put spread). When P(up) < 1 - tilt_prob, keep only the call side
(bear call spread).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Leg:
    strike: float
    cp: str        # "CE" | "PE"
    qty: int       # +1 long, -1 short (per lot)


@dataclass
class Signal:
    action: str                     # "short_condor" | "bull_put" | "bear_call" | "long_straddle" | "none"
    edge: float
    sigma_hat: float
    iv: float
    legs: list[Leg] = field(default_factory=list)
    reason: str = ""


def _snap(strikes: np.ndarray, x: float, direction: str) -> float:
    """Nearest listed strike at or beyond x ('up' -> >= x, 'down' -> <= x)."""
    if direction == "up":
        c = strikes[strikes >= x]
        return float(c.min()) if c.size else float(strikes.max())
    c = strikes[strikes <= x]
    return float(c.max()) if c.size else float(strikes.min())


def decide(F: float, T: float, sigma_hat: float, iv: float, strikes: np.ndarray,
           cfg: dict, p_up: float | None = None, event: bool = False,
           use_tilt: bool = False, force: str | None = None) -> Signal:
    s = cfg["strategy"]
    strikes = np.sort(np.asarray(strikes, dtype=float))
    if not all(np.isfinite([F, T, sigma_hat, iv])) or T <= 0 or strikes.size < 4:
        return Signal("none", np.nan, sigma_hat, iv, reason="missing inputs")
    edge = iv / sigma_hat - 1

    mode = force
    if mode is None:
        if edge > s["edge_short"]:
            mode = "short"
        elif edge < s["edge_long"]:
            mode = "long"
        else:
            return Signal("none", edge, sigma_hat, iv, reason="edge inside band")
    if mode == "short" and event and s.get("skip_event_weeks", True) and force is None:
        return Signal("none", edge, sigma_hat, iv, reason="scheduled event in window")

    if mode == "long":
        k = float(strikes[np.abs(strikes - F).argmin()])
        return Signal("long_straddle", edge, sigma_hat, iv,
                      [Leg(k, "CE", +1), Leg(k, "PE", +1)], "IV below forecast")

    m1 = s["short_k"] * sigma_hat * math.sqrt(T)
    m2 = s["wing_k"] * sigma_hat * math.sqrt(T)
    sc = _snap(strikes, F * math.exp(m1), "up")
    sp = _snap(strikes, F * math.exp(-m1), "down")
    lc = _snap(strikes, max(F * math.exp(m2), sc + 1), "up")
    lp = _snap(strikes, min(F * math.exp(-m2), sp - 1), "down")
    if not (lp < sp < sc < lc):
        return Signal("none", edge, sigma_hat, iv, reason="strike grid too narrow")
    put_side = [Leg(sp, "PE", -1), Leg(lp, "PE", +1)]
    call_side = [Leg(sc, "CE", -1), Leg(lc, "CE", +1)]

    if use_tilt and p_up is not None and np.isfinite(p_up):
        if p_up > s["tilt_prob"]:
            return Signal("bull_put", edge, sigma_hat, iv, put_side, f"IV rich, P(up)={p_up:.2f}")
        if p_up < 1 - s["tilt_prob"]:
            return Signal("bear_call", edge, sigma_hat, iv, call_side, f"IV rich, P(up)={p_up:.2f}")
    return Signal("short_condor", edge, sigma_hat, iv, put_side + call_side, "IV above forecast")


def max_loss_points(sig: Signal, entry_prices: dict) -> float:
    """Worst-case loss per unit at expiry (points), given entry prices per leg."""
    net = sum(-leg.qty * entry_prices[(leg.strike, leg.cp)] for leg in sig.legs)  # credit > 0
    if sig.action == "long_straddle":
        return -net
    widths = []
    for cp in ("PE", "CE"):
        side = [l for l in sig.legs if l.cp == cp]
        if side:
            widths.append(abs(side[0].strike - side[1].strike))
    return max(widths) - net
