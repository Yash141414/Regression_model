import math

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import txn_charges
from src.features import volatility as vol
from src.features.options import cm_iv, max_pain
from src.models.validate import diebold_mariano, walk_forward
from src.strategy.pricing import black76, implied_vol
from src.strategy.signals import decide, max_loss_points


# ---------------------------------------------------------------- pricing
@pytest.mark.parametrize("cp", ["CE", "PE"])
@pytest.mark.parametrize("K", [22000, 24000, 26000])
@pytest.mark.parametrize("sigma", [0.08, 0.15, 0.6])
def test_iv_round_trip(cp, K, sigma):
    F, T, r = 24000.0, 5 / 252, 0.065
    p = black76(F, K, T, sigma, r, cp)
    intrinsic = math.exp(-r * T) * max(F - K, 0) if cp == "CE" else math.exp(-r * T) * max(K - F, 0)
    if p - intrinsic < 0.05:
        pytest.skip("no time value left to invert")
    assert implied_vol(p, F, K, T, r, cp) == pytest.approx(sigma, abs=1e-5)


def test_put_call_parity():
    F, K, T, r, s = 24100.0, 24000.0, 0.02, 0.065, 0.14
    c, p = black76(F, K, T, s, r, "CE"), black76(F, K, T, s, r, "PE")
    assert c - p == pytest.approx(math.exp(-r * T) * (F - K), abs=1e-8)


def test_iv_rejects_arbitrage_price():
    assert math.isnan(implied_vol(0.0, 24000, 24000, 0.02, 0.06, "CE"))
    assert math.isnan(implied_vol(30000, 24000, 24000, 0.02, 0.06, "CE"))


# ---------------------------------------------------------------- vol estimators
def _gbm_ohlc(n=4000, sigma=0.2, steps=78, seed=0):
    """Simulated daily OHLC from an intraday GBM path (no drift, no overnight gap)."""
    rng = np.random.default_rng(seed)
    dt = 1 / (252 * steps)
    inc = rng.normal(0, sigma * np.sqrt(dt), (n, steps))
    intraday = np.concatenate([np.zeros((n, 1)), np.cumsum(inc, axis=1)], axis=1)
    open_level = np.concatenate([[0.0], np.cumsum(intraday[:-1, -1])])
    logp = open_level[:, None] + intraday
    o, c = logp[:, 0], logp[:, -1]
    h, l = logp.max(axis=1), logp.min(axis=1)
    return pd.DataFrame(np.exp(np.c_[o, h, l, c]), columns=["open", "high", "low", "close"])


def test_range_estimators_recover_gbm_vol():
    df = _gbm_ohlc(n=2000, steps=375)    # 1-minute steps over a 6h15m NSE session
    for est in (vol.parkinson_var, vol.garman_klass_var, vol.rogers_satchell_var):
        ann = np.sqrt(252 * est(df).mean())
        # Discrete sampling biases range estimators slightly downward.
        assert ann == pytest.approx(0.2, rel=0.08), est.__name__
    assert vol.yang_zhang_vol(df, 22).median() == pytest.approx(0.2, rel=0.1)


def test_forward_rv_uses_only_next_h_days():
    v = pd.Series(np.arange(1, 11, dtype=float))
    f = vol.forward_rv(v, 3)
    assert f.iloc[0] == pytest.approx(np.sqrt(252 * np.mean([2, 3, 4])))
    assert np.isnan(f.iloc[-3:]).all()      # not enough future data


# ---------------------------------------------------------------- no look-ahead
def test_har_features_do_not_see_the_future():
    df = _gbm_ohlc(600, seed=1)
    f1 = vol.har_components(vol.daily_var(df))
    df2 = df.copy()
    df2.iloc[400:] = df2.iloc[400:].sample(frac=1, random_state=3).values   # scramble the future
    f2 = vol.har_components(vol.daily_var(df2))
    pd.testing.assert_frame_equal(f1.iloc[:400], f2.iloc[:400])


def test_walk_forward_purges_overlapping_targets():
    """A model trained at t must only see rows <= t - h."""
    n, h = 60, 5
    df = pd.DataFrame({"x": np.arange(n, dtype=float), "y": np.arange(n, dtype=float)},
                      index=pd.bdate_range("2020-01-01", periods=n))
    seen = []

    class Spy:
        def fit(self, X, y):
            seen.append(X.index.max()); self.c = 0; return self

        def predict(self, X):
            return np.zeros(len(X))

    out = walk_forward(df, ["x"], "y", Spy, horizon=h, min_train=10, refit_every=1)
    pos = {d: i for i, d in enumerate(df.index)}
    for t, last_train in zip(out.index, seen):
        assert pos[last_train] <= pos[t] - h


# ---------------------------------------------------------------- options utils
def test_cm_iv_interpolates_total_variance():
    pts = [(0.02, 0.10), (0.04, 0.20)]
    iv = cm_iv(pts, 0.03)
    w = (0.1 ** 2 * 0.02 + 0.2 ** 2 * 0.04) / 2
    assert iv == pytest.approx(np.sqrt(w / 0.03))
    assert cm_iv(pts, 0.01) == 0.10 and cm_iv(pts, 0.1) == 0.20


def test_max_pain():
    o = pd.DataFrame({"strike": [100, 100, 110, 110, 120, 120],
                      "opt_type": ["CE", "PE"] * 3,
                      "oi": [0, 1000, 10, 10, 1000, 0]})
    assert max_pain(o) == 110


# ---------------------------------------------------------------- signal + costs
CFG = {"strategy": {"edge_short": 0.15, "edge_long": -0.15, "short_k": 1.0, "wing_k": 2.0,
                    "tilt_prob": 0.6, "skip_event_weeks": True}}
STRIKES = np.arange(22000, 26050, 50)


def test_decide_bands():
    T = 5 / 252
    assert decide(24000, T, 0.10, 0.13, STRIKES, CFG).action == "short_condor"
    assert decide(24000, T, 0.15, 0.12, STRIKES, CFG).action == "long_straddle"
    assert decide(24000, T, 0.12, 0.125, STRIKES, CFG).action == "none"
    assert decide(24000, T, 0.10, 0.13, STRIKES, CFG, event=True).action == "none"
    s = decide(24000, T, 0.10, 0.13, STRIKES, CFG, p_up=0.7, use_tilt=True)
    assert s.action == "bull_put" and all(l.cp == "PE" for l in s.legs)


def test_condor_strikes_ordered_and_max_loss():
    s = decide(24000, 5 / 252, 0.12, 0.16, STRIKES, CFG)
    sp, lp, sc, lc = (l.strike for l in s.legs)     # put side, then call side
    assert lp < sp < 24000 < sc < lc
    prices = {(l.strike, l.cp): 10.0 if l.qty < 0 else 3.0 for l in s.legs}
    credit = 2 * (10 - 3)
    width = max(sp - lp, lc - sc)
    assert max_loss_points(s, prices) == pytest.approx(width - credit)


def test_charges_sell_side_has_stt():
    c = {"brokerage_per_order": 20, "stt_sell_pct": 0.001, "exchange_pct": 0.0003503,
         "sebi_pct": 1e-6, "stamp_buy_pct": 3e-5, "gst_pct": 0.18}
    v = 100000.0
    assert txn_charges(v, "sell", c) - txn_charges(v, "buy", c) == pytest.approx(v * (0.001 - 3e-5))


def test_diebold_mariano_sign():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1.0, 0.3, 500), rng.normal(1.3, 0.3, 500)
    stat, p = diebold_mariano(a, b, 4)
    assert stat < -5 and p < 1e-6
