"""Daily paper-trading run. Execute after the NSE bhavcopy is out (~7 pm IST).

    python -m src.live.daily_signal            # update data, print signal, log/settle paper trades
    python -m src.live.daily_signal --no-fetch # use data already on disk
    python -m src.live.daily_signal --log      # log a paper trade even if today is not an expiry day

Steps:
  1. refresh Yahoo index data and the last few bhavcopies
  2. rebuild features (chain features update incrementally)
  3. fit Model A (HAR-ext) and Model B on all history whose target is known
  4. forecast 5-day vol, compare with the ATM IV of the next weekly expiry
  5. print the decision, and on expiry days log it to paper_trades.csv
  6. settle earlier paper trades whose expiry has passed (stop-loss rule included)
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.backtest.engine import Market, simulate_trade
from src.config import load_config, path
from src.data import fetch_bhavcopy, fetch_index
from src.features import build as fb
from src.features.options import t_years, update_chain_features
from src.models.direction import UpProbability
from src.models.har import LogVolRegressor
from src.strategy.signals import Leg, Signal, decide

LOG_COLS = ["logged_on", "entry", "expiry", "action", "edge", "sigma_hat", "iv", "fwd", "p_up",
            "strikes", "credit_pts", "max_loss_pts", "lots", "exit_reason", "exit_date",
            "spot_T", "pnl_rs"]


def refresh_data() -> None:
    fetch_index.run()
    fetch_bhavcopy.run(date.today() - timedelta(days=10), date.today())


def fit_and_forecast(df: pd.DataFrame, cfg: dict) -> tuple[pd.Timestamp, float, float]:
    feats_v, feats_d = fb.VOL_FEATURES_EXT, fb.DIR_FEATURES
    train_v = df.dropna(subset=feats_v + ["y_log_rv"])
    train_d = df.dropna(subset=feats_d + ["y_up"])
    mv = LogVolRegressor("ols").fit(train_v[feats_v], train_v["y_log_rv"])
    md = UpProbability().fit(train_d[feats_d], train_d["y_up"])
    last = df.dropna(subset=feats_v).index.max()
    x = df.loc[[last]]
    sigma = float(mv.predict_vol(x[feats_v])[0])
    p_up = float(md.predict(x[feats_d])[0]) if x[feats_d].notna().all(axis=None) else np.nan
    return last, sigma, p_up


def parse_legs(txt: str) -> list[Leg]:
    legs = []
    for part in str(txt).split("/"):
        k, cp, side = float(part[:-2]), "CE" if part[-2] == "C" else "PE", part[-1]
        legs.append(Leg(k, cp, +1 if side == "+" else -1))
    return legs


def settle_open(log: pd.DataFrame, mkt: Market, cfg: dict, asof: pd.Timestamp) -> pd.DataFrame:
    for i, row in log[log["exit_reason"].fillna("open") == "open"].iterrows():
        if row["action"] == "none":
            continue
        sig = Signal(row["action"], row["edge"], row["sigma_hat"], row["iv"], parse_legs(row["strikes"]))
        res = simulate_trade(mkt, pd.Timestamp(row["entry"]), pd.Timestamp(row["expiry"]), sig,
                             cfg, cfg["costs"], row["fwd"], settle_by=asof)
        for k in ("exit_reason", "exit_date", "spot_T", "pnl_rs"):
            if k in res:
                log.at[i, k] = res[k]
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--log", action="store_true", help="log a paper trade even on non-expiry days")
    a = ap.parse_args()
    cfg = load_config()

    if not a.no_fetch:
        refresh_data()
    update_chain_features()
    df = fb.build(include_chain=True)

    d, sigma, p_up = fit_and_forecast(df, cfg)
    mkt = Market()
    if d not in mkt.dates:
        d = mkt.dates[mkt.dates <= d].max()
        print(f"(no bhavcopy for latest index date; using chain date {d.date()})")
    expiries = [e for e in mkt.expiries if e > d and (e - d).days >= 1]
    is_entry_day = d in set(mkt.expiries)   # weekly cycle: enter at expiry-day close
    e = expiries[0]
    if not is_entry_day and (e - d).days < cfg["options"]["min_dte_days"] and len(expiries) > 1:
        e = expiries[1]

    from src.features.options import atm_iv, parity_forward
    opts = mkt.price.loc[(d, e)].reset_index()
    opts.columns = ["strike", "opt_type", "price"]
    opts["contracts"] = 1
    T = t_years(d, e)
    F, _ = parity_forward(opts, T, cfg["options"]["risk_free"])
    iv = atm_iv(opts, F, T, cfg["options"]["risk_free"])
    event = bool(df.at[d, "event_next_h"]) if d in df.index else False
    use_tilt = bool(cfg["strategy"].get("use_tilt", False))
    sig = decide(F, T, sigma, iv, opts["strike"].unique(), cfg, p_up=p_up, event=event,
                 use_tilt=use_tilt)

    print("\n" + "=" * 64)
    print(f" Nifty weekly options signal: close of {d.date()}  (next expiry {e.date()})")
    print("=" * 64)
    print(f"  Forecast 5d realized vol (HAR-ext) : {sigma:6.2%}")
    print(f"  ATM implied vol, {e.date()}       : {iv:6.2%}")
    print(f"  Edge = IV / forecast - 1           : {sig.edge:+6.1%}   "
          f"(sell > {cfg['strategy']['edge_short']:+.0%}, buy < {cfg['strategy']['edge_long']:+.0%})")
    print(f"  P(up over 5d), Model B             : {p_up:6.2f}   (tilt {'ON' if use_tilt else 'OFF'})")
    print(f"  Forward                            : {F:,.1f}   event in window: {event}")
    print(f"  Decision                           : {sig.action.upper()}  {sig.reason}")
    for l in sig.legs:
        px = mkt.px(d, e, l.strike, l.cp)
        print(f"     {'BUY ' if l.qty > 0 else 'SELL'} {int(l.strike)} {l.cp}  @ {px:,.2f}")
    print(f"  Entry day (expiry-day close)       : {'YES' if is_entry_day else 'no, informational only'}")

    log_path = path("paper_trades")
    log = pd.read_csv(log_path, parse_dates=["entry", "expiry"]) if log_path.exists() \
        else pd.DataFrame(columns=LOG_COLS)
    if (is_entry_day or a.log) and not (log["entry"] == d).any():
        row = {"logged_on": date.today().isoformat(), "entry": d, "expiry": e, "action": sig.action,
               "edge": sig.edge, "sigma_hat": sigma, "iv": iv, "fwd": F, "p_up": p_up,
               "exit_reason": "open" if sig.action != "none" else "no trade"}
        if sig.action != "none":
            res = simulate_trade(mkt, d, e, sig, cfg, cfg["costs"], F, settle_by=d)
            row.update({k: res.get(k) for k in ("strikes", "credit_pts", "max_loss_pts", "lots")})
            if res.get("action") == "none":
                row.update({"action": "none", "exit_reason": res.get("reason")})
        log = pd.concat([log, pd.DataFrame([row])], ignore_index=True)
        print(f"  -> logged paper trade to {log_path.name}")
    log = settle_open(log, mkt, cfg, d)
    log[LOG_COLS].to_csv(log_path, index=False)

    closed = log[log["pnl_rs"].notna()]
    if len(closed):
        print(f"\n  Paper P&L: {len(closed)} closed trades, total Rs {closed['pnl_rs'].astype(float).sum():,.0f}, "
              f"win rate {(closed['pnl_rs'].astype(float) > 0).mean():.0%}")
    print()


if __name__ == "__main__":
    main()
