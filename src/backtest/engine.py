"""Weekly-expiry options backtest driven by the model forecasts.

Cycle: at the close of each weekly expiry day d, open a structure in the NEXT
weekly expiry E (about 5 trading days away, the same as the forecast horizon).
Hold it to expiry, or close it early if a short-premium position hits its stop.
Settle at intrinsic value against the Nifty close on E (NSE cash-settles
index options at the closing index value).

Fills are bhavcopy closes (the settle price if the contract didn't trade)
adjusted by slippage. Costs follow config.yaml. P&L is reported per unit in
index points (independent of sizing) and in rupees with risk-based lot sizing.

Usage:  python -m src.backtest.engine
"""
from __future__ import annotations

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config, path
from src.data.build_chain import load_chain
from src.data.fetch_index import load
from src.features.options import load_chain_features, t_years
from src.strategy.pricing import payoff
from src.strategy.signals import Signal, decide, max_loss_points


# ---------------------------------------------------------------------------
# Costs
# ---------------------------------------------------------------------------
def slip(price: float, c: dict) -> float:
    return max(c["slippage_pts"], c["slippage_pct"] * price)


def txn_charges(value: float, side: str, c: dict, orders: int = 1) -> float:
    """Statutory and broker charges in rupees on a premium turnover `value` (rupees)."""
    brok = c["brokerage_per_order"] * orders
    exch, sebi = value * c["exchange_pct"], value * c["sebi_pct"]
    gst = (brok + exch + sebi) * c["gst_pct"]
    stt = value * c["stt_sell_pct"] if side == "sell" else 0.0
    stamp = value * c["stamp_buy_pct"] if side == "buy" else 0.0
    return brok + exch + sebi + gst + stt + stamp


def zero_costs(c: dict) -> dict:
    return {k: 0.0 for k in c}


# ---------------------------------------------------------------------------
# Market data access
# ---------------------------------------------------------------------------
class Market:
    def __init__(self):
        chain = load_chain()
        opts = chain[chain["instrument"] == "OPT"]
        self.price = opts.set_index(["date", "expiry", "strike", "opt_type"])["price"].sort_index()
        self.price = self.price[~self.price.index.duplicated()]
        self.strikes = opts.groupby(["date", "expiry"])["strike"].unique()
        self.expiries = sorted(opts["expiry"].unique())
        self.dates = pd.DatetimeIndex(sorted(opts["date"].unique()))
        self.index_close = load("nifty")["close"]
        self.underlying = chain.dropna(subset=["underlying"]).groupby("date")["underlying"].first()

    def px(self, d, e, k, cp) -> float:
        try:
            v = float(self.price.loc[(d, e, k, cp)])
            return v if v > 0 else float("nan")
        except KeyError:
            return float("nan")

    def settle_spot(self, e) -> float:
        if e in self.index_close.index:
            return float(self.index_close.loc[e])
        if e in self.underlying.index:
            return float(self.underlying.loc[e])
        return float("nan")


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
def entry_schedule(mkt: Market) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(entry date, target expiry): every expiry date that is also a trading day."""
    exp_set = set(mkt.expiries)
    out = []
    for d in mkt.dates:
        if d not in exp_set:
            continue
        nxt = [e for e in mkt.expiries if e > d]
        if nxt and (nxt[0] - d).days <= 10:
            out.append((d, nxt[0]))
    return out


def simulate_trade(mkt: "Market", d, e, sig: Signal, cfg: dict, c: dict, F: float,
                   force: str | None = None, settle_by=None) -> dict:
    """Fill, size, path-check and settle one structure. Returns the trade fields.

    `settle_by` (live use) caps the evaluation date; unfinished trades return
    exit_reason="open".
    """
    lot = cfg["contract"]["lot_size"]
    risk = cfg["risk"]
    # ---- entry fills ------------------------------------------------
    mid = {(l.strike, l.cp): mkt.px(d, e, l.strike, l.cp) for l in sig.legs}
    if not all(np.isfinite(v) for v in mid.values()):
        return {"action": "none", "reason": "missing leg price"}
    fill = {key: p + (slip(p, c) if leg.qty > 0 else -slip(p, c))
            for leg in sig.legs for key, p in [((leg.strike, leg.cp), mid[(leg.strike, leg.cp)])]}
    credit = sum(-l.qty * fill[(l.strike, l.cp)] for l in sig.legs)   # >0 credit, <0 debit
    mloss = max_loss_points(sig, fill)
    if not np.isfinite(mloss) or mloss <= 0:
        return {"action": "none", "reason": "non-positive max loss"}

    # ---- sizing ---------------------------------------------------------
    if force:
        lots = 1                       # baselines: one lot every week, pure per-unit comparison
    else:
        thr = cfg["strategy"]["edge_short"] if credit > 0 else abs(cfg["strategy"]["edge_long"])
        scale = float(np.clip(abs(sig.edge) / (2 * thr), 0.5, 1.0))
        lots = int(min(risk["max_lots"],
                       math.floor(risk["capital"] * risk["risk_per_trade"] * scale / (mloss * lot))))
        if lots < 1 and mloss * lot <= risk["capital"] * risk["max_risk_per_trade"]:
            lots = 1                   # one lot is allowed if it stays within the hard cap
        if lots < 1:
            return {"action": "none", "reason": "one lot exceeds max risk"}
    units = lots * lot

    # ---- daily path: stop-loss for short premium -------------------------
    exit_date, exit_reason, exit_px = e, "expiry", None
    if credit > 0:
        stop = cfg["strategy"]["stop_mult"] * credit
        last = e if settle_by is None else min(e, pd.Timestamp(settle_by) + pd.Timedelta(days=1))
        path_days = mkt.dates[(mkt.dates > d) & (mkt.dates < last)]
        for t in path_days:
            cur = {(l.strike, l.cp): mkt.px(t, e, l.strike, l.cp) for l in sig.legs}
            if not all(np.isfinite(v) for v in cur.values()):
                continue
            cost_to_close = sum(-l.qty * cur[(l.strike, l.cp)] for l in sig.legs)
            if cost_to_close - credit >= stop:
                exit_date, exit_reason = t, "stop"
                exit_px = {k: (p - slip(p, c) if l.qty > 0 else p + slip(p, c))
                           for l in sig.legs for k, p in [((l.strike, l.cp), cur[(l.strike, l.cp)])]}
                break

    legs_txt = "/".join(f"{int(l.strike)}{l.cp[0]}{'+' if l.qty > 0 else '-'}" for l in sig.legs)
    if exit_px is None and settle_by is not None and pd.Timestamp(settle_by) < e:
        return {"reason": sig.reason, "exit_reason": "open", "strikes": legs_txt,
                "credit_pts": credit, "max_loss_pts": mloss, "lots": lots}

    # ---- exit / settlement ------------------------------------------------
    charges = 0.0
    for l in sig.legs:
        k = (l.strike, l.cp)
        charges += txn_charges(fill[k] * units, "buy" if l.qty > 0 else "sell", c)
    if exit_px is not None:
        exit_val = sum(l.qty * exit_px[(l.strike, l.cp)] for l in sig.legs)   # value received
        for l in sig.legs:
            k = (l.strike, l.cp)
            charges += txn_charges(exit_px[k] * units, "sell" if l.qty > 0 else "buy", c)
        S_T = float("nan")
    else:
        S_T = mkt.settle_spot(e)
        if not np.isfinite(S_T):
            return {"action": "none", "reason": "no settlement price"}
        exit_val = sum(l.qty * payoff(S_T, l.strike, l.cp) for l in sig.legs)
        for l in sig.legs:   # STT on exercise of ITM long options
            if l.qty > 0:
                charges += payoff(S_T, l.strike, l.cp) * units * c["stt_exercise_pct"]

    pnl_pts = credit + exit_val     # per unit, after slippage, before charges
    pnl_rs = pnl_pts * units - charges
    return {"reason": sig.reason, "exit_date": exit_date, "exit_reason": exit_reason,
                 "spot_T": S_T, "move_pct": S_T / F - 1 if np.isfinite(S_T) else np.nan,
                 "strikes": legs_txt,
                 "credit_pts": credit, "max_loss_pts": mloss, "lots": lots,
                 "pnl_pts": pnl_pts, "charges_rs": charges, "pnl_rs": pnl_rs,
                 "pnl_pts_net": pnl_rs / units}


def run_backtest(variant: str = "model", vol_col: str = "har_ext_vol", use_tilt: bool = False,
                 costs_on: bool = True, mkt: Market | None = None,
                 preds: pd.DataFrame | None = None, feats: pd.DataFrame | None = None) -> pd.DataFrame:
    cfg = load_config()
    c = cfg["costs"] if costs_on else zero_costs(cfg["costs"])
    mkt = mkt or Market()
    preds = preds if preds is not None else pd.read_pickle(path("processed") / "oos_predictions.pkl")
    cf = load_chain_features()
    feats = feats if feats is not None else pd.read_pickle(path("processed") / "features.pkl")
    force = {"always_short": "short", "always_long": "long"}.get(variant)

    rows = []
    for d, e in entry_schedule(mkt):
        if d not in cf.index or d not in preds.index:
            continue
        fr = cf.loc[d]
        if fr.get("expiry_1") != e:
            continue
        F, T, iv = fr["fwd_1"], t_years(d, e), fr["iv_1"]
        sigma = preds.at[d, vol_col] if vol_col in preds else np.nan
        p_up = preds.at[d, "p_up"] if "p_up" in preds else np.nan
        event = bool(feats.at[d, "event_next_h"]) if d in feats.index else False
        strikes = mkt.strikes.get((d, e), np.array([]))
        sig: Signal = decide(F, T, sigma, iv, strikes, cfg, p_up=p_up, event=event,
                             use_tilt=use_tilt, force=force)
        base = {"entry": d, "expiry": e, "action": sig.action, "edge": sig.edge,
                "sigma_hat": sigma, "iv": iv, "fwd": F}
        if sig.action == "none":
            rows.append({**base, "reason": sig.reason})
            continue

        rows.append({**base, **simulate_trade(mkt, d, e, sig, cfg, c, F, force=force)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Performance summary
# ---------------------------------------------------------------------------
def summarize(bt: pd.DataFrame, capital: float) -> dict:
    if "pnl_rs" not in bt:
        bt = bt.assign(pnl_rs=np.nan, pnl_pts_net=np.nan, charges_rs=np.nan, credit_pts=np.nan,
                       exit_reason=None)
    tr = bt[bt["action"] != "none"]
    weekly = bt.set_index("entry")["pnl_rs"].fillna(0.0)
    eq = capital + weekly.cumsum()
    dd = (eq - eq.cummax())
    ret = weekly / capital
    return {
        "weeks": len(bt), "trades": len(tr),
        "short": int((tr["credit_pts"] > 0).sum()), "long": int((tr["credit_pts"] < 0).sum()),
        "win_rate": float((tr["pnl_rs"] > 0).mean()) if len(tr) else np.nan,
        "total_pnl_rs": float(tr["pnl_rs"].sum()),
        "avg_pnl_rs": float(tr["pnl_rs"].mean()) if len(tr) else np.nan,
        "avg_pnl_pts_net": float(tr["pnl_pts_net"].mean()) if len(tr) else np.nan,
        "worst_trade_rs": float(tr["pnl_rs"].min()) if len(tr) else np.nan,
        "best_trade_rs": float(tr["pnl_rs"].max()) if len(tr) else np.nan,
        "charges_rs": float(tr["charges_rs"].sum()),
        "stops": int((tr.get("exit_reason") == "stop").sum()) if len(tr) else 0,
        "sharpe_ann": float(ret.mean() / ret.std() * np.sqrt(52)) if ret.std() > 0 else np.nan,
        "max_dd_rs": float(dd.min()),
        "cagr_on_capital": float((eq.iloc[-1] / capital) ** (52 / max(len(bt), 1)) - 1),
    }


def edge_analysis(short_bt: pd.DataFrame, long_bt: pd.DataFrame, q: int = 5) -> pd.DataFrame:
    """Does the model's edge sort the weekly outcomes of the always-on baselines?

    If the forecast has value, short-condor P&L should rise and long-straddle
    P&L should fall as edge = IV / sigma_hat - 1 increases.
    """
    cols = ["entry", "edge", "pnl_pts_net", "fwd"]
    s = short_bt.dropna(subset=["pnl_pts_net"])[cols].set_index("entry")
    l = long_bt.dropna(subset=["pnl_pts_net"])[cols].set_index("entry")
    d = s.join(l[["pnl_pts_net"]], rsuffix="_long", how="inner")
    d["bucket"] = pd.qcut(d["edge"], q, labels=[f"Q{i + 1}" for i in range(q)])
    t = d.groupby("bucket", observed=True).agg(
        edge_min=("edge", "min"), edge_max=("edge", "max"), weeks=("edge", "size"),
        short_condor_pts=("pnl_pts_net", "mean"), long_straddle_pts=("pnl_pts_net_long", "mean"))
    import statsmodels.api as sm
    for name, col in (("short_condor", "pnl_pts_net"), ("long_straddle", "pnl_pts_net_long")):
        y = d[col] / d["fwd"] * 1e4      # bps of the forward
        res = sm.OLS(y, sm.add_constant(d["edge"])).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
        t.attrs[name] = (float(res.params["edge"]), float(res.tvalues["edge"]))
    return t


def run_all() -> dict:
    cfg = load_config()
    cap = cfg["risk"]["capital"]
    mkt = Market()
    preds = pd.read_pickle(path("processed") / "oos_predictions.pkl")
    feats = pd.read_pickle(path("processed") / "features.pkl")
    variants = {
        "model (HAR-ext)": dict(variant="model", vol_col="har_ext_vol"),
        "model + direction tilt": dict(variant="model", vol_col="har_ext_vol", use_tilt=True),
        "model, zero costs": dict(variant="model", vol_col="har_ext_vol", costs_on=False),
        "always short condor": dict(variant="always_short", vol_col="har_ext_vol"),
        "always long straddle": dict(variant="always_long", vol_col="har_ext_vol"),
    }
    if "har_chain_vol" in preds:
        variants["model (HAR+chain)"] = dict(variant="model", vol_col="har_chain_vol")

    results, books = {}, {}
    for name, kw in variants.items():
        bt = run_backtest(mkt=mkt, preds=preds, feats=feats, **kw)
        books[name] = bt
        results[name] = summarize(bt, cap)
        print(f"  {name:24s} trades={results[name]['trades']:4d} "
              f"pnl=Rs {results[name]['total_pnl_rs']:>12,.0f}  sharpe={results[name]['sharpe_ann']:.2f}")
    summary = pd.DataFrame(results).T
    edge_tables = {"HAR-ext": edge_analysis(books["always short condor"], books["always long straddle"])}
    if "har_chain_vol" in preds:
        edge_tables["HAR+chain"] = edge_analysis(
            run_backtest("always_short", vol_col="har_chain_vol", mkt=mkt, preds=preds, feats=feats),
            run_backtest("always_long", vol_col="har_chain_vol", mkt=mkt, preds=preds, feats=feats))
    main = books["model (HAR-ext)"]
    main.to_csv(path("reports") / "trades_model.csv", index=False)
    write_report(summary, books, cap, edge_tables)
    return {"summary": summary, "books": books, "edge": edge_tables}


def write_report(summary: pd.DataFrame, books: dict, cap: float, edge_tables: dict) -> None:
    from src.models.validate import _md
    rep = path("reports")
    main = books["model (HAR-ext)"]
    tr = main[main["action"] != "none"].copy()
    lines = ["# Backtest report", "",
             f"Weekly cycle from {main['entry'].min():%Y-%m-%d} to {main['entry'].max():%Y-%m-%d}. "
             f"Capital Rs {cap:,.0f}, fixed (no compounding). Fills at bhavcopy close ± slippage, "
             "with full statutory costs.", "",
             "## Variants", "", _md(summary.astype(float), "{:,.2f}"), ""]
    for name, t in edge_tables.items():
        b_s, t_s = t.attrs["short_condor"]
        b_l, t_l = t.attrs["long_straddle"]
        lines += [f"## Signal value: {name} edge quintiles vs always-on baselines (net points per unit)",
                  "", "This is the key test. With a useful forecast, short-condor P&L rises across "
                  "quintiles and long-straddle P&L falls.", "", _md(t.astype(float), "{:,.3f}"), "",
                  f"Slope of weekly P&L (bps of forward) on edge, HAC t-stat: "
                  f"short condor {b_s:+.1f} (t={t_s:.2f}), long straddle {b_l:+.1f} (t={t_l:.2f}).", ""]
    if len(tr):
        tr["year"] = pd.to_datetime(tr["entry"]).dt.year
        by_year = tr.groupby("year").agg(trades=("pnl_rs", "size"), pnl_rs=("pnl_rs", "sum"),
                                         win_rate=("pnl_rs", lambda x: (x > 0).mean()))
        by_type = tr.groupby("action").agg(trades=("pnl_rs", "size"), pnl_rs=("pnl_rs", "sum"),
                                           avg_rs=("pnl_rs", "mean"),
                                           win_rate=("pnl_rs", lambda x: (x > 0).mean()))
        tr["edge_bucket"] = pd.cut(tr["edge"], [-np.inf, -0.3, -0.15, 0.15, 0.3, 0.5, np.inf])
        by_edge = tr.groupby("edge_bucket", observed=True).agg(
            trades=("pnl_pts_net", "size"), avg_pts_net=("pnl_pts_net", "mean"))
        by_edge.index = by_edge.index.astype(str)
        lines += ["## Model (HAR-ext): by year", "", _md(by_year.astype(float), "{:,.2f}"), "",
                  "## By structure", "", _md(by_type.astype(float), "{:,.2f}"), "",
                  "## By edge size (net points per unit)",
                  "If the model has real edge, larger |edge| should give better P&L.", "",
                  _md(by_edge.astype(float), "{:,.2f}"), "",
                  "## Worst 5 trades", "",
                  _md(tr.nsmallest(5, "pnl_rs")[["entry", "action", "edge", "strikes", "move_pct",
                                                 "exit_reason", "pnl_rs"]].set_index("entry"),
                      "{:,.3f}"), ""]
    (rep / "backtest_report.md").write_text("\n".join(lines), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for name, bt in books.items():
        if "zero costs" in name:
            continue
        s = bt.set_index("entry")["pnl_rs"].fillna(0).cumsum()
        ax.plot(s.index, s.values / 1e5, lw=1.2 if name.startswith("model") else 0.8,
                ls="-" if name.startswith("model") else "--", label=name)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("cumulative P&L (Rs lakh)"); ax.legend(fontsize=8)
    ax.set_title("Weekly Nifty options strategy: cumulative net P&L")
    fig.tight_layout(); fig.savefig(rep / "equity_curve.png", dpi=130); plt.close(fig)
    print(f"report written to {rep / 'backtest_report.md'}")


if __name__ == "__main__":
    run_all()
