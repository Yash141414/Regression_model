"""Walk-forward validation, forecast metrics and the model comparison report.

Usage:  python -m src.models.validate
Writes:
  data/processed/oos_predictions.pkl   out-of-sample forecasts for every model
  reports/model_report.md              comparison tables + full-sample HAC fits
  reports/*.png                        charts
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from src.config import load_config, path
from src.features import build as fb
from src.models.direction import ReturnRidge, UpProbability
from src.models.har import LogVolRegressor, fit_hac, vif


# ---------------------------------------------------------------------------
# Walk-forward engine
# ---------------------------------------------------------------------------
def walk_forward(df: pd.DataFrame, features: list[str], target: str,
                 factory: Callable[[], object], horizon: int, min_train: int,
                 refit_every: int, extra: Callable | None = None) -> pd.DataFrame:
    """Expanding-window out-of-sample predictions with a purge gap.

    A forecast made at the close of day t is trained only on rows t' <= t - h.
    Their targets (days t'+1..t'+h) are fully observed by day t, so no future
    information leaks into the fit through overlapping targets.
    """
    pos = pd.Series(np.arange(len(df)), index=df.index)
    feat_ok = df[features].notna().all(axis=1)
    train_ok = feat_ok & df[target].notna()
    out, model, since_fit = [], None, refit_every
    for t in df.index[feat_ok]:
        cutoff = pos[t] - horizon
        if cutoff < 0:
            continue
        if since_fit >= refit_every or model is None:
            mask = train_ok & (pos <= cutoff)
            if mask.sum() < min_train:
                continue
            model = factory().fit(df.loc[mask, features], df.loc[mask, target])
            since_fit = 0
        x = df.loc[[t], features]
        row = {"date": t, "pred": float(model.predict(x)[0])}
        if extra is not None:
            row.update(extra(model, x))
        out.append(row)
        since_fit += 1
    return pd.DataFrame(out).set_index("date")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def oos_r2(y, yhat, ybench) -> float:
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - ybench) ** 2)


def qlike(real_vol, fc_vol) -> np.ndarray:
    """QLIKE loss on variances (robust to noise in the volatility proxy; Patton 2011)."""
    r = (real_vol / fc_vol) ** 2
    return r - np.log(r) - 1


def newey_west_var(x: np.ndarray, lags: int) -> float:
    x = x - x.mean()
    n = len(x)
    v = x @ x / n
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (x[l:] @ x[:-l]) / n
    return v


def diebold_mariano(loss_a, loss_b, lags: int) -> tuple[float, float]:
    """DM statistic for H0: equal loss. A negative stat means model A is better."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    stat = d.mean() / np.sqrt(newey_west_var(d, lags) / len(d))
    return float(stat), float(2 * (1 - norm.cdf(abs(stat))))


def mincer_zarnowitz(y, yhat) -> tuple[float, float, float]:
    """Regress outcome on forecast: an unbiased forecast has a = 0 and b = 1."""
    res = sm.OLS(np.asarray(y), sm.add_constant(np.asarray(yhat))).fit()
    return float(res.params[0]), float(res.params[1]), float(res.rsquared)


@dataclass
class VolSpec:
    name: str
    features: list[str]
    kind: str = "ols"
    min_train: int | None = None


def _vol_extra(model, x):
    return {"vol": float(model.predict_vol(x)[0])}


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------
def evaluate(df: pd.DataFrame | None = None) -> dict:
    cfg = load_config()
    m = cfg["model"]
    h, min_train, every = m["horizon"], m["min_train"], m["refit_every"]
    df = fb.load_features() if df is None else df
    has_chain = "log_iv_h" in df and df["log_iv_h"].notna().sum() > 300

    specs = [
        VolSpec("har", fb.VOL_FEATURES_BASE),
        VolSpec("har_ext", fb.VOL_FEATURES_EXT),
        VolSpec("har_ext_ridge", fb.VOL_FEATURES_EXT, "ridge"),
    ]
    if has_chain:
        specs.append(VolSpec("har_chain", fb.VOL_FEATURES_CHAIN, "ridge", min_train=500))

    preds = pd.DataFrame(index=df.index)
    for s in specs:
        wf = walk_forward(df, s.features, "y_log_rv",
                          lambda s=s: LogVolRegressor(s.kind, m["ridge_alpha"]),
                          h, s.min_train or min_train, every, extra=_vol_extra)
        preds[f"{s.name}_log"] = wf["pred"]
        preds[f"{s.name}_vol"] = wf["vol"]
        print(f"  vol model {s.name:14s} {len(wf):5d} OOS forecasts")

    # Benchmarks (no fitting): random walk of recent RV and VIX-as-forecast.
    preds["rw_w_log"], preds["rw_w_vol"] = df["log_rv_w"], df["rv_w"]
    preds["rw_m_log"], preds["rw_m_vol"] = df["log_rv_m"], df["rv_m"]
    preds["vix_log"], preds["vix_vol"] = df["log_vix"], df["vix"]
    if has_chain:
        preds["iv_log"], preds["iv_vol"] = df["log_iv_h"], df["iv_cm_h"]

    # Direction models
    dir_feats = fb.DIR_FEATURES
    wf_r = walk_forward(df, dir_feats, "y_ret", lambda: ReturnRidge(), h, min_train, every)
    wf_p = walk_forward(df, dir_feats, "y_up", lambda: UpProbability(), h, min_train, every)
    preds["ret_pred"], preds["p_up"] = wf_r["pred"], wf_p["pred"]
    if has_chain:
        wf_pc = walk_forward(df, fb.DIR_FEATURES_CHAIN, "y_up", lambda: UpProbability(),
                             h, 500, every)
        preds["p_up_chain"] = wf_pc["pred"]
    print(f"  direction models: {wf_r.shape[0]} OOS forecasts")

    preds = preds.join(df[["y_log_rv", "y_rv", "y_ret", "y_up"]])
    preds.to_pickle(path("processed") / "oos_predictions.pkl")
    report = write_report(df, preds, [s.name for s in specs], has_chain, h)
    return report


def vol_table(preds: pd.DataFrame, names: list[str], h: int, bench: str = "rw_w") -> pd.DataFrame:
    cols = [f"{n}_log" for n in names] + [f"{n}_vol" for n in names] + ["y_log_rv", "y_rv"]
    d = preds[cols].dropna()
    y, yv = d["y_log_rv"], d["y_rv"]
    loss_b = qlike(yv, d[f"{bench}_vol"])
    rows = []
    for n in names:
        a, b, mz_r2 = mincer_zarnowitz(y, d[f"{n}_log"])
        ql = qlike(yv, d[f"{n}_vol"])
        dm, p = diebold_mariano(ql, loss_b, h - 1) if n != bench else (np.nan, np.nan)
        rows.append({
            "model": n,
            "R2_oos_vs_mean": oos_r2(y, d[f"{n}_log"], y.expanding().mean().shift(h).bfill()),
            f"R2_oos_vs_{bench}": oos_r2(y, d[f"{n}_log"], d[f"{bench}_log"]),
            "RMSE_log": float(np.sqrt(np.mean((y - d[f"{n}_log"]) ** 2))),
            "QLIKE": float(ql.mean()),
            f"DM_vs_{bench}": dm, "DM_p": p,
            "MZ_a": a, "MZ_b": b, "MZ_R2": mz_r2,
        })
    t = pd.DataFrame(rows).set_index("model")
    t.attrs["n"], t.attrs["start"], t.attrs["end"] = len(d), d.index.min(), d.index.max()
    return t


def direction_table(preds: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        d = preds[[c, "y_up", "y_ret"]].dropna()
        p, y = d[c], d["y_up"]
        conf = (p > 0.6) | (p < 0.4)
        rows.append({
            "model": c, "n": len(d),
            "hit_rate": float(((p > 0.5) == (y > 0.5)).mean()),
            "base_rate_up": float(y.mean()),
            "AUC": float(roc_auc_score(y, p)),
            "brier": float(np.mean((p - y) ** 2)),
            "brier_base": float(np.mean((y.expanding().mean().shift(5).bfill() - y) ** 2)),
            "share_confident": float(conf.mean()),
            "hit_rate_confident": float(((p[conf] > 0.5) == (y[conf] > 0.5)).mean()) if conf.any() else np.nan,
        })
    return pd.DataFrame(rows).set_index("model")


def _md(t: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    """Small DataFrame -> markdown table without needing `tabulate`."""
    cols = [t.index.name or ""] + list(t.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for idx, row in t.iterrows():
        vals = [fmt.format(v) if isinstance(v, (float, np.floating)) and np.isfinite(v)
                else ("" if isinstance(v, float) else str(v)) for v in row.values]
        lines.append("| " + " | ".join([str(idx)] + vals) + " |")
    return "\n".join(lines)


def _coef_table(res) -> pd.DataFrame:
    return pd.DataFrame({"coef": res.params, "HAC_t": res.tvalues, "p": res.pvalues})


def write_report(df, preds, names, has_chain, h) -> dict:
    rep = path("reports")
    out = {}
    lines = ["# Model report", "",
             f"Horizon: {h} trading days. All results are out-of-sample walk-forward forecasts "
             "(expanding window, purge gap = horizon) unless marked full-sample.", ""]

    base_names = [n for n in names if n != "har_chain"] + ["rw_w", "rw_m", "vix"]
    t1 = vol_table(preds, base_names, h)
    out["vol_full"] = t1
    lines += [f"## Model A: volatility, long sample ({t1.attrs['start']:%Y-%m-%d} → "
              f"{t1.attrs['end']:%Y-%m-%d}, n={t1.attrs['n']})", "", _md(t1), ""]
    if has_chain:
        t2 = vol_table(preds, names + ["rw_w", "vix", "iv"], h)
        out["vol_chain"] = t2
        lines += [f"## Model A: with option-chain features ({t2.attrs['start']:%Y-%m-%d} → "
                  f"{t2.attrs['end']:%Y-%m-%d}, n={t2.attrs['n']})", "", _md(t2), ""]

    lines += ["Reading the table: `R2_oos_vs_rw_w` > 0 means the model beats the "
              "\"next week's vol = last week's vol\" forecast. DM < 0 with p < 0.05 means a "
              "significantly lower QLIKE loss. In a Mincer-Zarnowitz regression a forecast is "
              "unbiased when a ≈ 0 and b ≈ 1. VIX and IV get a negative intercept because they sit "
              "above realized vol on average (the volatility risk premium). Compare `iv` (the "
              "market's weekly ATM implied vol) with the models: it is a strong forecaster in "
              "its own right, and that caps how much trading edge a vol model can find.", ""]

    full = fit_hac(df, fb.VOL_FEATURES_EXT, lags=h)
    lines += ["## Full-sample HAR-ext fit (Newey-West t-stats)", "", _md(_coef_table(full), "{:.4f}"),
              "", f"R² = {full.rsquared:.3f}, n = {int(full.nobs)}", ""]
    lines += ["### VIF (collinearity)", "", _md(vif(df, fb.VOL_FEATURES_EXT).to_frame(), "{:.1f}"), ""]
    lb = sm.stats.acorr_ljungbox(full.resid, lags=[h, 2 * h], return_df=True)
    lines += ["### Ljung-Box on residuals", "",
              "Autocorrelation up to lag h-1 is expected from the overlapping targets; "
              "that is why the t-stats use HAC errors.", "", _md(lb, "{:.4g}"), ""]

    dcols = ["p_up"] + (["p_up_chain"] if has_chain else [])
    t3 = direction_table(preds, dcols)
    out["direction"] = t3
    d = preds[["ret_pred", "y_ret"]].dropna()
    r2_ret = oos_r2(d["y_ret"], d["ret_pred"], 0.0)
    lines += ["## Model B: direction", "", _md(t3), "",
              f"Ridge return regression: OOS R² vs zero forecast = {r2_ret:.4f} (n={len(d)}).",
              "A small or negative number is normal here; this is why Model B only tilts strikes.", ""]

    (rep / "model_report.md").write_text("\n".join(lines), encoding="utf-8")
    _plots(preds, rep)
    print(f"report written to {rep / 'model_report.md'}")
    return out


def _plots(preds, rep):
    d = preds[["har_ext_vol", "y_rv", "vix_vol"]].dropna()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(d.index, d["y_rv"], lw=0.6, color="0.6", label="Realized (next 5d)")
    ax.plot(d.index, d["har_ext_vol"], lw=0.9, label="HAR-ext forecast")
    ax.plot(d.index, d["vix_vol"], lw=0.9, alpha=0.8, label="India VIX")
    ax.set_ylabel("annualized vol"); ax.legend(); ax.set_title("Out-of-sample 5-day vol forecast")
    fig.tight_layout(); fig.savefig(rep / "vol_forecast.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(np.log(d["har_ext_vol"]), np.log(d["y_rv"]), s=3, alpha=0.3)
    lim = [np.log(0.04), np.log(1.0)]
    ax.plot(lim, lim, color="k", lw=0.8)
    ax.set_xlabel("log forecast"); ax.set_ylabel("log realized"); ax.set_title("Forecast vs realized")
    fig.tight_layout(); fig.savefig(rep / "vol_scatter.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    evaluate()
