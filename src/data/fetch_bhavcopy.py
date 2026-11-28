"""Download NSE F&O bhavcopies and keep only NIFTY futures/options.

NSE publishes two formats:
  * legacy  (to ~Jul-2024): content/historical/DERIVATIVES/YYYY/MON/foDDMONYYYYbhav.csv.zip
  * UDiFF   (Jul-2024 on) : content/fo/BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip

Both are parsed into one schema and stored as data/raw/bhav/YYYYMMDD.csv:
  date, instrument (FUT|OPT), expiry, strike, opt_type (CE|PE|XX),
  open, high, low, close, settle, oi, chg_oi, contracts, underlying, lot

Usage:
  python -m src.data.fetch_bhavcopy                 # from config chain_start to today
  python -m src.data.fetch_bhavcopy --start 2024-01-01 --end 2024-03-31
"""
from __future__ import annotations

import argparse
import io
import time
import zipfile
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import requests

from src.config import load_config, path

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/",
}
BASE = "https://nsearchives.nseindia.com"
UDIFF_FROM = date(2024, 7, 8)
COLS = ["date", "instrument", "expiry", "strike", "opt_type", "open", "high", "low",
        "close", "settle", "oi", "chg_oi", "contracts", "underlying", "lot"]


def _legacy_url(d: date) -> str:
    mon = d.strftime("%b").upper()
    return f"{BASE}/content/historical/DERIVATIVES/{d.year}/{mon}/fo{d:%d}{mon}{d.year}bhav.csv.zip"


def _udiff_url(d: date) -> str:
    return f"{BASE}/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"


def _read_zip(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        name = z.namelist()[0]
        return pd.read_csv(z.open(name), low_memory=False)


def parse_legacy(raw: pd.DataFrame, d: date) -> pd.DataFrame:
    raw = raw.rename(columns=lambda c: c.strip())
    raw = raw[(raw["SYMBOL"].str.strip() == "NIFTY") & raw["INSTRUMENT"].isin(["FUTIDX", "OPTIDX"])]
    out = pd.DataFrame({
        "date": pd.Timestamp(d),
        "instrument": np.where(raw["INSTRUMENT"] == "FUTIDX", "FUT", "OPT"),
        "expiry": pd.to_datetime(raw["EXPIRY_DT"], format="%d-%b-%Y"),
        "strike": raw["STRIKE_PR"].astype(float),
        "opt_type": raw["OPTION_TYP"].str.strip(),
        "open": raw["OPEN"], "high": raw["HIGH"], "low": raw["LOW"],
        "close": raw["CLOSE"], "settle": raw["SETTLE_PR"],
        "oi": raw["OPEN_INT"], "chg_oi": raw["CHG_IN_OI"], "contracts": raw["CONTRACTS"],
        "underlying": np.nan, "lot": np.nan,
    })
    return out


def parse_udiff(raw: pd.DataFrame, d: date) -> pd.DataFrame:
    raw = raw[(raw["TckrSymb"] == "NIFTY") & raw["FinInstrmTp"].isin(["IDF", "IDO"])]
    out = pd.DataFrame({
        "date": pd.Timestamp(d),
        "instrument": np.where(raw["FinInstrmTp"] == "IDF", "FUT", "OPT"),
        "expiry": pd.to_datetime(raw["XpryDt"]),
        "strike": raw["StrkPric"].fillna(0).astype(float),
        "opt_type": raw["OptnTp"].fillna("XX"),
        "open": raw["OpnPric"], "high": raw["HghPric"], "low": raw["LwPric"],
        "close": raw["ClsPric"], "settle": raw["SttlmPric"],
        "oi": raw["OpnIntrst"], "chg_oi": raw["ChngInOpnIntrst"], "contracts": raw["TtlTradgVol"],
        "underlying": raw["UndrlygPric"], "lot": raw["NewBrdLotQty"],
    })
    return out


def trim(df: pd.DataFrame, keep_expiries: int, band: float) -> pd.DataFrame:
    """Keep futures plus options on the nearest expiries within a strike band."""
    fut = df[df["instrument"] == "FUT"].sort_values("expiry")
    opt = df[df["instrument"] == "OPT"]
    if fut.empty or opt.empty:
        return df
    fwd = float(fut["close"].iloc[0])
    expiries = sorted(opt["expiry"].unique())[:keep_expiries]
    opt = opt[opt["expiry"].isin(expiries)
              & opt["strike"].between(fwd * (1 - band), fwd * (1 + band))]
    return pd.concat([fut, opt], ignore_index=True)[COLS]


def fetch_day(session: requests.Session, d: date) -> pd.DataFrame | None:
    """Return the parsed NIFTY rows for a trading day, or None for holidays/missing files."""
    order = [(_udiff_url, parse_udiff), (_legacy_url, parse_legacy)]
    if d < UDIFF_FROM:
        order.reverse()
    for url_fn, parser in order:
        for attempt in range(3):
            try:
                r = session.get(url_fn(d), headers=HEADERS, timeout=30)
            except requests.RequestException:
                time.sleep(2 * (attempt + 1))
                continue
            if r.status_code == 200 and r.content[:2] == b"PK":
                return parser(_read_zip(r.content), d)
            if r.status_code in (403, 429, 503):
                time.sleep(5 * (attempt + 1))
                continue
            break  # 404 etc: try the other format
    return None


def run(start: date, end: date) -> None:
    cfg = load_config()
    bcfg = cfg["bhavcopy"]
    out_dir = path("bhav")
    missing_file = out_dir / "_missing.txt"
    missing = set(missing_file.read_text().split()) if missing_file.exists() else set()
    today = date.today()

    session = requests.Session()
    session.get("https://www.nseindia.com", headers=HEADERS, timeout=30)  # cookies

    d, n_new, n_skip = start, 0, 0
    while d <= end:
        key = f"{d:%Y%m%d}"
        target = out_dir / f"{key}.csv"
        if d.weekday() < 5 and not target.exists() and key not in missing:
            df = fetch_day(session, d)
            if df is None or df.empty:
                # Only remember a miss for days safely in the past (files appear after close).
                if (today - d).days > 3:
                    missing.add(key)
                n_skip += 1
            else:
                trim(df, bcfg["keep_expiries"], bcfg["strike_band"]).to_csv(target, index=False)
                n_new += 1
                if n_new % 50 == 0:
                    print(f"  ... {d}  ({n_new} files saved)", flush=True)
            time.sleep(bcfg["sleep_sec"])
        d += timedelta(days=1)

    missing_file.write_text("\n".join(sorted(missing)))
    print(f"bhavcopy: saved {n_new} new days, {n_skip} holidays/missing, in {out_dir}")


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=cfg["dates"]["chain_start"])
    ap.add_argument("--end", default=date.today().isoformat())
    a = ap.parse_args()
    run(datetime.fromisoformat(a.start).date(), datetime.fromisoformat(a.end).date())


if __name__ == "__main__":
    main()
