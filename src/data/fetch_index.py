"""Download daily OHLC for Nifty, India VIX and macro series from Yahoo Finance.

Usage:  python -m src.data.fetch_index
Writes data/raw/<name>.csv with columns date, open, high, low, close.
"""
from __future__ import annotations

import pandas as pd
import yfinance as yf

from src.config import load_config, path


def download(ticker: str, start: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, progress=False, auto_adjust=False, threads=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close"]]
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    # Yahoo sometimes returns a partial row for the current session with NaN close.
    df = df.dropna(subset=["close"])
    df = df[~df.index.duplicated(keep="last")]
    return df


def clean_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Fix rows where Yahoo's high/low don't bracket open/close, and drop zero rows."""
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)].copy()
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    return df


def run() -> None:
    cfg = load_config()
    start = cfg["dates"]["index_start"]
    raw = path("raw")
    for name, ticker in cfg["tickers"].items():
        df = download(ticker, start)
        if name in ("nifty", "vix"):
            df = clean_ohlc(df)
        df.to_csv(raw / f"{name}.csv")
        print(f"{name:7s} {ticker:10s} {len(df):5d} rows  {df.index.min().date()} -> {df.index.max().date()}")


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(path("raw") / f"{name}.csv", index_col="date", parse_dates=True)


if __name__ == "__main__":
    run()
