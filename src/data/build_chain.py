"""Combine the daily bhavcopy files into one tidy NIFTY chain table.

Usage:  python -m src.data.build_chain
Output: data/processed/chain.pkl  (pickle keeps dtypes and loads fast)
"""
from __future__ import annotations

import pandas as pd

from src.config import path


def build() -> pd.DataFrame:
    files = sorted(p for p in path("bhav").glob("*.csv"))
    if not files:
        raise FileNotFoundError("No bhavcopy files. Run: python -m src.data.fetch_bhavcopy")
    df = pd.concat((pd.read_csv(p, parse_dates=["date", "expiry"]) for p in files),
                   ignore_index=True)
    # Use the close when the contract traded, otherwise the exchange settle price.
    df["price"] = df["close"].where(df["contracts"] > 0, df["settle"])
    df = df.sort_values(["date", "instrument", "expiry", "strike", "opt_type"]).reset_index(drop=True)
    df.to_pickle(path("processed") / "chain.pkl")
    print(f"chain: {len(df):,} rows, {df['date'].nunique()} days "
          f"{df['date'].min().date()} -> {df['date'].max().date()}")
    return df


def load_chain() -> pd.DataFrame:
    p = path("processed") / "chain.pkl"
    if not p.exists():
        return build()
    return pd.read_pickle(p)


if __name__ == "__main__":
    build()
