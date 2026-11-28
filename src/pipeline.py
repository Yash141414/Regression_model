"""Run the full research pipeline end to end.

    python -m src.pipeline            # download/refresh, features, models, backtest
    python -m src.pipeline --no-fetch # reuse data on disk
"""
from __future__ import annotations

import argparse
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args()
    t0 = time.time()

    if not a.no_fetch:
        from src.data import fetch_bhavcopy, fetch_index
        print("[1/5] index data");  fetch_index.run()
        print("[2/5] NSE bhavcopies (incremental)"); fetch_bhavcopy.run(*_bhav_range())
    from src.features.options import update_chain_features
    from src.features import build as fb
    from src.models.validate import evaluate
    from src.backtest.engine import run_all

    print("[3/5] option-chain features"); update_chain_features()
    print("[4/5] features + walk-forward models"); evaluate(fb.build(include_chain=True))
    print("[5/5] backtest"); run_all()
    print(f"done in {time.time() - t0:,.0f}s. See reports/")


def _bhav_range():
    from datetime import date, datetime
    from src.config import load_config
    start = datetime.fromisoformat(load_config()["dates"]["chain_start"]).date()
    return start, date.today()


if __name__ == "__main__":
    main()
