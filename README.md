# Nifty 50 Options: Volatility Regression Model

A regression framework for trading **Nifty 50 weekly options**, built only on free end-of-day data.

- **Model A** (main signal) is a HAR regression. It forecasts Nifty's realized volatility over the next 5 trading days, roughly one weekly expiry.
- **Model B** is a direction model. It can tilt strikes, but it is off by default because it showed no out-of-sample edge.

**Trading rule:** compare the vol forecast with the implied vol of the next weekly expiry.

- Options rich → sell a defined-risk iron condor
- Options cheap → buy a straddle
- Otherwise → stand aside

> Research and paper trading only. Not investment advice. Short-volatility strategies have heavy left tails.

---

## Why forecast volatility rather than direction?

| | Daily returns | Realized volatility |
|---|---|---|
| Autocorrelation | ≈ 0 | strong and persistent (vol clusters) |
| Out-of-sample R² here | **−0.06** (direction model) | **0.56** (HAR-ext) |

An option's price is mostly a bet on volatility. The question an options trader can actually answer is: *"Is the vol the market is charging me higher or lower than the vol that will happen?"*

## Pipeline

```
Yahoo (^NSEI, ^INDIAVIX, S&P, USDINR, Brent) ──┐
NSE F&O bhavcopy (2019→, both file formats) ───┼─► features (known at close t) ─► walk-forward models ─► signal ─► backtest / paper trade
data/events.csv (budget, election days) ───────┘
```

| Step | Module | What it does |
|---|---|---|
| Data | `src/data/fetch_index.py`, `fetch_bhavcopy.py`, `build_chain.py` | Downloads data and keeps only NIFTY contracts. Handles both NSE formats (legacy and UDiFF, from Jul-2024). |
| Vol features | `src/features/volatility.py` | Parkinson, Garman-Klass, Rogers-Satchell and Yang-Zhang estimators. Daily variance = overnight² + Rogers-Satchell. Builds the HAR daily, weekly and monthly components. |
| Option features | `src/features/options.py` | Black-76 IV with the forward from put-call parity, ATM IV, constant-maturity IV, term slope, skew, PCR, max pain. Time is measured in **trading** years. |
| Models | `src/models/har.py`, `direction.py`, `validate.py` | OLS with Newey-West errors, Ridge, logistic regression. Expanding-window walk-forward with a purge gap, scored by OOS R², QLIKE, Diebold-Mariano and Mincer-Zarnowitz. |
| Strategy | `src/strategy/signals.py`, `pricing.py` | Turns edge into a structure and picks strikes from the forecast move. |
| Backtest | `src/backtest/engine.py` | Weekly cycle with fills at bhavcopy closes plus slippage, a stop-loss and full Indian F&O charges. |
| Live | `src/live/daily_signal.py` | Daily signal, `paper_trades.csv` log and automatic settlement. |

## Model A: what the regression is

```
log RV(t+1..t+5) = b0 + b_d·log RV_d + b_w·log RV_w + b_m·log RV_m      ← HAR (Corsi 2009)
                 + c1·log VIX + c2·Δlog VIX                               ← market's forward view
                 + c3·min(r_t,0) + c4·Σ5 min(r,0)                         ← leverage effect
                 + c5·|overnight gap| + c6·event_next_5d                  ← jumps and scheduled events
                 [+ log IV, term slope, skew, PCR, days-to-expiry]        ← "har_chain" variant
```

Full-sample fit (Newey-West t-stats) is in `reports/model_report.md`. The drivers that matter:

- **VIX:** t ≈ 9
- **5-day negative-return sum:** t ≈ −7. Falls raise future vol.
- **Event week:** t ≈ 4.6. Vol is about 39% higher.
- **The three HAR terms**

## Results (Mar-2015 → Nov-2026 out-of-sample, 5-day horizon)

| Forecast | OOS R² (log vol) | vs "last week's vol" | QLIKE |
|---|---|---|---|
| HAR (basic) | 0.41 | better, DM p = 0.04 | 0.285 |
| **HAR-ext** | **0.56** | **better, DM p < 0.001** | **0.207** |
| India VIX as forecast | 0.14 | | 0.262 |

On the 2021–26 subsample, where option-chain features exist, the market's own weekly ATM IV is about as good as the model:

| | HAR-ext | HAR + chain | Weekly ATM IV |
|---|---|---|---|
| QLIKE | 0.182 | 0.173 | **0.169** |
| OOS R² | 0.49 | 0.49 | 0.45 |

**This is the central finding.** The regression forecasts volatility well, but weekly Nifty options already price most of that information. In trading-day terms, the RMS of weekly IV (17.3%) almost equals realized vol (17.6%).

### Backtest (Mar-2019 → Nov-2026, 402 weekly cycles, ₹10L capital, all costs)

| Variant | Trades | Net P&L | Sharpe | Max DD |
|---|---|---|---|---|
| Model (HAR-ext), short when edge > +15%, long when < −15% | 95 | about +₹0.7L | 0.27 | about −₹0.96L |
| Always short ±1σ condor, 1 lot | 400 | about −₹1.9L | −0.57 | about −₹2.2L |
| Always long ATM straddle, 1 lot | 401 | about +₹0.5L | 0.06 | about −₹2.8L |

Exact figures are in `reports/backtest_report.md`, which the pipeline regenerates.

How to read it honestly:

- The signal does sort outcomes. Short-condor P&L is only positive in the top edge quintile, with a slope t-stat of about 2 (borderline significant).
- The strategy avoids the large losses of always selling premium.
- Most of the model's profit came from a few long straddles bought when IV was cheap, especially in 2020. Since late 2024 the strategy has given money back.
- Overall this is **a modest, fragile edge**: about 1% a year on capital. It is not a money machine, and you should not trade it with real money until it has a long paper-trading record.

## How to use it to trade Nifty options

Run the live signal **after about 7 pm IST**, once the bhavcopy is published:

```bash
python -m src.live.daily_signal
```

Example output:

```
 Forecast 5d realized vol (HAR-ext) : 13.45%
 ATM implied vol, 2026-12-01       : 15.59%
 Edge = IV / forecast - 1           : +15.9%   (sell > +15%, buy < -15%)
 Decision                           : SHORT_CONDOR
    SELL 25550 PE / BUY 25150 PE / SELL 26350 CE / BUY 26750 CE
```

The weekly routine:

1. **Entry day = weekly expiry day.** Near the close, open the structure for the *next* weekly expiry. The script logs paper trades automatically on expiry days.
2. **Read the edge:**
   - Above +15%: market IV is rich compared with what the model expects. Sell the condor. Short strikes go at ±1σ̂ of the forecast move and wings at ±2σ̂, so the loss is always capped.
   - Below −15%: market IV is cheap. Buy the ATM straddle.
   - In between: no trade. Most weeks fall here, and that is the point.
3. **Size by risk:** the maximum loss of the structure should be about 2% of capital, with a hard cap of 5%.
4. **Manage the trade:** close a short condor if its loss reaches 2× the credit received. Otherwise hold to expiry; Nifty options are cash-settled at the closing index value.
5. **Skip short-vol trades in event weeks** (budget, election results). Add RBI policy and FOMC dates to `data/events.csv` to extend this.

All thresholds live in `config.yaml`.

## Setup and running

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt

python -m src.pipeline         # first run downloads about 1,900 bhavcopies (about 40 min), then models and backtest
python -m src.pipeline --no-fetch   # rerun models and backtest on cached data (about 4 min)
python -m pytest tests         # pricing, estimators, no-look-ahead checks
```

Outputs:
- `reports/model_report.md`, `reports/backtest_report.md`
- `reports/*.png`
- `reports/trades_model.csv`
- `notebooks/walkthrough.ipynb`

## Known limitations and next steps

- **Crash overshoot:** in March 2020 the HAR-ext forecast spiked to about 280% vol, because the leverage terms extrapolate. Fix by winsorizing inputs or capping the forecast relative to VIX.
- **End-of-day fills:** bhavcopy close prices are not real fills. Real entries happen around 15:15 from a live quote, so treat slippage settings as critical.
- **Lot size:** rupee P&L uses today's lot size (65) for all history. The points-per-unit columns don't depend on it.
- **Event calendar:** `data/events.csv` only holds budget and election dates. Add RBI MPC, FOMC and US CPI dates.
- **Ideas to improve the edge:**
  - Forecast the *option P&L* (realized minus implied variance) directly instead of RV.
  - Use intraday data (a broker API) for a better RV measure.
  - Choose strikes with the skew in mind.
  - Delta-hedge the straddles.
  - Regime filters.
- **Overfitting guard:** don't tune thresholds against the backtest and then believe the backtest. Choose changes on 2019–2023 and confirm them on 2024–26 and in paper trading.
