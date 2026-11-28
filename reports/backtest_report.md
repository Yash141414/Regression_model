# Backtest report

Weekly cycle from 2019-03-07 to 2026-11-23. Capital Rs 1,000,000, fixed (no compounding). Fills at bhavcopy close ± slippage, with full statutory costs.

## Variants

|  | weeks | trades | short | long | win_rate | total_pnl_rs | avg_pnl_rs | avg_pnl_pts_net | worst_trade_rs | best_trade_rs | charges_rs | stops | sharpe_ann | max_dd_rs | cagr_on_capital |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| model (HAR-ext) | 402.00 | 95.00 | 85.00 | 10.00 | 0.68 | 72,532.90 | 763.50 | 9.04 | -24,336.34 | 53,386.37 | 10,773.77 | 9.00 | 0.27 | -96,385.12 | 0.01 |
| model + direction tilt | 402.00 | 95.00 | 85.00 | 10.00 | 0.69 | 75,093.95 | 790.46 | 9.45 | -24,336.34 | 53,386.37 | 10,141.96 | 10.00 | 0.28 | -95,495.69 | 0.01 |
| model, zero costs | 402.00 | 95.00 | 85.00 | 10.00 | 0.69 | 88,890.75 | 935.69 | 11.63 | -24,082.50 | 53,849.24 | 0.00 | 8.00 | 0.33 | -93,174.30 | 0.01 |
| always short condor | 402.00 | 400.00 | 399.00 | 1.00 | 0.70 | -194,859.88 | -487.15 | -7.49 | -38,685.60 | 11,473.02 | 47,868.82 | 68.00 | -0.57 | -218,337.20 | -0.03 |
| always long straddle | 402.00 | 401.00 | 0.00 | 401.00 | 0.43 | 51,481.04 | 128.38 | 1.98 | -38,945.16 | 88,900.93 | 32,020.15 | 0.00 | 0.06 | -284,729.03 | 0.01 |
| model (HAR+chain) | 402.00 | 8.00 | 8.00 | 0.00 | 0.88 | 19,698.82 | 2,462.35 | 37.88 | -13,845.45 | 6,669.18 | 964.55 | 1.00 | 0.37 | -13,845.45 | 0.00 |

## Signal value: HAR-ext edge quintiles vs always-on baselines (net points per unit)

This is the key test. With a useful forecast, short-condor P&L rises across quintiles and long-straddle P&L falls.

| bucket | edge_min | edge_max | weeks | short_condor_pts | long_straddle_pts |
|---|---|---|---|---|---|
| Q1 | -0.479 | -0.020 | 80.000 | -5.640 | 2.230 |
| Q2 | -0.018 | 0.047 | 80.000 | -15.638 | -1.748 |
| Q3 | 0.047 | 0.101 | 80.000 | -6.853 | 1.012 |
| Q4 | 0.103 | 0.161 | 80.000 | -20.907 | 42.465 |
| Q5 | 0.162 | 0.686 | 80.000 | 11.565 | -44.326 |

Slope of weekly P&L (bps of forward) on edge, HAC t-stat: short condor +39.9 (t=1.97), long straddle -70.9 (t=-1.17).

## Signal value: HAR+chain edge quintiles vs always-on baselines (net points per unit)

This is the key test. With a useful forecast, short-condor P&L rises across quintiles and long-straddle P&L falls.

| bucket | edge_min | edge_max | weeks | short_condor_pts | long_straddle_pts |
|---|---|---|---|---|---|
| Q1 | -0.127 | -0.031 | 58.000 | 0.890 | -7.414 |
| Q2 | -0.031 | 0.003 | 58.000 | -7.757 | -23.789 |
| Q3 | 0.005 | 0.032 | 58.000 | -2.010 | -21.495 |
| Q4 | 0.033 | 0.078 | 58.000 | -38.420 | 54.316 |
| Q5 | 0.079 | 0.309 | 58.000 | 0.828 | 3.238 |

Slope of weekly P&L (bps of forward) on edge, HAC t-stat: short condor -2.4 (t=-0.05), long straddle +37.1 (t=0.32).

## Model (HAR-ext): by year

| year | trades | pnl_rs | win_rate |
|---|---|---|---|
| 2019 | 10.00 | 26,236.81 | 0.50 |
| 2020 | 23.00 | 71,680.91 | 0.78 |
| 2021 | 12.00 | -1,069.72 | 0.58 |
| 2022 | 17.00 | 29,336.21 | 0.76 |
| 2023 | 6.00 | 8,107.91 | 0.83 |
| 2024 | 7.00 | 281.65 | 0.71 |
| 2025 | 10.00 | -36,445.31 | 0.50 |
| 2026 | 10.00 | -25,595.56 | 0.70 |

## By structure

| action | trades | pnl_rs | avg_rs | win_rate |
|---|---|---|---|---|
| long_straddle | 9.00 | 86,556.36 | 9,617.37 | 0.44 |
| short_condor | 86.00 | -14,023.46 | -163.06 | 0.71 |

## By edge size (net points per unit)
If the model has real edge, larger |edge| should give better P&L.

| edge_bucket | trades | avg_pts_net |
|---|---|---|
| (-inf, -0.3] | 4.00 | 269.65 |
| (-0.3, -0.15] | 5.00 | -0.84 |
| (0.15, 0.3] | 77.00 | -6.51 |
| (0.3, 0.5] | 9.00 | 31.69 |

## Worst 5 trades

| entry | action | edge | strikes | move_pct | exit_reason | pnl_rs |
|---|---|---|---|---|---|---|
| 2026-10-27 00:00:00 | short_condor | 0.178 | 22350P-/21950P+/23200C-/23650C+ | 0.046 | expiry | -24,336.342 |
| 2026-03-10 00:00:00 | short_condor | 0.161 | 23750P-/23200P+/24950C-/25550C+ |  | stop | -19,600.869 |
| 2024-09-26 00:00:00 | short_condor | 0.158 | 25850P-/25500P+/26550C-/26900C+ | -0.036 | expiry | -19,291.672 |
| 2025-06-19 00:00:00 | short_condor | 0.221 | 24400P-/24000P+/25200C-/25650C+ | 0.030 | expiry | -17,635.298 |
| 2024-12-12 00:00:00 | short_condor | 0.178 | 24250P-/23900P+/25000C-/25350C+ | -0.027 | expiry | -15,204.557 |
