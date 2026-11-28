# Model report

Horizon: 5 trading days. All results are out-of-sample walk-forward forecasts (expanding window, purge gap = horizon) unless marked full-sample.

## Model A: volatility, long sample (2015-03-13 → 2026-11-18, n=2877)

| model | R2_oos_vs_mean | R2_oos_vs_rw_w | RMSE_log | QLIKE | DM_vs_rw_w | DM_p | MZ_a | MZ_b | MZ_R2 |
|---|---|---|---|---|---|---|---|---|---|
| har | 0.412 | 0.221 | 0.318 | 0.285 | -2.018 | 0.044 | 0.316 | 1.162 | 0.417 |
| har_ext | 0.559 | 0.416 | 0.276 | 0.207 | -5.066 | 0.000 | 0.075 | 1.030 | 0.556 |
| har_ext_ridge | 0.559 | 0.416 | 0.276 | 0.207 | -5.066 | 0.000 | 0.076 | 1.030 | 0.556 |
| rw_w | 0.245 | 0.000 | 0.361 | 0.343 |  |  | -0.798 | 0.619 | 0.383 |
| rw_m | 0.270 | 0.033 | 0.355 | 0.340 | -0.099 | 0.921 | -0.709 | 0.681 | 0.364 |
| vix | 0.144 | -0.133 | 0.384 | 0.262 | -2.574 | 0.010 | -0.127 | 1.066 | 0.503 |

## Model A: with option-chain features (2021-04-19 → 2026-11-18, n=1380)

| model | R2_oos_vs_mean | R2_oos_vs_rw_w | RMSE_log | QLIKE | DM_vs_rw_w | DM_p | MZ_a | MZ_b | MZ_R2 |
|---|---|---|---|---|---|---|---|---|---|
| har | 0.327 | 0.287 | 0.303 | 0.237 | -4.498 | 0.000 | -0.166 | 0.932 | 0.320 |
| har_ext | 0.485 | 0.454 | 0.265 | 0.182 | -3.499 | 0.000 | 0.114 | 1.037 | 0.485 |
| har_ext_ridge | 0.485 | 0.454 | 0.265 | 0.182 | -3.499 | 0.000 | 0.115 | 1.037 | 0.484 |
| har_chain | 0.489 | 0.458 | 0.265 | 0.173 | -3.452 | 0.001 | -0.124 | 0.948 | 0.481 |
| rw_w | 0.057 | 0.000 | 0.359 | 0.339 |  |  | -1.025 | 0.519 | 0.273 |
| vix | 0.108 | 0.054 | 0.349 | 0.221 | -2.370 | 0.018 | -0.099 | 1.060 | 0.434 |
| iv | 0.446 | 0.413 | 0.275 | 0.169 | -3.291 | 0.001 | -0.310 | 0.886 | 0.486 |

Reading the table: `R2_oos_vs_rw_w` > 0 means the model beats the "next week's vol = last week's vol" forecast. DM < 0 with p < 0.05 means a significantly lower QLIKE loss. In a Mincer-Zarnowitz regression a forecast is unbiased when a ≈ 0 and b ≈ 1. VIX and IV get a negative intercept because they sit above realized vol on average (the volatility risk premium). Compare `iv` (the market's weekly ATM implied vol) with the models: it is a strong forecaster in its own right, and that caps how much trading edge a vol model can find.

## Full-sample HAR-ext fit (Newey-West t-stats)

|  | coef | HAC_t | p |
|---|---|---|---|
| const | -0.5870 | -7.7301 | 0.0000 |
| log_rv_d | 0.0542 | 2.9001 | 0.0037 |
| log_rv_w | 0.0644 | 1.7505 | 0.0800 |
| log_rv_m | 0.1051 | 2.5544 | 0.0106 |
| log_vix | 0.6079 | 9.0494 | 0.0000 |
| d_log_vix | 0.1124 | 1.0933 | 0.2743 |
| neg_ret_d | -3.0252 | -2.7856 | 0.0053 |
| neg_ret_w | -4.1418 | -7.2525 | 0.0000 |
| abs_gap | -1.9476 | -0.9741 | 0.3300 |
| event_next_h | 0.3304 | 4.5745 | 0.0000 |

R² = 0.523, n = 3631

### VIF (collinearity)

|  | VIF |
|---|---|
| log_rv_d | 2.8 |
| log_rv_w | 3.8 |
| log_rv_m | 3.0 |
| log_vix | 2.8 |
| d_log_vix | 1.5 |
| neg_ret_d | 2.0 |
| neg_ret_w | 2.1 |
| abs_gap | 1.9 |
| event_next_h | 1.1 |

### Ljung-Box on residuals

Autocorrelation up to lag h-1 is expected from the overlapping targets; that is why the t-stats use HAC errors.

|  | lb_stat | lb_pvalue |
|---|---|---|
| 5 | 3962 | 0 |
| 10 | 3984 | 0 |

## Model B: direction

| model | n | hit_rate | base_rate_up | AUC | brier | brier_base | share_confident | hit_rate_confident |
|---|---|---|---|---|---|---|---|---|
| p_up | 2850.000 | 0.565 | 0.568 | 0.447 | 0.249 | 0.248 | 0.155 | 0.511 |
| p_up_chain | 1396.000 | 0.538 | 0.559 | 0.456 | 0.251 | 0.251 | 0.203 | 0.537 |

Ridge return regression: OOS R² vs zero forecast = -0.0637 (n=2850).
A small or negative number is normal here; this is why Model B only tilts strikes.
