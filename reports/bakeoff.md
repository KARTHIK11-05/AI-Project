# Bake-off report

Universe as of 2026-11-13; delisted companies excluded; results are optimistic by an unknown amount.

## 1. Setup

- Event table hash: `83ff59bf8be2d9bcc609fdb65931327e138f30608a8d76291b0530d15d1ff921`
- Config hash: `3f01de999f5594108b5dd828d33584ac814c41231bd9cd812a407a8db2d43ae6`
- Harness hash: `b39f69bdb21f2a32fd8128c9f5b4659399015cbcba9639c02da8aed9dc846bbd`
- Selection rule (PRD section 4) fixed in `research/selection.py` at commit `b66078e`, before any result existed.
- Every model answers the same question on the same events: will the setup reach its target before its stop within 60 trading days? Costs 0.20% per side; tuning 50 trials or 2 hours per model per fold, on validation slices only.

| Fold | Training events | Test events | Scored events | Tests |
| --- | --- | --- | --- | --- |
| fold1 | 2501 | 1450 | 1450 | 2017-01-01 to 2019-01-01 |
| fold2 | 4067 | 1008 | 1008 | 2019-01-01 to 2021-01-01 |
| fold3 | 4855 | 2127 | 2127 | 2021-01-01 to 2023-01-01 |
| fold4 | 6990 | 3048 | 3048 | 2023-01-01 to 2025-01-01 |

## 2. Overall

- ARIMA, ETS and GARCH check both barriers on daily closes: simulated paths have no intraday highs, so their target hits are slightly understated.
- Each model trades the events at or above its own threshold, chosen on the validation slice; a win is a trade with R above zero.

| Model | Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 7633 | 37.7% | +0.208 | +0.059 to +0.351 | +0.85% | 8.0 | 64.3% |
| garch | 6170 | 37.2% | +0.198 | +0.044 to +0.345 | +0.81% | 7.0 | 63.9% |
| ets | 3030 | 37.4% | +0.173 | -0.026 to +0.373 | +0.72% | 8.0 | 60.2% |
| arima | 2386 | 36.5% | +0.151 | -0.063 to +0.373 | +0.62% | 8.0 | 56.9% |
| xgb | 1341 | 40.0% | +0.326 | +0.048 to +0.570 | +1.37% | 7.0 | 28.7% |
| lstm | 1141 | 40.4% | +0.294 | +0.069 to +0.537 | +1.30% | 8.0 | 60.3% |

## 3. Per regime

### 2017-18

| Model | Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 1450 | 36.3% | +0.134 | -0.182 to +0.437 | +0.52% | 9.0 | 51.3% |
| garch | 1450 | 36.3% | +0.134 | -0.182 to +0.437 | +0.52% | 9.0 | 51.3% |
| ets | 1450 | 36.3% | +0.134 | -0.182 to +0.437 | +0.52% | 9.0 | 51.3% |
| arima | 1450 | 36.3% | +0.134 | -0.182 to +0.437 | +0.52% | 9.0 | 51.3% |
| xgb | 8 | 62.5% | +1.344 | +0.190 to +2.343 | +6.10% | 10.5 | 1.5% |
| lstm | 252 | 38.9% | +0.224 | -0.238 to +0.750 | +0.91% | 9.0 | 24.4% |

### 2019-20

| Model | Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 1008 | 39.7% | +0.231 | -0.161 to +0.631 | +1.03% | 8.0 | 42.9% |
| garch | 369 | 42.3% | +0.377 | -0.055 to +0.768 | +1.77% | 6.0 | 37.0% |
| ets | 1005 | 39.7% | +0.231 | -0.157 to +0.630 | +1.04% | 8.0 | 40.3% |
| arima | 138 | 39.1% | +0.197 | -0.209 to +0.589 | +0.89% | 8.0 | 25.1% |
| xgb | 32 | 31.2% | -0.028 | -0.694 to +0.675 | -0.12% | 11.0 | 12.5% |
| lstm | 430 | 39.8% | +0.197 | -0.238 to +0.599 | +0.90% | 9.0 | 54.0% |

### 2021-22

| Model | Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 2127 | 35.1% | +0.129 | -0.143 to +0.410 | +0.56% | 7.0 | 38.4% |
| garch | 1641 | 34.7% | +0.128 | -0.147 to +0.407 | +0.55% | 6.0 | 37.2% |
| ets | 538 | 34.9% | +0.131 | -0.174 to +0.428 | +0.48% | 5.0 | 35.5% |
| arima | 745 | 35.3% | +0.139 | -0.181 to +0.504 | +0.60% | 6.0 | 43.8% |
| xgb | 114 | 41.2% | +0.427 | -0.072 to +0.903 | +2.02% | 4.0 | 21.4% |
| lstm | 72 | 31.9% | +0.093 | -0.454 to +0.619 | +0.45% | 5.0 | 11.8% |

### 2023-24

| Model | Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 3048 | 39.6% | +0.290 | +0.043 to +0.515 | +1.16% | 8.0 | 29.4% |
| garch | 2710 | 38.5% | +0.250 | +0.007 to +0.473 | +1.00% | 7.0 | 24.8% |
| ets | 37 | 48.6% | +0.757 | +0.073 to +1.565 | +3.19% | 5.0 | 5.4% |
| arima | 53 | 49.1% | +0.691 | -0.024 to +1.374 | +3.01% | 9.0 | 9.8% |
| xgb | 1187 | 39.9% | +0.319 | +0.018 to +0.587 | +1.32% | 7.0 | 28.7% |
| lstm | 387 | 43.7% | +0.486 | +0.110 to +0.835 | +2.14% | 7.0 | 26.0% |

## 4. Probability quality

| Model | Scored events | Base rate | PR-AUC | Brier score | Precision at threshold |
| --- | --- | --- | --- | --- | --- |
| rule_baseline | 7633 | 36.0% | 0.358 | 0.2306 | 36.0% |
| garch | 7633 | 36.0% | 0.352 | 0.2358 | 36.1% |
| ets | 7633 | 36.0% | 0.364 | 0.2350 | 35.3% |
| arima | 7633 | 36.0% | 0.365 | 0.2408 | 33.9% |
| xgb | 7633 | 36.0% | 0.383 | 0.2314 | 39.1% |
| lstm | 7633 | 36.0% | 0.383 | 0.2300 | 39.0% |

Calibration: mean predicted / observed target rate (events) per probability band, over all scored test events.

| Model | 0.0-0.2 | 0.2-0.4 | 0.4-0.6 | 0.6-0.8 | 0.8-1.0 |
| --- | --- | --- | --- | --- | --- |
| rule_baseline | - | 0.35 / 0.36 (7633) | - | - | - |
| garch | 0.15 / 0.40 (162) | 0.30 / 0.36 (7471) | - | - | - |
| ets | 0.16 / 0.39 (71) | 0.31 / 0.36 (7069) | 0.45 / 0.38 (468) | 0.68 / 0.24 (25) | - |
| arima | 0.15 / 0.32 (135) | 0.30 / 0.36 (5213) | 0.46 / 0.36 (1970) | 0.67 / 0.39 (295) | 0.84 / 0.45 (20) |
| xgb | - | 0.33 / 0.35 (6322) | 0.43 / 0.39 (1311) | - | - |
| lstm | - | 0.35 / 0.36 (6887) | 0.42 / 0.40 (746) | - | - |

## 5. Native forecasting metrics

- ARIMA, ETS and GARCH check both barriers on daily closes: simulated paths have no intraday highs, so their target hits are slightly understated.
- MAE ratio below 1 beats a random walk that forecasts no change; QLIKE is zero for a perfect variance forecast and is shown beside a naive trailing-variance forecast.

| Model | Horizon (days) | Forecasts | MAE | Random-walk MAE | MAE ratio | QLIKE | Naive QLIKE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arima | 1 | 7222 | 0.02012 | 0.01988 | 1.012 | 1.703 | 1.757 |
| arima | 20 | 7222 | 0.09791 | 0.09359 | 1.046 | 0.273 | 0.277 |
| ets | 1 | 7223 | 0.01999 | 0.01988 | 1.006 | 1.757 | 1.757 |
| ets | 20 | 7223 | 0.09402 | 0.09358 | 1.005 | 0.307 | 0.277 |
| garch | 1 | 7222 | 0.01988 | 0.01988 | 1.000 | 1.710 | 1.757 |
| garch | 20 | 7222 | 0.09359 | 0.09359 | 1.000 | 0.352 | 0.277 |

GARCH ablation (XGBoost with and without `garch_vol_20`, same parameters and events):

| Variant | Trades | Expectancy (R) |
| --- | --- | --- |
| xgb | 1341 | +0.326 |
| xgb_no_garch | 1489 | +0.282 |

Advantage of the GARCH feature: +0.045 R (95% interval -0.039 to +0.131).

## 6. Runtime

| Model | Fit (s) | Predict (s) | Total, folds 1-4 (s) | Tuning (min) | Trials |
| --- | --- | --- | --- | --- | --- |
| rule_baseline | 0.0 | 1188.8 | 1194.0 | 16.6 | 5 |
| garch | 0.0 | 183.3 | 188.0 | 4.0 | 250 |
| ets | 0.0 | 83.7 | 86.5 | 1.7 | 250 |
| arima | 0.0 | 1041.5 | 1043.9 | 299.2 | 250 |
| xgb | 2.3 | 1.2 | 5.0 | 4.1 | 250 |
| lstm | 214.5 | 260.5 | 477.2 | 449.0 | 189 |

## 7. Holdout

Scored once, with the parameters frozen before it was touched (`reports/holdout_run_log.md`).

| Model | Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 1346 | 34.6% | +0.038 | -0.174 to +0.245 | +0.17% | 9.0 | 31.5% |
| garch | 1346 | 34.6% | +0.038 | -0.174 to +0.245 | +0.17% | 9.0 | 31.5% |
| ets | 6 | 50.0% | +0.473 | -1.772 to +2.914 | +2.28% | 3.5 | 3.6% |
| arima | 4 | 75.0% | +1.827 | -0.363 to +2.938 | +7.69% | 14.0 | 1.5% |
| xgb | 79 | 36.7% | +0.050 | -0.372 to +0.511 | +0.35% | 9.0 | 19.3% |
| lstm | 45 | 33.3% | +0.016 | -0.648 to +0.662 | +0.08% | 14.0 | 13.5% |

## 8. Recommendation

**Recommended champion: xgb**

Incumbent: xgb. A challenger replaces it only if the 95% interval of its expectancy advantage excludes zero, it is worse in at most 1 regime(s), and the advantage holds on the holdout; ties go to the simpler, then faster, model.

| Challenger | Advantage (R) | Interval | Worse regimes | Holdout advantage (R) | Passes | Why not |
| --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | -0.119 | -0.314 to +0.093 | 2017-18, 2021-22, 2023-24 | -0.011 | no | the 95% interval of the advantage (-0.314 to +0.093) does not exclude zero; worse than xgb in 3 regimes (2017-18, 2021-22, 2023-24); no advantage on the holdout (-0.011 R) |
| garch | -0.128 | -0.319 to +0.078 | 2017-18, 2021-22, 2023-24 | -0.011 | no | the 95% interval of the advantage (-0.319 to +0.078) does not exclude zero; worse than xgb in 3 regimes (2017-18, 2021-22, 2023-24); no advantage on the holdout (-0.011 R) |
| ets | -0.153 | -0.469 to +0.201 | 2017-18, 2021-22 | +0.423 | no | the 95% interval of the advantage (-0.469 to +0.201) does not exclude zero; worse than xgb in 2 regimes (2017-18, 2021-22) |
| arima | -0.175 | -0.504 to +0.170 | 2017-18, 2021-22 | +1.777 | no | the 95% interval of the advantage (-0.504 to +0.170) does not exclude zero; worse than xgb in 2 regimes (2017-18, 2021-22) |
| lstm | -0.032 | -0.330 to +0.276 | 2017-18, 2021-22 | -0.033 | no | the 95% interval of the advantage (-0.330 to +0.276) does not exclude zero; worse than xgb in 2 regimes (2017-18, 2021-22); no advantage on the holdout (-0.033 R) |

Against the rule baseline, xgb gains +0.119 R (-0.093 to +0.314): not a clear advantage.

Findings:

- No model beats xgb.
- Nothing beats the rule baseline.
