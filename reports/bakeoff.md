# Bake-off report

Universe as of 2026-11-13; delisted companies excluded; results are optimistic by an unknown amount.

## 1. Setup

- Event table hash: `073949644ceefb0b8081b3e82458b1a5d580ebd9628d1d7cd815b87d4b283941`
- Config hash: `f87b3b2850d3eae7081f23e71dd71962d5f3482abf60754f8fe0dfe31f89aadd`
- Harness hash: `b39f69bdb21f2a32fd8128c9f5b4659399015cbcba9639c02da8aed9dc846bbd`
- Selection rule (PRD section 4) fixed in `research/selection.py` at commit `b66078e`, before any result existed.
- Every model answers the same question on the same events: will the setup reach its target before its stop within 60 trading days? Costs 0.20% per side; tuning 50 trials or 2 hours per model per fold, on validation slices only.

| Fold | Training events | Test events | Scored events | Tests |
| --- | --- | --- | --- | --- |
| fold1 | 2507 | 1457 | 1457 | 2017-01-01 to 2019-01-01 |
| fold2 | 4079 | 1017 | 1017 | 2019-01-01 to 2021-01-01 |
| fold3 | 4875 | 2107 | 2107 | 2021-01-01 to 2023-01-01 |
| fold4 | 6992 | 3039 | 3039 | 2023-01-01 to 2025-01-01 |

## 2. Overall

- ARIMA, ETS and GARCH check both barriers on daily closes: simulated paths have no intraday highs, so their target hits are slightly understated.
- Each model trades the events at or above its own threshold, chosen on the validation slice; a win is a trade with R above zero.

| Model | Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 7620 | 38.0% | +0.217 | +0.066 to +0.361 | +0.89% | 8.0 | 61.7% |
| garch | 6809 | 37.5% | +0.201 | +0.050 to +0.345 | +0.83% | 7.0 | 61.7% |
| ets | 3042 | 37.6% | +0.183 | -0.031 to +0.381 | +0.76% | 8.0 | 61.7% |
| arima | 3258 | 36.2% | +0.156 | -0.044 to +0.349 | +0.66% | 8.0 | 57.9% |
| xgb | 2537 | 39.6% | +0.279 | +0.064 to +0.495 | +1.18% | 8.0 | 48.1% |
| lstm | 1766 | 39.1% | +0.272 | +0.084 to +0.463 | +1.20% | 7.0 | 74.0% |

## 3. Per regime

### 2017-18

| Model | Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 1457 | 36.7% | +0.147 | -0.170 to +0.453 | +0.57% | 9.0 | 50.3% |
| garch | 1457 | 36.7% | +0.147 | -0.170 to +0.453 | +0.57% | 9.0 | 50.3% |
| ets | 1457 | 36.7% | +0.147 | -0.170 to +0.453 | +0.57% | 9.0 | 50.3% |
| arima | 1457 | 36.7% | +0.147 | -0.170 to +0.453 | +0.57% | 9.0 | 50.3% |
| xgb | 174 | 35.6% | +0.106 | -0.245 to +0.513 | +0.37% | 8.0 | 16.2% |
| lstm | 266 | 38.7% | +0.230 | -0.233 to +0.747 | +0.94% | 9.0 | 32.9% |

### 2019-20

| Model | Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 1017 | 39.9% | +0.240 | -0.149 to +0.645 | +1.07% | 8.0 | 43.3% |
| garch | 1017 | 39.9% | +0.240 | -0.149 to +0.645 | +1.07% | 8.0 | 43.3% |
| ets | 1013 | 39.9% | +0.240 | -0.150 to +0.642 | +1.07% | 8.0 | 43.3% |
| arima | 138 | 38.4% | +0.170 | -0.242 to +0.564 | +0.78% | 7.5 | 25.2% |
| xgb | 980 | 40.4% | +0.264 | -0.125 to +0.669 | +1.18% | 8.0 | 43.9% |
| lstm | 434 | 39.4% | +0.179 | -0.273 to +0.603 | +0.83% | 9.0 | 60.3% |

### 2021-22

| Model | Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 2107 | 35.4% | +0.141 | -0.139 to +0.432 | +0.61% | 7.0 | 36.0% |
| garch | 1634 | 35.0% | +0.137 | -0.134 to +0.419 | +0.60% | 6.0 | 33.7% |
| ets | 536 | 34.9% | +0.132 | -0.180 to +0.437 | +0.51% | 5.0 | 37.9% |
| arima | 1610 | 35.2% | +0.144 | -0.137 to +0.431 | +0.65% | 6.0 | 29.4% |
| xgb | 138 | 39.1% | +0.341 | -0.060 to +0.744 | +1.53% | 4.0 | 20.3% |
| lstm | 691 | 37.2% | +0.256 | -0.013 to +0.572 | +1.14% | 6.0 | 30.7% |

### 2023-24

| Model | Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 3039 | 39.7% | +0.295 | +0.044 to +0.524 | +1.18% | 8.0 | 29.4% |
| garch | 2701 | 38.6% | +0.255 | +0.009 to +0.482 | +1.02% | 7.0 | 28.5% |
| ets | 36 | 50.0% | +0.801 | +0.104 to +1.624 | +3.40% | 5.0 | 4.7% |
| arima | 53 | 50.9% | +0.746 | -0.010 to +1.468 | +3.26% | 9.0 | 8.7% |
| xgb | 1245 | 39.6% | +0.309 | +0.020 to +0.583 | +1.27% | 8.0 | 28.8% |
| lstm | 375 | 42.7% | +0.440 | +0.070 to +0.789 | +1.95% | 7.0 | 29.3% |

## 4. Probability quality

| Model | Scored events | Base rate | PR-AUC | Brier score | Precision at threshold |
| --- | --- | --- | --- | --- | --- |
| rule_baseline | 7620 | 36.2% | 0.360 | 0.2311 | 36.2% |
| garch | 7620 | 36.2% | 0.353 | 0.2366 | 36.2% |
| ets | 7620 | 36.2% | 0.365 | 0.2358 | 35.5% |
| arima | 7620 | 36.2% | 0.369 | 0.2409 | 34.3% |
| xgb | 7620 | 36.2% | 0.381 | 0.2321 | 38.4% |
| lstm | 7620 | 36.2% | 0.384 | 0.2307 | 38.1% |

Calibration: mean predicted / observed target rate (events) per probability band, over all scored test events.

| Model | 0.0-0.2 | 0.2-0.4 | 0.4-0.6 | 0.6-0.8 | 0.8-1.0 |
| --- | --- | --- | --- | --- | --- |
| rule_baseline | - | 0.35 / 0.36 (7620) | - | - | - |
| garch | 0.15 / 0.39 (159) | 0.30 / 0.36 (7461) | - | - | - |
| ets | 0.16 / 0.38 (73) | 0.31 / 0.36 (7050) | 0.45 / 0.37 (473) | 0.68 / 0.25 (24) | - |
| arima | 0.15 / 0.31 (134) | 0.30 / 0.36 (5206) | 0.46 / 0.36 (1970) | 0.67 / 0.39 (291) | 0.83 / 0.53 (19) |
| xgb | 0.19 / 1.00 (1) | 0.33 / 0.36 (6230) | 0.43 / 0.39 (1389) | - | - |
| lstm | - | 0.35 / 0.36 (6881) | 0.42 / 0.39 (739) | - | - |

## 5. Native forecasting metrics

- ARIMA, ETS and GARCH check both barriers on daily closes: simulated paths have no intraday highs, so their target hits are slightly understated.
- MAE ratio below 1 beats a random walk that forecasts no change; QLIKE is zero for a perfect variance forecast and is shown beside a naive trailing-variance forecast.

| Model | Horizon (days) | Forecasts | MAE | Random-walk MAE | MAE ratio | QLIKE | Naive QLIKE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arima | 1 | 7213 | 0.02009 | 0.01985 | 1.012 | 1.704 | 1.755 |
| arima | 20 | 7213 | 0.09764 | 0.09342 | 1.045 | 0.273 | 0.277 |
| ets | 1 | 7214 | 0.01996 | 0.01985 | 1.005 | 1.755 | 1.755 |
| ets | 20 | 7214 | 0.09383 | 0.09341 | 1.004 | 0.306 | 0.277 |
| garch | 1 | 7213 | 0.01985 | 0.01985 | 1.000 | 1.712 | 1.755 |
| garch | 20 | 7213 | 0.09342 | 0.09342 | 1.000 | 0.349 | 0.277 |

GARCH ablation (XGBoost with and without `garch_vol_20`, same parameters and events):

| Variant | Trades | Expectancy (R) |
| --- | --- | --- |
| xgb | 2537 | +0.279 |
| xgb_no_garch | 833 | +0.317 |

Advantage of the GARCH feature: -0.038 R (95% interval -0.201 to +0.121).

## 6. Runtime

| Model | Fit (s) | Predict (s) | Total, folds 1-4 (s) | Tuning (min) | Trials |
| --- | --- | --- | --- | --- | --- |
| rule_baseline | 0.0 | 1216.0 | 1221.7 | 16.6 | 5 |
| garch | 0.0 | 188.0 | 193.0 | 4.0 | 250 |
| ets | 0.0 | 84.3 | 87.2 | 1.7 | 250 |
| arima | 0.0 | 1046.2 | 1049.3 | 299.2 | 250 |
| xgb | 2.3 | 1.2 | 6.0 | 4.1 | 250 |
| lstm | 215.2 | 260.3 | 478.8 | 449.0 | 189 |

## 7. Holdout

Scored once, with the parameters frozen before it was touched (`reports/holdout_run_log.md`).

| Model | Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 1380 | 34.1% | +0.022 | -0.185 to +0.224 | +0.10% | 10.0 | 31.5% |
| garch | 1380 | 34.1% | +0.022 | -0.185 to +0.224 | +0.10% | 10.0 | 31.5% |
| ets | 7 | 42.9% | +0.223 | -1.526 to +2.244 | +1.07% | 4.0 | 4.8% |
| arima | 5 | 60.0% | +1.227 | -0.518 to +2.924 | +5.22% | 8.0 | 1.5% |
| xgb | 112 | 40.2% | +0.271 | -0.053 to +0.599 | +1.17% | 10.0 | 16.3% |
| lstm | 50 | 36.0% | +0.140 | -0.327 to +0.572 | +0.53% | 14.5 | 11.2% |

## 8. Recommendation

**Recommended champion: xgb**

Incumbent: xgb. A challenger replaces it only if the 95% interval of its expectancy advantage excludes zero, it is worse in at most 1 regime(s), and the advantage holds on the holdout; ties go to the simpler, then faster, model.

| Challenger | Advantage (R) | Interval | Worse regimes | Holdout advantage (R) | Passes | Why not |
| --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | -0.062 | -0.206 to +0.076 | 2019-20, 2021-22, 2023-24 | -0.250 | no | the 95% interval of the advantage (-0.206 to +0.076) does not exclude zero; worse than xgb in 3 regimes (2019-20, 2021-22, 2023-24); no advantage on the holdout (-0.250 R) |
| garch | -0.078 | -0.211 to +0.053 | 2019-20, 2021-22, 2023-24 | -0.250 | no | the 95% interval of the advantage (-0.211 to +0.053) does not exclude zero; worse than xgb in 3 regimes (2019-20, 2021-22, 2023-24); no advantage on the holdout (-0.250 R) |
| ets | -0.096 | -0.301 to +0.116 | 2019-20, 2021-22 | -0.049 | no | the 95% interval of the advantage (-0.301 to +0.116) does not exclude zero; worse than xgb in 2 regimes (2019-20, 2021-22); no advantage on the holdout (-0.049 R) |
| arima | -0.123 | -0.400 to +0.157 | 2019-20, 2021-22 | +0.955 | no | the 95% interval of the advantage (-0.400 to +0.157) does not exclude zero; worse than xgb in 2 regimes (2019-20, 2021-22) |
| lstm | -0.007 | -0.199 to +0.179 | 2019-20, 2021-22 | -0.132 | no | the 95% interval of the advantage (-0.199 to +0.179) does not exclude zero; worse than xgb in 2 regimes (2019-20, 2021-22); no advantage on the holdout (-0.132 R) |

Against the rule baseline, xgb gains +0.062 R (-0.076 to +0.206): not a clear advantage.

Findings:

- No model beats xgb.
- Nothing beats the rule baseline.
