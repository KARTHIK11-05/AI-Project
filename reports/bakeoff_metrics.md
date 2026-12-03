# Bake-off: technical metrics

Interim progress: these are the bake-off results of the interim champion. They are rebuilt with `python -m research.study_pdfs` after the final training (D50). Out-of-sample backtest results, not a live track record (D80).

Companion to the bake-off report (`reports/bakeoff.md`): the same saved results (event table `073949644ceefb0b`, config `f87b3b2850d3eae7`), nothing refitted. Task: will the setup reach its target before its stop within 60 trading days? Costs 0.20% per side. Universe as of 2026-11-13; delisted companies excluded; results are optimistic by an unknown amount.

## Key points

- Base rate: 36.2% of setups hit the target in folds 1-4 and 31.9% on the holdout.
- xgb (champion): precision 38.4% against the 36.2% base rate (lift 1.06x), recall 35.3%, F1 0.368, ROC-AUC 0.522; it took 2537 of 7620 setups.
- Trading: xgb +0.279R per trade (profit factor 1.32, max drawdown 48.1%) against the rule baseline's +0.217R (profit factor 1.25, max drawdown 61.7%).
- Holdout: xgb +0.271R per trade over 112 trades, interval -0.053 to +0.599; the interval includes zero, so it is not statistically clear.
- Highest ROC-AUC on folds 1-4: 0.527 (lstm); 0.5 is no better than chance, so the ranking signal is weak for every model.

## 1. Walk-forward test folds (2017-01-02 to 2024-12-31)

### Folds 1-4: classification at each model's threshold

Positive class: the setup hit its target before its stop (label 1). Predicted positive: the model took the trade (probability at or above its threshold, chosen on the validation slice).

| Model | Events | Base rate | Accuracy | Precision | Recall | Specificity | F1 | Balanced acc. | MCC | Lift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 7620 | 36.2% | 36.2% | 36.2% | 100.0% | 0.0% | 0.532 | 50.0% | - | 1.00x |
| garch | 7620 | 36.2% | 39.2% | 36.2% | 89.4% | 10.7% | 0.516 | 50.0% | 0.001 | 1.00x |
| ets | 7620 | 36.2% | 52.2% | 35.5% | 39.2% | 59.7% | 0.373 | 49.4% | -0.011 | 0.98x |
| arima | 7620 | 36.2% | 50.4% | 34.3% | 40.6% | 56.0% | 0.372 | 48.3% | -0.033 | 0.95x |
| xgb | 7620 | 36.2% | 56.1% | 38.4% | 35.3% | 67.8% | 0.368 | 51.6% | 0.032 | 1.06x |
| lstm | 7620 | 36.2% | 58.3% | 38.1% | 24.4% | 77.5% | 0.297 | 51.0% | 0.022 | 1.05x |

### Folds 1-4: confusion matrix

| Model | True positive | False positive | False negative | True negative | Trades taken |
| --- | --- | --- | --- | --- | --- |
| rule_baseline | 2759 | 4861 | 0 | 0 | 7620 |
| garch | 2467 | 4342 | 292 | 519 | 6809 |
| ets | 1081 | 1961 | 1678 | 2900 | 3042 |
| arima | 1119 | 2139 | 1640 | 2722 | 3258 |
| xgb | 974 | 1563 | 1785 | 3298 | 2537 |
| lstm | 673 | 1093 | 2086 | 3768 | 1766 |

### Folds 1-4: probability quality (threshold-free)

| Model | ROC-AUC | PR-AUC | PR-AUC lift over base rate | Brier score | Brier skill score | Log loss |
| --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 0.501 | 0.360 | 1.00x | 0.2311 | -0.001 | 0.6549 |
| garch | 0.491 | 0.353 | 0.97x | 0.2366 | -0.024 | 0.6740 |
| ets | 0.505 | 0.365 | 1.01x | 0.2358 | -0.021 | 0.6661 |
| arima | 0.503 | 0.369 | 1.02x | 0.2409 | -0.043 | 0.6771 |
| xgb | 0.522 | 0.381 | 1.05x | 0.2321 | -0.005 | 0.6573 |
| lstm | 0.527 | 0.384 | 1.06x | 0.2307 | +0.001 | 0.6540 |

### Folds 1-4: trading performance (taken trades)

| Model | Trades | Win rate | Expectancy (R) | 95% interval (R) | Total R | Profit factor | Avg win / avg loss (R) | Payoff ratio | Sharpe per trade | Mean ROI | Median days | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 7620 | 38.0% | +0.217 | +0.066 to +0.361 | +1652.3 | 1.25 | +2.86 / -1.40 | 2.04 | 0.102 | +0.89% | 8 | 61.7% |
| garch | 6809 | 37.5% | +0.201 | +0.050 to +0.345 | +1371.5 | 1.23 | +2.88 / -1.41 | 2.05 | 0.094 | +0.83% | 7 | 61.7% |
| ets | 3042 | 37.6% | +0.183 | -0.031 to +0.381 | +557.0 | 1.21 | +2.85 / -1.42 | 2.00 | 0.086 | +0.76% | 8 | 61.7% |
| arima | 3258 | 36.2% | +0.156 | -0.044 to +0.349 | +508.9 | 1.18 | +2.86 / -1.38 | 2.07 | 0.075 | +0.66% | 8 | 57.9% |
| xgb | 2537 | 39.6% | +0.279 | +0.064 to +0.495 | +708.2 | 1.32 | +2.89 / -1.43 | 2.02 | 0.128 | +1.18% | 8 | 48.1% |
| lstm | 1766 | 39.1% | +0.272 | +0.084 to +0.463 | +480.7 | 1.32 | +2.90 / -1.42 | 2.05 | 0.126 | +1.20% | 7 | 74.0% |

## 2. Holdout, scored once

Scored once with the parameters frozen before it was touched (`reports/holdout_run_log.md`); signals 2025-03-27 to 2026-08-25.

### Holdout: classification at each model's threshold

Positive class: the setup hit its target before its stop (label 1). Predicted positive: the model took the trade (probability at or above its threshold, chosen on the validation slice).

| Model | Events | Base rate | Accuracy | Precision | Recall | Specificity | F1 | Balanced acc. | MCC | Lift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 1380 | 31.9% | 31.9% | 31.9% | 100.0% | 0.0% | 0.484 | 50.0% | - | 1.00x |
| garch | 1380 | 31.9% | 31.9% | 31.9% | 100.0% | 0.0% | 0.484 | 50.0% | - | 1.00x |
| ets | 1380 | 31.9% | 68.0% | 42.9% | 0.7% | 99.6% | 0.013 | 50.1% | 0.017 | 1.34x |
| arima | 1380 | 31.9% | 68.2% | 60.0% | 0.7% | 99.8% | 0.013 | 50.2% | 0.036 | 1.88x |
| xgb | 1380 | 31.9% | 65.9% | 36.6% | 9.3% | 92.4% | 0.149 | 50.9% | 0.030 | 1.15x |
| lstm | 1380 | 31.9% | 67.1% | 36.0% | 4.1% | 96.6% | 0.073 | 50.3% | 0.017 | 1.13x |

### Holdout: confusion matrix

| Model | True positive | False positive | False negative | True negative | Trades taken |
| --- | --- | --- | --- | --- | --- |
| rule_baseline | 440 | 940 | 0 | 0 | 1380 |
| garch | 440 | 940 | 0 | 0 | 1380 |
| ets | 3 | 4 | 437 | 936 | 7 |
| arima | 3 | 2 | 437 | 938 | 5 |
| xgb | 41 | 71 | 399 | 869 | 112 |
| lstm | 18 | 32 | 422 | 908 | 50 |

### Holdout: probability quality (threshold-free)

| Model | ROC-AUC | PR-AUC | PR-AUC lift over base rate | Brier score | Brier skill score | Log loss |
| --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | - | - | - | 0.2191 | -0.009 | 0.6302 |
| garch | 0.522 | 0.323 | 1.01x | 0.2171 | +0.000 | 0.6256 |
| ets | 0.531 | 0.340 | 1.07x | 0.2199 | -0.013 | 0.6319 |
| arima | 0.534 | 0.339 | 1.06x | 0.2208 | -0.017 | 0.6332 |
| xgb | 0.513 | 0.335 | 1.05x | 0.2192 | -0.009 | 0.6303 |
| lstm | 0.495 | 0.320 | 1.00x | 0.2213 | -0.019 | 0.6346 |

### Holdout: trading performance (taken trades)

| Model | Trades | Win rate | Expectancy (R) | 95% interval (R) | Total R | Profit factor | Avg win / avg loss (R) | Payoff ratio | Sharpe per trade | Mean ROI | Median days | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rule_baseline | 1380 | 34.1% | +0.022 | -0.185 to +0.224 | +29.8 | 1.02 | +2.82 / -1.43 | 1.97 | 0.010 | +0.10% | 10 | 31.5% |
| garch | 1380 | 34.1% | +0.022 | -0.185 to +0.224 | +29.8 | 1.02 | +2.82 / -1.43 | 1.97 | 0.010 | +0.10% | 10 | 31.5% |
| ets | 7 | 42.9% | +0.223 | -1.526 to +2.244 | +1.6 | 1.22 | +2.91 / -1.80 | 1.62 | 0.088 | +1.07% | 4 | 4.8% |
| arima | 5 | 60.0% | +1.227 | -0.518 to +2.924 | +6.1 | 3.33 | +2.92 / -1.31 | 2.22 | 0.528 | +5.22% | 8 | 1.5% |
| xgb | 112 | 40.2% | +0.271 | -0.053 to +0.599 | +30.4 | 1.32 | +2.77 / -1.41 | 1.97 | 0.126 | +1.17% | 10 | 16.3% |
| lstm | 50 | 36.0% | +0.140 | -0.327 to +0.572 | +7.0 | 1.15 | +2.92 / -1.43 | 2.05 | 0.065 | +0.53% | 14 | 11.2% |
