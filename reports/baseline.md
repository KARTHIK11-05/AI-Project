# Backtest: rule_baseline

Universe as of 2026-11-13; delisted companies excluded; results are optimistic by an unknown amount.

- Event table hash: `83ff59bf8be2d9bcc609fdb65931327e138f30608a8d76291b0530d15d1ff921`
- Config hash: `648a27a703fce78659101e146a67bc025579e4b391a861ef0111cdc884bd400a`

## Notes

- 2011-13 can only ever be training data in an expanding design, and so is the rest of 2011-16: every fold trains on it and none tests it. No result below covers it.
- Stage 5 (the fundamental and event vetoes) is not in the backtest: its inputs are live only (D9). Events are the stage 1-4 survivors with the price-action trigger.
- Trades follow `core/trade_rule.simulate_trade`, with costs of 0.20% per side. Per-trade figures treat every event independently; a win is a trade with R above zero.
- The interval is the central 95% of 2,000 month-block bootstrap draws (seed 42). Drawdown comes from a separate curve risking 1% of equity per trade with at most 10 trades open.

## Folds

| Fold | Tests | Train before | Validation from | Training events | Fit | Validation | Test events | Threshold | Trades |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fold1 | 2017-01-01 to 2019-01-01 | 2016-10-04 | 2015-08-10 | 2501 | 1621 | 705 | 1450 | 0.00 | 1450 |
| fold2 | 2019-01-01 to 2021-01-01 | 2018-10-03 | 2017-03-22 | 4067 | 2651 | 1222 | 1008 | 0.00 | 1008 |
| fold3 | 2021-01-01 to 2023-01-01 | 2020-10-06 | 2018-10-24 | 4855 | 3993 | 787 | 2127 | 0.00 | 2127 |
| fold4 | 2023-01-01 to 2025-01-01 | 2022-10-06 | 2020-06-15 | 6990 | 4629 | 2333 | 3048 | 0.00 | 3048 |

## Overall

| Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- |
| 7633 | 37.7% | +0.208 | +0.059 to +0.351 | +0.85% | 8.0 | 64.3% |

Outcomes: target 2749, stop 4713, timeout 171

## Per regime

### 2017-18

| Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- |
| 1450 | 36.3% | +0.134 | -0.182 to +0.437 | +0.52% | 9.0 | 51.3% |

### 2019-20

| Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- |
| 1008 | 39.7% | +0.231 | -0.161 to +0.631 | +1.03% | 8.0 | 42.9% |

### 2021-22

| Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- |
| 2127 | 35.1% | +0.129 | -0.143 to +0.410 | +0.56% | 7.0 | 38.4% |

### 2023-24

| Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- |
| 3048 | 39.6% | +0.290 | +0.043 to +0.515 | +1.16% | 8.0 | 29.4% |
