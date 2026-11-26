# Backtest: rule_baseline

Universe as of 2026-11-13; delisted companies excluded; results are optimistic by an unknown amount.

- Event table hash: `073949644ceefb0b8081b3e82458b1a5d580ebd9628d1d7cd815b87d4b283941`
- Config hash: `f87b3b2850d3eae7081f23e71dd71962d5f3482abf60754f8fe0dfe31f89aadd`

## Notes

- 2011-13 can only ever be training data in an expanding design, and so is the rest of 2011-16: every fold trains on it and none tests it. No result below covers it.
- Stage 5 (the fundamental and event vetoes) is not in the backtest: its inputs are live only (D9). Events are the stage 1-4 survivors with the price-action trigger.
- Trades follow `core/trade_rule.simulate_trade`, with costs of 0.20% per side. Per-trade figures treat every event independently; a win is a trade with R above zero.
- The interval is the central 95% of 2,000 month-block bootstrap draws (seed 42). Drawdown comes from a separate curve risking 1% of equity per trade with at most 10 trades open.

## Folds

| Fold | Tests | Train before | Validation from | Training events | Fit | Validation | Test events | Threshold | Trades |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fold1 | 2017-01-01 to 2019-01-01 | 2016-10-04 | 2015-08-10 | 2507 | 1627 | 705 | 1457 | 0.00 | 1457 |
| fold2 | 2019-01-01 to 2021-01-01 | 2018-10-03 | 2017-03-22 | 4079 | 2657 | 1229 | 1017 | 0.00 | 1017 |
| fold3 | 2021-01-01 to 2023-01-01 | 2020-10-06 | 2018-10-24 | 4875 | 4001 | 795 | 2107 | 0.00 | 2107 |
| fold4 | 2023-01-01 to 2025-01-01 | 2022-10-06 | 2020-06-15 | 6992 | 4646 | 2317 | 3039 | 0.00 | 3039 |

## Overall

| Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- |
| 7620 | 38.0% | +0.217 | +0.066 to +0.361 | +0.89% | 8.0 | 61.7% |

Outcomes: target 2759, stop 4690, timeout 171

## Per regime

### 2017-18

| Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- |
| 1457 | 36.7% | +0.147 | -0.170 to +0.453 | +0.57% | 9.0 | 50.3% |

### 2019-20

| Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- |
| 1017 | 39.9% | +0.240 | -0.149 to +0.645 | +1.07% | 8.0 | 43.3% |

### 2021-22

| Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- |
| 2107 | 35.4% | +0.141 | -0.139 to +0.432 | +0.61% | 7.0 | 36.0% |

### 2023-24

| Trades | Win rate | Expectancy (R) | 95% interval | Mean ROI | Median days held | Max drawdown |
| --- | --- | --- | --- | --- | --- | --- |
| 3039 | 39.7% | +0.295 | +0.044 to +0.524 | +1.18% | 8.0 | 29.4% |
