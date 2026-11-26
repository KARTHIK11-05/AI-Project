# SMC/ICT confirmation delta

- Events: 7,620 out-of-sample events of `xgb` v2 in bake-off test folds 1-4 (the holdout is not used)
- Event-table hash: `073949644ceefb0b8081b3e82458b1a5d580ebd9628d1d7cd815b87d4b283941`
- Config hash: `f87b3b2850d3eae7081f23e71dd71962d5f3482abf60754f8fe0dfe31f89aadd`
- Universe as of 2026-11-13; delisted companies excluded; results are optimistic by an unknown amount.
- Hit rate is the share of events whose trade reached its target. The interval is the central 95% of 2,000 paired month-block draws (seed 42). Delta is the difference capped at 5 points, or 0 when the interval includes zero.

| Status | Events | Hit rate | Difference vs neutral (points) | 95% interval | Delta (points) |
| --- | --- | --- | --- | --- | --- |
| confirm | 685 | 38.4% | +2.7 | -1.2 to +6.8 | +0.0 |
| neutral | 3,605 | 35.7% | - | - | +0.0 |
| conflict | 3,330 | 36.3% | +0.5 | -1.7 to +2.8 | +0.0 |

**SMC is display-only:** no status differs from neutral by more than chance, so every delta is 0 and the status is shown on the card only.
