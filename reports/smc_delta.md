# SMC/ICT confirmation delta

- Events: 7,633 out-of-sample events of `xgb` v1 in bake-off test folds 1-4 (the holdout is not used)
- Event-table hash: `83ff59bf8be2d9bcc609fdb65931327e138f30608a8d76291b0530d15d1ff921`
- Config hash: `56f320a8dd94d91d32540c7c04f2a71e58c689426bc0e179c4126d813b53cfd3`
- Universe as of 2026-11-13; delisted companies excluded; results are optimistic by an unknown amount.
- Hit rate is the share of events whose trade reached its target. The interval is the central 95% of 2,000 paired month-block draws (seed 42). Delta is the difference capped at 5 points, or 0 when the interval includes zero.

| Status | Events | Hit rate | Difference vs neutral (points) | 95% interval | Delta (points) |
| --- | --- | --- | --- | --- | --- |
| confirm | 678 | 38.1% | +2.4 | -1.5 to +6.7 | +0.0 |
| neutral | 3,613 | 35.6% | - | - | +0.0 |
| conflict | 3,342 | 36.0% | +0.3 | -1.9 to +2.6 | +0.0 |

**SMC is display-only:** no status differs from neutral by more than chance, so every delta is 0 and the status is shown on the card only.
