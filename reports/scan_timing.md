# Scan timing

- Date scanned: 2026-11-13; 4,339 tickers (the whole lake except the benchmark)
- Champion: `xgb` v1; config hash `dde5c3dfee34df04512b78dbdeea1204442d15ca878457897951ff8a93a9e9e5`
- Universe as of 2026-11-13; delisted companies excluded; results are optimistic by an unknown amount.
- Fundamentals: fetched live from Yahoo for each event, as on the day of a real scan
- A fresh state store was used, so nothing came from the scan cache.

**Total: 131.4 s (2.2 min).**

| Stage | What it does | Seconds | Share |
| --- | --- | --- | --- |
| funnel | stages 1-4 on every ticker | 121.5 | 92% |
| trigger | support bounce and cool-off on survivors | 6.1 | 5% |
| stage5 | fundamentals and news vetoes on events | 2.0 | 1% |
| score | champion, calibration, SMC, gate, analogs | 0.2 | 0% |
| save | write the scan to state.sqlite | 0.0 | 0% |

| Count | Value |
| --- | --- |
| input | 4,339 |
| excluded | 650 |
| stage1 | 2,430 |
| stage2 | 1,121 |
| stage3 | 19 |
| stage4 | 90 |
| passed | 29 |
| no_event | 26 |
| events | 3 |
| stage5 | 0 |
| scored | 3 |
| gate | 3 |
| gate_probability | 3 |
| gate_rr | 0 |
| gate_risk | 0 |
| gate_target | 0 |
| watchlist | 0 |
| over_cap | 0 |
| immediate | 0 |

Result: 0 Immediate, 0 on the watchlist, Wait.
