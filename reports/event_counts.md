# Event table

Universe as of 2026-11-13; delisted companies excluded; results are optimistic by an unknown amount.

- Event table hash: `83ff59bf8be2d9bcc609fdb65931327e138f30608a8d76291b0530d15d1ff921`
- Config hash: `648a27a703fce78659101e146a67bc025579e4b391a861ef0111cdc884bd400a`
- Events: 11732 from 1573 tickers, signals 2011-10-24 to 2026-08-14
- Calendar: 2011-01-03 to 2026-11-13; signals from 2026-08-17 on are left out because their 60-day label window is not complete (D30)

## Per fold

| Fold | Scored signals | Training events | Fit | Validation | Test events |
| --- | --- | --- | --- | --- | --- |
| fold1 | 2017-01-01 to 2019-01-01 | 2501 | 1621 | 705 | 1450 |
| fold2 | 2019-01-01 to 2021-01-01 | 4067 | 2651 | 1222 | 1008 |
| fold3 | 2021-01-01 to 2023-01-01 | 4855 | 3993 | 787 | 2127 |
| fold4 | 2023-01-01 to 2025-01-01 | 6990 | 4629 | 2333 | 3048 |
| holdout | 2025-03-27 to 2026-08-17 | 10038 | 6176 | 3660 | 1346 |

- Holdout signals from 2025-01-01 to the day before 2025-03-27 are not scored (D28): 92
- Every fold has at least 30 test events (smallest: fold2, 1008).

## Per year

| Year | Events | Target | Stop | Timeout | Target share |
| --- | --- | --- | --- | --- | --- |
| 2011 | 29 | 6 | 23 | 0 | 20.7% |
| 2012 | 370 | 140 | 199 | 31 | 37.8% |
| 2013 | 271 | 92 | 175 | 4 | 33.9% |
| 2014 | 728 | 311 | 407 | 10 | 42.7% |
| 2015 | 606 | 173 | 420 | 13 | 28.5% |
| 2016 | 657 | 218 | 416 | 23 | 33.2% |
| 2017 | 962 | 375 | 543 | 44 | 39.0% |
| 2018 | 488 | 109 | 363 | 16 | 22.3% |
| 2019 | 373 | 110 | 244 | 19 | 29.5% |
| 2020 | 635 | 274 | 358 | 3 | 43.1% |
| 2021 | 1233 | 458 | 762 | 13 | 37.1% |
| 2022 | 894 | 267 | 611 | 16 | 29.9% |
| 2023 | 1606 | 706 | 854 | 46 | 44.0% |
| 2024 | 1442 | 450 | 978 | 14 | 31.2% |
| 2025 | 837 | 249 | 550 | 38 | 29.7% |
| 2026 | 601 | 204 | 384 | 13 | 33.9% |
| Total | 11732 | 4142 | 7287 | 303 | 35.3% |
