# Event table

Universe as of 2026-11-13; delisted companies excluded; results are optimistic by an unknown amount.

- Event table hash: `073949644ceefb0b8081b3e82458b1a5d580ebd9628d1d7cd815b87d4b283941`
- Config hash: `f87b3b2850d3eae7081f23e71dd71962d5f3482abf60754f8fe0dfe31f89aadd`
- Events: 11758 from 1572 tickers, signals 2011-10-20 to 2026-08-25
- Calendar: 2011-01-03 to 2026-11-25; signals from 2026-08-26 on are left out because their 60-day label window is not complete (D30)

## Per fold

| Fold | Scored signals | Training events | Fit | Validation | Test events |
| --- | --- | --- | --- | --- | --- |
| fold1 | 2017-01-01 to 2019-01-01 | 2507 | 1627 | 705 | 1457 |
| fold2 | 2019-01-01 to 2021-01-01 | 4079 | 2657 | 1229 | 1017 |
| fold3 | 2021-01-01 to 2023-01-01 | 4875 | 4001 | 795 | 2107 |
| fold4 | 2023-01-01 to 2025-01-01 | 6992 | 4646 | 2317 | 3039 |
| holdout | 2025-03-27 to 2026-08-26 | 10031 | 6181 | 3646 | 1380 |

- Holdout signals from 2025-01-01 to the day before 2025-03-27 are not scored (D28): 92
- Every fold has at least 30 test events (smallest: fold2, 1017).

## Per year

| Year | Events | Target | Stop | Timeout | Target share |
| --- | --- | --- | --- | --- | --- |
| 2011 | 31 | 6 | 24 | 1 | 19.4% |
| 2012 | 365 | 139 | 196 | 30 | 38.1% |
| 2013 | 268 | 90 | 174 | 4 | 33.6% |
| 2014 | 737 | 313 | 414 | 10 | 42.5% |
| 2015 | 609 | 182 | 415 | 12 | 29.9% |
| 2016 | 656 | 211 | 422 | 23 | 32.2% |
| 2017 | 967 | 383 | 540 | 44 | 39.6% |
| 2018 | 490 | 108 | 366 | 16 | 22.0% |
| 2019 | 374 | 111 | 242 | 21 | 29.7% |
| 2020 | 643 | 277 | 363 | 3 | 43.1% |
| 2021 | 1219 | 457 | 749 | 13 | 37.5% |
| 2022 | 888 | 267 | 607 | 14 | 30.1% |
| 2023 | 1598 | 706 | 846 | 46 | 44.2% |
| 2024 | 1441 | 450 | 977 | 14 | 31.2% |
| 2025 | 833 | 246 | 549 | 38 | 29.5% |
| 2026 | 639 | 213 | 413 | 13 | 33.3% |
| Total | 11758 | 4159 | 7297 | 302 | 35.4% |
