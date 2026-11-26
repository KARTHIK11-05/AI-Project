# Probability calibration

- Champion: `xgb` v2, trained through 2024-12-31
- Event-table hash: `073949644ceefb0b8081b3e82458b1a5d580ebd9628d1d7cd815b87d4b283941`
- Config hash: `f87b3b2850d3eae7081f23e71dd71962d5f3482abf60754f8fe0dfe31f89aadd`
- Universe as of 2026-11-13; delisted companies excluded; results are optimistic by an unknown amount.
- Map: isotonic, fitted on 7,620 out-of-sample predictions from the bake-off's test folds 1-4; the holdout is never fitted on. Every step rests on at least 100 events.
- Buckets are 10 equal-width bands of the calibrated probability. A bucket with at least 30 events is checked and must sit within 5 points of its realised target rate.

## 1. The map

Raw scores in each range all get the same calibrated probability.

| Raw probability | Calibrated |
| --- | --- |
| 0.190 to 0.255 | 26.4% |
| 0.255 to 0.280 | 33.6% |
| 0.280 to 0.292 | 33.9% |
| 0.292 to 0.299 | 34.9% |
| 0.299 to 0.304 | 35.6% |
| 0.304 to 0.325 | 35.6% |
| 0.325 to 0.371 | 35.8% |
| 0.371 to 0.383 | 36.6% |
| 0.383 to 0.386 | 36.9% |
| 0.386 to 0.398 | 38.0% |
| 0.398 to 0.425 | 38.5% |
| 0.425 to 0.528 | 40.5% |

## 2. Forward check

Folds 2-4, each calibrated by a map fitted only on the folds before it.

| Bucket | Events | Mean calibrated | Realised | Gap (points) | Check |
| --- | --- | --- | --- | --- | --- |
| 0.20-0.30 | 629 | 24.9% | 37.7% | +12.7 | **off** |
| 0.30-0.40 | 5534 | 37.2% | 36.7% | -0.5 | within |

## 3. Holdout

1,380 holdout events, calibrated with the final map.

| Bucket | Events | Mean calibrated | Realised | Gap (points) | Check |
| --- | --- | --- | --- | --- | --- |
| 0.30-0.40 | 1355 | 36.3% | 31.9% | -4.5 | within |
| 0.40-0.50 | 25 | 40.5% | 32.0% | -8.5 | too few to check |

## 4. Verdict

Checked buckets more than 5 points from their realised rate: 1

- forward check 0.20-0.30 (+12.7)
