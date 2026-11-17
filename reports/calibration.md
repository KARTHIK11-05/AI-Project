# Probability calibration

- Champion: `xgb` v1, trained through 2024-12-31
- Event-table hash: `83ff59bf8be2d9bcc609fdb65931327e138f30608a8d76291b0530d15d1ff921`
- Config hash: `fd7a3b8ce1ad99a730d7f73f3a0d1b0a34b9025b5025d05e6cd2fa02ff80352c`
- Universe as of 2026-11-13; delisted companies excluded; results are optimistic by an unknown amount.
- Map: isotonic, fitted on 7,633 out-of-sample predictions from the bake-off's test folds 1-4; the holdout is never fitted on. Every step rests on at least 100 events.
- Buckets are 10 equal-width bands of the calibrated probability. A bucket with at least 30 events is checked and must sit within 5 points of its realised target rate.

## 1. The map

Raw scores in each range all get the same calibrated probability.

| Raw probability | Calibrated |
| --- | --- |
| 0.201 to 0.294 | 32.7% |
| 0.294 to 0.323 | 35.3% |
| 0.323 to 0.383 | 35.6% |
| 0.383 to 0.394 | 37.7% |
| 0.394 to 0.452 | 38.6% |
| 0.452 to 0.511 | 49.0% |

## 2. Forward check

Folds 2-4, each calibrated by a map fitted only on the folds before it.

| Bucket | Events | Mean calibrated | Realised | Gap (points) | Check |
| --- | --- | --- | --- | --- | --- |
| 0.20-0.30 | 772 | 27.6% | 35.8% | +8.2 | **off** |
| 0.30-0.40 | 4064 | 35.7% | 35.9% | +0.2 | within |
| 0.40-0.50 | 1347 | 43.3% | 39.2% | -4.1 | within |

## 3. Holdout

1,346 holdout events, calibrated with the final map.

| Bucket | Events | Mean calibrated | Realised | Gap (points) | Check |
| --- | --- | --- | --- | --- | --- |
| 0.30-0.40 | 1343 | 36.0% | 32.4% | -3.6 | within |
| 0.40-0.50 | 3 | 49.0% | 0.0% | -49.0 | too few to check |

## 4. Verdict

Checked buckets more than 5 points from their realised rate: 1

- forward check 0.20-0.30 (+8.2)
