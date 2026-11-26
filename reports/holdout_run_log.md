# Holdout run log

The holdout is scored once, after all tuning is frozen in `models/registry/frozen_params.json` (PRD section 4). A later run needs a decision-log row. Hashes are shown to 16 characters; `reports/holdout_runs.json` holds them in full.

| Run | Timestamp (UTC) | Event table | Config | Harness | Frozen parameters | Events scored | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2026-11-15T06:08:03+00:00 | 83ff59bf8be2d9bc | 3f01de999f559410 | b39f69bdb21f2a32 | 0d3e73c33cd1eb96 | 1346 | first run |
| 2 | 2026-11-26T04:55:11+00:00 | 073949644ceefb0b | f87b3b2850d3eae7 | b39f69bdb21f2a32 | 0d3e73c33cd1eb96 | 1380 | D81 |

## Run 1: frozen holdout parameters

- arima: max_p=1, max_q=1
- ets: form=additive
- garch: dist=t
- lstm: dropout=0.216, hidden=49, layers=1, learning_rate=0.0004
- rule_baseline: none
- xgb: learning_rate=0.011, max_depth=2, n_estimators=308, scale_pos_weight=1.0158, subsample=0.6198

## Run 2: frozen holdout parameters

- arima: max_p=1, max_q=1
- ets: form=additive
- garch: dist=t
- lstm: dropout=0.216, hidden=49, layers=1, learning_rate=0.0004
- rule_baseline: none
- xgb: learning_rate=0.011, max_depth=2, n_estimators=308, scale_pos_weight=1.0158, subsample=0.6198
