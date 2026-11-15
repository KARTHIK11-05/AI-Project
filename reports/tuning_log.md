# Tuning log

Every contender was tuned on each fold's validation slice with the same budget: 50 trials or 2 hours, whichever ended first. A contender with nothing to tune was evaluated once. The objective is the Brier score of the validation probabilities (lower is better); the harness then picks the threshold. The parameters below are frozen in `models/registry/frozen_params.json` before the holdout is scored.

| Model | Fold | Trials | Minutes | Stopped by | Best Brier | Parameters |
| --- | --- | --- | --- | --- | --- | --- |
| arima | fold1 | 50 | 25.0 | trials | 0.2422 | max_p=2, max_q=5 |
| arima | fold2 | 50 | 46.7 | trials | 0.2254 | max_p=2, max_q=2 |
| arima | fold3 | 50 | 27.2 | trials | 0.2223 | max_p=5, max_q=1 |
| arima | fold4 | 50 | 94.4 | trials | 0.2484 | max_p=3, max_q=1 |
| arima | holdout | 50 | 106.0 | trials | 0.2431 | max_p=1, max_q=1 |
| ets | fold1 | 50 | 0.1 | trials | 0.2273 | form=damped |
| ets | fold2 | 50 | 0.2 | trials | 0.2161 | form=damped |
| ets | fold3 | 50 | 0.1 | trials | 0.2164 | form=damped |
| ets | fold4 | 50 | 0.5 | trials | 0.2416 | form=damped |
| ets | holdout | 50 | 0.7 | trials | 0.2394 | form=additive |
| garch | fold1 | 50 | 0.3 | trials | 0.2239 | dist=normal |
| garch | fold2 | 50 | 0.5 | trials | 0.2155 | dist=normal |
| garch | fold3 | 50 | 0.3 | trials | 0.2150 | dist=t |
| garch | fold4 | 50 | 1.1 | trials | 0.2426 | dist=t |
| garch | holdout | 50 | 1.7 | trials | 0.2412 | dist=t |
| lstm | fold1 | 50 | 22.1 | trials | 0.2211 | dropout=0.4139, hidden=58, layers=1, learning_rate=0.0005 |
| lstm | fold2 | 50 | 57.9 | trials | 0.2149 | dropout=0.1188, hidden=52, layers=2, learning_rate=0.0001 |
| lstm | fold3 | 35 | 124.5 | time | 0.2179 | dropout=0.236, hidden=52, layers=2, learning_rate=0.0001 |
| lstm | fold4 | 36 | 121.8 | time | 0.2350 | dropout=0.4577, hidden=32, layers=1, learning_rate=0.0001 |
| lstm | holdout | 18 | 122.8 | time | 0.2319 | dropout=0.216, hidden=49, layers=1, learning_rate=0.0004 |
| rule_baseline | fold1 | 1 | 0.5 | no_space | 0.2236 | none |
| rule_baseline | fold2 | 1 | 1.3 | no_space | 0.2158 | none |
| rule_baseline | fold3 | 1 | 1.1 | no_space | 0.2183 | none |
| rule_baseline | fold4 | 1 | 4.2 | no_space | 0.2386 | none |
| rule_baseline | holdout | 1 | 9.5 | no_space | 0.2330 | none |
| xgb | fold1 | 50 | 0.5 | trials | 0.2189 | learning_rate=0.0156, max_depth=2, n_estimators=103, scale_pos_weight=0.8349, subsample=0.9069 |
| xgb | fold2 | 50 | 0.6 | trials | 0.2139 | learning_rate=0.0101, max_depth=4, n_estimators=103, scale_pos_weight=0.7722, subsample=0.7865 |
| xgb | fold3 | 50 | 0.7 | trials | 0.2167 | learning_rate=0.0134, max_depth=4, n_estimators=203, scale_pos_weight=0.9775, subsample=0.6803 |
| xgb | fold4 | 50 | 1.1 | trials | 0.2365 | learning_rate=0.02, max_depth=2, n_estimators=102, scale_pos_weight=1.2566, subsample=0.9012 |
| xgb | holdout | 50 | 1.2 | trials | 0.2331 | learning_rate=0.011, max_depth=2, n_estimators=308, scale_pos_weight=1.0158, subsample=0.6198 |
