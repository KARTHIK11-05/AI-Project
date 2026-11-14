# Bake-off timing

Measured on fold1 with at most 500 test events, every model untuned. The full run predicts 12680 validation and test events over 4 folds and fits on 31307 events (each fold fits twice).

| Model | Fit (s) | Predict (s) | Total (s) | Events predicted | Seconds per event | Untuned full run (h) | Tuning, at most (h) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| arima | 0.0 | 138.6 | 139.1 | 1205 | 0.1151 | 0.41 | 6.34 |
| ets | 0.0 | 5.4 | 5.9 | 1205 | 0.0045 | 0.02 | 0.31 |
| garch | 0.0 | 11.2 | 11.6 | 1205 | 0.0093 | 0.03 | 0.65 |
| lstm | 22.9 | 24.3 | 47.6 | 1205 | 0.0202 | 0.12 | 2.41 |
| rule_baseline | 0.0 | 61.3 | 61.9 | 1205 | 0.0509 | 0.18 | 0.07 |
| xgb | 1.3 | 0.2 | 1.8 | 1205 | 0.0002 | 0.00 | 0.07 |

- Tuning gives every model 50 trials or 2 hours per fold, whichever ends first; one trial is one fit on the fit rows and one prediction of the validation slice. A model with nothing to tune is evaluated once.
- Seconds per event is prediction time over validation and test events; fit time is scaled by the number of training events.
