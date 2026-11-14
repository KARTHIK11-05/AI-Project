# Harness review (Task 1.23)

A separate pass over `core/trade_rule.py`, `data/db.py`, `features/events.py` and
`research/harness.py` (with `models/contenders/rule_baseline.py`), looking only for
lookahead, leakage and off-by-one errors. Done on 2026-11-14 at commit 86441cb, after the
baseline run. Each finding was turned into a failing test before it was fixed. After this
review the harness is frozen: a change to it reopens Phase 1.

## What was checked

| Area | Checked | Result |
| --- | --- | --- |
| Trade rule | ATR uses bars up to the signal only; entry is the next open; the entry day is trading day 1 and day 60 is the last held day; timeout and stop exits at the next open; target before stop on the same day; gap fills at the open; `open` while the next price is unknown; costs on both sides | Correct |
| Replay | `iter_replay` truncates the data day by day and stops at the first non-open result | Correct; 100 real events agree three ways (Task 1.22) |
| Price reader | `end > asof` raises before any file access; `simulated_asof` caps the as-of inside the harness, nested blocks keep the earlier date and it is lifted on errors | Correct |
| Quality gate effects | Quarantine and trimming are decided on the full history (D24) | Known limit, see finding 4 |
| Event table | Trigger and features are point-in-time (lookahead suite, 20 real tickers); cool-off counted from the last kept event and started by unresolved events; regime from the signal date; labels from `simulate_trade` | Correct; finding 2 on dtypes |
| Folds | Purge of exactly 60 trading days plus the exit check; validation slice purged the same way; windows half-open; folds expand | Correct; finding 1 on the holdout end |
| Simulation | First fit as of the day before the validation slice and second as of the day before the test; fit rows all exit before that date; predictions one date at a time under the cap; trade columns hidden from `predict_proba`; threshold from validation rows only | Correct |
| Settlement | Trades re-run through `simulate_trade` on prices up to the table's last exit | Correct; outcome only, never shown to the model |
| Metrics | Win = R above zero; bootstrap by calendar month with a fixed seed; equity curve slots held through the exit date | Correct |
| Rule baseline | Reads prices up to the signal date only; fired on 200 of 200 sampled real events, so the flags agree with the event table | Correct |

## Findings

| # | Finding | Severity | Test added | Status |
| --- | --- | --- | --- | --- |
| 1 | **Holdout right-censoring.** The holdout had no end, and the event table keeps only resolved trades. A holdout signal in the last 61 trading days of data is kept if it resolved quickly (mostly targets hit or stops hit early) and dropped if not, which biases the holdout. | High for the holdout; none for folds 1-4 | `test_holdout_ends_when_its_last_outcome_is_known` (`tests/test_harness_split.py`) | Fixed: the holdout ends `LABEL_WINDOW_DAYS` + 1 trading days before the calendar's last day (now 2026-08-17), so every scored signal has its whole label window. The event table must be built to the same date as the calendar. |
| 2 | **Trade columns could become text.** A ticker whose only events were still open produced R, risk and return columns of `None` (object dtype). Combining tickers relied on pandas ignoring all-empty entries, which pandas has deprecated; a later pandas would make those columns object and change the event-table hash. | Medium (silent hash change on upgrade) | `test_open_only_ticker_keeps_numeric_dtypes` (`tests/test_events.py`) | Fixed: the columns are always float, and empty frames are not combined. A build of 150 sampled tickers plus two young ones gives the same 496 rows and hash before and after, so the saved table (d11b253fc7823325) stands. |
| 3 | **Fold 4 outcomes use early-2025 prices.** A fold 4 test trade signalled in late 2024 can exit as late as March 2025, inside the holdout period. Fold results guide tuning in Phase 2, so the price path of early 2025 reaches tuning decisions through those outcomes. No holdout event or label is used. | Low | `test_holdout_scoring_starts_after_the_last_fold4_outcome` (`tests/test_harness_split.py`), `test_holdout_fits_before_holdout_start_and_scores_from_score_start` (`tests/test_harness_sim.py`) | **Fixed (D28), owner chose (b):** the holdout trains as of 2025-01-01 as before but scores only from 2025-03-27 (`Fold.score_start`). On the saved table 47 fold 4 trades exit in 2025, the last on 2025-02-06; 92 of 1,438 holdout setups fall before the scoring start and are never scored. |
| 4 | **Quarantine and trimming look at the whole history.** A ticker with a bad print in 2020 is used only from 2020, and one that stopped trading is quarantined, decided with data from after the dates being tested. This removes events; it adds no information to features or labels. | Low; part of the survivorship limit | None (no code change) | Known limit (D24), covered by the survivorship note printed on every report. |

## After the review

- `pytest -m "not network"` must stay green, and the trade-rule agreement test must pass on the saved event table.
- The harness (`research/harness.py`), the trade rule and the event-table build are frozen for Phase 2. All four findings are settled: 1-3 fixed, 4 a known limit.
