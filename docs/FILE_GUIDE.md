# File Guide

What each file in this repository does, in short simple words.

**Status** is either **Exists** (the file is in the repository now) or **Planned** (it will be created by the task shown in `tasks/todo.md`). Any task that adds, renames or removes a file updates this guide in the same commit.

Last updated: 2026-11-13 (Phase 1, sub-phase 1C).

## Documents and plan

| File | What it does | Status |
| --- | --- | --- |
| `docs/PRD v2 — Multi-Agent AI Trading & Investment System.md` | Says what the system must do, the rules it must never break, the phases and the decision log. | Exists |
| `docs/TRD v2 — Multi-Agent AI Trading & Investment System.md` | Says how the system is built: modules, contracts, data tables and the tests behind each gate. | Exists |
| `docs/FILE_GUIDE.md` | This file. A plain map of the repository. | Exists |
| `tasks/plan.md` | The build plan: decisions, working rules, build order, test strategy and risks. | Exists |
| `tasks/todo.md` | The task list. Every task with its tests, and a checklist for each checkpoint and gate. | Exists |
| `CLAUDE.md` | The rule book read at the start of every coding session: module names, public functions and rules that must not be reversed. | Exists |

## Project setup

| File | What it does | Status |
| --- | --- | --- |
| `requirements.txt` | The exact version of every Python library the project uses. | Exists |
| `pyproject.toml` | Settings for the test runner, including the test markers. | Exists |
| `.gitignore` | Tells git which files to leave out, such as the price data and the database. | Exists |
| `<folder>/__init__.py` | Marks a folder as a Python package and says in one line what it holds. | Exists |
| `.venv/` | The local Python 3.11 environment built from `requirements.txt`. Not kept in git. | Exists |
| `config.py` | Holds every number and setting in one place and refuses to load if one is missing or wrong. | Exists |

## `core/` — rules shared by everything

| File | What it does | Status |
| --- | --- | --- |
| `core/trade_rule.py` | The one place that defines a trade: entry, stop, target, timeout and costs. Labels, backtests and the live monitor all use it. | Exists |
| `core/state.py` | Reads and writes the SQLite database that holds all live state. | Exists |
| `core/calendar.py` | Knows NSE trading days and market hours. | Exists |

## `data/` — prices in, checked and stored

| File | What it does | Status |
| --- | --- | --- |
| `data/build_universe.py` | Builds the list of all NSE and BSE companies to track (`python -m data.build_universe`). | Exists |
| `data/universe.csv` | The company list itself, one row per company, with the date it was built. | Exists |
| `data/downloader.py` | Downloads daily prices from Yahoo and saves one file per stock (`python -m data.downloader`); `--top-up` adds just the latest days, and downloads a stock in full again if Yahoo has re-adjusted its history (D86). | Exists |
| `data/db.py` | The only way to read prices. Blocks any read of data from after the date being simulated. | Exists |
| `data/quality_checker.py` | Runs five checks on each stock's data. Skips the part before a stock's last bad day, and sets aside stocks with too little clean data left (`python -m data.quality_checker`). | Exists |
| `data/fundamentals.py` | Fetches company figures such as debt and P/E from Yahoo once a day and stores them with the date fetched. Also notes whether the company is a bank, NBFC or insurer. Used in live scans only. | Exists |
| `data/news_trial/` | The live news run's own database and its log of every cycle (D71). Not kept in git. | Exists |
| `data/snapshot.py` | Freezes a copy of the price files for research and checks it has not changed (`python -m data.snapshot freeze --decision D81`, `verify`). Research and the tests that re-run its results read the copy, so the weekly refresh cannot change them (D81). | Exists |
| `data/lake_research/` | The frozen research copy: prices up to 2026-11-25, `universe.csv`, its own quality results (`quality.sqlite`, `data_quality.txt`) and `MANIFEST.json` with the digest (D81). Not kept in git. | Exists |
| `data/archive/` | Files kept from before the D81 rebuild: the 13 November event table and the tuning files before the rebind. Not kept in git. | Exists |
| `data/lake/` | The stored price files, one per stock plus NIFTY 50 (4,340 files, about 420 MB on 2026-11-13). Not kept in git. | Exists |

## `features/` — turning prices into signals

| File | What it does | Status |
| --- | --- | --- |
| `features/__init__.py` | Lists every feature function, so the lookahead test checks each one. | Exists |
| `features/price_action.py` | Finds swing highs and lows, support and resistance zones, candle patterns and the trend. Each is dated on the day it becomes known. | Exists |
| `features/smc_features.py` | Finds fair value gaps, order blocks, liquidity sweeps and structure breaks. Used only to confirm a setup. | Exists |
| `features/ml_features.py` | Calculates the 60 indicators (RSI, MACD, ATR and others) the models learn from, and the 20 daily measures the LSTM reads. | Exists |
| `features/funnel.py` | Screening stages 1 to 4: liquidity, trend, relative strength and volume. Says which stage a stock failed and why. | Exists |
| `features/events.py` | Builds the table of every past setup with its features and whether it won or lost, and saves it with a fingerprint (hash). | Exists |

## `models/` — the prediction models

| File | What it does | Status |
| --- | --- | --- |
| `models/base.py` | The shape every model must have, so any model can be swapped in. | Exists |
| `models/sentiment_model.py` | Loads FinBERT from the local cache and turns a headline into a score from -1 (negative) to +1 (positive). Used only by the sentiment agent. | Exists |
| `models/feature_importance.py` | The feature study's model: fits a regressor and measures how much worse it gets when a feature is shuffled (D91). Nothing else uses it. | Exists |
| `models/volatility.py` | Fits the GARCH volatility forecast, used as a feature and by the GARCH model. | Exists |
| `models/path_sim.py` | Simulates 2,000 possible 60-day price paths per setup and counts how many reach the target before the stop; also holds what the ARIMA, ETS and GARCH models share. | Exists |
| `models/contenders/rule_baseline.py` | The simple rule-based model that sets the floor every other model must beat. | Exists |
| `models/contenders/xgb.py` | The XGBoost model: learns from the 60 features of each setup; can leave out the GARCH feature to measure what it adds. | Exists |
| `models/contenders/garch.py` | The GARCH model: assumes no trend, only the stock's own volatility, as a benchmark. | Exists |
| `models/contenders/arima.py` | The ARIMA model: forecasts each stock's trend from its last 500 days of returns and simulates paths with that trend. | Exists |
| `models/contenders/ets.py` | The Exponential Smoothing model: smooths each stock's last 500 days of prices into a trend (plain or flattening) and simulates paths from its own forecast spread. | Exists |
| `models/contenders/lstm.py` | The LSTM neural network model: one network for all stocks that reads the last 60 days of 20 daily measures before each setup; three copies are averaged. | Exists |
| `models/calibration.py` | Adjusts model scores so that "70%" really means about 70%. Every step of the adjustment rests on at least 100 past events. | Exists |
| `models/registry/__init__.py` | Lists the models that can compete, saves and loads each one by name and version, and reads and writes `champion.json`. | Exists |
| `models/registry/xgb/` | The trained XGBoost models: `v1` (the first interim champion) and `v2` (the champion now), each with its model, calibration, SMC adjustment and analog pool. In git since D95 so a clone runs the same champion. | Exists |
| `models/registry/frozen_params.json` | Every model's tuned settings per period, frozen before the holdout is touched. | Exists |
| `models/registry/` | Saved models (kept out of git, except `xgb/` since D95), plus `champion.json`, which names the model currently in use. | Folder exists; `champion.json` exists (xgb v1, accepted by the mentor; D46), complete since Phase 3 (D47-D49) |

## `research/` — testing models fairly

| File | What it does | Status |
| --- | --- | --- |
| `research/harness.py` | The backtest engine: splits history into train and test periods, simulates trades and measures results. | Exists |
| `research/baseline.py` | Builds the full table of past setups (leaving out the most recent ones whose outcome cannot be known yet), writes `reports/event_counts.md`, and runs the simple rule model through the backtest, writing `reports/baseline.md`. | Exists |
| `research/report.py` | Writes the backtest, event-count, timing, tuning and bake-off reports. | Exists |
| `research/bakeoff.py` | Runs every model through the same backtest on the same events, times them, and saves every prediction to `reports/bakeoff_results.parquet`. | Exists |
| `research/tuning.py` | Gives every model the same tuning budget (50 tries or 2 hours) and tunes it only on the validation part of the training years. | Exists |
| `research/native_metrics.py` | Measures how well ARIMA, ETS and GARCH forecast prices and volatility, against simple yardsticks, and runs XGBoost with and without the GARCH feature. | Exists |
| `research/fold_runs.py` | The overnight run: tunes every model with the same budget, freezes the settings, then scores every model on the four test periods and saves everything the report needs. Also records and calibrates the champion. | Exists |
| `research/selection.py` | The fixed rule that decides which model wins, written before any result existed. | Exists |
| `research/holdout.py` | Makes sure the final test data is scored only once, after the settings are frozen, and logs every run. | Exists |
| `research/paper_report.py` | Compares paper-trading results with the backtest and writes `reports/paper_vs_backtest.md`; until there are 30 closed trades over 3 months it says the sample is too small to judge (D87). | Exists |
| `research/study_pdfs.py` | Turns the bake-off into two PDFs for study, from the saved results: the bake-off report, and the technical metrics (accuracy, precision, recall, confusion matrix, ROC-AUC, Brier, profit factor and more) for 2017-2024 and the holdout (`python -m research.study_pdfs`, D95). | Exists |
| `research/feature_study.py` | The isolated feature influence study: 30 stocks drawn by 2011 size, 2011-2024; which features and families go with 5, 20 and 60-day price moves, as rank correlation and weightage %; fundamentals as a side study (D91). | Exists |

## `decision/` — the scan

| File | What it does | Status |
| --- | --- | --- |
| `decision/smc_confirm.py` | Measures how much an SMC confirmation should raise or lower a score. Today the answer is zero: SMC is shown but does not change the score. | Exists |
| `decision/analogs.py` | Estimates expected return and days to target from the 200 most similar past setups, and sets the champion's pass mark and the two medians behind the time/ROI label. | Exists |
| `decision/gate.py` | The final pass or fail check on a candidate: score above the pass mark, reward at least 3 times the risk, risk at most 5%, target at least 12% above entry. Says which checks failed. | Exists |
| `decision/vetoes.py` | Stage 5: rejects stocks with too much debt (banks, NBFCs and insurers excused), an extreme P/E or a serious recent news event. Missing figures are flagged, never rejected. | Exists |
| `decision/scanner.py` | Runs a full scan and returns up to five candidates, a watchlist, or "wait", and saves the result. Finds today's setups the same way the training data did. Runs one scan at a time and reuses a finished scan for the same day and model. | Exists |

## `agents/` — background workers

| File | What it does | Status |
| --- | --- | --- |
| `agents/news_agent.py` | Collects news on held and watched stocks and raises alerts. Never touches positions. Reads the feeds, links stories to stocks and groups repeats (4.2); runs the cycle that sorts, checks, estimates and saves each story and sends rate-limited alerts that wait for acknowledgement (4.6). | Built (4.2, 4.6) |
| `agents/source_verifier.py` | Decides how far a news item can be trusted, based on who reported it; an official denial lowers it and is logged. | Built (4.3) |
| `agents/event_classifier.py` | Sorts a news item into a category such as leadership change or legal trouble. | Built (4.4) |
| `agents/impact_assessor.py` | Estimates the likely effect of a news event from how stocks moved after similar past news: a direction, a size band and a confidence, with the past events listed. | Built (4.5) |
| `agents/news_eval.py` | Loads the frozen labelled news set and scores the news modules against it (`python -m agents.news_eval`). | Built (4.1) |
| `agents/sentiment.py` | Scores recent headlines with FinBERT and logs each score with its time and model version. Shown on cards only, never part of the score. | Exists |
| `agents/alert_volume.py` | Counts the alerts the news agent sent over the live run, per day and per stock, against the limits, and writes the review (`python -m agents.alert_volume --trial`). | Exists |
| `agents/position_monitor.py` | Records a candidate you take as a paper trade, and checks every open paper trade with the one trade rule, closing it on target, stop or timeout. | Built (5.1) |
| `agents/watchlist_monitor.py` | Watches the watchlist: promotes a stock when its price comes back near the trigger level or a newer scan ranks it Immediate, and drops it when price closes at its stop. Never opens a trade. | Built (5.2) |
| `agents/learning.py` | Logs every closed trade, checks whether recent results have fallen below what the model promised (drift) and queues a retrain when they have; retrains the model on schedule. | Built (5.3, 5.4) |
| `agents/garbage_collector.py` | Clears out old unconfirmed news, repeated copies of a story and scan caches older than 90 days; never deletes trades, alerts or retrain records. | Built (5.5) |
| `agents/maintenance.py` | Runs the weekly price refresh, the daily price top-up after 16:30 (D86), the monthly clean-up and the quarterly retrain after market hours, pausing the monitors while each runs. | Built (5.5) |
| `agents/reasoning.py` | Asks the local LLM to explain a candidate and rejects any text containing an invented number, showing a fixed template instead. | Built (5.6) |

## Dashboard and operations

| File | What it does | Status |
| --- | --- | --- |
| `app.py` | The Streamlit dashboard (`streamlit run app.py`): one page at a time from the sidebar, with the chat box. | Built (5.7) |
| `ui/pages_scan.py` | The Status and Scan pages and the candidate card, with its chart, explanation and Take paper trade button. | Built (5.7) |
| `ui/pages_monitor.py` | The Watchlist (with what changed since your last visit), Positions, Alerts (each to acknowledge) and Learning (drift and retrain history) pages. | Built (5.8) |
| `ui/chat.py` | The chat box: filters candidates by quadrant and answers a question about one candidate or alert from its record, with the number check; it will not compare scans. | Built (5.9) |
| `charts/component.py` | Draws the candle chart with swings, zones and trade lines, and saves pictures of past setups for checking by eye. | Exists |
| `charts/frontend/` | The self-hosted chart library (Lightweight Charts v4.2.0) and its licence. | Exists |
| `ops/system_controller.py` | Starts the whole system, makes sure only one copy runs, and shuts it down cleanly. Only one copy runs (5.10, D82); it starts the dashboard, runs the self-test, runs the four background jobs (positions, watchlist, news, maintenance) and stops them cleanly on Ctrl+C (5.12, D84). | Exists |
| `start_trading.bat` | The desktop shortcut's target: starts the system if it is not already running and opens the trading dashboard in the browser once it is up (D93). | Exists |
| `trading.lock`, `trading.lock.holder.json` | The lock that keeps a second copy of the system from starting, and the note of which process holds it (D82). Created while the system runs. Not kept in git. | Created at run time |
| `ops/selftest.py` | Checks at start-up that everything the system needs is working: settings, prices, the model, calibration, the state database, the news feeds and Ollama. Stops at the first problem and shows it on the Status page (`python -m ops.selftest`, D83). | Exists |
| `ops/stability.py` | Writes the stability log from the record the controller keeps of each start and stop: crashes (a power cut included), two copies running at once, and the run of clean NSE trading days toward the 30 the paper period needs, with each week's alerts and paper trades (`python -m ops.stability`, 5.15, D92). | Exists |
| `ops/selftest_event.json` | One fixed past event (GSFC.NS, 2 January 2017) that the self-test asks the champion model to score, to prove the saved model really works (D83). | Exists |

## Tests, evidence and tracking

| File | What it does | Status |
| --- | --- | --- |
| `tests/conftest.py` | Shared test helpers: fake price data, a fake Yahoo that counts its calls, a file walker for the source-scan tests, hand-built trade paths, the feature lookahead checks and a fake price reader. | Exists |
| `tests/test_*.py` | One test file per module. Each proves that module does what the plan says. | Exists (grows every task) |
| `tests/test_e2e.py` | One run of the whole system with only the internet faked: boot, a real scan on a past date, a paper trade, the days replayed until it closes, the learning-log row, a clean shutdown (5.13). | Exists |
| `tests/test_stability.py` | Checks the stability log: a clean stop, a crash found by the next start, an error, two copies at once; only trading days count, a weekend crash breaks the next one; the controller records each run (5.15, D92). | Exists |
| `tests/test_paper_report.py` | Checks the paper report: 30 trades over 3 months before any verdict, the 95% interval for the sample size, only trades from scans under the champion, the same report every time (5.14). | Exists |
| `tests/test_study_pdfs.py` | Checks the study PDFs: each metric against its definition and scikit-learn, key points taken from the numbers, long tables split across pages, the same bytes every time (D95). | Exists |
| `tests/test_feature_study.py` | Checks the feature study: stocks sized by 2011 only, no look past the date or past 2024, the planted feature found first, weightage summing to 100%, fundamentals only after their lag, a deterministic report, no model or state written (D91). | Exists |
| `tests/test_price_top_up.py` | Checks the daily price top-up: it adds only new days, downloads a stock in full when Yahoo re-adjusted its history, and never takes a day's bar before its close settles (D86). | Exists |
| `tests/test_feature_invariance.py` | Checks that no feature uses data from after its own date, on fake data and on 20 real stocks. | Exists |
| `tests/fixtures/` | Small fixed data files used by tests: sample NSE and BSE lists, and `news_labelled.jsonl`, the frozen set of 52 real news events with their labels (4.1, D57). | Exists |
| `tracker/phase_status.json` | Records which phase is open or complete and the evidence for it. Written by code only. | Exists |
| `tracker/__init__.py` | The tracker's rules: what each status change needs, and a check that finds a broken file. | Exists |
| `tracker/__main__.py` | The command that updates the phase tracker (`python -m tracker status`). | Exists |
| `tracker/suite_report.py` | Runs the tests and writes their results as tables (`python -m tracker.suite_report`). | Exists |
| `reports/` | Saved evidence produced by code: data quality, backtests, the bake-off, calibration and more. Never edited by hand. | Exists |
| `reports/research_snapshot.md` | The research snapshot's date, file count, digest and quality counts (D81). | Exists |
| `reports/stability_log.md` | Each controller run and how it ended, crashes and lock violations, clean NSE trading days and the longest streak against the 30-day target, each week's alerts and paper trades, and the heartbeats now (5.15, D92). | Generated |
| `reports/paper_vs_backtest.md` | Paper trades so far against the out-of-sample backtest win rate, with the verdict or the statement that the sample is too small (5.14, D87). | Exists |
| `reports/feature_study.md` | The feature influence study: the stocks, why these features, weightage by family and feature per tier and horizon, rank correlations, the fundamentals side study (D91). | Exists |
| `reports/feature_study.png` | The study's weightage by family as bars, one panel per horizon. | Exists |
| `reports/bakeoff_report.pdf` | The bake-off report as a PDF, marked as interim progress until the final training (D95). | Generated |
| `reports/bakeoff_metrics.md`, `reports/bakeoff_metrics.pdf` | The bake-off's technical metrics: accuracy, precision, recall, F1, MCC, confusion matrix, ROC-AUC, PR-AUC, Brier, log loss, profit factor, payoff and Sharpe per trade, for 2017-2024 and the holdout (D95). | Generated |
| `reports/feature_study.pdf` | A two-page summary of the study in plain words for readers outside the project: headline, chart, key findings, what it means for the federated training, how far to trust it, how it was done (D91). | Exists |
| `reports/feature_study_ic.parquet` | Every rank correlation the study measured, per group, horizon and feature. | Exists |
| `reports/feature_study_weights.parquet` | Every weightage the study measured, per feature and per family. | Exists |
| `data/quality_live.txt` | The running system's latest quality report, after each weekly refresh and daily top-up; not committed (D86). | Generated |
| `data/feature_study/fundamentals.json` | The annual statements the feature study fetched once from Yahoo, with the fetch date, so the report can be rebuilt (D91). | Exists |
| `reports/data_quality.txt` | The quality gate's result: counts, and one line per quarantined, trimmed or missing stock. | Exists |
| `reports/charts/` | Pictures of sample past setups, drawn by `charts/component.py` for the check by eye. | Exists |
| `reports/harness_review.md` | The separate review of the backtest code for lookahead and off-by-one errors: what was checked, what was found and the test added for each finding. | Exists |
| `reports/bakeoff_results.parquet` | Every model's probability for every scored setup, with whether it was taken and its result. | Exists |
| `reports/tuning_results.json` | The full record of every tuning trial, also used to resume an interrupted run. | Exists |
| `reports/tuning_log.md` | The tuning summary: tries, time and chosen settings per model and period. | Exists |
| `reports/native_forecasts.parquet` | ARIMA, ETS and GARCH forecasts on the scored setups and what actually happened. | Exists |
| `reports/ablation_results.parquet` | XGBoost with and without the GARCH feature, on the same setups. | Exists |
| `reports/bakeoff.md` | The bake-off report for the mentor: every model on every period, probability quality, forecasting accuracy, run times, the holdout and the recommendation. | Exists |
| `reports/holdout_results.parquet` | Every model's probabilities on the holdout, scored once. | Exists |
| `reports/holdout_runs.json` | The full record of every holdout run, with fingerprints and frozen settings. | Exists |
| `reports/calibration.md` | How the champion's scores are turned into probabilities, and the check that they match what really happened, on data the adjustment never saw. | Exists |
| `reports/calibration.png` | The same check as a picture: the adjustment, and predicted against real hit rates. | Exists |
| `reports/scan_timing.md` | How long one scan of every stock takes, stage by stage, and what it found. | Exists |
| `reports/smc_delta.md` | Whether SMC confirm or conflict readings changed past hit rates, and so whether SMC moves the score. | Exists |
| `reports/alert_volume_review.md` | The live news run: alerts per day and per stock against the limits, every alert with its review, the hours no cycle ran (D88), and the stories that did not alert; written from `data/news_trial/review.json`. | Generated |
| `reports/news_eval.md` | How well the news modules do on the labelled set: source checking, story type and severity, against the 93% target, with the misses spelled out. | Exists |
| `reports/holdout_run_log.md` | The readable holdout run log: when it ran, on what, with which settings. | Exists |
| `reports/test_results.md` | The latest full test run in tables: totals, per phase, gate tests, per file, and anything that did not pass. | Exists |
| `reports/bakeoff_timing.md` | How long each model takes on a small sample, and the projected time of the full bake-off (Checkpoint 2B). | Exists |
| `reports/event_counts.md` | How many past setups there are per test period and per year, with the fingerprint of the table they came from. | Exists |
| `reports/baseline.md` | The simple rule model's backtest: overall and one table per market period. The floor every other model must beat. | Exists |
