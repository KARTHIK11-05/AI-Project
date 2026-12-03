# Implementation Plan: Multi-Agent AI Trading & Investment System

Source documents: `docs/PRD v2 — ...md` and `docs/TRD v2 — ...md` (as updated 12 Nov 2026, through decision D17).
Task list: `tasks/todo.md` (82 tasks, 17 sub-phases, 6 gates).

## Overview

A clean rebuild of an on-demand NSE/BSE swing-trade screener. Daily OHLCV goes into a Parquet lake, point-in-time features feed a four-stage funnel, a frozen backtest harness ranks six model contenders (milestone M1), and the winning model fills a pluggable scoring slot used by the scanner, the dashboard, the monitors and the learning loop. The system never places an order.

This plan re-slices the PRD's six phases into 17 smaller sub-phases. Every task is written test-first, every sub-phase ends in a test checkpoint, and every PRD phase ends in a gate that must be fully green before the next phase starts.

## Decisions this plan is built on

Confirmed with the owner on 12 Nov 2026:

| # | Decision | Effect on the plan |
| --- | --- | --- |
| P1 | All six phases are planned at full task detail. | Phases 3-5 are written against the `SetupModel` interface, so they hold whichever model wins. |
| P2 | No v1 assets are available. Everything is rebuilt. | Phase 0 builds the universe and downloads all prices from 2011. Phase 4 builds a new labelled news set. There is no `archive/v1/`, no v1 XGBoost reference number and no v1 93% news benchmark. |
| P3 | TRD defaults are final. | Close-based stop, `HOLDOUT_START = 2025-01-01`, `COST_PER_SIDE_PCT = 0.20%`. The "(confirm)" markers come out of the TRD (Task 0.3). |
| P4 | Capital allocator removed (D17); `VETO_DE = 200` with banks, NBFCs and insurers exempt (D16). | No sizing module or sizing on cards. Stage 5 needs a sector lookup for the exemption. |

Defaults I chose where the documents were silent (change any of them before the task that uses it):

- The repository root is `C:\AI-Project` (the TRD calls it `trading-system-v2/`; outside the docs the project is not versioned, D94).
- The mentor reviewed the bake-off report and accepted XGBoost as the champion (D46, 17 Nov 2026). The plan no longer waits on the mentor.
- **The bake-off chose the model; final training comes last (D50).** The owner will train the final champion with federated learning and is designing it now. Phases 3-5 go ahead on the interim `xgb` v1. The final training is a reserved slot at the end of this plan, with no tasks until the owner hands over the design.
- `events.py` is built in Phase 1, not Phase 2, because the rule baseline cannot run through the harness without an event table. Phase 2 does the full build from 2011.
- `models/base.py` (the `SetupModel` interface) is also built in Phase 1, because `run_backtest` takes it as an argument.
- Fundamentals snapshots move from Phase 4 to Phase 3, because the Stage 5 veto needs them. Sentiment stays in Phase 4.

## Working rules

Set by the owner on 12 Nov 2026. They apply to every session.

1. **Stop and report after every sub-phase.** When a sub-phase checkpoint or a phase gate is fully green, work stops. The report says what was built, the test results, the commits made, anything that differs from the plan, and what the next sub-phase is. The next sub-phase starts only when the owner says so.
2. **Commit in reasonable chunks.** One commit per task as a rule, with a message that says what changed and why. Tests and the code they cover go in the same commit. Generated data (the lake, `events.parquet`, `state.sqlite`) is never committed.
3. **Any change to the project is written into the docs in the same session.** A changed interface, parameter, threshold, module name or flow updates the TRD, adds a decision-log row to the PRD, and updates `CLAUDE.md` and this plan if they are affected.
4. **`docs/FILE_GUIDE.md` says what every file does, in short simple words.** A task that adds, renames or removes a file updates the guide in the same commit.

## Architecture decisions

- **Point-in-time is enforced in one place.** `data/db.get_ohlcv` is the only read path and raises `LookaheadError` when `end > asof`. Features, models and the harness all read through it.
- **One universal lookahead test.** Every feature module must pass *truncation invariance*: the value at date t computed from data ending at t equals the value at t computed from the full series. This catches the swing-confirmation leak and most others. Two shapes of feature function exist (D25): frame functions return one row per date, and their rows up to t must not change when later data is removed; list functions (swings, zones, gaps) take an `asof` date that filters the full-series result, which must equal the result on data ending at t. Exact feature definitions are in TRD section 7.1.
- **Funnel stages are measured, then judged (D26).** `features/funnel.py` computes each stage's numbers per date, then applies the thresholds from config, so every rejection carries its stage and reason and boundary tests hit thresholds exactly. Exact rules are in TRD section 7.2. The event trigger is `price_action.support_bounce` (TRD section 7.3), so it sits with the other price-action features and in the lookahead suite.
- **Folds are counted in trading days (D27).** `research/harness.py` builds the four folds and the holdout from `config.REGIMES` and the benchmark's calendar. The purge drops the last 60 trading days before each test start and any row whose exit falls in the test; the validation slice, the last 20% of the training window, is purged the same way. Exact rules are in TRD section 8.1. Each fold fits, picks its threshold on the validation slice, refits and scores the test one date at a time inside `data.db.simulated_asof`, which refuses any read past the simulated date even when a model passes its own as-of (TRD section 8.2). The holdout ends 61 trading days before the last data date, so it scores only resolved signals (Task 1.23 review), and it scores only from 2025-03-27, after the last possible fold 4 exit, while still training as of 2025-01-01 (D28, owner's choice (b) on review finding 3). Metrics count a win as R above zero and bootstrap whole calendar months (TRD section 8.3); drawdown comes from a separate 1%-risk, 10-slot equity curve that never affects the per-trade numbers.
- **The trade rule is replayable.** `simulate_trade` returns outcome `open` when the data ends before the trade resolves. The label generator, the harness and the live position monitor call the same function on more or less data, which is what makes the three-way agreement test possible.
- **The saved event table stops at the last resolvable date (D30).** Signals in the last 61 trading days are left out of `events.parquet`, because only their quick outcomes could be known; `reports/event_counts.md` records each build's hash and counts.
- **One simulator for the classical models (D35).** ARIMA, ETS and GARCH only supply a daily mean and volatility; `models/path_sim.py` turns them into P(target before stop) with the trade rule's barriers on closes. A contender that cannot fit an event falls back to the training hit rate. The three share one base class, `PathContender` (D36); ARIMA's volatility is GARCH on its residuals; ETS uses its own forecast variance, stepped day by day (D37).
- **The LSTM's inputs are features too (D38).** Its 20 daily inputs come from `features/ml_features.sequence_features`, so the lookahead suite covers them; normalisation is fitted on training windows only.
- **Contender settings live in config (D34).** Each contender's default hyperparameters and search ranges are config parameters, validated on import; XGBoost's are `XGB_DEFAULTS` and `XGB_SEARCH`.
- **Equal tuning, one contract (D32).** `research/tuning.py` tunes every contender for 50 trials or 2 hours on the validation slice, minimising the Brier score; every registered contender passes `tests/test_contender_contract.py`, which runs over the registry list.
- **Native metrics use the contenders' own forecasts (D40).** MAE against a random walk and QLIKE against realised variance are computed from the same `path` that produces each classical model's probability, at 1 and 20 days, out of sample.
- **Calibration rests on enough events (D47).** `python -m research.fold_runs calibrate` fits the isotonic map on the champion's fold 1-4 predictions with at least 100 events under every step, saves it beside the model and checks it on folds calibrated from earlier folds and on the holdout (`reports/calibration.md`, `.png`).
- **SMC earns its place from data (D48).** `python -m decision.smc_confirm` measures each status's hit rate against neutral on the out-of-sample events; a difference whose interval includes zero moves nothing. It is display-only today.
- **Analogs and the champion's last fields (D49).** `python -m decision.analogs` saves the out-of-sample analog pool beside the model and writes the threshold (on `p_adj`) and quadrant medians into `champion.json`.
- **The gate names what failed (D51).** `decision.gate.check_gate` is pure, passes on equality (float rounding included) and returns the failed checks, so Wait can count rejections per condition.
- **Stage 5 is fixed (D52).** Fundamentals are fetched once per day and stored; Yahoo's industry decides the bank/NBFC/insurer exemption; missing figures are flagged, never vetoed; the event veto reads confirmed high or critical news from `news_events`.
- **A live scan sees events as training did (D53).** `scan()` reuses the event table's selection rule and features, runs Stage 5 before the model, plans levels from the scan-date close and saves scans, candidates and watchlist names.
- **One scan at a time, finished scans reused (D54).** A repeat for the same date and champion version is rebuilt from `scans`; a second scan while one runs is refused; a failed scan stores nothing.
- **Scan time is measured (D55).** A full-universe scan took 2.2 minutes (`reports/scan_timing.md`); 50 replayed past dates each gave at most five Immediate candidates or Wait.
- **Calibration's 5-point check moves to the final training (D56).** Owner decision at Gate 3: the one bucket 8.2 points off on the interim champion is recorded, and the check must pass on the final model.
- **Test results are a saved report (D45).** `python -m tracker.suite_report` runs the tests and writes `reports/test_results.md` (totals, per phase, gate tests, per file, failures); gates attach it as evidence.
- **The report and the champion come from saved files (D44).** `python -m research.fold_runs report` rebuilds `reports/bakeoff.md` without refitting, with the selection rule's own recommendation; `python -m research.fold_runs champion` refits the winner on 2011-2024 with its frozen settings and writes `champion.json`.
- **The holdout is locked in code (D43).** `python -m research.holdout` runs only after tuning is frozen and only once; a repeat needs a decision-log id, and every run is logged with its hashes and parameters.
- **One command runs the bake-off (D42).** `python -m research.fold_runs` tunes every model on every fold (holdout fold included, validation slices only), freezes the parameters in the registry, then scores folds 1-4 and saves the results, native forecasts and ablation; tuning is checkpointed so a stopped run resumes.
- **The selection rule is code, committed first (D41).** `research/selection.select_champion` applies the PRD section 4 rule to the results rows; it was committed before the fold runs, and the report cites that commit.
- **One sample per fold for every model (D31).** `research/bakeoff.py` samples each fold's test events once (at most 5,000, by month, fixed seed) and runs every model through the same `run_backtest` call; unsampled test rows still train later folds. Results carry the table, config and harness hashes.
- **Models are reached by name (D29).** `models/registry` lists the contenders, saves immutable versions and validates `champion.json`; everything after the bake-off loads the champion through `load_champion` and never imports a contender. Exact rules are in TRD section 5.3.
- **Model libraries stay inside `models/`.** This includes the GARCH volatility feature: the fit lives in `models/volatility.py` and is passed into the feature builder as a function (see Open question 2).
- **All network access sits behind injectable functions.** Yahoo, news feeds and Ollama are replaced by fakes in tests. The fast suite never touches the network.
- **Reports are deterministic.** No timestamps or unordered iteration in report bodies; seeds come from `config.py`. Every report prints the survivorship note, the event-table hash and the config hash.

## Dependency graph

```
config.py ── CLAUDE.md
   │
   ├── core/calendar.py
   ├── core/state.py (SQLite) ── tracker/phase_status.json
   │
   └── data: build_universe → downloader → db.get_ohlcv (asof guard) → quality_checker
                                              │
              core/trade_rule.py ◄────────────┤
                     │                        │
                     │      features: price_action → smc_features
                     │                ml_features (+ GARCH vol via models/volatility)
                     │                funnel (stages 1-4)
                     │                        │
                     └──────► features/events.py (event table + labels + hash)
                                              │
              models/base.py (SetupModel) ────┤
                                              ▼
                              research/harness.py ── research/report.py
                                              │      research/baseline.py (Phase 1 floor)
                                              │
                    models/contenders/* ── research/bakeoff.py ── models/registry
                                              │
                    models/calibration.py ── champion.json
                                              │
              decision/analogs.py ── decision/scanner.py (stages 5-6, gate, cap, wait)
                                         ▲            │
                agents/news_* ───────────┘            ▼
                (event veto, alerts)        agents/position_monitor, watchlist_monitor
                agents/sentiment (FinBERT via models/sentiment_model; cards only)
                agents/alert_volume (live run review, D71)
                                            agents/learning (log, drift, retrain) ──► bakeoff
                                            agents/reasoning (Ollama + number check)
                                                      │
                                    app.py (Streamlit) ── ops/system_controller.py
```

Build order follows this graph top to bottom. The two riskiest modules, the trade rule and the harness, come as early as their dependencies allow.

## Test strategy

Framework: `pytest`, configured in `pyproject.toml`. Tests live in `tests/`, one file per module, named `test_<module>.py`.

| Marker | Meaning | Runs in |
| --- | --- | --- |
| (none) | Small: pure logic on synthetic OHLCV, no I/O | Every task |
| `integration` | Uses a temporary lake or temporary SQLite file | Every task |
| `slow` | Minutes: clean install, model fits, full-lake runs | Sub-phase checkpoints and gates |
| `network` | Live Yahoo, news feeds or Ollama | Gates only, opt-in |
| `gate` | The named tests from TRD section 15 | Gates |
| `phase0` ... `phase5` | Which PRD phase the test belongs to | Checkpoints and gates |

Commands:

- Per task (fast loop): `pytest tests/test_<module>.py`
- Before every commit: `pytest -m "not slow and not network"`
- Sub-phase checkpoint: `pytest -m "not network"`
- Phase gate: `pytest -m "phaseN and gate"`, then `pytest` (everything), then the saved reports listed in the gate

Rules for every task:

1. Write the tests named in the task first and watch them fail for the right reason.
2. Write the minimum code to pass, then refactor with the tests green.
3. Prefer real code over mocks: a real temporary SQLite file, a real temporary Parquet lake, real `simulate_trade`. Fakes are used only at the network boundary.
4. No test is skipped, deleted or weakened to reach green. A later phase that breaks an earlier phase's test reopens that phase (PRD section 7).

Shared fixtures (built in Task 0.1 and 1.1, in `tests/conftest.py`): a seeded synthetic OHLCV generator, hand-built price paths for each trade-rule case, a temporary lake, a temporary state database and a fake Yahoo download function that counts its calls.

## Phase map

| PRD phase | Sub-phase | Tasks | Ends with |
| --- | --- | --- | --- |
| 0 Foundation | 0A Skeleton and contracts | 0.1-0.6 | Checkpoint 0A |
|  | 0B Data lake | 0.7-0.11 | **Gate 0** |
| 1 Features, trade rule, funnel, harness | 1A Trade rule | 1.1-1.4 | Checkpoint 1A |
|  | 1B Features | 1.5-1.11 | Checkpoint 1B |
|  | 1C Funnel and event table | 1.12-1.14 | Checkpoint 1C |
|  | 1D Harness and baseline | 1.15-1.23 | **Gate 1** |
| 2 Model bake-off (M1) | 2A Model slot and bake-off runner | 2.1-2.4 | Checkpoint 2A |
|  | 2B Contenders | 2.5-2.9 | Checkpoint 2B |
|  | 2C Evaluation and champion | 2.10-2.14 | **Gate 2 (M1)** |
| 3 Decision engine and scanner | 3A Champion artefacts | 3.1-3.3 | Checkpoint 3A |
|  | 3B Scanner | 3.4-3.8 | **Gate 3** |
| 4 Event risk and live overlays | 4A News pipeline | 4.1-4.6 | Checkpoint 4A |
|  | 4B Scanner link, sentiment, evaluation | 4.7-4.10 | **Gate 4** |
| 5 Operations, dashboard, paper gate | 5A Monitors and learning loop | 5.1-5.5 | Checkpoint 5A |
|  | 5B Reasoning and dashboard | 5.6-5.9 | Checkpoint 5B |
|  | 5C Controller | 5.10-5.13 | Checkpoint 5C |
|  | 5D Paper report | 5.14 | **Gate 5** |
|  | 5E Paper-trading period: dropped (D93); the stability log's code was built (D92) | 5.15-5.16 (dropped) | none |
| Final training (reserved, D50) | Federated learning, designed by the owner | none yet | Set when the design is handed over |

Every gate also carries the PRD section 12 item: PRD, TRD and flow diagram match the code as built, and `tracker/phase_status.json` is updated by code with the evidence linked.

## Parallel work

Most of the plan is a chain, but these groups are independent once their inputs exist:

- 1B feature modules (1.5-1.10) can be built in any order after 0B.
- 2B contenders (2.5-2.9) are independent of each other after 2A; all are checked by the same contract tests.
- 4A news modules can start any time after Phase 0, because they depend only on `core/state.py`. They are scheduled in Phase 4 to keep one phase open at a time.
- 5B dashboard pages can be built alongside 5A monitors.

## Risks and mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Lookahead in features or harness invalidates every later result. | High | As-of guard in `get_ohlcv`; truncation-invariance test on every feature module (1.11); injection test (1.16); separate review pass (1.23). |
| Full Yahoo download of about 5,000 tickers from 2011 is rate-limited or fails part-way. | High | Downloader is resumable and idempotent (0.8); the run is its own task (0.11) with a retry list; failures go to quarantine, not into the lake. |
| The rebuilt universe will not have exactly 5,366 rows. | Low | The count and build date are recorded in the quality report; the documents are updated to the real figure (Open question 1). |
| The harness is frozen after Phase 1 but a flaw appears in Phase 2. | High | Phase 1 is reopened per PRD section 7; all bake-off runs are repeated. Results Parquet carries the harness and config hashes so stale results are detectable. |
| Classical models and the LSTM are too slow per fold. | Medium | Capped 5,000-event sample per fold with a fixed seed (2.3); runtime measured on fold 1 before the full run (2.11). |
| Windows signal handling: `SIGTERM` is not delivered the way it is on Linux. | Medium | Shutdown is driven by `system_status = SHUTDOWN` in SQLite; `SIGINT`/`SIGBREAK` handlers only set that status (5.12). Tests use the status path. |
| No labelled news set exists (v1 set is gone). | Medium | Task 4.1 built a new set of 52 events, labelled before any classifier code was written, so the set cannot be fitted to the classifier. At the owner's request Claude labelled it under fixed rules written first (TRD 11.1, D57); the set is frozen by a content hash, and Task 4.4 tests that the classifier holds no text taken from it. |
| One news event is reported in different words, so its stories are not grouped and its sources are undercounted (D58). | Low | Grouping errs towards splitting, so a story is never wrongly raised to Confirmed; an exchange filing confirms on its own. The live run (4.10) notes any missed or doubled alert. |
| The analog library is small at first (44 labelled events with prices, 4 to 7 per category), so most estimates are low or medium confidence and the size bands rest on few moves (D63). | Medium | Confidence says so on every alert and the analogs are listed; the system's own events add to the library as they are stored, and the live run (4.10) reads the estimates. |
| A serious story waits behind the alert limits, or a misclassified routine story is rated medium and uses up a ticker's alerts (D65; the first live cycle had one such miss). | Medium | Held-back alerts are never dropped and go out most serious first; every story is stored and the event veto reads it whether alerted or not; the live run (4.10) counts alerts and misses. |
| An official denial is worded in a way `is_denial` does not recognise, so a denied story keeps its state (D59). | Low | The alert still goes to the owner for review; the live run (4.10) notes any missed denial, and new wording is added with a test. |
| Ollama or FinBERT is missing on the machine. | Low | Both sit behind interfaces with fakes; the explanation falls back to the fixed template; the self-test reports the missing dependency. |
| The plan drifts from the documents. | Medium | Task 0.3 reconciles the documents first; every gate has the docs-match-code item. |

## Open questions

None of these block Phase 0. Each names the task where it must be settled.

1. **Universe size.** Settled in Task 0.7 (D23): the first build on 2026-11-13 gave 4,340 companies against v1's 5,366, and the documents now use the real figure.
2. **GARCH feature and the import rule.** Settled in Task 1.10 (D25): the fit is `models/volatility.garch_vol_forecast`, passed into `features.ml_features.indicator_vector` as `vol_forecast`, and TRD section 7.1 says so. Original note: TRD section 7.1 puts the GARCH volatility feature in `features/ml_features.py`, but TRD section 5.3 forbids `arch` outside `models/`. I plan to keep the fit in `models/volatility.py` and pass it into the feature builder as a function, so `features/` never imports `arch` (Task 1.10). The TRD needs one line to say so.
3. **Minimum hold of 5 days.** PRD section 3 states a 5-day minimum hold, but the trade rule in TRD section 5.2 lets the target be hit on day 1. I plan to follow the TRD and treat "5 days" as a description of intent, not an enforced rule (Task 1.2).
4. **News categories.** Settled in Task 4.1 (D57): seven plus "other", held in `config.NEWS_CATEGORIES`, with written rules for each category, state and severity in TRD 11.1. Original note: the TRD lists seven categories and says to copy an eighth from `archive/v1`, which no longer exists. I plan to ship seven plus "other" (Task 4.1).
5. **News accuracy target.** The PRD target is "at or above v1's 93%" on the v1 set. With a new set, I plan to keep 93% as the target on the new set (Task 4.9).
6. **Classifier method.** Settled (D60, D61): rules first (blind run 86.5% on category), then, at the owner's choice, Qwen2.5 through Ollama for stories the rules are unsure of: 92.3% on category, one story short of 93%, written up in Task 4.9. D62 replaced Qwen2.5 with Qwen3.5 9B; scored from a cold start (D64): 90.4% on category, 73.1% on severity. Original note: the TRD does not say how `event_classifier.py` classifies. I plan keyword and pattern rules first, measured on the labelled set, with a local Qwen2.5 zero-shot fallback only if the rules miss the target (Task 4.4).
7. **Alert limit.** The Phase 4 gate reviews alert volume "against a set limit" that is not given. I plan 3 alerts per ticker per day and 20 per day in total, held in `config.py` (Task 4.6).
8. **Paper-versus-backtest tolerance.** The Phase 5 gate says "any gap outside tolerance" without a number. I plan to use the PRD section 8 rule: paper win rate inside the backtest's 95% interval for the sample size (Task 5.14).
9. **Future NSE holidays.** `core/calendar.py` knows past holidays from the NIFTY date index but needs a supplied list for dates after the lake ends. Nothing in Phases 0-4 needs future dates. I plan to load NSE's published holiday list when the position monitor is built (Task 5.1), held in config.
10. **Final training (D50).** Reserved for the owner. To settle when the design is handed over: the federated method and its gate, how it fits the quarterly retrain, and whether paper trading waits for the final model (the 5E period itself was dropped, D93).
11. **Research data (D81).** Settled on 26 Nov 2026: Yahoo revises old prices, so research reads a frozen copy (`data/lake_research/`, `python -m data.snapshot`) and the research record was rebuilt on it once, with the tuning unchanged (`research.fold_runs rebind`) and a second holdout run under D81.
12. **Fresh prices for the live system (D86).** Settled on 27 Nov 2026: a daily top-up after 16:30 IST (and on the dashboard's Update prices now button) adds the latest days between weekly full refreshes; a stock whose stored closes Yahoo has re-adjusted is downloaded in full instead. Open: how late Yahoo publishes some stocks' bars, which decides whether a morning run is added.
13. **Gaps in the news trial's cycle log (D88).** Settled on 1 Dec 2026: the alert-volume review states the hours at either end of the window with no cycle (`read_cycles` takes `now`); the gap between cycles is measured as before.
14. **A short news trial (D89).** Settled on 1 Dec 2026 by the owner: the trial's 2 days 8 hours (the computer shut down on 27 Nov) are enough for Task 4.10; the review's fixes (an L&T alias, no alert from a mention-only link or a broker view, merging reworded repeats, name-only NSE filings) wait for the owner after Gate 4.
15. **Fewer false news alerts (D90).** Settled on 2 Dec 2026 by the owner, before Gate 4 closes: a due story is kept back when its headline does not name the stock, when it is a broker's view or list, or when it rewords a story alerted on the stock within 48 hours; "L&T" links LT.NS. Runtime settings, so the research hash is unchanged. On the trial: the 4 right alerts kept, 5 of 7 false ones gone; name-only NSE filings still alert.
16. **Feature influence study (D91).** Settled on 2 Dec 2026 by the owner, the first step of the final-training design (D50): 30 stocks drawn by 2011 size tier, 2011-2024, 5/20/60-day forward returns; rank correlation and weightage % per tier; fundamentals as a side study. Isolated: reports only.
