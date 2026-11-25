# PRD v2 — Multi-Agent AI Trading & Investment System

Nov 12, 2026 · @KARTHIK K PRASAD

## 1. Why v2

v2 is a clean rebuild in which the prediction model is a pluggable slot, so XGBoost becomes one contender in a bake-off instead of being wired into every layer. No v1 code, data or labelled set is carried over: everything is rebuilt (D20).

This PRD replaces the July 2026 PRD (v1.0). It was written from the v1 documents and the current system flowchart, which was the only document still matching the code.

| What went wrong in v1 | What v2 does about it |
| --- | --- |
| PRD and TRD stayed at their July 2026 state while the code moved on. | Three living documents only, and "docs match code" is a gate item in every phase (section 12). |
| XGBoost was imported directly by training, the scanner and the retrain pipeline, so comparing another model meant touching all three. | One model interface and a model registry. The scanner reads whichever model the registry names as champion. |
| Phase 4 was marked Complete while Phases 1, 2 and 3 were reopened, which the v1 gate protocol forbade. | Each gate item is tied to a test or a saved report, not a ticked box. |
| The flowchart shows leaks and mismatches: current-snapshot fundamentals used in training, a score formula that is not really 90/10, target checked on the high but stop on the close, and a retraining rule that differs between PRD and code. | Each is fixed by design. TRD section 2 lists every flow change and its reason. |
| Scope was sized for a team: six horizon models, a contrast-query chatbot, per-trade retraining. | Scope is cut to what one person can build and verify (section 9). |

## 2. Purpose and scope

The system screens all NSE and BSE cash equities on demand and returns at most five explainable swing-trade candidates, or tells the user to wait. It never places an order.

**In scope**

- A five-stage screening funnel followed by a model score, run when the user starts a scan.
- A model bake-off that decides which model fills the scoring slot (section 4).
- Each candidate shows a calibrated win probability, entry, stop, target, risk-reward, predicted ROI%, expected days to target and a time/ROI quadrant label.
- Continuous monitoring of open paper positions, the watchlist and verified news on held or watched stocks.
- A local dashboard with charts and a plain-language explanation from a local LLM.
- A learning loop that logs every closed trade and retrains on a schedule, never silently.
- A forward paper-trading period before real capital is considered.

**Out of scope**

- Intraday trading, options, futures, and any broker integration or automatic order.
- LLM-generated numbers. The LLM explains structured output and adds no figure of its own.
- Backtest claims for sentiment or fundamentals. Free sources give no point-in-time history, so both are live-only overlays (decision D9).

## 3. Locked constraints

These hold in every phase. "Carried" means unchanged from v1 and its decision log; "Revised" and "New" are v2 changes.

| Constraint | Detail | Status |
| --- | --- | --- |
| Market | NSE + BSE main-board cash equities only. Universe built 2026-11-13: 4,340 companies, one row per ISIN (2,631 with an NSE listing, 1,709 BSE-only). | Revised (D2, D23) |
| Holding period | No intraday. Minimum hold 5 days. One label window of 60 trading days. | Revised (D8) |
| Signal priority | Price action originates every signal. SMC/ICT may only confirm or downgrade a candidate that already exists. | Carried |
| Risk-reward | Minimum 1:3. Stop is ATR-based and clipped to 4-5% of entry; target is 3x that risk (12-15%). | Revised (D1, D11) |
| One trade rule | The label generator, the backtest and the live monitor call the same function for entry, stop, target and timeout. | New (D11) |
| Output discipline | At most 5 candidates per scan. "No qualifying setup, wait" is a valid result. | Carried |
| Candidate completeness | Calibrated win probability, predicted ROI%, RR, expected days to target and a quadrant label on every candidate. | Revised |
| Model-agnostic core | No module outside `models/` imports a model library. The champion is named in the registry. | New (D7) |
| Validation | Expanding walk-forward, 60-trading-day purge between train and test, results per regime, one locked holdout (Jan 2025 - Oct 2026). | Revised |
| Overlays | Sentiment and fundamentals are used live only: as a veto and as displayed context. They are not model inputs. | New (D9) |
| Learning | Every closure is logged. Retraining runs quarterly or on a drift trigger. A new model replaces the champion only if it beats it, and the swap is logged. | Revised (D10) |
| News agent | Alerts and explains only. It never opens, closes or sizes a position. | Carried |
| News trust order | Official filing > two independent tier-1 sources > tier-2 corroboration > single source or social media (watch only). | Carried |
| Scans | On demand only. Position, watchlist and news monitoring are continuous. | Carried (D3) |
| Reasoning LLM | Local Qwen3.5 9B through Ollama, the only local model. Same no-invented-numbers contract. | Carried (D4), model D62 |
| Dashboard and charts | Streamlit, with self-hosted Lightweight Charts. No TradingView proprietary code. | Carried (D5) |
| State | All runtime state lives in one SQLite database. JSON files are exports only. | New (D12) |
| Final gate | Forward paper trading decides go/no-go, not the backtest. | Carried |

## 4. Model bake-off

Every contender answers the same question on the same events: will this setup reach its target before its stop within 60 trading days? That is the only way a classifier, a return forecaster and a volatility model can be ranked in one table.

The contender list is ARIMA, LSTM, GARCH and Exponential Smoothing against XGBoost, plus a rule baseline as the floor.

| Contender | Family | How it answers the question | Status |
| --- | --- | --- | --- |
| Rule baseline | Price-action rules | Fires on a support bounce in an uptrend; probability is its historical hit rate. | Required (floor) |
| XGBoost | Gradient-boosted trees | Probability from the feature vector. | Required (incumbent) |
| LSTM | Recurrent neural network | Probability from the last 60 days of features as a sequence. | Required |
| ARIMA | Classical time series | Forecasts returns; simulated 60-day paths give the share that hit target before stop. | Required |
| Exponential Smoothing (ETS) | Classical time series | Forecasts level and trend; same path simulation. | Required |
| GARCH(1,1) | Volatility model | Forecasts volatility, not direction. Scored alone as a zero-drift benchmark, and also supplies volatility to the ARIMA paths and a feature to the ML models. | Required |

**Fairness rules**

1. Same event table, same folds, same costs and the same trade rule for every model.
2. Same tuning budget per model per fold: 50 trials or 2 hours, whichever ends first.
3. Thresholds are chosen on validation data inside the training window, never on test data.
4. The holdout (Jan 2025 - Oct 2026) is scored once, after all tuning is frozen, and the run is logged.

**Metrics**

- Primary: expectancy in R per trade after costs, for trades above each model's threshold, per regime.
- Secondary: precision at threshold, PR-AUC, Brier score, trade count, max drawdown, fit time and scoring time.
- Native, for the mentor's reference: forecast MAE against a random walk for ARIMA and ETS; QLIKE against realised volatility for GARCH.

**Selection rule, fixed before any results exist**

A challenger replaces XGBoost only if all three hold: the bootstrap 95% interval of its expectancy advantage excludes zero, it is worse in at most one regime, and the advantage holds on the holdout. On a tie the simpler, faster model wins. "No model beats XGBoost" and "nothing beats the rule baseline" are both valid findings and are reported as such.

Expect ARIMA and ETS to show little directional skill on daily equity returns. The report should show that with numbers, not assume it.

**Deliverable (milestone M1):** a bake-off report with one table per regime, the overall table with intervals, runtimes, and a recommendation. TRD section 9 has the full specification.

**What the bake-off decides (D50).** The bake-off picks which model fills the scoring slot. It is not the final training. The champion's final training will use federated learning, designed by the owner and reserved for last (section 6, "Final training"). Until then the champion refitted after the bake-off is an interim model that the rest of the system is built and tested on.

## 5. System flow in brief

The flow keeps v1's shape: data, features, funnel, score, dashboard, monitors, learning. The one structural change is a research lane that owns the model, with the scanner reading its output. The diagram is in TRD section 1.

1. **Data.** Build the universe, download daily OHLCV from Yahoo into a Parquet lake, run the five-check quality gate.
2. **Features.** Price action, then SMC/ICT, then the indicator vector. The trade rule produces labels from the same data.
3. **Research (offline).** The backtest harness runs every contender; the winner is calibrated and written to the model registry.
4. **Scanner (on demand).** Stages 1-4 filter on liquidity, trend, relative strength and volume. Stage 5 applies fundamental and event vetoes. Stage 6 scores survivors with the champion. The decision gate returns Immediate, Watchlist or Wait.
5. **Dashboard.** Candidate cards with chart and explanation. The user decides whether to take a paper trade.
6. **Monitors (always on).** Open positions, the watchlist, the news agent and maintenance run as background threads.
7. **Learning.** Each closure is logged, drift is checked, a scheduled retrain produces a challenger, and the challenger must beat the champion to replace it.

**Improvements over the v1 flow**

- The model is swappable without touching the scanner, the dashboard or the retrain job.
- The score is a calibrated probability, so "70%" on a card means roughly 70% of similar past setups hit target.
- Vetoes run before the model, so cheap rejections cost no scoring time.
- Label, backtest and live monitor share one trade rule, so backtest results describe the trades the system will actually track.
- Sentiment and fundamentals no longer enter training, which removes a lookahead leak.
- Retraining has one rule instead of two conflicting ones, and a new model must earn promotion.
- Runtime state moves from seven JSON files shared by four threads into one SQLite database.
- Every backtest report states that the universe is today's listings, so survivorship bias is visible, not hidden.

## 6. Phases and gates

Six phases, one at a time. Phases 0-2 are the critical path to the mentor's bake-off report; Phases 3-5 rebuild the live system around whichever model wins. A phase closes only when every gate item has a passing test or a saved report behind it. Effort figures are estimates for one person working part-time.

### Phase 0 - Foundation (about 1 week)

A new repository with a trustworthy dataset and the rules that stop drift.

1. New repo with `CLAUDE.md` (module names, public functions, fixed parameters) and a single `config.py`.
2. Pinned Python environment.
3. Universe file rebuilt from the current NSE equity and BSE active lists; the row count is recorded at build time (D20).
4. Daily OHLCV from 2011 downloaded fresh into a Parquet lake (D20).
5. Five-check quality gate with a quarantine list for failing tickers.
6. SQLite state store and the phase tracker file.

**Gate**

- [ ] Environment installs from the pinned file on a clean machine.
- [ ] A second load of any ticker makes zero network calls.
- [ ] Quality report saved and reviewed; quarantined tickers listed with reasons.
- [ ] `CLAUDE.md` and `config.py` exist, and an import-time check fails loudly on a missing parameter.
- [ ] Tracker file exists with Phase 0 evidence linked.

### Phase 1 - Features, trade rule, funnel and harness (2-3 weeks)

Everything the bake-off stands on. The harness is the riskiest module in the project.

1. Trade-rule module: entry, stop, target, timeout, costs. Labels come from it.
2. Price-action features: swings, support/resistance zones, candlestick patterns, trend state.
3. SMC/ICT features and the indicator vector, including a GARCH volatility feature.
4. Funnel stages 1-4, computed point-in-time for any historical date.
5. Backtest harness: purged walk-forward splitter, next-day-open entry, costs, per-regime report.
6. Chart renderer that overlays swings, zones and patterns on candles.
7. Rule baseline run through the harness as the floor.

**Gate**

- [ ] A deliberately injected lookahead bug is caught by the harness.
- [ ] Two identical runs produce byte-identical reports.
- [ ] Label, backtest outcome and a monitor replay agree on a sample of 100 historical trades.
- [ ] Detections checked by eye on 5-10 stocks with the chart renderer.
- [ ] Baseline report saved, per regime.
- [ ] A separate review pass of the harness code is written up.

### Phase 2 - Model bake-off (about 3 weeks) - milestone M1

1. Model interface and registry.
2. Event table: every funnel-pass setup since 2011 with features and label.
3. All required contenders implemented behind the interface.
4. Tuning under the equal-budget rule; evaluation on all folds, then the holdout once.
5. Bake-off report and champion decision.

**Gate**

- [ ] Every contender runs through the same harness call with no model-specific branches.
- [ ] A test confirms no random train/test split exists anywhere.
- [ ] Holdout scored exactly once; the run log shows it.
- [ ] Report saved with per-regime tables, intervals and runtimes.
- [ ] Champion recorded in the decision log after mentor review.

### Phase 3 - Decision engine and scanner (about 2 weeks)

1. Probability calibration on out-of-sample predictions.
2. SMC/ICT confirmation step, sized from backtest evidence or made display-only.
3. Stage 5 vetoes and the Stage 6 score wired into an on-demand scan.
4. Decision gate: probability threshold, RR of at least 1:3, risk at most 5%, target at least 12% above entry.
5. Predicted ROI% and days to target from historical analogs; quadrant label.
6. Cap of 5, the Wait response, and watchlist rules.

**Gate**

- [x] Boundary tests pass just above and just below each gate threshold.
- [x] A test built to return more than 5 candidates returns 5.
- [x] A test with no qualifying setup returns Wait.
- [x] A test proves SMC/ICT cannot create a candidate.
- [ ] Calibration plot saved; each probability bucket is within 5 points of its realised rate. *Deferred to the final training (D56): the plot is saved; one forward-check bucket is 8.2 points off on the interim champion.*
- [x] Full-universe scan time recorded.

### Phase 4 - Event risk and live overlays (about 2 weeks)

1. News agent: multi-tier ingestion, de-duplication, verification states, event classification, analog-based impact estimate.
2. Critical-event veto feeding Stage 5.
3. FinBERT sentiment and fundamentals snapshots, stored with the time they were fetched.

**Gate**

- [ ] A new labelled set of at least 45 events, labelled before any classifier code is written (by Claude at the owner's request, under fixed written rules, D57), is run; verification and classification accuracy are documented.
- [ ] A test confirms the news agent has no write path to positions.
- [ ] Alert volume over a live run (three days, D72) is reviewed against a set limit.
- [ ] Dashboard and reports state that sentiment and fundamentals carry no backtest claim.

### Phase 5 - Operations, dashboard and paper-trading gate (about 2 weeks, then at least 3 months of paper trading)

1. Controller with single-instance lock, boot self-test and graceful shutdown.
2. Streamlit dashboard live from boot: status, candidates, charts, alerts, explanation.
3. Position, watchlist, news and maintenance threads.
4. Learning log, drift check, quarterly retrain with champion-versus-challenger promotion.
5. Paper trading on new data.

**Gate**

- [ ] Boot halts when any single self-test check is deliberately broken.
- [ ] A second launch exits immediately, citing the lock.
- [ ] A shutdown signal during a task lets the task finish first.
- [ ] Position monitor handles any number of open positions.
- [ ] Every closure appears in the learning log; every model swap shows before and after metrics.
- [ ] At least 30 closed paper trades over at least 3 months, all made by v2.
- [ ] Paper results compared with the backtest; any gap outside tolerance investigated.
- [ ] Go/no-go decision written down.

### Final training - federated learning (reserved for the owner, last)

Reserved (D50). The owner is designing the champion's final training with federated learning; this section is filled in when that design is handed over. Until then nothing here is planned or built, and Phases 3-5 run on the interim champion.

Fixed so far:

1. The final model enters through the same `SetupModel` interface and `champion.json`, so the scanner, monitors and dashboard do not change.
2. After it is recorded, calibration, the SMC delta, the threshold and the quadrant medians are measured again for it, and every checked calibration bucket must then be within 5 points of its realised rate (the Gate 3 item deferred by D56).

To settle when the design is handed over: the method and its gate, how it fits the quarterly retrain (TRD 12.3), and whether the Phase 5 paper-trading period runs on the interim champion or waits for the final model.

## 7. Phase status tracker

All six phases restart at Not started. None of the v1 tracker's Complete marks carry over. The same table lives in `tracker/phase_status.json`, which is the copy that tests read.

| Phase | Name | Status | Evidence | Verified |
| --- | --- | --- | --- | --- |
| 0 | Foundation | Complete | `reports/data_quality.txt`, TRD v2 (flow diagram, section 1) | 2026-11-13 |
| 1 | Features, trade rule, funnel and harness | Not started |  |  |
| 2 | Model bake-off (M1) | Not started |  |  |
| 3 | Decision engine and scanner | Not started |  |  |
| 4 | Event risk and live overlays | Not started |  |  |
| 5 | Operations, dashboard and paper-trading gate | Not started |  |  |

Status values are Not started, In progress, Complete and Reopened. Only Complete unlocks the next phase. If a later phase exposes a flaw in an earlier one, the earlier phase goes to Reopened and work on the later phase stops until it is closed again: every later phase that was In progress or Complete also goes to Reopened, and its evidence is cleared (D22). A phase can be marked Complete only with evidence files that exist in the repository. The file is changed only through `python -m tracker`, which refuses any change that breaks these rules and logs every change in its history; a test checks the committed file against the same rules.

## 8. Success metrics

Success is measured by expectancy after costs, not by win rate alone. At 1:3 risk-reward the break-even win rate is 25%. A 70-75% win rate at 1:3 would mean +1.8R to +2.0R per trade, which very few real strategies sustain, so v2 keeps it as an aspiration and gates on the measures below (decision D13).

| Metric | Target | Measured in |
| --- | --- | --- |
| Bake-off delivered | All required contenders compared under the fairness rules; report reviewed by the mentor | Phase 2 |
| Out-of-sample expectancy | Above 0R after costs, with the lower end of the 95% interval above 0, and positive in at least 3 of the 4 test regimes | Phases 2-3 |
| Win rate | Reported per regime. Break-even is 25%; 70-75% is the aspiration | Phases 2-3 |
| Calibration | Each probability bucket within 5 points of its realised hit rate | Phase 3 |
| Output discipline | Zero scans return more than 5 candidates; Wait returned whenever nothing passes | Phases 3 and 5 |
| News classification | At or above 93% (the v1 figure, kept as the target) on the new labelled set of at least 45 events, with verification accuracy reported beside it. Reached 90.4% (47 of 52), accepted by the owner as the floor (D70) | Phase 4 |
| Paper versus backtest | Paper win rate inside the backtest's 95% interval for the sample size, on at least 30 closed trades | Phase 5 |
| Stability | 30 consecutive days with no crash and no lock violation | Phase 5 |

A timed-out trade is closed at market on day 60 and counted by its realised R, so it is neither forced into a win nor a loss.

## 9. Cut from v2, and rebuilt instead of salvaged

The cuts remove work that one person cannot verify properly. No v1 assets are available, so nothing is salvaged (D20).

| Cut | Replaced by | Reason |
| --- | --- | --- |
| Six separate horizon-band evaluations | One 60-day label plus an expected days-to-target figure and a quadrant label | The v1 model only ever had one label; six would need six validated models. |
| Trendline detector | Swings and support/resistance zones only | Hard to detect reliably and not needed by any model input. Can return later. |
| Sentiment and fundamentals in training and backtests | Live veto and displayed context | Yahoo gives only current values and recent headlines, so any historical use is lookahead. |
| Retraining on every trade closure | Logged closures, quarterly or drift-triggered retrain | One closed trade is not evidence; per-closure retraining mostly adds noise. |
| Chatbot with contrast queries | Explanation per candidate plus a quadrant filter | Keeps the no-invented-numbers check simple enough to test. |
| GLOSSARY, ARCHITECTURE and SESSION\_PROTOCOL as separate documents | PRD, TRD and `CLAUDE.md` | Fewer documents to keep in step. The glossary can stay as a static reference. |
| Capital allocator (position sizing) | Nothing in v2. Cards show entry, stop and target; the user decides the size. | Owner's call. Can be built later as a separate module if wanted. |

**Rebuilt instead of salvaged (D20)**

- `data/universe.csv` is rebuilt from the current exchange lists in Phase 0; its row count and build date are recorded in the data-quality report.
- The Parquet lake is downloaded fresh from 2011 and must pass the v2 quality gate.
- A new labelled news test set of at least 45 events is built in Phase 4, before any classifier code exists.
- There is no v1 XGBoost reference number and no v1 paper-trade record to compare against.
- The system flowchart is still followed; it is a design reference, not an asset.

## 10. Risk register

| Risk | Phase | Mitigation |
| --- | --- | --- |
| Lookahead in the harness invalidates every later result. | 1 | Data access is blocked past the simulated date; an injected-bug test must fail; separate review pass. |
| Labels look 60 days ahead, so training rows near a fold boundary leak into the test period. | 1-2 | 60-trading-day purge between train and test in every fold. |
| Survivorship bias: the universe is today's listings, so delisted losers are missing and backtests look better than reality. | 0-2 | Stated on every report. Liquidity filter applied point-in-time. Adding NSE bhavcopy archives is a later option. |
| Bake-off is unfair because the favourite model gets more tuning. | 2 | Equal budget rule; selection rule fixed before results. |
| Holdout is reused until something looks good. | 2 | Scored once; the run is logged; a second run needs a decision-log entry. |
| Classical models are too slow across about 4,300 tickers. | 2 | They are fitted only on setup events, on a capped sample with a fixed seed shared by all models. |
| Yahoo data gaps, rate limits or bad BSE-only tickers. | 0 | Batched download with retry, quality gate, quarantine list. |
| Sentiment or fundamentals leak future information. | 3-4 | Live-only use; snapshots stored with fetch time. |
| News agent floods the user or misses a real event. | 4-5 | Verification states, rate limit, labelled-set review, alerts never instruct a trade. |
| Scope creep on a one-person build. | All | Cut list in section 9; one phase at a time. |
| Documents drift from the code again. | All | Rules in section 12; "docs match code" is a gate item. |
| An AI coding session renames modules or reverses decisions. | All | `CLAUDE.md` read first in every session; import-time validation fails loudly. |
| Backtest results do not survive live conditions. | 5 | Paper-trading gate overrides the backtest. |

## 11. Decision log

Newest first. D1-D5 are carried from v1; D6-D20 were made on 12 Nov 2026 with this rewrite and its build plan; later rows are dated.

| ID | Date | Decision | Reason |
| --- | --- | --- | --- |
| D77 | 2026-11-25 | Garbage collection and maintenance (Task 5.5). Expired news means Unconfirmed and never alerted, after `GC_NEWS_EXPIRE_DAYS` = 30; a duplicate is a second row of the same ticker and headline within `NEWS_DUPLICATE_HOURS`. Scans go after `GC_SCAN_CACHE_DAYS` = 90. Two narrow deletes join `StateStore`: `prune_news_events` (refuses alerts) and `prune_scans`. Maintenance jobs run only outside market hours; their last runs are heartbeats; the status is restored after each. | Developing and Confirmed stories feed the impact analogs, so only stories nobody could act on expire. Running jobs after the close keeps the monitors from pausing in NSE hours. The weekly lake refresh means a paper trade's close is seen up to a week late; its outcome is still exact, because the monitor replays every day's bar. |
| D76 | 2026-11-25 | Retrain job (Task 5.4). The challenger is the champion's model type refitted through `run_bakeoff` on the newest test fold with that fold's frozen parameters; its metric and the champion's saved one are the mean R of taken trades on that fold with the month-block bootstrap interval. Promotion needs a higher expectancy and an interval whose low end is not below the champion's; it recalibrates, re-measures the SMC delta and rebuilds the analog pool, threshold and medians. Every run is logged, failures included. The rebuilt table goes to `models/registry/retrain/`. | Reads "interval does not sit below" strictly (the low end), so a noisier challenger with a higher mean cannot replace the champion. The fold and parameters are the frozen ones, so the comparison is like for like and the holdout stays locked. Federated final training (D50) replaces the refit when its design is handed over. |
| D75 | 2026-11-25 | Learning log and drift check (Task 5.3). Every closure is logged once from the position monitor. Drift: at least `DRIFT_MIN_TRADES` closures under the current champion, wins below the central 95% (`DRIFT_INTERVAL_LEVEL`) Binomial interval around the champion's out-of-sample win rate, which is the analog pool's hit rate at or above the threshold. A new table, `drift_checks`, keeps every check and queues a retrain when drifted (one queued at a time). | The champion's out-of-sample trades are the ones the analog pool already holds, scored on folds 1-4 only, so the expected rate needs no new run. The queue must outlive a restart and show on the dashboard, so it lives in SQLite like all runtime state (rule 11). |
| D74 | 2026-11-25 | Watchlist monitor rules (Task 5.2). Drop on a close at or below the stored stop; promote on a close within `WATCHLIST_TRIGGER_PCT` of the trigger level, or when a scan dated after the name was added ranks it Immediate. `watchlist` gains `changed_at` and `reason`. | Watchlist names passed the gate already (D53), so the TRD's "score rises above threshold" can only mean a later scan passing it with the price; reading saved scans keeps the champion out of a five-minute loop. The dashboard needs the time of a promotion to show what changed since the last visit. |
| D73 | 2026-11-25 | Paper positions (Task 5.1) gain `signal_date`, `scan_id`, `candidate_record` (JSON), `risk_pct`, `return_pct`, `days_held` and `checked_at`, added to older databases as empty columns. The position monitor replays each open position with `replay_trade` from its signal date; a taken candidate carries the scan's planned levels until its entry bar exists, then the trade rule's own. | The trade rule needs the signal date to replay a trade, and the learning log needs the candidate as scored; keeping both on the position means no join back to a scan that garbage collection may have pruned. |
| D72 | 2026-11-25 | Owner decision (choice A) to finish the build in three days. The live news run of Task 4.10 is cut from seven days to three (`NEWS_TRIAL_DAYS` = 3): 25 November 07:51 to 28 November 07:51 IST, three market days; the scheduled task stops on 28 November. Phase 5 code (Tasks 5.1 onwards) starts now, while the run goes on, although Task 5.1 depends on Gate 4; the tracker starts Phase 5 only once Gate 4 closes. During this sprint, Checkpoints 5A and 5C are reported briefly and work goes on; Checkpoint 5B (the owner's real scan and explanation) and the gates still stop for the owner. The three-month paper-trading period (Task 5.15) and the go/no-go are unchanged. | Free feeds keep no archive, so the run cannot be replayed and needs real time. Three market days still show the alert limits, repeat stories across days and feed failures; Phase 5 code does not depend on the run's result, only on its modules, which are built and tested. |
| D71 | 2026-11-25 | One-week live run (Task 4.10), owner's choice A. The news cycle runs on ten large NSE stocks (`NEWS_TRIAL_TICKERS`: Adani Enterprises, Bharti Airtel, HDFC Bank, ICICI Bank, Infosys, ITC, L&T, Reliance, SBI, TCS) for `NEWS_TRIAL_DAYS` = 7, every 30 minutes from Windows Task Scheduler, in its own store under `NEWS_TRIAL_DIR` (not committed). `run_cycle` gains `tickers`; `python -m agents.news_agent cycle` runs one cycle and writes the heartbeat and a cycle-log line; `agents/alert_volume.py` writes `reports/alert_volume_review.md` from `news_events`, the cycle log and a review file of false and missed alerts. | The real watchlist and positions are empty, so the agent would watch nothing; a separate store keeps a week of trial stories out of the system's event veto. The cycle log counts every send and shows gaps when the computer was off, which `news_events` alone cannot. |
| D70 | 2026-11-24 | Owner decision on the D69 shortfall: accept category accuracy of 47 of 52 (90.4%) as the floor and move on. The 93% target stays in config and in the report, which keeps showing the gap; the floor test keeps the classifier from dropping below 47 (category) and 38 (severity). No fresh set is labelled and no other model is tried for now. | The five misses are stories that fit two types, and the type changes nothing the system does: the event veto and the alerts depend on the verification state (52 of 52) and the severity, not the category. |
| D69 | 2026-11-24 | News evaluation report (Task 4.9). `python -m agents.news_eval --report` writes `reports/news_eval.md` from the baseline, the verifier, the rules alone and the rules with Qwen3.5 9B from a cold start; two runs gave byte-identical reports. Results on the 52 events: verification 52 of 52 (100%); category 45 (86.5%) with the rules and 47 (90.4%) with the model; severity 36 and 38. The 93% target needs 49, so the best classifier is 2 stories short. The five misses are written up with their headlines: three where a regulator acts on a governance scandal (S04, S28) or a resignation follows one (S25, S52), and one where a flight cancellation was read as regulatory (S40). The target is now `NEWS_CLASSIFICATION_TARGET_PCT` in config. Every scan carries `OVERLAY_NOTE`: sentiment and fundamentals carry no backtest claim. The next step on the shortfall is the owner's decision. | The report makes the shortfall and its causes visible without tuning the rules on the only test set (D60). A cold start makes the report repeatable, so a later change to the classifier can be compared against it line by line. |
| D68 | 2026-11-24 | Owner decision: FinBERT sentiment log (Task 4.8). The FinBERT loader and scorer sit in `models/sentiment_model.py`, because `transformers` loads `torch` and rule 4 keeps model libraries inside `models/`; `transformers` is added to the libraries that rule covers. `agents/sentiment.py` reads the feeds, scores each headline and logs it in `sentiment_log`, with the scorer injectable for tests. The checkpoint is ProsusAI/finbert at a pinned revision (`0bc2ac1`) from the local cache. A headline's score is P(positive) minus P(negative). A card shows the mean of the distinct headlines logged in the last 72 hours, neutral within 0.15 of zero, or "unavailable". The scanner does not read the log, so sentiment cannot change any score or rank; a test runs the same scan with all headlines at +1 and at -1 and gets identical candidates. | Rule 4 stays whole with no exception. Pinning the revision means a logged score can be traced to the exact weights that made it. Keeping the scanner blind to sentiment is the simplest way to guarantee D9: it is context, not a signal, until six months of logged history can be tested through the challenger route. |
| D67 | 2026-11-24 | Owner decision: a same-day rescan rechecks the news. A scan for the same date and champion is still served from `scans` (D54), but first a stock that now has an event veto is dropped from its list and counted in `vetoed_since_scan`, and every card gets its current active alerts (`decision.scanner.refresh_news`). No model runs; a dropped Immediate place is not refilled, because the stocks past the cap are not saved. The saved scan stays as the record of what the scan found. | Without this, a serious event confirmed after the day's first scan would not remove the stock, and its alerts would not show, until the next day. The recheck is cheap, and the scan's own result stays intact for the record. |
| D66 | 2026-11-24 | Scanner link to the news pipeline (Task 4.7). A candidate card's active alerts are the alerts the news cycle sent on that stock (`alerted_at` set) that nobody has acknowledged yet, read by `decision.vetoes.active_alerts`. Before this, the card listed every unacknowledged `news_events` row, so routine stories that were stored but never sent showed up as alerts. The event veto is unchanged: a Confirmed high or critical event vetoes the stock at Stage 5 until 72 hours after its timestamp, the 72nd hour included. Tests run the real news cycle on fake feeds, then a scan, end to end. | The card should show what the alert limits let through, so it matches what the owner was told. Routine rows are kept for the record and the impact analogs, not to be shown as warnings. |
| D65 | 2026-11-20 | News cycle and alerts (Task 4.6). Each cycle reads the feeds for held and watched stocks, then sorts, checks and estimates each new or changed story and saves it. A story keeps its identity across cycles through its links. An official denial lowers the press stories it contradicts and stays on record. Alerts go out for Developing or Confirmed stories rated medium or worse, most serious first, at most 3 per stock and 10 in all in any 24 hours; the rest wait. A story alerts again only when its state rises. Every alert says "review" and stays unseen until acknowledged. The summary is written by code from the labels and quotes only the headline. The news code never writes positions. A new `alerted_at` column in `news_events` records when each alert went out, and older databases gain it on opening. First live cycle: 21 stories, 3 alerts, no errors. | The TRD asks for rate limits, de-duplication and acknowledgement but gave no numbers. Low-rated stories are routine by the D57 rules, and alerting them flooded the first live run (10 alerts, mostly daily price round-ups). Holding alerts back instead of dropping them means a serious story is delayed, never lost. |
| D64 | 2026-11-20 | Correction to D62 and the owner's choice to score from a cold start. The drop in severity from 39 to 38 of 52 after updating Ollama to 0.40.16 was not caused by the update. Ollama reuses the shared start of the prompt from earlier questions, and one borderline story (S37) flips between medium and high depending on what the model was asked first. D62's 39 came from a model that had answered two test questions first. From a cold start, both Ollama versions give category 47 and severity 38 of 52 every time. The scoring test now unloads the model before each of two runs and requires identical answers; the floor is 47 / 38. Ollama is back on 0.40.16. | A floor must come from a run that can be repeated exactly; a cold start is a fixed starting point. Since both versions agree from a cold start, there was no reason to stay on the older one. |
| D63 | 2026-11-20 | Impact estimate (Task 4.5). The estimate rests on analogs: past news of the same type and severity, widened to the same type when fewer than 3 share the severity. Each analog's move is the stock against the Nifty 50, from the close before the news to 5 trading days later; news about the whole market takes the Nifty's own move. Prices come only through the guarded reader, and only analogs whose 5 days had ended by the as-of date count. Owner decision: the library starts with the 52 labelled stories (Developing or Confirmed only) and grows with every event the system stores. The output gives a direction (up, down or mixed), a size band (under 2%, 2-5%, 5-10%, over 10%), a confidence (low, medium, high) and the analogs listed. It never gives a single figure, and an Unconfirmed story gets no estimate. The numbers are in config (`NEWS_IMPACT_*`). | The TRD asks for direction, a band, confidence and analogs but did not say where analogs come from or how a move is measured. Starting from the labelled set gives useful estimates from the first day; the system's own events take over as they build up. Measuring against the Nifty separates the news from the market's own swing. |
| D62 | 2026-11-19 | Owner decision: one local model, Qwen3.5 9B (`qwen3.5:9b`, 6.6 GB), for the event classifier and later the reasoning agent; all other Ollama models were removed. It fits the 8 GB RTX 4060. The call now turns the model's thinking step off so it answers directly. Scored once on the labelled set with the D61 scheme unchanged: category 90.4% (47 of 52), severity 75.0% (39 of 52), against 48 and 37 with Qwen2.5; a second run was identical. The owner kept Qwen3.5 and its counts replace the D61 floor. | One model keeps disk and memory use low and the setup simple. It got one more story right overall (86 answers against 85), and severity drives the event veto. The lower category floor is the owner's choice, recorded here, not a tuning step. |
| D61 | 2026-11-19 | Owner decision: add the local Qwen2.5 model (through Ollama) to the event classifier. The rules answer first. A story goes to the model only when the rules are unsure: no category matches, or two different categories match. The model gets the TRD 11.1 label rules word for word and answers category and severity. If the model fails or answers outside the allowed labels, the rules' answer is used. The call is fixed (temperature 0, the config seed), so repeat runs give the same answers. First scoring run: 10 of 52 stories went to the model; category 92.3% (48 of 52), severity 71.2% (37 of 52); a second run was identical. Category is one story short of the 93% target, and the shortfall goes to Task 4.9 for the owner. | The model has never seen the labelled set, so scoring it there stays fair, unlike tuning the rules on their misses (D60). Using it only where the rules are unsure keeps most answers fast and explainable. Falling back to the rules means news handling keeps working when Ollama is down. |
| D60 | 2026-11-19 | Event classifier (Task 4.4). Keyword rules written from the TRD 11.1 definitions, with the headline read first and the TRD tie rules applied by rule order. The labelled set was scored once, before any rule saw a miss: category 86.5% (45 of 52) and severity 69.2% (36 of 52), against a majority floor of 19.2% and 51.9%. That run is recorded as the honest first figure and kept as a floor by a test. Category is below the 93% target. The rules are not changed to fix the seven misses, because the set is the only test the classifier has. The next step (an LLM fallback, a fresh test set, or accepting the figure) is the owner's decision. | Tuning rules on the stories they are scored on would make the score meaningless. Recording the first blind figure keeps the measure honest, and the floor test stops later changes quietly lowering it. |
| D59 | 2026-11-19 | Source verifier (Task 4.3). The state follows the D57 trust rules exactly, with the source counts in config. An official denial (an exchange filing or the company's own statement, naming the company) lowers the state by one level: Confirmed becomes Developing, which lifts the event veto, and Developing becomes Unconfirmed. Further denials do not lower it more. The denial is stored with the story's sources and the reversal is logged. Only explicit denial wording counts; an exchange asking for a clarification does not. | The TRD says a later official denial downgrades the state but not by how much. One level takes a confirmed story out of the veto without erasing it, and the alert stays for the owner to review. Storing the denial with the sources means the state can always be re-derived from what is stored. |
| D58 | 2026-11-19 | News ingestion (Task 4.2). The feeds are NSE announcements (tier 0), Economic Times and Business Standard (tier 1) and Mint (tier 2), held in `config.NEWS_FEEDS`. Moneycontrol is left out because its RSS stopped updating in April 2024. PTI joins tier 1 as a wire. A story that credits another press or wire outlet counts for that outlet, not for the one carrying it, and an outlet counts once however many of its feeds carry the story. Official sources count only through their own feed, never because a story mentions them. Items are linked to held and watched stocks by listed name or exchange symbol (symbols under three letters are not matched). Items with near-identical headlines about one stock within 24 hours form one story. Items older than 72 hours are dropped. | Every number had to be in config. The feeds chosen were the ones that answered with current items on 2026-11-19. Counting the original reporter rather than each paper that reprints PTI copy follows the D57 rule that repeats add nothing. Taking official confirmation only from the official feed keeps a press story from confirming itself. Grouping on headline wording can split one event into two stories, which undercounts sources; it never overcounts, so it can never wrongly raise a story to Confirmed. |
| D57 | 2026-11-19 | Owner decision: Claude labels the Task 4.1 news set instead of the owner. Claude collected 52 real Indian market events (2018-2025) and labelled each one under rules written down before labelling and before any classifier code (TRD 11.1). The category is the main event on the story's date, with three tie rules. The state counts independent sources by tier: repeats of another outlet's report and official sources that do not name the company do not count. Tier 0 also covers regulators, courts, police and government, and two tier 2 sources give Developing. Severity uses a four-level scale with examples. The categories, states, severities and tiers are in config. The set is committed and frozen by a content hash. The owner can review every label and the rule behind it on the labelling page; a change made before Task 4.4 starts is taken in with a decision-log row and a new hash, and after that the set does not change. Task 4.4 adds a test that the classifier holds no text taken from the set. | The owner judged that labels set by Claude would be more consistent than their own. Fixed written rules keep the labels reproducible and checkable. Freezing the set before the classifier exists stops the labels being bent towards it, and the no-copied-text test stops the classifier being bent towards the labels. Most official news here comes from the RBI, SEBI, courts or government rather than exchange filings, so tier 0 had to name them. Re-reported stories had to stop counting twice. |
| D56 | 2026-11-17 | Owner decision at Gate 3, option (c): the Phase 3 gate item "each probability bucket within 5 points of its realised rate" is deferred to the final training (D50). On the interim champion the holdout's one checked bucket passes (3.6 points) but one forward-check bucket (0.20-0.30, 772 events) is 8.2 points off (D47). The check is run again on the final model's calibration, where it must pass; until then the interim map stays in use and the gap stays recorded in `reports/calibration.md`. Phase 3 closes with this item open and marked deferred. | The calibration map is rebuilt for whatever model the federated training produces, so fixing the interim map now would be work thrown away; the flagged bucket also comes from the smallest fitting set (fold 2 calibrated on fold 1 alone), which the final map does not use. Deferring keeps the 5-point rule unchanged and makes it a condition of the final model instead of dropping it. |
| D55 | 2026-11-17 | The full-universe scan time and the historical replay (Task 3.8) are fixed in TRD section 10. `python -m decision.scanner timing` scans every lake ticker on the last trading day with a fresh store and live fundamentals and writes `reports/scan_timing.md` with the time per stage. Result: 2.2 minutes, 3 events, no Immediate candidate (all three failed the probability gate), so Wait. The replay scans 50 seeded busy event dates and every one returns at most five Immediate candidates or Wait; a past-date scan inside `simulated_asof` reads nothing after its date. | The TRD asked for the scan time but not how to measure it; a fresh store keeps the cache from hiding the cost, and live fundamentals include the Yahoo calls a real scan makes. Busy dates are where the cap could bite. Replayed scores before 2025 come from a model trained on those years, so the replay is a test of the scan's mechanics and its as-of discipline, not of skill. |
| D54 | 2026-11-17 | The scan guard and cache (Task 3.7) are fixed in TRD section 10. The cache key is the scan id, date plus champion name and version; a hit rebuilds the stored result and marks it `cached`. The guard is a process lock that refuses a second scan at once (`ScanBusyError`) and is released on success or failure; a failed scan stores nothing. | The TRD gave the rule but not the key, what a refused scan does or what happens after a crash. Refusing at once gives the dashboard a clear message instead of a hidden wait. Writing only finished scans means a crash cannot leave a half result that the cache would then serve. A process lock is enough because only the dashboard starts scans and the controller lock keeps one copy running; a file lock would add a stale-lock problem for no gain. |
| D53 | 2026-11-17 | `scan()` (Task 3.6) is fixed in TRD section 10 step 6. A survivor is an event only when the event table's own selection rule picks the scan date, so live features equal the event table's (checked on a real event). Stage 5 runs before the model. Card levels are the trade rule's from the scan-date close. The trigger level is the support zone's top; more than 2% above it (`WATCHLIST_TRIGGER_PCT`) goes to the watchlist. Wait means no Immediate candidate. A past-date scan fetches no fundamentals. The candidate record adds `p_raw`, `trigger_level` and `fundamentals` to the TRD fields, and `ScanResult` adds `scan_id` and `asof`. A real scan of three stocks on 2017-01-02 found GSFC's event, scored it and rejected it at the probability gate. | The TRD named the steps and fields but not where an event comes from at scan time, the entry price before the next open, the trigger level, or what counts toward Wait. Reusing the event-table rule means the model sees live events exactly as it was trained on them. The next open is unknown at scan time and the position monitor replays the real trade from the signal date anyway, so the close is the honest planning price. The card needs the fundamentals and the trigger level, and the scan id makes the Task 3.7 cache a key lookup. |
| D52 | 2026-11-17 | Fundamentals snapshots and the Stage 5 vetoes (Task 3.5) are fixed in TRD sections 11.2 and 11.4. The financial exemption from the debt-to-equity veto uses Yahoo's industry: banks (regional, diversified), credit services and mortgage finance (NBFCs and housing finance), financial conglomerates and every insurance industry, held in `FINANCIAL_EXEMPT_INDUSTRIES`; brokers and asset managers (capital markets, asset management) are not exempt. The industry is stored as a 0/1 `financial_exempt` metric. Snapshots are fetched once per day and reused. Missing figures never veto and are flagged; a P/E of exactly 150 or a debt-to-equity of exactly 200 passes. The event veto reads `state` = confirmed and `impact.severity` high or critical, which Phase 4 must write. | The universe file has no sector, so the exemption needed a source; Yahoo's industry was checked on a bank, two NBFCs, two insurers, a broker and two non-financial companies on 2026-11-17. Banks report no debt-to-equity at all, so the exemption also stops a needless missing-data flag. D16 names banks, NBFCs and insurers only, so other financial firms keep the veto. The schema's value column is numeric, so the industry is reduced to the one fact the veto needs. Fixing the news fields now lets Stage 5 be tested before the news pipeline exists. |
| D51 | 2026-11-17 | The decision gate (Task 3.4) is fixed in TRD section 10 step 4. `check_gate` is a pure function of `p_adj`, RR, risk % and target %, with the champion's threshold, `RR_MULTIPLE`, `RISK_MAX_PCT` and `MIN_TARGET_PCT` as bounds; it reports every failed check by name. Equality passes, and float rounding at a bound counts as equality. NaN fails; a champion with no threshold raises. | The TRD gave the four conditions and "at least"/"at most" but not how to treat values on the bound. The trade rule sets RR to exactly 3 and, at 4% risk, the target to exactly 12%, so a computed 2.9999999999999996 would wrongly fail every trade. Naming the failed checks lets the Wait response count rejections per condition. No new parameter: the bounds already live in config. |
| D50 | 2026-11-17 | The bake-off selects the model; it is not the final training. Owner decision: the champion's final training will use federated learning, which the owner is designing. Until then `xgb` v1 (refitted on 2011-2024, D44, D46) is an interim champion: Phases 3-5 are built and tested on it, and its calibration, SMC delta, threshold and quadrant medians (D47-D49) are interim too. Final training is reserved as the last build step (section 6, "Final training"; TRD section 9.6) and nothing in it is specified or built until the owner hands over the design. Its model must enter through the existing `SetupModel` interface and `champion.json`, after which the Phase 3 commands (`calibrate`, `decision.smc_confirm`, `decision.analogs`) are re-run for it. | The owner's plan separates choosing the model from training it. Keeping the scanner, monitors and dashboard behind the registry means they do not change when the final model arrives, so the rest of the build can go ahead now. Marking the current numbers interim stops the 0.40 threshold and the calibration map from being read as final. |
| D49 | 2026-11-17 | Analogs, the threshold and the quadrant medians (Task 3.3) are fixed in TRD section 10 step 5. The analog pool is XGBoost's 7,633 out-of-sample events in folds 1-4, saved beside the model; a candidate's 200 analogs are the nearest by calibrated probability among pool events whose trade had closed by the as-of date, ties to the most recent. Setup type is the trigger; there is one, the support bounce. The threshold is chosen with the harness rule on the pool's `p_adj`; the medians are each pool event's own estimate as of its signal date. Result: threshold 0.40, medians 10 days and +0.73% ROI. Only the top step of the calibration map (49.0%, raw score 0.452 or more) clears 0.40: 155 of the 7,633 pool events (2%), at +0.78R a trade, against +0.21R for all; on the holdout, 3 of 1,346 events clear it and all three lost. Live scans will mostly return Wait. | The TRD named the analog rule and the medians but not the tie-break, the as-of cut, the setup type or the threshold's scale. Calibrated probability takes only six values, so the tie-break decides which 200 events are used; the most recent are the closest market. Only closed trades are known on the as-of date. The gate compares the threshold with `p_adj`, so it is chosen on that scale. The threshold result is reported, not changed: whether to accept a gate that passes about 2% of events is the owner's call at Checkpoint 3A. |
| D48 | 2026-11-17 | The SMC/ICT delta (Task 3.2) is fixed in TRD section 10 step 3. It is measured on XGBoost's 7,633 out-of-sample events in bake-off folds 1-4 (not the holdout): hit rate per status, the difference against neutral with a 95% paired month-block interval, capped at 0.05 (`SMC_DELTA_CAP`) and set to 0 when the interval includes zero. Result: confirm 678 events at 38.1% against neutral 3,613 at 35.6% (+2.4 points, interval -1.5 to +6.7); conflict 3,342 at 36.0% (+0.3, -1.9 to +2.6). Both deltas are 0, so SMC is display-only: the status is shown on the card and does not move the score. | The TRD set the rule; this records the measurement and the bootstrap it uses, the same paired month-block draws as the selection rule, so a market-wide month that lifts every status alike does not count as evidence. Conflict events did not do worse than neutral, so treating a conflict as a warning would have no backing in the data. |
| D47 | 2026-11-17 | Calibration (Task 3.1) is fixed in TRD section 10 step 2. The isotonic map is fitted on XGBoost's 7,633 out-of-sample predictions from bake-off test folds 1-4 and saved beside the model as `calibration.json`; every step of the map must rest on at least 100 events (`CALIBRATION_MIN_STEP`), small steps being merged into their closer neighbour. The check uses 10 equal-width buckets; a bucket with at least 30 events must sit within 5 points of its realised rate. It is run on data the checked map never saw: folds 2-4 calibrated by maps fitted on earlier folds, and the holdout with the final map. `matplotlib` 3.11.2 is added to draw `reports/calibration.png`. Result: on the holdout the one checked bucket (1,343 events) is 3.6 points off; in the forward check two buckets pass and one (0.20-0.30, 772 events, mostly fold 2 calibrated on fold 1 alone) is 8.2 points off. The map runs from 32.7% to 49.0%: the model cannot rank a setup below about a one-in-three chance. | Plain isotonic regression gave the single highest-scored event its own step at 100%, so any live score above 0.511 would have read as a certain win and ranked first; the forward check showed six buckets off by 12 to 63 points. A 100-event floor keeps each step's standard error near 5 points, the size of the tolerance, and was set from that before rerunning. Checking the final map only on its own fitting data would pass by construction, so the check uses the forward split and the holdout. The one flagged bucket comes from the smallest fitting set (one fold); the final map uses all four. |
| D46 | 2026-11-17 | The mentor reviewed `reports/bakeoff.md` and accepted its result: XGBoost (`xgb` v1, refitted on 2011-2024, `models/registry/champion.json`) is the champion that Phases 3-5 build on. No challenger met the section 4 rule against it, and its advantage over the rule baseline (+0.119R a trade, interval -0.093 to +0.314) is not clear of zero; the report records this as "Nothing beats the rule baseline." The holdout gave XGBoost +0.050R a trade over 79 trades. The rule baseline stays in the registry as the floor every later retrain is compared with. | Approval relayed by the owner after the mentor read the bake-off report and a technical-metrics summary, as the Phase 2 gate requires. The selection rule (D41) kept the incumbent because nothing beat it; recording that the baseline gap is not significant keeps the weak edge visible to Phase 3, where calibration and the gate must not overstate it. |
| D45 | 2026-11-15 | Test results are saved as a report: `python -m tracker.suite_report [-m EXPR]` (`tracker/suite_report.py`) runs pytest in-process, records each test's outcome, time and markers, and writes `reports/test_results.md` with a summary, counts per phase, every gate test, counts per file and every test that did not pass. | The owner asked for the test outcomes in a table in `reports/`. Reports are written by code only (rule 13), so a small recorder writes it instead of a hand copy; it also gives each phase gate a saved, readable test record to attach as tracker evidence. |
| D44 | 2026-11-14 | The bake-off report and champion recording (Task 2.14) are fixed in TRD sections 9.4 and 9.5. The report is rebuilt from the saved result files alone, in the eight TRD sections, and its recommendation is the selection rule's output, not a judgement. Probability quality includes a calibration table in five bands in place of a plot, since reports are text. The champion is refitted on the holdout fold's training rows with its frozen holdout-fold parameters and recorded in `champion.json`, with calibration, threshold and quadrant medians left for Phase 3. | Rebuilding from files means the report can be regenerated and checked without a half-day run. Tying the recommendation to `select_champion` keeps the decision the one fixed before any result existed. Refitting with the holdout-fold parameters uses the same training window and settings the holdout scored, so the champion is the model that was tested. |
| D43 | 2026-11-14 | The holdout lock (Task 2.13) is fixed in TRD section 9.3. The holdout run refuses to start before tuning is frozen or if the event table or harness changed since; it uses only the frozen holdout-fold parameters, and every run is logged with a UTC timestamp, the hashes and the parameters. A second run is refused unless it names the decision-log row that allows it. | Section 4 says the holdout is scored once after tuning is frozen and the run is logged; the lock makes that a property of the code rather than a promise, and the decision id leaves an auditable trail if a re-run is ever justified (for example, a harness flaw that reopens Phase 1). |
| D42 | 2026-11-14 | The fold runs (Task 2.12) are one command, `python -m research.fold_runs`, fixed in TRD section 9.3. Every contender is tuned on every fold including the holdout fold, on validation slices only, and the parameters are frozen in `models/registry/frozen_params.json` (committed, written once) before anything is scored. Folds 1-4 are then scored and saved with the native forecasts and the GARCH ablation, so the report rebuilds without refitting. Tuning is checkpointed per contender and fold. A trial that repeats earlier parameters reuses their score. | The run takes about half a day; a checkpoint keeps a crash from costing it. Tuning the holdout fold now, inside its own training window, means the holdout run in Task 2.13 only applies frozen parameters and touches no tuning. Reusing repeated scores leaves the trial count, and so the equal budget, unchanged while saving hours on two-choice spaces. |
| D41 | 2026-11-14 | The section 4 selection rule is fixed in code (`research/selection.py`, TRD section 9.4) before any result exists. The advantage interval comes from a paired month-block bootstrap; "worse in a regime" means lower expectancy there, and a regime with no trade counts as worse; "holds on the holdout" means a higher holdout mean R. The rule baseline is a challenger like any other. A tie means several challengers pass and none is clearly better than another; it goes to the simplest (rule baseline, GARCH, ETS, ARIMA, XGBoost, LSTM), then the fastest. | The PRD gave the three conditions and the tie-break in words. Writing them as code first, with the commit cited in the report, means the result cannot shape the rule. Pairing the bootstrap by month removes market-wide swings that hit both models alike, which an unpaired comparison would count as noise. Letting the baseline challenge XGBoost makes "nothing beats the rule baseline" an outcome the rule can act on. |
| D40 | 2026-11-14 | Native metrics and the GARCH ablation (Task 2.10) are fixed in TRD section 9.2. Each classical contender's forecast is its own path at the signal date, summed over 1 and 20 days (`NATIVE_HORIZONS`), scored on what followed: MAE against a zero-return random walk for the mean, QLIKE against realised variance for the volatility, with a trailing-variance forecast as a naive yardstick. The ablation runs XGBoost with and without the GARCH feature with the same parameters per fold on the same events. The runner accepts models built per fold. | The PRD named the metrics but not the forecast origins, horizons or yardsticks. Using the contenders' own paths means the native table measures exactly the forecasts that produce their probabilities. A naive variance forecast gives QLIKE a reference point; without one the number cannot be read. The same parameters for both XGBoost variants isolate the feature's effect. |
| D39 | 2026-11-14 | The bake-off runner gets a command for Checkpoint 2B: `python -m research.bakeoff timing` runs all six contenders untuned through fold 1 on 500 test events and writes `reports/bakeoff_timing.md` with measured times and projections for the full run. | The checkpoint asks for fit and scoring times to size the full run; a command in the repo makes that measurement repeatable and code-written, as reports must be. |
| D38 | 2026-11-14 | The LSTM contender (Task 2.9) is fixed in TRD section 9.1. Its input is the last 60 days of 20 daily features (`SEQUENCE_FEATURES`), defined with the same builders as the indicator vector and checked by the lookahead suite. Inputs are normalised on the training windows only. One network per seed (3 seeds) is trained for 15 epochs with Adam on the CPU and the probabilities are averaged. Layers (1-2), hidden size (32-64), dropout and learning rate are tuned. | The TRD said "about 20 normalised features" without naming them; these cover returns, candle shape, trend, momentum, volatility, volume and range, all already defined for the indicator vector. Placing the sequence builder in `features/` puts it under the lookahead suite. A fixed epoch count keeps the tuning budget on the TRD's four parameters. |
| D37 | 2026-11-14 | The ETS contender (Task 2.8) is fixed in TRD section 9.1: AutoETS with additive errors and an additive trend, plain or damped (tuned), on the trailing 500 log closes. The path's daily drift and variance are the day-by-day steps of its own mean forecast and forecast variance, the variance read off its 80% interval. | The TRD named the model form choice and "own error variance" but not how a cumulative log-price forecast becomes daily steps. Differencing the mean and the variance gives each day's drift and spread, so the simulated paths reproduce the model's own forecast distribution at every horizon. Additive error on log price is multiplicative on price, which suits stock prices; any interval level gives the same spread. |
| D36 | 2026-11-14 | The ARIMA contender (Task 2.7) is fixed in TRD section 9.1: AutoARIMA (non-seasonal) on the trailing 500 log returns gives the daily drift, and a zero-mean GARCH(1,1) on its residuals gives the daily volatility, simulated with the shared path simulator. The tuned order search bounds `max_p` and `max_q` (default 3, range 1-5) are in config. ARIMA, ETS and GARCH share one base class for reading prices, fallbacks and saving. | The TRD said "ARIMA mean, GARCH variance" without saying which series the GARCH sees; fitting it to the residuals keeps the volatility from double-counting what the mean already explains. Daily returns are not seasonal, so the seasonal search is off. One base class keeps the three classical models' fallbacks identical. |
| D35 | 2026-11-14 | The shared path simulator and the GARCH contender (Task 2.6) are fixed in TRD section 9.1. Paths are 2,000 per event (`SIM_PATHS`), 60 days, both barriers checked on closes, with the same seed for every event. Barriers are the trade rule's, measured from the signal close because the next open is unknown on the signal date. GARCH is zero-mean GARCH(1,1) on the trailing 500 log returns, normal or Student-t errors (tuned), with the training hit rate as the fallback when a fit is not possible. | The TRD gave the path count, horizon and close-only barriers but not the barrier distances, the shocks or what to do with short histories. The same seed for every event makes each probability depend only on its own data. Early events (2011-12) have fewer than 500 returns, so a fallback is needed; the hit rate is the rule baseline's own answer, so a GARCH that cannot fit is no better or worse than the floor. |
| D34 | 2026-11-14 | The XGBoost contender (Task 2.5) is fixed in TRD section 9.1. It uses the 60 frozen feature columns only, single-threaded with the config seed. Its five tuned parameters (depth, learning rate, trees, row subsampling, class weight) have defaults and search ranges in `config.py` (`XGB_DEFAULTS`, `XGB_SEARCH`), validated on import. A flag drops the GARCH feature for the ablation, under the name `xgb_no_garch`. | The TRD named the parameters but not their ranges, and every number belongs in config. The ranges are the usual ones for a few thousand rows; the log scale for the learning rate spreads trials evenly across orders of magnitude. One thread keeps two fits identical, which the contract suite requires. |
| D33 | 2026-11-14 | The mentor approved the plan as it stands: the contenders are the rule baseline, XGBoost, LSTM, ARIMA, ETS and GARCH (D15), and the common task is the probability that a setup hits its target before its stop, with native forecasting metrics (MAE against a random walk, QLIKE) in a side table. Both open decisions are closed and sub-phase 2B proceeds as planned. | Approval relayed by the owner at Checkpoint 2A, before any contender was built, as the plan required. |
| D32 | 2026-11-14 | Tuning and the contender contract (Task 2.4) are fixed in TRD section 9.3. Every contender is tuned with Optuna's seeded TPE sampler for 50 trials or 2 hours, whichever ends first, on the validation slice only, minimising the Brier score of its probabilities; the harness then picks the threshold as before. A contender with nothing to tune is evaluated once. Every registered contender takes `reader=None` and its hyperparameters as keywords, declares `search_space` (None for the rule baseline), and must pass the contract suite. | The TRD gave the budget but no objective. The Brier score uses every validation event and rewards honest probabilities, which the threshold rule and Phase 3 calibration depend on; tuning on expectancy at the chosen threshold would stack a second selection on the threshold's own and overfit the validation slice. One constructor shape lets the runner tune any contender without naming it. |
| D31 | 2026-11-14 | The bake-off runner (Task 2.3) is fixed in TRD section 9.3. Each fold's test events are sampled once, at most `BAKEOFF_SAMPLE_CAP` (5,000), by calendar month with the fixed seed, and every model is scored on that sample; a fold's unsampled test rows still train the later folds. Each model runs through `run_backtest` one fold at a time, timed by a wrapper that names no model. The results file adds the regime, signal date, threshold and whether the event was taken to the TRD's columns, and carries the event-table, config and harness hashes and the runtimes. | The TRD gave the cap, the stratification and the file but not the rounding or how sampling meets the expanding folds. Dropping unsampled test rows from the whole table would shrink every later training window. The extra columns let the report rebuild expectancy, regime tables and runtimes without refitting; the hashes make results from a changed harness, table or config detectable (Task 2.12). All four test folds currently hold fewer than 5,000 events, so nothing is sampled yet. |
| D30 | 2026-11-14 | The saved event table (Task 2.2) keeps only signals whose whole 60-day label window lies inside the data: signals before the trading day 61 days before the calendar's last day, the same bound as the holdout's end. The per-ticker build in `features/events.py` is unchanged; `research.baseline.build_events` applies the cut. The build writes `reports/event_counts.md`, its run log, with the table's hash and counts per fold and year. | The table keeps resolved trades only, so the last 61 trading days held the quick outcomes and lacked the slow ones (the bias found in the Task 1.23 review). The harness already excluded them; cutting them from the table protects every later user of it, such as the analogs and the retrain. Folds 1-4 and the scored holdout keep exactly the same rows. |
| D29 | 2026-11-14 | The model registry (Task 2.1) is fixed in TRD section 5.3. Contenders are registered by name and imported on demand; saved models are versioned `v1`, `v2`, ... under `models/registry/<name>/`, never overwritten and not committed. `champion.json` has exactly the TRD section 14 fields and is validated on write and on read; its calibration path, threshold and quadrant medians stay null until Phase 3. The model-library import check also catches `importlib.import_module` and `__import__` with a literal name. | The TRD named the registry and the champion fields but not versioning, file layout or validation. Immutable versions let the quarterly retrain keep the old champion beside a challenger; validating on read means a hand-edited or stale `champion.json` fails loudly at boot instead of loading the wrong model. Lazy imports keep `torch` out of every process that only reads the champion's name. |
| D28 | 2026-11-14 | Owner decision on harness review finding 3, option (b). The holdout still trains as of `HOLDOUT_START` (2025-01-01) but scores only signals from 2025-03-27, the 61st trading day of 2025 (`Fold.score_start`, `LABEL_WINDOW_DAYS` trading days after the holdout start). The 92 holdout setups signalled before that date are never scored; 1,346 remain up to 2026-08-17. Folds 1-4 are unchanged. | 47 fold 4 test trades close in early 2025 (the last on 2025-02-06), so their outcomes, which guide tuning in Phase 2, use holdout-period prices. Starting holdout scoring after the latest possible fold 4 exit removes the overlap at the cost of about 6% of holdout setups. Accepting and disclosing it (a) left a known leak; dropping late fold 4 trades (c) would bias the 2023-24 results toward quick trades. |
| D27 | 2026-11-14 | Harness rules for sub-phase 1D are fixed in TRD section 8. Folds come from `REGIMES`, with half-open windows, trading days taken from the benchmark, and the holdout returned only on request. The purge drops the last 60 trading days before a test start and also any row whose stored exit is on or after it. The validation slice is the last 20% of a training window's trading days (`VALIDATION_FRACTION`), and the rows fitted before it are purged against it the same way. Each fold fits on the rows before the validation slice, picks the threshold on the validation slice (the candidate from 0 to 0.95 in steps of 0.05 with the best mean R over at least 30 trades, otherwise 0), refits on the whole training window and scores the test period one date at a time. Every fit and every simulated date runs inside `data.db.simulated_asof`, which refuses any price read with a later as-of. Trades are settled again by `simulate_trade`, not copied from the event table. A win is a trade with R above zero, so a timeout counts by its realised R. The 95% interval of expectancy comes from 2,000 resamples of whole calendar months by signal date, seeded, for each regime separately. Drawdown comes from a closed-trade equity curve risking 1% of equity per trade with at most 10 trades open; it is a research measure, not position sizing, so D17 stands. The backtest report is Markdown in `reports/`, with one table per tested regime. The rule baseline re-checks the support bounce and the uptrend from prices up to each signal date and predicts the training hit rate; since every event already passes that rule, it takes every event, and `research/baseline.py` runs it on the full event table. The chart draws the last 250 bars with swings on their confirmation date and only the zones touched in view, and inlines Lightweight Charts v4.2.0 so nothing loads from the network; screenshots come from headless Edge or Chrome, so no new package is needed. The harness review (Task 1.23) ended the holdout 61 trading days before the last data date, so it scores only signals whose outcome is known, and made the event table's trade columns always numeric; `reports/harness_review.md` lists one open question for the owner (fold 4 outcomes reach into early 2025). | TRD 8.1 gave the fold table and the 60-day purge but not how to count it or where the validation slice starts. Counting in trading days matches the label window; the exit check makes the purge exact even at the boundary; purging the fit rows against the validation slice keeps threshold choice free of the same leak. The TRD said thresholds come from validation data but gave no rule; maximising validation expectancy matches the primary metric, and the 30-trade floor stops a threshold being picked on a handful of trades. Refitting on the whole window uses the most recent data for the test. The as-of cap had to work for models that call `get_ohlcv` themselves (TRD 5.3), so it sits in the reader. |
| D26 | 2026-11-13 | Funnel rules for sub-phase 1C are fixed in TRD section 7.2, with their parameters in `config.py`. Each stage is measured and judged separately and returns pass or fail with a reason. Stage 1 uses 20-day averages for both traded value and volume, so one quiet day does not drop a liquid stock. Stage 2's "higher highs and higher lows" is the confirmed-swing trend from `trend_state`. Stage 3 compares 126-trading-day returns of the stock and NIFTY 50 over the same two dates. Stage 4: rising volume is the 5-day average above the 20 days before it; a breakout is a close above the prior 20-day high on at least 1.5x average volume; heavy selling is a close 2% or more down on at least 1.5x average volume in the last 5 days; RSI(14) must lie in [20, 80]. A quarantined ticker is excluded from a scan rather than counted as a stage failure. The event trigger is a confirmed support bounce (`price_action.support_bounce`): a touch of the nearest support zone in the last 3 bars, no close below it, and a bullish close above it. After an event the ticker's next 10 trading days are blocked. Regimes are the fold periods (2011-16, 2017-18, 2019-20, 2021-22, 2023-24, holdout). The event table keeps resolved trades only and carries the trade's outcome, dates, risk and return besides the label. | The TRD gives the thresholds but not the exact measurements; a single-day volume test would flicker in and out, and reusing `trend_state` keeps one definition of an uptrend. "Rising volume" and "heavy selling" had no definition; these are the usual ones and are held in config. The trigger was named but not defined; putting it in `price_action.py` keeps rule 1 visible and puts it in the lookahead suite. |
| D25 | 2026-11-13 | Feature definitions for sub-phase 1B are fixed in TRD section 7.1, with their parameters in `config.py`. Swings use 3 bars each side and are dated at confirmation, 3 bars after they form. Zones group confirmed swings within 1.5% of each other and exist from the second touch. Six candle patterns are detected (no doji), and trend comes from the last two confirmed swing highs and lows. Fair value gaps need at least 0.2% of price; an order block is the last opposite candle within 5 bars before a candle whose body is at least 1.5 x ATR. SMC status is a points score (structure, recent sweep, premium/discount, price in a gap or block): +2 or more confirms, -1 or less conflicts. The model feature vector is the 60 indicator columns named in `FEATURE_COLUMNS`, including the GARCH(1,1) forecast, whose fit stays in `models/volatility.py` and is passed into the feature builder; price action and SMC are not model inputs. Every public feature function is registered and must pass the lookahead check on 20 real tickers. | The TRD named the features but not their exact rules; without one written definition the event table, the rule baseline and the chart could each detect a different swing. |
| D24 | 2026-11-13 | A stock with bad days in its price history (missing values, gaps over 7 days, impossible bars, or moves over 50%) is used only from the day after its last bad day. It is quarantined only if less than a year of fresh, clean data remains. Prices are never edited. | Owner's call (option B). The strict rule quarantined 1,527 of 4,340 stocks, most for one bad day in 12 years. The new rule keeps 3,690 usable (877 of them from a later date, median 4.6 clean years) and still keeps every bad day out of the backtest. The cut-off is set by later data errors, not by returns, so it does not select on performance. |
| D23 | 2026-11-13 | Universe rules: equity shares only (ISIN `INE` with security type `01`); NSE series EQ, BE and BZ; SME boards on both exchanges left out; BSE names taken from the last 5 daily bhavcopies. First build: 4,340 companies, not v1's 5,366. | BSE's scrip-list API refuses scripted access, but its bhavcopy files download. The ISIN rule removes ETFs, DVR classes, rights entitlements, InvITs and bonds. NSE's main list already leaves out its SME board, so BSE's is left out too; SME stocks rarely pass the liquidity filter. |
| D22 | 2026-11-13 | Reopening a phase also reopens every later phase that was started, and clears their evidence. | Later phases are built on the flawed one (for example, bake-off results on a reopened harness), so their evidence must be produced again. |
| D21 | 2026-11-13 | Technical indicators are hand-coded in `features/ml_features.py`; no indicator library is used. | `ta` 0.11 no longer builds on current setuptools and pandas-ta is unmaintained. Hand-coded formulas are checked against hand-worked reference values (Task 1.10). |
| D20 | 2026-11-12 | No v1 assets are salvaged: the universe, the price lake and the labelled news set are all rebuilt, and the repository has no v1 archive folder. | Owner's call (plan decision P2): no v1 assets are available. |
| D19 | 2026-11-12 | TRD defaults are final: close-based stop, holdout from 2025-01-01, cost of 0.20% per side including slippage. | Owner's call (plan decision P3). Closes the stop-rule, holdout and cost open decisions. |
| D18 | 2026-11-12 | Build follows `tasks/plan.md`: 17 sub-phases, work stops for an owner report after each one, commits are made per task, and `docs/FILE_GUIDE.md` describes every file. | Owner's call: smaller steps with a review point after each, and a plain map of the repository. |
| D17 | 2026-11-12 | Capital allocator removed from v2. No position sizing; paper trades are tracked in R and percent. | Owner's call. An allocator can be added later if wanted. |
| D16 | 2026-11-12 | Stage 5 debt-to-equity veto tightened from 500 to 200 (2x debt); banks, NBFCs and insurers are exempt. | Owner's call: 5x debt was too loose. Live-only filter, so backtests are unaffected. |
| D15 | 2026-11-12 | Contenders are the rule baseline, XGBoost, LSTM, ARIMA, ETS and GARCH. Logistic regression and LightGBM are dropped. | Owner's call: keep the bake-off to the models the mentor asked about. |
| D14 | 2026-11-12 | Output cap raised from 3 to 5 candidates per scan. | Owner's call. The quality gate is unchanged, so a scan can still return fewer than 5, or Wait. |
| D13 | 2026-11-12 | Success is gated on expectancy after costs; 70-75% win rate is an aspiration. | At 1:3 the break-even is 25%; gating on 70% invites overfitting. |
| D12 | 2026-11-12 | Runtime state lives in one SQLite database. | Four threads sharing JSON files can corrupt or misread state. |
| D11 | 2026-11-12 | One trade rule for label, backtest and live monitor; stop clipped to 4-5%, target 3x risk. | v1 labelled on fixed 15%/5% but traded on ATR stops, and quoted a 12-30% target that 3x a 4-5% stop cannot produce. |
| D10 | 2026-11-12 | Retrain quarterly or on drift; challenger must beat champion. | Replaces two conflicting v1 rules (per closure in the PRD, quarterly in the code). |
| D9 | 2026-11-12 | Sentiment and fundamentals are live-only overlays. | No point-in-time history is available from free sources. |
| D8 | 2026-11-12 | One 60-day label; no separate horizon models. | Matches what was actually trained; keeps validation honest. |
| D7 | 2026-11-12 | The model is a pluggable slot; the bake-off picks the champion. | Mentor's request to evaluate other models against XGBoost. |
| D6 | 2026-11-12 | Rebuild from scratch; v1 code archived read-only. | Documentation and code had diverged too far to trust. |
| D5 | 2026-11-09 | Dashboard is Streamlit. | Meets the live local dashboard need. |
| D4 | 2026-11-09 | Reasoning LLM is local Qwen2.5 through Ollama. | Free, private, works offline. |
| D3 | 2026-11-09 | Setup scans are on demand only. | Keeps Yahoo request volume low. |
| D2 | 2026-11-09 | Universe is the full NSE + BSE list, 5,366 companies. | Matches the intended scope. |
| D1 | 2026-11-09 | Minimum risk-reward is 1:3. The rule baseline now uses 1:3 as well. | One rule for every contender makes the bake-off comparable. |

**Open decisions**

- [x] Confirm the contender list with the mentor. Closed by D33.
- [x] Confirm the mentor accepts barrier-hit probability as the common task, with native forecast metrics as a side table. Closed by D33.

## 12. Documentation rules

Three living documents: this PRD, the TRD (which holds the flow diagram) and `CLAUDE.md` in the repo. Two working files sit beside them: `docs/FILE_GUIDE.md`, a short description of every file, and `tasks/plan.md` with `tasks/todo.md`, the build plan and task list. Everything else is either generated or static.

1. A change to an interface, a parameter, a threshold or the flow updates the TRD in the same session, and adds a row to the decision log here.
2. `config.py` is the source of truth for every number. If a document and the config disagree, the config wins and the document is fixed that day.
3. Every phase gate carries one more item than listed in section 6: PRD, TRD and flow diagram match the code as built.
4. The flow diagram is redrawn whenever a module is added, removed or renamed.
5. Each session starts by reading `CLAUDE.md`, the tracker and the open phase's gate, and ends by updating the tracker.
6. A file that is added, renamed or removed is updated in `docs/FILE_GUIDE.md` in the same commit.
7. Work stops after each sub-phase in `tasks/plan.md` for a report to the owner, and resumes on the owner's word.
8. Reports and the tracker are produced by code and saved under `reports/` and `tracker/`. They are evidence, not documentation, and are never edited by hand.
