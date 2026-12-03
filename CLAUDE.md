# CLAUDE.md — Trading System constitution

Read this first in every coding session. It names every module and public function, and the rules that must not be reversed. If this file, a document and `config.py` disagree, `config.py` wins and the documents are fixed in the same session.

## Start and end of every session

1. Read this file, `tracker/phase_status.json` (`python -m tracker status`) and the open phase's gate in `tasks/todo.md`.
2. Work the next unticked task in `tasks/todo.md`, test first.
3. **Stop and report after every sub-phase** (checkpoint or gate). Do not start the next sub-phase until the owner says so.
   Owner exception for the three-day sprint (D72, 25 Nov 2026): Phase 5 code starts before Gate 4 closes; Checkpoints 5A and 5C are reported briefly without stopping; Checkpoint 5B and every gate still stop.
   Owner decision D80 (25 Nov 2026): the paper is submitted in January 2027, so Gate 5 closes on the built system; the three-month paper-trading period and the go/no-go (Tasks 5.15-5.16) move to sub-phase 5E after the submission. Never describe backtest or holdout results as a live track record.
   D93 (3 Dec 2026): the paper-trading period (5E, Tasks 5.15-5.16) is dropped; nothing is left to build for it. The stability log and paper report stay built.
   D94 (3 Dec 2026): "v2" names the project only inside the docs (PRD, TRD and their file names); the dashboard, launcher, shortcut, lock file, package and code say "Trading System". A model version such as `xgb v2` is not the project name and stays.
   Launcher (D93): `start_trading.bat`, the desktop shortcut "Trading System"'s target, starts the system if needed and opens the dashboard.
   D85 (26 Nov 2026): no automatic retrain before `AUTO_RETRAIN_HOLD_UNTIL` (2027-02-01), so xgb v2 stays the champion the paper describes.
   D81 (26 Nov 2026): research reads the frozen snapshot `data/lake_research/` (prices to 2026-11-25), never the live lake the weekly refresh rewrites; a new snapshot needs a new decision.
4. End by updating the tracker through `python -m tracker`, never by hand.

## Rules that must not be reversed

These come from PRD section 3 and TRD section 5.5. Changing one needs a new decision-log row in the PRD, signed off by the owner.

1. **Price action originates every signal.** An event exists only when a ticker passes funnel stages 1-4 and shows a price-action trigger.
2. **SMC/ICT only confirms or downgrades** a candidate that already exists. No SMC function produces events.
3. **No autonomous execution.** The system never places, sizes or closes a real order. Paper trades are tracked in R and percent only; there is no capital allocator (D17).
4. **No model library imports outside `models/`.** `xgboost`, `torch`, `statsforecast`, `arch` and `transformers` (D68) are imported only inside `models/`. Lanes 4-7 load the champion through `models/registry/champion.json`.
5. **No data read past the as-of date.** `data/db.get_ohlcv` is the only read path for prices and raises `LookaheadError` when `end > asof`. It also refuses quarantined tickers and starts trimmed ones at their `usable_from` date (D24); only the quality gate and the price top-up's merge (D86, which rewrites the whole file) pass `raw=True`. Features are dated at confirmation, never at the swing bar.
6. **One trade rule.** Labels, the backtest harness and the live position monitor all call `core/trade_rule.simulate_trade`.
7. **No random train/test split** anywhere. Only the expanding, purged walk-forward folds in `research/harness.py`.
8. **The holdout (from `HOLDOUT_START`) is scored once**, after all tuning is frozen, and the run is logged.
9. **Sentiment and fundamentals are live-only.** They never enter training, labels or backtests (D9).
10. **The LLM adds no number.** Every figure in generated text must appear in the input JSON, or the text is discarded.
11. **All runtime state lives in `state.sqlite`.** SQL write statements exist only in `core/state.py`.
12. **Every number lives in `config.py`**, which validates itself on import. No magic numbers in modules.
13. **Reports and the tracker are written by code** and never edited by hand.

## Working rules (owner, 12 Nov 2026)

- One commit per task; tests and the code they cover go in the same commit. Never commit `data/lake/`, `events.parquet` or `state.sqlite`.
- A change to an interface, parameter, threshold, module name or flow updates the TRD, adds a PRD decision-log row, and updates this file and `tasks/plan.md` in the same session.
- A file that is added, renamed or removed updates `docs/FILE_GUIDE.md` in the same commit.
- No test is skipped, deleted or weakened to reach green. A later phase that breaks an earlier test reopens that phase.
- **Final training is reserved (D50).** The bake-off selected the model; the final training will use federated learning, which the owner is designing. `xgb` v1 is an interim champion. Do not plan or build federated training until the owner hands over the design (PRD section 6 "Final training", TRD 9.6); keep everything behind `SetupModel` and `champion.json` so the final model drops in.

## Environment and commands

- Python 3.11 in `.venv` (`.venv\Scripts\python.exe`). Exact versions in `requirements.txt`; not changed mid-phase.
- Fast loop: `pytest tests/test_<module>.py`
- Before every commit: `pytest -m "not slow and not network"`
- Sub-phase checkpoint: `pytest -m "not network"`
- Phase gate: `pytest -m "phaseN and gate"`, then `pytest`
- Markers (registered, `--strict-markers`): `integration`, `slow`, `network`, `gate`, `phase0`-`phase5`.

## Conventions

- **OHLCV frames** have a `DatetimeIndex` named `date` (sorted, unique, trading days only) and columns `open`, `high`, `low`, `close`, `volume` in that order. `volume` is an integer.
- **Percent parameters** ending in `_PCT` are in percentage points: `RISK_MIN_PCT = 4.0` means 4%.
- **Times** are timezone-aware. Market time is IST (`core.calendar.IST`, UTC+05:30).
- **Network access** (Yahoo, news feeds, Ollama) sits behind injectable functions; tests use fakes and never touch the network unless marked `network`.
- **Seeds** come from `config.SEED`. Reports contain no timestamps or unordered iteration, and print the survivorship note, the event-table hash and `config.config_hash()`.

## Public functions

Signatures fixed by the TRD. Changing one is an interface change (see Working rules).

```python
# config.py
def parameters() -> dict[str, object]: ...
def config_hash(params: Mapping[str, object] | None = None) -> str: ...   # PARAMETER_SPEC only
def runtime_parameters() -> dict[str, object]: ...   # RUNTIME_SPEC (D84): intervals, poll, port; validated, not hashed

# core/trade_rule.py  (TRD 5.2) — imports only config, pandas, numpy
def simulate_trade(ohlcv: pd.DataFrame, signal_date: pd.Timestamp) -> TradeResult: ...
def iter_replay(ohlcv: pd.DataFrame, signal_date: pd.Timestamp) -> Iterator[TradeResult]: ...
def replay_trade(ohlcv: pd.DataFrame, signal_date: pd.Timestamp) -> TradeResult: ...
def wilder_atr(ohlcv: pd.DataFrame, period: int | None = None) -> pd.Series: ...
# TradeResult.outcome: target | stop | timeout | open | no_trade; .label is 1 only on target

# features/price_action.py  (TRD 7.1) — list functions take asof; it filters the full result
def find_swings(ohlcv: pd.DataFrame, asof=None, bars: int | None = None) -> pd.DataFrame: ...
# columns kind, swing_bar, confirmed_at, price; known at confirmed_at = swing_bar + SWING_BARS bars
def find_zones(ohlcv: pd.DataFrame, asof=None) -> pd.DataFrame: ...   # kind, low, high, touches, known_at, last_touch_at
def zone_features(ohlcv: pd.DataFrame) -> pd.DataFrame: ...   # per date: nearest support and resistance
def candle_patterns(ohlcv: pd.DataFrame) -> pd.DataFrame: ...   # 0/1 per name in CANDLE_PATTERNS
def trend_state(ohlcv: pd.DataFrame) -> pd.Series: ...   # up | down | sideways, from confirmed swings
def support_bounce(ohlcv: pd.DataFrame) -> pd.Series: ...   # the event trigger (TRD 7.3, D26)

# features/smc_features.py  (TRD 7.1) — confirms or downgrades only; produces no events
def fair_value_gaps(ohlcv: pd.DataFrame, asof=None) -> pd.DataFrame: ...   # kind, first_bar, confirmed_at, bottom, top, filled_at
def order_blocks(ohlcv: pd.DataFrame, asof=None) -> pd.DataFrame: ...      # kind, ob_bar, confirmed_at, bottom, top, broken_at
def liquidity_sweeps(ohlcv: pd.DataFrame, asof=None) -> pd.DataFrame: ...  # kind, swing_bar, confirmed_at, level
def structure_breaks(ohlcv: pd.DataFrame, asof=None) -> pd.DataFrame: ...  # kind (bos|choch), direction, swing_bar, confirmed_at, level
def premium_discount(ohlcv: pd.DataFrame) -> pd.Series: ...                # 0 at swing low, 1 at swing high
def smc_status(ticker: str, date, *, ohlcv=None, reader=None) -> str: ... # confirm | neutral | conflict, for an existing event

# features/funnel.py  (TRD 7.2, D26) — measures per date, then thresholds from config
def funnel_measures(ohlcv: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame: ...
def funnel_stages(measures: pd.DataFrame) -> pd.DataFrame: ...   # stageN, stageN_reason, passed, failed_stage, reason
def funnel_frame(ohlcv: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame: ...   # measures joined with stages
def run_funnel(asof, tickers: list[str] | None = None, *, reader=None) -> FunnelResult: ...
# FunnelResult: asof, survivors, stage_counts (input, excluded, stage1-4 rejected, passed), verdicts, excluded

# features/events.py  (TRD 7.3, 14) — event = funnel pass + support_bounce, cool-off, label from simulate_trade
def build_event_table(tickers: list[str] | None = None, *, asof=None, reader=None, vol_forecast=None) -> pd.DataFrame: ...
def ticker_events(ticker: str, ohlcv: pd.DataFrame, benchmark: pd.DataFrame, *, vol_forecast=None) -> pd.DataFrame: ...
def select_events(passed: pd.Series, trigger: pd.Series) -> pd.DatetimeIndex: ...
def regime_of(dates) -> np.ndarray: ...
def event_table_hash(events: pd.DataFrame) -> str: ...
def save_event_table(events: pd.DataFrame, path: Path | None = None) -> str: ...   # Parquet + hash in metadata
def load_event_table(path: Path | None = None) -> tuple[pd.DataFrame, str]: ...   # raises EventTableError on mismatch

# features/__init__.py — every public feature function is registered: name -> (function, "frame" | "asof")
FEATURE_FUNCTIONS: dict[str, tuple[Callable, str]]

# features/ml_features.py  (TRD 7.1) — columns are config.FEATURE_COLUMNS, in order
def indicator_vector(ohlcv: pd.DataFrame, vol_forecast=None, garch_dates=None) -> pd.DataFrame: ...
def sequence_features(ohlcv: pd.DataFrame) -> pd.DataFrame: ...   # config.SEQUENCE_FEATURES per date, the LSTM's inputs (D38)

# models/volatility.py — passed into indicator_vector as vol_forecast; features/ never imports arch
def garch_vol_forecast(log_returns: pd.Series, horizon: int) -> float: ...   # % over horizon days

# models/base.py  (TRD 5.3)
class SetupModel(Protocol):
    name: str
    def fit(self, events: pd.DataFrame, asof: pd.Timestamp) -> None: ...
    def predict_proba(self, events: pd.DataFrame) -> pd.Series: ...
    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> "SetupModel": ...

# data/  (TRD 6)
def get_ohlcv(ticker: str, start: date | None, end: date, asof: date) -> pd.DataFrame: ...
def simulated_asof(day) -> ContextManager: ...   # harness: inside it, any read with a later asof raises
def sync_universe_data(tickers: list[str] | None = None, full: bool = False) -> SyncReport: ...
def top_up_universe_data(tickers=None, *, now=None, download=None, store=None, lake_dir=None, universe=None, sleep=time.sleep) -> TopUpReport: ...   # D86: last PRICE_TOP_UP_LOOKBACK_DAYS; a moved close -> full download
def download_end(now) -> date: ...   # Yahoo's exclusive end: no day's bar before PRICE_TOP_UP_AFTER IST
def run_quality_gate() -> QualityReport: ...
def use_research_lake(on: bool = True) -> None: ...   # D81: reads that name no lake use the frozen snapshot; research mains call it first
def research_lake() -> ContextManager: ...   # the same, for one block (tests: the research_lake fixture)
# data/snapshot.py  (D81) — python -m data.snapshot freeze --decision D<n> | verify; data/lake_research/, reports/research_snapshot.md
def freeze(*, source=None, target=None, decision_id: str, report_path=None) -> dict: ...   # copy, quality gate on the copy, MANIFEST.json
def verify(target=None) -> dict: ...   # SnapshotError if any file changed

# research/harness.py  (TRD 8, D27) — expanding purged folds; windows are [start, end)
def make_folds(trading_days=None, *, include_holdout: bool = False, reader=None) -> list[Fold]: ...
def split_fold(events: pd.DataFrame, fold: Fold) -> FoldSplit: ...   # fit, validation, train, test
# Fold: name, regime, train_start, fit_end, validation_start, train_end, test_start, score_start, test_end
#   holdout (D28): trains against test_start = HOLDOUT_START, scores from score_start (LABEL_WINDOW_DAYS trading days later),
#   test_end LABEL_WINDOW_DAYS + 1 trading days before the calendar's end; folds 1-4: score_start == test_start
def run_backtest(model: SetupModel, events: pd.DataFrame, folds: list[Fold]) -> PerformanceReport: ...   # also *, reader=
def choose_threshold(proba: pd.Series, r_multiple: pd.Series) -> float: ...   # validation slice only
def performance_summary(trades: pd.DataFrame) -> pd.DataFrame: ...   # overall + per regime; SUMMARY_COLUMNS
def month_block_bootstrap(r_multiple, signal_dates) -> np.ndarray: ...   # BOOTSTRAP_DRAWS means, whole calendar months
def equity_curve(trades: pd.DataFrame) -> EquityCurve: ...   # drawdown only: 1% risk, at most 10 open (equity, taken, max_open, max_drawdown_pct)
# PerformanceReport: model_name, folds (FoldResult: fold, threshold, counts), predictions, trades, summary, event_table_hash, config_hash

# models/registry/__init__.py  (TRD 5.3, 14, D29) — lanes 4-7 reach a model only via load_champion
CONTENDERS: dict[str, str]   # name -> "module:Class", imported on demand; the contract suite runs over it
def contender_class(name: str) -> type: ...
def save_model(model: SetupModel, version: str | None = None, *, root=None) -> str: ...   # REGISTRY_DIR/<name>/<vN>/model, never overwritten
def load_model(name: str, version: str, *, root=None) -> SetupModel: ...
def versions(name: str, *, root=None) -> list[str]: ...
def write_champion(champion: Champion, *, root=None) -> Path: ...   # validated, sorted JSON
def write_frozen_params(params: dict, *, event_table_hash, config_hash, harness_hash, root=None) -> Path: ...   # once (D42)
def read_frozen_params(*, root=None) -> dict: ...   # RegistryError if tuning is not frozen
def rebind_frozen_params(*, decision_id, event_table_hash, config_hash, harness_hash, root=None) -> Path: ...   # D81: same params, new hashes, old under rebound
def read_champion(*, root=None) -> Champion: ...   # RegistryError if missing or malformed
def load_champion(*, root=None) -> SetupModel: ...
# Champion: model_name, version, model_path, calibration_path, threshold, quadrant_medians, trained_through, event_table_hash

# models/contenders/rule_baseline.py  (TRD 9.1) — the floor
class RuleBaseline:   # SetupModel; RuleBaseline(reader=None); fires(ticker, signal_date) -> bool; hit_rate

# models/path_sim.py  (TRD 9.1, 9.2, D35) — closes only; SIM_PATHS paths, LABEL_WINDOW_DAYS days, SEED for every event
def hit_probability(sigma, up: float, down: float, *, mu=0.0, df=None, n_paths=None, n_days=None, seed=None) -> float: ...
def trade_barriers(ohlcv: pd.DataFrame, signal_date) -> tuple[float, float]: ...   # log distances, from the signal close
def trailing_log_returns(ohlcv: pd.DataFrame, signal_date, n: int) -> pd.Series: ...
# models/volatility.py: garch_variance_path(log_returns, horizon, dist="normal") -> (daily sigma, Student-t df or None)
class PathContender:  # base of ARIMA, ETS, GARCH (D36): subclass sets name, search_space, params; path(history) -> (mu, sigma, df); fallback = training hit rate
# models/base.py: suggest(trial, search) -> dict   # one trial's parameters from a config (name, low, high, int|float|log) tuple

# models/contenders/arima.py  (TRD 9.1, D36) — AutoARIMA mean on trailing GARCH_WINDOW returns, GARCH(1,1) on its residuals
class ArimaContender:  # ArimaContender(reader=None, **params); max_p, max_q from ARIMA_DEFAULTS / ARIMA_SEARCH

# models/contenders/ets.py  (TRD 9.1, D37) — AutoETS "AAN" on trailing GARCH_WINDOW log closes, own forecast variance
class EtsContender:  # EtsContender(reader=None, *, form=None); form in ETS_FORMS (additive | damped)

# models/contenders/lstm.py  (TRD 9.1, D38) — last SEQUENCE_DAYS of sequence_features; LSTM_SEEDS nets averaged; CPU
class LstmContender:  # LstmContender(reader=None, **params); layers, hidden, dropout, learning_rate from LSTM_DEFAULTS / LSTM_SEARCH; sequences(events), member_proba(events)

# models/contenders/garch.py  (TRD 9.1, D35) — zero drift, GARCH(1,1) on trailing GARCH_WINDOW returns; fallback = training hit rate
class GarchContender:  # GarchContender(reader=None, *, dist=None); dist in GARCH_DISTS

# models/contenders/xgb.py  (TRD 9.1, D34) — FEATURE_COLUMNS only; reads no prices
class XGBContender:  # XGBContender(reader=None, *, use_garch=True, **params); params from XGB_DEFAULTS / XGB_SEARCH; use_garch=False -> name "xgb_no_garch"

# research/baseline.py — python -m research.baseline [--rebuild]
def build_events(path=None, *, tickers=None, asof=None, reader=None) -> tuple[pd.DataFrame, str]: ...   # cut by resolvable (D30)
def resolvable(events: pd.DataFrame, trading_days) -> pd.DataFrame: ...   # signals before days[-(LABEL_WINDOW_DAYS + 1)]
def run_baseline(events: pd.DataFrame, *, reader=None, report_path=None, universe_date=None, trading_days=None) -> PerformanceReport: ...

# research/bakeoff.py  (TRD 9.3, D31) — names no contender; one sample per fold for every model
def run_bakeoff(models: list[SetupModel], events: pd.DataFrame, folds: list[Fold] | None = None, *, reader=None, sample_cap=None) -> BakeoffResult: ...
def sample_test_events(test: pd.DataFrame, cap: int | None = None, seed: int | None = None) -> pd.DataFrame: ...   # by month, SEED
def write_results(result: BakeoffResult, path: Path | None = None) -> Path: ...   # reports/bakeoff_results.parquet + hashes
def load_results(path: Path | None = None) -> tuple[pd.DataFrame, dict]: ...
def harness_hash() -> str: ...   # research/harness.py + core/trade_rule.py
def main(argv=None) -> int: ...   # python -m research.bakeoff timing [--sample N] [--fold NAME] -> reports/bakeoff_timing.md (D39)
# BakeoffResult: results (RESULT_COLUMNS), reports (per model), runtimes, samples, event_table_hash, params (model -> fold -> params)
class PerFold:   # PerFold(name, build: Callable[[Fold], SetupModel], params={}) — a model built per fold (D40)

# research/native_metrics.py  (TRD 9.2, D40) — forecasts at the signal date, scored on what followed
def forecast_rows(model, events: pd.DataFrame, *, reader=None, scoring_asof=None) -> pd.DataFrame: ...   # FORECAST_COLUMNS
def native_table(rows: pd.DataFrame) -> pd.DataFrame: ...   # model, horizon, n, mae, mae_random_walk, mae_ratio, qlike, qlike_naive
def mae_vs_random_walk(actual, forecast) -> dict: ...
def qlike(forecast_var, realised_var) -> float: ...
def garch_ablation(events, folds=None, *, reader=None, sample_cap=None, params=None) -> BakeoffResult: ...   # xgb vs xgb_no_garch

# research/tuning.py  (TRD 9.3, D32) — same budget for all: TUNING_TRIALS or TUNING_HOURS, Brier on validation only
def tune(build: Callable[..., SetupModel], space: Callable | None, events: pd.DataFrame, fold: Fold, *, n_trials=None, hours=None, clock=time.monotonic) -> TuningResult: ...
def brier_score(proba: pd.Series, label: pd.Series) -> float: ...
# TuningResult: best_params, best_value, trials, seconds, stopped_by (trials | time | no_space), history; to_dict / from_dict
# Contender contract (tests/test_contender_contract.py): name == registry key; cls(reader=None, **params); search_space None or trial -> params

# models/calibration.py  (TRD 10 step 2, D47) — isotonic map, every step on >= CALIBRATION_MIN_STEP events
def fit_calibration(proba, label, *, min_step: int | None = None) -> Calibration: ...
def bucket_table(proba, label, *, buckets=None, min_trades=None, tolerance_pct=None) -> pd.DataFrame: ...   # bucket, low, high, n, mean_predicted, realised, gap_points, checked, off
# Calibration: x, y (breakpoints), n; transform(proba) -> np.ndarray; save(path); Calibration.load(path)   # <name>/<version>/calibration.json

# decision/smc_confirm.py  (TRD 10 step 3, D48) — python -m decision.smc_confirm; rates existing events only
def event_statuses(events: pd.DataFrame, *, status_fn=None, reader=None) -> pd.Series: ...   # confirm | neutral | conflict per row
def estimate_delta(label, status, signal_date) -> SmcDelta: ...   # paired month-block interval; 0 if it includes zero; capped at SMC_DELTA_CAP
def measure_smc_delta(events, results, *, model_name, fold_names, status_fn=None, reader=None) -> tuple[SmcDelta, pd.DataFrame]: ...   # folds 1-4 only
def render_smc_delta(delta, *, event_table_hash, universe_date, model_name="xgb", version="v1") -> str: ...   # reports/smc_delta.md
# SmcDelta: effects (StatusEffect: status, n, hit_rate, diff, low, high, delta), n_events; effect(s), scored, adjust(p_cal, status), save, load   # <name>/<version>/smc_delta.json

# decision/analogs.py  (TRD 10 step 5, D49) — python -m decision.analogs; pool, threshold, quadrant medians
def analog_pool(results, events, calibration, *, model_name, fold_names, delta=None, statuses=None) -> pd.DataFrame: ...   # POOL_COLUMNS, folds 1-4 only
def find_analogs(pool, p_cal: float, asof, *, setup_type=SETUP_TYPE, k=None) -> pd.DataFrame: ...   # ANALOG_COUNT nearest, closed by asof, ties to most recent
def estimate(analogs) -> AnalogEstimate: ...   # predicted_roi_pct (mean return), expected_days (median among winners), n, winners
def quadrant(predicted_roi_pct, expected_days, medians) -> str: ...   # "less|more time, high|low ROI"
def historical_medians(pool) -> dict: ...   # expected_days, predicted_roi_pct
def complete_champion(pool, *, registry_root=None) -> Champion: ...   # threshold on p_adj, medians; analog_pool.parquet beside the model

# decision/gate.py  (TRD 10 step 4, D51) — pure; equality (and float rounding at a bound) passes
def check_gate(*, p_adj, rr, risk_pct, target_pct, threshold) -> GateResult: ...   # passed, failed (GATE_CHECKS: probability, rr, risk, target)
def trade_measures(entry, stop, target) -> dict: ...   # risk_pct, rr, target_pct

# data/fundamentals.py  (TRD 11.4, D52) — live only; never imported by features, models, research or core
def get_fundamentals(ticker, as_of, *, store=None, fetch=None) -> dict | None: ...   # day's snapshot, stored or fetched; as_of + METRICS + financial_exempt
def latest_fundamentals(ticker, *, store=None, asof=None) -> dict | None: ...
def snapshot_from_info(info) -> dict: ...   # Yahoo info -> metrics; financial_exempt 1/0/None from FINANCIAL_EXEMPT_INDUSTRIES

# decision/vetoes.py  (TRD 7.2 stage 5, 11.2, D16, D52, D66) — live scans only
def stage5(ticker, *, snapshot, store, now) -> VetoResult: ...   # ticker, vetoed, reasons (debt_to_equity, pe, event), flags, quality, events
def fundamentals_veto(snapshot) -> tuple[reasons, flags]: ...   # missing data flags, never vetoes
def event_veto(ticker, *, store, now) -> list[str]: ...   # news_events: confirmed, impact.severity high|critical, within EVENT_VETO_HOURS
def active_alerts(ticker, *, store) -> list[str]: ...   # news_events sent as alerts (alerted_at set), not acknowledged; the card's active_alerts (D66)

# agents/news_agent.py  (TRD 11.1, Tasks 4.2 and 4.6, D58, D65) — ingestion, the cycle that writes news_events, alerts
def fetch_feeds(feeds=None, *, fetch=None, now=None) -> FetchResult: ...   # items (tier from config.NEWS_FEEDS), failures, dropped_old
def tracked_tickers(store) -> list[str]: ...   # open positions + watchlist rows still "watching"
def ticker_names(tickers, *, universe=None) -> dict[str, tuple[str, ...]]: ...   # listed name, lower case, plus symbols and NEWS_NAME_ALIASES (D90)
def link_tickers(item: NewsItem, names) -> tuple[str, ...]: ...   # a name in the headline or description (`named`)
def named(text, variants) -> bool: ...   # whole words, any case; a name in capitals (symbol, "L&T") as written
def in_headline(headline, variants) -> bool: ...   # D90: a name, a distinctive word of it (NEWS_HEADLINE_WORD_MAX_NAMES), or its capitals ("SBI")
def headline_of(row) -> str: ...   # the headline a stored story's summary quotes
def alert_block(row, sent, names) -> str | None: ...   # D90: named only in the description | a broker view or list | a repeat of <id>
def credited_outlet(text, outlet) -> str | None: ...   # "(PTI)", "according to Reuters"; never tier 0
def cluster_stories(linked: Iterable[tuple[NewsItem, str]]) -> tuple[Cluster, ...]: ...   # per ticker, NEWS_DUPLICATE_*
def ingest(tickers, *, feeds=None, fetch=None, names=None, now=None) -> IngestResult: ...   # clusters, failures, n_items, n_linked
def run_cycle(*, store, now=None, feeds=None, fetch=None, names=None, llm=ollama_llm, reader=None, labelled=None, tickers=None) -> CycleResult: ...   # Task 4.6, D65; tickers replaces the tracked ones (D71)
#   new or changed stories: classify, verify, assess, write news_events; official denials; then alerts within NEWS_ALERT_* limits, unless alert_block (D90)
def alerts(store, *, unseen_only=True) -> list[Alert]: ...   # Alert: ALERT_FIELDS, suggested_action always "review"
def acknowledge(store, event_id) -> None: ...   # marks an alert seen; KeyError if unknown
# CycleResult: tickers, written, alerted, held_back, reversals, errors, failures
def main(argv=None) -> int: ...   # python -m agents.news_agent cycle [--trial | --db PATH] [--tickers T,...] [--log PATH]: one cycle, heartbeat, cycle-log line (D71)

# agents/alert_volume.py  (Task 4.10, D71) — python -m agents.alert_volume --trial [--start DATE] [--days N] [--review PATH] [--out PATH]
def alert_volume_summary(store, *, start, days=None, names=None) -> AlertVolume: ...   # per IST day, per ticker, most in any NEWS_ALERT_WINDOW_HOURS; within_limits; not_alerted with the reason
def read_cycles(path, *, start, days=None, now=None) -> Cycles: ...   # cycle log: n, longest gap, no-cycle hours at either end (D88), feed failures, crashes, alerts sent
def render_alert_review(summary, *, cycles=None, review=None, tickers=None) -> str: ...   # reports/alert_volume_review.md; false and missed alerts from the review file
# Cluster: id, ticker, items; headline, first_seen, sources() (labelled-set shape: name, tier, repeats?, note?), outlets, corroboration

# agents/position_monitor.py  (TRD 12.2, Task 5.1, rules 3 and 6, D73) — no exit logic of its own
def take_paper_trade(candidate, *, store, model_version, scan_id=None, calendar=None) -> str: ...   # trade id <ticker>@<signal date>; planned levels until entered
def check_positions(*, store, now, reader=None) -> MonitorResult: ...   # replay_trade per open position; checked, closed, errors
def due(now, *, last_run, calendar) -> bool: ...   # NSE hours, and once after the close
def run_once(*, store, now=None, reader=None, calendar=None, last_run=None) -> MonitorResult | None: ...   # pauses on DOWNLOADING or MAINTENANCE; heartbeat always
def market_calendar(*, reader=None, today=None) -> NSECalendar: ...   # benchmark history, weekdays after

# agents/watchlist_monitor.py  (TRD 12.2, Task 5.2, D53, D74) — promotion never opens a position
def check_watchlist(*, store, now, reader=None) -> WatchResult: ...   # drop at the stop; promote near the trigger or on a newer Immediate scan
def run_once(*, store, now=None, reader=None, calendar=None) -> WatchResult | None: ...   # NSE hours; pauses; heartbeat
# WatchResult: checked, promoted, dropped, errors; statuses WATCHING, PROMOTED, DROPPED

# agents/learning.py  (TRD 12.3, Tasks 5.3-5.4, D75) — imports no model library
def record_closure(store, position) -> bool: ...   # one learning_log row per closed trade id
def check_drift(*, store, now=None, champion_version=None, oos_win_rate=None, registry_root=None) -> DriftCheck | None: ...   # None below DRIFT_MIN_TRADES; drift_checks row; queues a retrain
def win_interval(n, p0, level=None) -> tuple[int, int]: ...   # central Binomial interval of wins
def oos_win_rate(pool, *, threshold) -> float: ...   # analog pool hit rate at or above the threshold
def pending_retrain(store) -> dict | None: ...; def mark_retrain_done(store, check, *, run_id) -> None: ...
def retrain(*, store, trigger, now=None, steps=None) -> RetrainResult: ...   # quarterly | drift | manual; retrain_log every run (D76)
def should_promote(champion: Score, challenger: Score) -> bool: ...   # higher expectancy, low end not below
def promote_challenger(challenger, *, table_hash, trained_through, registry_root, recalibrate, measure_delta, complete): ...
def run_pending_retrain(*, store, now=None, steps=None) -> RetrainResult | None: ...
# BakeoffSteps: build_events, score_champion, fit_challenger, promote; Score: version, expectancy, ci_low, ci_high, trades

# agents/garbage_collector.py  (TRD 12.4, Task 5.5, D77) — never deletes trades, learning, alerts or retrains
def collect(*, store, now) -> GcResult: ...   # expired and duplicate news, scans older than GC_SCAN_CACHE_DAYS
# agents/maintenance.py  (TRD 12.2, Task 5.5, D77)
def due_jobs(store, *, now) -> list[str]: ...   # lake_refresh weekly, price_top_up each weekday after PRICE_TOP_UP_AFTER (D86), garbage_collection monthly, retrain quarterly
def run_now(store, job, *, now=None, jobs=None) -> str | None: ...   # one job at once, same status and heartbeat; the dashboard's Update prices now
def last_settled_close(now) -> datetime: ...   # the latest weekday PRICE_TOP_UP_AFTER at or before now
def run_due(*, store, now=None, jobs=None, pending_retrain=None) -> list[str]: ...   # outside market hours; DOWNLOADING or MAINTENANCE, then restored
def retrain_held(now) -> bool: ...   # D85: no automatic retrain before config.AUTO_RETRAIN_HOLD_UNTIL (2027-02-01)
# core/state.py: StateStore.prune_news_events(ids) (refuses alerts), StateStore.prune_scans(scan_ids)

# agents/reasoning.py  (TRD 13, Task 5.6, rule 10, D78) — the number check
def explain(record, *, llm=ollama_text, kind="trade candidate") -> Explanation: ...   # text, source (llm | template), rejected, error
def number_check(text, record) -> tuple[str, ...]: ...   # figures not in the input JSON; empty passes
def explain_input(record) -> dict: ...   # record + p_cal_pct, p_adj_pct
def template(record) -> str: ...   # fixed words, only the record's figures; alerts too
def ollama_text(prompt, *, post=None) -> str: ...

# agents/sentiment.py  (TRD 11.4, Task 4.8, D9, D68) — display only; the scanner never reads sentiment_log
def log_sentiment(tickers, *, store, now=None, feeds=None, fetch=None, names=None, scorer=None, model_version=None) -> dict[str, int]: ...   # one row per headline
def card_sentiment(ticker, *, store, now) -> Sentiment: ...   # mean of distinct headlines in SENTIMENT_WINDOW_HOURS; label positive|negative|neutral|unavailable
def attach_sentiment(record, *, store, now) -> dict: ...   # record + "sentiment", nothing else changed
# models/sentiment_model.py: finbert_scorer(*, model=None, revision=None) -> (texts -> P(pos) - P(neg)); model_version() -> "<model>@<rev7>"

# agents/source_verifier.py  (TRD 11.1, Task 4.3, D57, D59) — state from sources; NEWS_CONFIRM_MIN_SOURCES, NEWS_DEVELOPING_MIN_SOURCES
def verify(sources) -> Verdict: ...   # state, counted, denied_by; repeats and names_company false do not count
def apply_denial(event, denial, *, now) -> tuple[dict, Reversal | None]: ...   # official denial: NEWS_DENIAL_LEVELS down, logged
def is_denial(text) -> bool: ...   # explicit denials only
def predict(event) -> dict: ...   # news_eval verifier: --verifier agents.source_verifier:predict
# Reversal: event_id, ticker, from_state, to_state, source, at

# agents/event_classifier.py  (TRD 11.1, Task 4.4, D60) — keyword rules; headline first; no text from the labelled set
def classify(headline, summary="", *, llm=None) -> Classification: ...   # category, severity, rule; llm only when unsure (D61)
def unsure(headline, summary="") -> bool: ...   # no category rule, or two categories, match
def build_prompt(headline, summary) -> str: ...   # TRD 11.1 label rules + story, JSON answer
def ollama_llm(prompt, *, post=None) -> str: ...   # NEWS_LLM_MODEL at NEWS_LLM_URL, temperature 0, SEED
def category_rules() -> tuple[str, ...]: ...
def predict(event) -> dict: ...   # news_eval classifier: --classifier agents.event_classifier:predict; first run 45/52 category, 36/52 severity
def predict_with_llm(event) -> dict: ...   # rules + Ollama for unsure stories; Qwen3.5 9B from a cold start: 47/52 category, 38/52 severity (D62, D64)

# agents/impact_assessor.py  (TRD 11.1, Task 4.5, D63) — analogs of the same category and severity; labels only, never a figure
def past_events(*, store=None, labelled=None) -> tuple[PastEvent, ...]: ...   # labelled set (first ticker) + stored news_events; Developing or Confirmed
def analog_moves(events, *, asof, reader=None) -> tuple[AnalogMove, ...]: ...   # vs BENCHMARK_TICKER over NEWS_IMPACT_HORIZON_DAYS; guarded reader; closed by asof
def assess(event, *, asof, moves) -> Impact | None: ...   # None if Unconfirmed; direction, band, confidence, match, analogs
def band_labels() -> tuple[str, ...]: ...   # from NEWS_IMPACT_BANDS_PCT, plus "unknown"
# Impact: direction (up|down|mixed|unknown), band, confidence (low|medium|high), category, severity, match, horizon_days, analogs; to_record() -> news_events.impact JSON

# agents/news_eval.py  (TRD 11.1, Tasks 4.1 and 4.9, D57, D69) — python -m agents.news_eval [--classifier MODULE:FUNC] [--verifier MODULE:FUNC] | --report [--out PATH]
def load_labelled_set(path=None, *, expected_hash=LABELLED_SET_HASH) -> list[dict]: ...   # frozen set; LabelledSetError if malformed, small, unbalanced or edited
def score(events, predict, *, fields=None) -> EvalResult: ...   # predict sees inputs(event) only; invalid, missing or failed answers count as wrong
def validate_event(event) -> list[str]: ...   # INPUT_FIELDS + LABEL_FIELDS (category, state, severity) + note; sources: name, tier, note?, repeats?, names_company?
def labelled_set_hash(events) -> str: ...   # sorted compact JSON per event
def majority_predictor(events) -> Predictor: ...   # the floor: the most common label of each field
def render_eval(results: Mapping[str, EvalResult], *, set_hash) -> str: ...   # accuracy, confusion and misses tables
def report_runs(events, *, verifier=None, rules=None, with_llm=None, reset=None) -> ReportRuns: ...   # baseline, verifier, rules, rules + LLM from a cold start
def render_news_report(runs, events) -> str: ...   # reports/news_eval.md: summary vs NEWS_CLASSIFICATION_TARGET_PCT, shortfall for the owner, tables; OVERLAY_NOTE
def write_news_report(runs, events, path=None) -> Path: ...
# agents/event_classifier.py: unload_llm(*, post=None)   # keep_alive 0: the next call starts cold (D64)
# EvalResult: n, fields, correct, accuracy, confusion (labelled x answered), misses, errors

# research/selection.py  (PRD 4, TRD 9.4, D41) — pure; committed before any result
def select_champion(results: pd.DataFrame, holdout: pd.DataFrame | None = None, *, runtimes=None, incumbent=None, baseline=None, complexity=None) -> Selection: ...
def paired_advantage(a: pd.DataFrame, b: pd.DataFrame) -> tuple[float, np.ndarray]: ...   # same months for both
# Selection: champion, incumbent, verdicts (Verdict per challenger), tied, beats_baseline, baseline_verdict, findings

# research/fold_runs.py  (TRD 9.3, D42) — python -m research.fold_runs; tune all folds + holdout fold, freeze, score folds 1-4
def run_folds(events: pd.DataFrame, *, reader=None, folds=None, names=None, registry_root=None, sample_cap=None, scoring_asof=None) -> BakeoffResult: ...
def tune_all(events: pd.DataFrame, folds: list[Fold], names: list[str], *, reader=None, path=None) -> dict: ...   # checkpointed in reports/tuning_results.json
def rebind(events, *, decision_id, registry_root=None, path=None) -> dict: ...   # D81: python -m research.fold_runs rebind --decision D<n>; nothing retuned
# outputs: reports/bakeoff_results.parquet, native_forecasts.parquet, ablation_results.parquet, tuning_results.json, tuning_log.md; models/registry/frozen_params.json
def record_champion(events: pd.DataFrame, selection: Selection, *, reader=None, fold=None, registry_root=None) -> Champion: ...   # refit on 2011-2024, champion.json (D44)
def calibrate_champion(results, meta, *, fold_names=None, reader=None, registry_root=None) -> tuple[Champion, Calibration]: ...   # folds 1-4 only, D47
def forward_calibration(rows: pd.DataFrame, fold_names: list[str]) -> pd.DataFrame: ...   # fold k calibrated on folds before it
# python -m research.fold_runs [run | report | champion | calibrate]   # calibrate -> calibration.json, reports/calibration.md and .png

# research/holdout.py  (PRD 4, TRD 9.3, D43) — python -m research.holdout [--decision D<n>]; once, after tuning is frozen
def run_holdout(events: pd.DataFrame, *, reader=None, fold=None, registry_root=None, decision_id=None, names=None, now=None) -> BakeoffResult: ...
# raises HoldoutError: not frozen, table or harness changed, or a repeat run without a D<n> decision id

# research/paper_report.py  (TRD 12.3, Task 5.14, D80, D87) — python -m research.paper_report [--db PATH] [--out PATH]
def summarise(store, *, champion, p0, p0_events) -> PaperSummary: ...   # closed, from a scan, under the champion; verdict too small | inside | below | above
def win_interval(n, p0, level=None) -> tuple[int, int]: ...   # PAPER_INTERVAL_LEVEL Binomial interval; equals agents.learning.win_interval
def backtest_win_rate(*, registry_root=None) -> tuple[str, float, int]: ...   # champion, out-of-sample win rate, events (the drift check's p0)
def render_paper_report(summary, *, event_table_hash, universe_date) -> str: ...
def write_paper_report(*, store=None, registry_root=None, path=None, universe_date=None) -> Path: ...   # reports/paper_vs_backtest.md

# research/feature_study.py  (TRD 9.6, D91) — python -m research.feature_study [--fetch-fundamentals] [--out PATH]; isolated: research lake, to FEATURE_STUDY_END
def size_table(tickers, *, reader=None, year=None, end=None) -> pd.DataFrame: ...   # size-year median traded value; passed funnel stage 1 that year
def draw_stocks(sizes, *, per_tier=None, tiers=None, seed=None) -> pd.DataFrame: ...   # thirds by traded value, FEATURE_STUDY_STOCKS_PER_TIER each, SEED
def study_rows(ticker, ohlcv, benchmark, *, end=None, horizons=None, every=None, vol_forecast=garch_vol_forecast) -> pd.DataFrame: ...   # features at the date; fwd_h, mkt_h, xs_h, end_h up to end
def market_features(ohlcv, benchmark) -> pd.DataFrame: ...   # relative return, NIFTY return and volatility, beta, correlation, NIFTY above its SMA
def cross_section_ic(rows, features, target) -> pd.DataFrame: ...; def by_month(per_date) -> pd.DataFrame: ...   # picking: across stocks on each date
def ic_summary(table, *, seed=None) -> pd.DataFrame: ...   # picking: mean over months, whole-month interval, stable
def stock_ic(rows, features, target) -> pd.DataFrame: ...; def timing_summary(rows, features, target) -> pd.DataFrame: ...   # timing: each stock over the whole period
def relabel_null(rows, features, target, *, draws=None, seed=None) -> pd.DataFrame: ...; def shift_null(...) -> pd.DataFrame: ...   # chance baselines
def against_null(observed, null) -> pd.DataFrame: ...   # null_low, null_high, beyond_chance
def weightage(rows, features, horizon, folds, *, target="fwd", seed=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: ...   # fwd | xs (over NIFTY); permutation drops on folds 1-4; % only with skill in FEATURE_STUDY_SIGNAL_FOLDS folds
def fundamental_features(dates, close, statements, *, lag_days=None) -> pd.DataFrame: ...   # side study: a year known FEATURE_STUDY_FUNDAMENTAL_LAG_DAYS after its end
def run_study(rows, stocks, folds, *, statements=None, horizons=None, n_eligible=None, snapshot=None) -> StudyResult: ...
def render_feature_study(result) -> str: ...; def write_feature_study(result, path=None) -> Path: ...   # reports/feature_study.md, .png, .pdf, _ic.parquet, _weights.parquet
def pdf_pages(result) -> list: ...; def write_feature_study_pdf(result, path) -> Path: ...   # two-page PDF in plain words, from the numbers; FEATURE_STUDY_AUTHOR on the cover
# models/feature_importance.py  (D91) — the study's regressor only
def fit_regressor(X, y, *, seed=None): ...   # XGBRegressor, XGB_DEFAULTS shape, FEATURE_STUDY_THREADS CPU threads
def permutation_drops(model, X, y, groups, *, score, repeats=None, seed=None) -> tuple[float, pd.Series]: ...   # base score, mean drop per group

# research/study_pdfs.py  (TRD 9.4, D95) — python -m research.study_pdfs; from saved results only, interim progress note
def classification_table(results, models) -> pd.DataFrame: ...   # at each threshold: accuracy, precision, recall, specificity, f1, mcc, lift, tp/fp/fn/tn
def probability_table(results, models) -> pd.DataFrame: ...   # roc_auc, pr_auc, pr_lift, brier, brier_skill, log_loss
def trading_table(results, events, models) -> pd.DataFrame: ...   # performance_summary + total R, profit factor, payoff, Sharpe per trade
def render_metrics(results, holdout, events, *, champion, meta, universe_date=None) -> str: ...   # reports/bakeoff_metrics.md
def write_markdown_pdf(text, path, *, title) -> Path: ...; def write_study_pdfs(*, reports_dir=None, events=None, champion=None) -> list[Path]: ...   # bakeoff_report.pdf, bakeoff_metrics.pdf

# research/report.py  (TRD 8.3) — deterministic Markdown, no timestamps
def render_backtest(report: PerformanceReport, *, universe_date: str | None = None) -> str: ...
def write_backtest_report(report: PerformanceReport, path: Path | None = None, *, universe_date: str | None = None) -> Path: ...
def render_event_counts(events: pd.DataFrame, event_table_hash: str, *, trading_days=None, universe_date=None, reader=None) -> str: ...
def render_tuning_log(tuned: dict) -> str: ...   # reports/tuning_log.md
def render_bakeoff(results, events, *, folds, holdout=None, runtimes=None, native=None, ablation=None, tuning=None, selection_commit: str, universe_date=None, meta=None) -> str: ...   # TRD 9.4, D44
def write_bakeoff_report(path=None, *, reports_dir=None, events=None, folds=None, selection_commit: str, universe_date=None, reader=None) -> Path: ...   # from saved files only
def render_calibration(calibration, *, champion, forward, holdout, universe_date=None) -> str: ...   # reports/calibration.md (D47)
def plot_calibration(calibration, forward, holdout, path: Path) -> Path: ...   # reports/calibration.png, same inputs same bytes
def render_timing(result: BakeoffResult, events: pd.DataFrame, folds: list[Fold], *, sample_cap: int) -> str: ...   # Checkpoint 2B
def write_event_counts(events: pd.DataFrame, event_table_hash: str, path: Path | None = None, *, trading_days=None, universe_date=None, reader=None) -> Path: ...   # reports/event_counts.md

# charts/component.py  (TRD 13) — Lightweight Charts v4.2.0, inlined from charts/frontend/
def chart_payload(ohlcv: pd.DataFrame, ticker: str, *, signal_date=None) -> dict: ...   # candles, markers, zones, lines, trade
def render_html(payload: dict) -> str: ...
def screenshot(html_path: Path, png_path: Path, *, browser: str | None = None, run=subprocess.run) -> Path: ...
def save_chart(ticker: str, signal_date, out_dir: Path | None = None, *, reader=None) -> Path: ...   # python -m charts.component
def card_html(ticker, signal_date, *, reader=None) -> str: ...   # the candidate card's chart (D79)

# app.py, ui/  (TRD 13, Tasks 5.7-5.9, D79) — streamlit run app.py; StateStore and registry only
# ui/pages_scan.py: status_page(store), prices_panel(store, status) (D86), scan_page(store), card(store, result, record), run_scan(store); FIELDS
# ui/pages_monitor.py: watchlist_page(store, now=None), positions_page(store), alerts_page(store), learning_page(store)
# ui/chat.py: answer(question, record, *, llm=None, kind) -> Explanation (source llm | template | refused); filter_by_quadrant(records, quadrant); chat_box(store)

# decision/scanner.py  (TRD 10, D53) — funnel, live_event, stage 5, champion via load_kit, SMC, gate, analogs, rank and cap
def scan(asof: date) -> ScanResult: ...   # also *, tickers, reader, store, fetch, now, kit, funnel, detect, status_fn, vol_forecast (stand-ins for tests)
def live_event(ticker, ohlcv, benchmark, asof, *, vol_forecast=None) -> LiveEvent | None: ...   # the event table's rule must select asof; same features
def planned_levels(ohlcv, signal_date) -> dict | None: ...   # trade rule levels from the signal close
def load_kit(registry_root=None) -> ScoringKit: ...   # model, calibration, delta, pool, threshold, medians; refuses an incomplete champion
def cached_scan(store, scan_id) -> ScanResult | None: ...   # D54: same date and champion version served from scans; ScanBusyError when one is running
def refresh_news(result, *, store, now) -> ScanResult: ...   # D67: a served scan drops stocks vetoed since (vetoed_since_scan) and refreshes active_alerts
def render_scan_timing(result, *, n_tickers, total_seconds, universe_date, fundamentals_live) -> str: ...   # reports/scan_timing.md (D55)
# OVERLAY_NOTE: every ScanResult.note and the reports say sentiment and fundamentals carry no backtest claim (D9, D69)
def last_trading_day(reader=None) -> date: ...   # the benchmark's last bar: the dashboard's scan date (D79)
# python -m decision.scanner timing [--asof DATE]   # full-universe scan, fresh store, live fundamentals
# ScanResult: scan_id, asof, immediate, watchlist, wait, stage_counts, model_name, model_version, cached, seconds (SCAN_STAGES); Candidate: CANDIDATE_FIELDS, to_record()

# ops/system_controller.py  (TRD 12.1, Task 5.10, D82) — python -m ops.system_controller [--lock PATH]
class InstanceLock:   # InstanceLock(path=None) on config.LOCK_PATH; acquire() -> self or LockHeldError; release(); context manager; recovered (a dead holder's file)
def read_holder(lock_path) -> dict | None: ...   # <lock>.holder.json: pid, started_at; None if missing or unreadable
def main(argv=None, *, boot=None) -> int: ...   # lock first; EXIT_LOCK_HELD (1) naming the holder; boot(lock) runs while held, its code returned
def boot(lock, *, store=None, dashboard=start_dashboard, stop_dashboard=stop_dashboard, selftest=None, workers=None, signals=True, poll=None, hold_on_failure=None) -> int: ...   # D84: dashboard, self-test (EXIT_SELFTEST_FAILED 2), RUNNING, threads, wait, stop
class Controller:   # Controller(workers, *, store, poll=None, clock=None); start() (RUNNING, one thread per Worker); request_shutdown(reason) (a flag only); wait(); stop() (SHUTDOWN, join)
def default_workers(store, *, reader=None, jobs=None) -> tuple[Worker, ...]: ...   # position_monitor, watchlist_monitor, news_agent, maintenance
# Worker(name, interval, task(now)); a cycle is skipped on DOWNLOADING or MAINTENANCE, an exception goes to the heartbeat; news_cycle(store, *, now) -> cycle record

# ops/stability.py  (TRD 12.1, Task 5.15, D92) — python -m ops.stability [--db PATH] [--out PATH]; reads the runs table
def classify_runs(rows) -> tuple[list[RunVerdict], list[Incident]]: ...   # ending clean | crash | unexplained | open; incidents crash | lock_violation
def day_table(verdicts, incidents, calendar, *, now) -> pd.DataFrame: ...   # NSE trading days only: date, ran, crashes, violations, clean
def streaks(days) -> tuple[int, int]: ...   # (current, longest) clean trading days; STABILITY_DAYS meets the target
def weekly_table(days, *, store) -> pd.DataFrame: ...   # per week: stability, alerts sent, paper trades opened and closed
def render_stability_log(*, store, now, calendar=None) -> str: ...; def write_stability_log(*, store=None, now=None, calendar=None, path=None) -> Path: ...   # reports/stability_log.md
# ops/system_controller.py: RunLog(store, *, recovered_pid=None, clock=None): running(), seen(), end(reason); boot writes one runs row per start (D92)

# ops/selftest.py  (TRD 12.1 step 3, Task 5.11, D83) — python -m ops.selftest [--db PATH]
def run_selftest(*, store, now=None, reader=None, registry_root=None, feeds=None, fetch=None, get=None) -> SelfTestResult: ...   # CHECKS in order, stops at the first failure; selftest heartbeat
def fixture_event() -> pd.DataFrame: ...   # ops/selftest_event.json: the event the champion scores
# CHECKS: config, lake, champion, calibration, sqlite, news, ollama; SelfTestResult: checks (Check: name, passed, detail), passed, failed, not_run(), summary()

# core/calendar.py
class NSECalendar:
    def __init__(self, trading_days: Iterable[date] | pd.DatetimeIndex, holidays: Iterable[date] = ()) -> None: ...
    def is_trading_day(self, d: date) -> bool: ...
    def add_trading_days(self, d: date, n: int) -> date: ...
    def trading_days_between(self, start: date, end: date) -> list[date]: ...
    def is_market_open(self, ts: datetime) -> bool: ...

# core/state.py  (TRD 5.4, 14) — one writer method per table, listed in StateStore.WRITERS
class StateStore:
    def __init__(self, path: Path | None = None) -> None: ...
    def query(self, sql: str, params: Sequence = ()) -> list[dict]: ...   # SELECT only
    def set_system_status(self, status: SystemStatus | str, detail: str = "") -> None: ...
    def get_system_status(self) -> dict | None: ...
    def write_run(self, run: Mapping) -> None: ...   # D92: the runs table, upsert on run_id

# tracker/  (PRD 7) — also `python -m tracker {status,start,evidence,complete,reopen}`
class Tracker:
    def start(self, phase: int, today: date | None = None) -> None: ...
    def add_evidence(self, phase: int, paths: list[Path], today: date | None = None) -> None: ...
    def complete(self, phase: int, evidence: list[Path], today: date | None = None) -> None: ...
    def reopen(self, phase: int, reason: str, today: date | None = None) -> None: ...

# tracker/suite_report.py  (D45) — python -m tracker.suite_report [-m EXPR] [--out PATH] -> reports/test_results.md
def run_tests(args: Sequence[str]) -> tuple[list[CaseResult], float, int]: ...   # pytest in-process: results, seconds, exit code
def render_suite_report(results, *, selection: str | None, seconds: float, exit_code: int) -> str: ...
# CaseResult: nodeid, outcome (passed | failed | skipped | error), seconds, markers; .file, .phase, .gate
```

## Modules

Status: **built** (exists and tested) or **planned** (task number in `tasks/todo.md`). `docs/FILE_GUIDE.md` has a one-line description of every file.

| Lane | Module | Status |
| --- | --- | --- |
| Config | `config.py` | built (0.2) |
| Core | `core/calendar.py` | built (0.4) |
| Core | `core/state.py` | built (0.5) |
| Core | `core/trade_rule.py` | built (1.1-1.4) |
| Tracker | `tracker/__init__.py` | built (0.6) |
| Tracker | `tracker/__main__.py` | built (0.6) |
| Tracker | `tracker/suite_report.py` | built (D45): test results report |
| Data | `data/build_universe.py` | built (0.7) |
| Data | `data/downloader.py` | built (0.8; daily top-up D86) |
| Data | `data/db.py` | built (0.9) |
| Data | `data/quality_checker.py` | built (0.10) |
| Data | `data/snapshot.py` | built (D81): the frozen research copy of the lake |
| Data | `data/fundamentals.py` | built (3.5) |
| Features | `features/__init__.py` | built (1.11): `FEATURE_FUNCTIONS` registry for the lookahead suite |
| Features | `features/price_action.py` | built (1.5-1.7, trigger 1.14) |
| Features | `features/smc_features.py` | built (1.8-1.9) |
| Features | `features/ml_features.py` | built (1.10; sequence features 2.9) |
| Features | `features/funnel.py` | built (1.12-1.13) |
| Features | `features/events.py` | built (1.14) |
| Models | `models/base.py` | built (1.16) |
| Models | `models/volatility.py` | built (1.10; variance path 2.6) |
| Models | `models/path_sim.py` | built (2.6) |
| Models | `models/calibration.py` | built (3.1) |
| Models | `models/sentiment_model.py` | built (4.8): FinBERT scorer, display-only sentiment (D68) |
| Models | `models/feature_importance.py` | built (D91): permutation importance for the feature study |
| Models | `models/contenders/rule_baseline.py` | built (1.20) |
| Models | `models/registry/__init__.py` | built (2.1): contender list, versioned saves, `champion.json` |
| Models | `models/contenders/xgb.py` | built (2.5) |
| Models | `models/contenders/garch.py` | built (2.6) |
| Models | `models/contenders/arima.py` | built (2.7) |
| Models | `models/contenders/ets.py` | built (2.8) |
| Models | `models/contenders/lstm.py` | built (2.9) |
| Research | `research/harness.py` | built (1.15-1.18) |
| Research | `research/baseline.py` | built (1.20; resolvable cut and counts report 2.2) |
| Research | `research/report.py` | built: backtest report (1.19), event counts (2.2), timing and tuning log (2.12), bake-off report (2.14), calibration report (3.1) |
| Research | `research/bakeoff.py` | built (2.3) |
| Research | `research/tuning.py` | built (2.4) |
| Research | `research/native_metrics.py` | built (2.10) |
| Research | `research/selection.py` | built (2.11) |
| Research | `research/fold_runs.py` | built (2.12) |
| Research | `research/holdout.py` | built (2.13) |
| Research | `research/paper_report.py` | built (5.14) |
| Research | `research/study_pdfs.py` | built (D95): the bake-off PDFs |
| Research | `research/feature_study.py` | built (D91): the isolated feature influence study |
| Decision | `decision/smc_confirm.py` | built (3.2) |
| Decision | `decision/analogs.py` | built (3.3) |
| Decision | `decision/gate.py` | built (3.4) |
| Decision | `decision/vetoes.py` | built (3.5) |
| Decision | `decision/scanner.py` | built (3.6-3.7) |
| Agents | `agents/news_agent.py` | built: ingestion (4.2); cycle and alerts (4.6) |
| Agents | `agents/source_verifier.py` | built (4.3) |
| Agents | `agents/event_classifier.py` | built (4.4) |
| Agents | `agents/impact_assessor.py` | built (4.5) |
| Agents | `agents/news_eval.py` | built (4.1) |
| Agents | `agents/sentiment.py` | built (4.8) |
| Agents | `agents/alert_volume.py` | built (4.10): the live run's alert-volume review |
| Agents | `agents/position_monitor.py` | built (5.1) |
| Agents | `agents/watchlist_monitor.py` | built (5.2) |
| Agents | `agents/learning.py` | built: log and drift (5.3), retrain and promotion (5.4) |
| Agents | `agents/garbage_collector.py` | built (5.5) |
| Agents | `agents/maintenance.py` | built (5.5) |
| Agents | `agents/reasoning.py` | built (5.6) |
| Dashboard | `app.py` | built (5.7) |
| Dashboard | `ui/pages_scan.py` | built (5.7) |
| Dashboard | `ui/pages_monitor.py` | built (5.8) |
| Dashboard | `ui/chat.py` | built (5.9) |
| Dashboard | `charts/component.py` | built (1.21) |
| Ops | `ops/system_controller.py` | built: lock (5.10); threads and shutdown (5.12) |
| Ops | `ops/selftest.py` | built (5.11) |
| Ops | `ops/stability.py` | built (5.15 code, D92): the stability log |

Layer rule: a module may import only from lanes above it in this table's order (config, core, data, features, models, research, decision, agents, dashboard, ops). `tracker/` imports only `config`.
