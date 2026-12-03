# TRD v2 — Multi-Agent AI Trading & Investment System

Nov 12, 2026 · @KARTHIK K PRASAD

## 1. Architecture and system flow

The system is seven lanes that feed downward, with one loop back. The diagram below is kept as text so it lives beside the code; a test fails if any module in `docs/FILE_GUIDE.md` is missing from it. It keeps the v1 flow and adds a Research lane that owns the model; the scanner only reads the champion that lane publishes. This TRD replaces the July 2026 TRD (v1.0) and is the companion to PRD v2.

```text
CORE, used by every lane:  config.py · trade_rule.py · state.py (SQLite) · calendar.py · tracker/
                           (suite_report.py: test results -> reports/test_results.md)

1 DATA       build_universe.py ──► downloader.py ──► data/lake/ ──► db.py: get_ohlcv() with as-of guard
             (NSE list + BSE bhavcopies)               (Parquet)       ▲   refuses quarantined tickers,
             downloader: weekly in full; daily top-up (D86)            │
             fundamentals.py (live only)        quality_checker.py ────┘   starts trimmed ones late (D24)
             snapshot.py: data/lake_research/, the frozen copy research reads (use_research_lake, D81)
                                                                                   │
2 FEATURES   price_action.py ──► smc_features.py        ml_features.py (+ volatility.py)
             features/: every feature function registered for the lookahead suite
             funnel.py (stages 1-4) ──► events.py (event table; labels from trade_rule.py)
                                                                                   │
3 RESEARCH   base.py (SetupModel) · contenders: rule_baseline.py xgb.py lstm.py arima.py ets.py garch.py
             (path_sim.py) ──► harness.py ──► baseline.py (Phase 1 floor run, reports/baseline.md)
             ──► bakeoff.py · tuning.py · native_metrics.py · selection.py
             ──► fold_runs.py (tune all, freeze in registry/frozen_params.json, score folds 1-4)
             holdout.py ──► report.py ──► calibration.py ──► models/registry/champion.json
             report.py ──► study_pdfs.py (D95): bake-off report and technical metrics as PDFs
             feature_study.py (D91, isolated; feature_importance.py): feature weightage, reports only
                                                                                   │
4 SCANNER    vetoes.py (stage 5) ──► champion score (stage 6) ──► smc_confirm.py ──► gate.py
             ──► analogs.py ──► scanner.py: up to 5 candidates, watchlist, or Wait
                                                                                   │
5 DASHBOARD  app.py · pages_scan.py · pages_monitor.py · chat.py · component.py (chart)
             reasoning.py (local LLM explanation, number check)
                                                                                   │
6 MONITORS   position_monitor.py · watchlist_monitor.py · maintenance.py · garbage_collector.py
             news: news_agent.py · source_verifier.py · event_classifier.py · impact_assessor.py
                   news_eval.py · sentiment.py · alert_volume.py ──► alerts, and the stage 5 event veto in lane 4
                   sentiment.py scores with FinBERT (models/sentiment_model.py); cards only, never the score
             ops: system_controller.py · selftest.py · stability.py (runs ──► stability log)
                                                                                   │
7 LEARNING   learning.py (log, drift, retrain) · paper_report.py
             └── challenger ──► back to lane 3; it must beat the champion to replace it
```

Read it top to bottom: data becomes features, Research turns features into a calibrated champion, and an on-demand scan uses that champion to fill the dashboard. Monitors watch what the user took, and Learning sends a challenger back to Research, where it must beat the champion to replace it.

Layer rule: a module may import only from lanes above it. Nothing in lanes 4-7 imports a model library; they go through `models/registry/`, and the sentiment agent through `models/sentiment_model.py` (D68).

## 2. Flow changes against v1

Eleven changes, each traced to something visible in the v1 flowchart. Everything not listed here keeps its v1 behaviour.

| # | v1 flow | v2 flow | Why |
| --- | --- | --- | --- |
| 1 | `train_xgboost.py`, `probability_scorer.py` and `retrain_pipeline.py` each know about XGBoost. | A model interface and a registry. Only `models/` imports model libraries; the scanner loads the champion by name. | Lets any contender run through the same code path. |
| 2 | Final score = 0.90 x p + 0.10 x (p + smc\_adj) + sentiment\_adj. | Calibrated p, then an SMC adjustment sized from backtest evidence, then the gate. Sentiment is not in the score. | The v1 formula reduces to p + 0.10 x smc\_adj, so SMC moved the score by only +0.015 or -0.02, and the trained threshold no longer matched the adjusted score. |
| 3 | `train_xgboost.py` imports `fundamental_features.py`, which reads today's yfinance snapshot. | Fundamentals never enter training or backtests. They are a live Stage 5 veto, stored with their fetch time. | Today's P/E and ROE applied to 2015 rows is lookahead. |
| 4 | Sentiment from Yahoo RSS added to the score and to `full_stack_strategy.py`. | Sentiment is shown on the card and logged forward. It can be tested as a feature once six months of logged history exist. | RSS has no history back to 2011, so it cannot be backtested. |
| 5 | Label: +15% before -5% in 60 days. Live: ATR stop of 4-5%, target 3x risk quoted as 12-30%. Target checked on the high, stop on the close. | One `trade_rule` module used by labels, harness and monitor. | Backtest results should describe the trades the monitor actually tracks. 3x a 4-5% stop is 12-15%, not 12-30%. |
| 6 | Retrain quarterly, plus a drift warning when win rate drops below 50%. v1 PRD said retrain on every closure. | Closures are logged. Drift compares at least 30 closed trades with the backtest interval. Retrain quarterly or on drift; the challenger must beat the champion on the newest fold. | One rule instead of two. A fixed 50% line ignores both sample size and the 25% break-even. |
| 7 | Stage 5 mixes fundamentals, event veto, XGBoost, SMC and sentiment. | Stage 5 is vetoes only. Stage 6 is the model score. | Cheap rejections run first; the model stage has one job. |
| 8 | Seven JSON state files read and written by four threads. | One SQLite database in WAL mode, one writer function per table. | Removes partial-write and stale-read races. |
| 9 | Three expanding folds, Optuna 150 trials, no purge shown. | Four expanding folds, 60-day purge, locked holdout, tuning inside the training window. | Labels reach 60 days forward, so adjacent folds overlap without a purge. |
| 10 | Backtests run on today's universe with no caveat. | Every report prints a survivorship note and the universe date. | Delisted stocks are missing from Yahoo; results are optimistic by an unknown amount. |
| 11 | Position monitor polls every 2 minutes around the clock. | Polls every 5 minutes during NSE hours (09:15-15:30 IST) and once after the close. | The stop is close-based, so off-hours polling does nothing. |

## 3. Tech stack

Python 3.11 on a single local machine. Exact versions are pinned in `requirements.txt` at Phase 0 and not changed mid-phase: the direct dependencies first, then every package they pull in, so a clean install resolves to the same environment.

| Layer | Libraries | Notes |
| --- | --- | --- |
| Data and storage | pandas, numpy, pyarrow, yfinance | Parquet lake for OHLCV; SQLite (WAL) for state and caches. |
| Features | Hand-coded indicators, swings, zones, candles and SMC logic on pandas/numpy | Public-domain formulas only. No indicator library: `ta` 0.11 no longer builds and pandas-ta is unmaintained (D21). |
| Backtest | Custom harness on pandas | No third-party engine; the point-in-time guard is easier to prove in code you own. |
| Tree model | xgboost, optuna |  |
| Classical time series | statsforecast (AutoARIMA, AutoETS), arch (GARCH) | statsforecast is fast enough to fit per event. |
| Sequence model | PyTorch (small LSTM) | CPU is enough at this size. |
| Calibration | scikit-learn `IsotonicRegression` | Fitted on out-of-sample predictions only. |
| Sentiment | transformers with a FinBERT checkpoint | Pretrained; live-only. |
| News ingestion | feedparser, requests | RSS and NSE/BSE announcement feeds, within each source's terms. |
| Reasoning | Ollama running Qwen3.5 9B (D62) | JSON in, text out, numbers checked after generation. |
| Dashboard | Streamlit, Lightweight Charts through a Streamlit component |  |
| Lifecycle | filelock or a PID file, `signal` handlers, `threading` |  |
| Tests | pytest | Every gate item maps to a test or a saved report. |

## 4. Repository structure

Folder names follow the v1 flowchart so the mental map carries over. New in v2: `core/`, `research/`, `models/contenders/`, `models/registry/`, `reports/`, `tracker/`, `ui/` and `charts/`. There is no `archive/` folder (D20). `docs/FILE_GUIDE.md` describes every file.

```
trading-system-v2/
  CLAUDE.md                 constitution: module names, public functions, fixed rules
  config.py                 every parameter, validated on import
  requirements.txt
  core/
    trade_rule.py           entry, stop, target, timeout, costs (single source)
    state.py                SQLite access, one writer function per table
    calendar.py             NSE trading days and market hours
  data/
    build_universe.py       NSE EQ list + BSE active list -> universe.csv
    downloader.py           batched Yahoo download with .NS/.BO retry
    db.py                   get_ohlcv(): the only read path
    quality_checker.py      five checks, quarantine list
    lake/                   one Parquet file per ticker
  features/
    price_action.py         swings, zones, candles, trend
    smc_features.py         FVG, order blocks, sweeps, BOS/CHoCH
    ml_features.py          indicator vector, GARCH volatility feature
    funnel.py               stages 1-4, point-in-time
    events.py               builds the event table with labels
  models/
    base.py                 SetupModel interface
    contenders/             rule_baseline, xgb, lstm, arima, ets, garch
    registry/               saved models, champion.json
    calibration.py
  research/
    harness.py              walk-forward splitter, simulator, metrics
    baseline.py             Phase 1 run: full event table, rule baseline, reports/baseline.md
    bakeoff.py              runs every contender, writes results
    report.py               builds the bake-off and backtest reports
    study_pdfs.py           the bake-off report and its technical metrics as PDFs (D95)
  decision/
    scanner.py              stages 5-6, gate, cap, wait, watchlist
    analogs.py              predicted ROI and days to target
  agents/
    news_agent.py, event_classifier.py, source_verifier.py, impact_assessor.py
    position_monitor.py, watchlist_monitor.py, garbage_collector.py
    learning.py             learning log, drift check, retrain job
    reasoning.py            Ollama explanation with number check
  ops/
    system_controller.py    lock, self-test, threads, shutdown
    selftest.py             boot checks
    stability.py            stability log from the run record (D92)
  app.py                    Streamlit dashboard
  ui/                       dashboard pages and chat box
  charts/                   Lightweight Charts component, self-hosted
  tests/                    one test file per module, plus conftest.py and fixtures/
  reports/                  generated evidence, never hand-edited
  tracker/                  phase_status.json and the tracker CLI (python -m tracker); suite_report.py writes reports/test_results.md (D45)
```

## 5. Core contracts

Four contracts hold the system together: the config, the trade rule, the model interface and the state store. They are written in Phase 0-1 and changed only through the decision log.

### 5.1 Config

`config.py` holds every number below and validates itself on import. All defaults are final (D19).

| Parameter | Default | Used by |
| --- | --- | --- |
| `LABEL_WINDOW_DAYS` | 60 trading days | trade rule, purge, analogs |
| `RISK_MIN_PCT`, `RISK_MAX_PCT` | 4%, 5% | trade rule |
| `RR_MULTIPLE` | 3 | trade rule, gate |
| `ATR_PERIOD` | 14 (Wilder smoothing) | trade rule |
| `COST_PER_SIDE_PCT` | 0.20% including slippage | trade rule |
| `SWING_BARS` | 3 bars each side; a swing is known 3 bars after it forms | price-action and SMC features |
| `ZONE_TOLERANCE_PCT`, `ZONE_MIN_TOUCHES` | 1.5%, 2 swings | support and resistance zones |
| `CANDLE_PATTERNS` | hammer, shooting star, bullish and bearish engulfing, morning and evening star | candle patterns |
| `CANDLE_LONG_BODY`, `CANDLE_WICK_MULTIPLE`, `CANDLE_STAR_BODY` | 0.5 of range, 2x body, 0.3 of first body | candle patterns |
| `FVG_MIN_GAP_PCT` | 0.2% of the middle bar's close | fair value gaps |
| `OB_IMPULSE_ATR`, `OB_LOOKBACK_BARS` | 1.5 x ATR(14), 5 bars | order blocks |
| `SMC_RECENT_BARS`, `SMC_EQUILIBRIUM` | 10 bars, 0.5 | `smc_status` |
| `SMC_CONFIRM_SCORE`, `SMC_CONFLICT_SCORE` | +2, -1 | `smc_status` |
| `SMC_DELTA_CAP` | 0.05 either way | SMC adjustment to `p_cal` (D48) |
| `FEATURE_COLUMNS` | the 60 indicator columns below, in order | model feature vector |
| `GARCH_WINDOW` | 500 daily log returns | GARCH feature and contender |
| `MIN_TRADED_VALUE` | Rs 1 crore per day, 20-day average | funnel stage 1 |
| `MIN_VOLUME`, `MIN_PRICE` | 50,000 shares (20-day average), Rs 10 | funnel stage 1 |
| `LIQUIDITY_BARS` | 20 days averaged for traded value and volume | funnel stage 1 |
| `TREND_SMA_SHORT`, `TREND_SMA_LONG` | 50 and 200 days | funnel stage 2 |
| `RS_LOOKBACK_BARS` | 126 trading days (about six months) | funnel stage 3 |
| `VOLUME_RISING_BARS`, `VOLUME_AVG_BARS` | 5 days against the 20 days before them | funnel stage 4 |
| `BREAKOUT_BARS`, `VOLUME_SURGE_RATIO` | 20 days, 1.5 x average volume | funnel stage 4 |
| `HEAVY_SELL_BARS`, `HEAVY_SELL_DROP_PCT` | 5 days, 2% | funnel stage 4 |
| `FUNNEL_RSI_PERIOD`, `FUNNEL_RSI_MIN`, `FUNNEL_RSI_MAX` | 14, 20, 80 (both ends pass) | funnel stage 4 |
| `TRIGGER_TOUCH_BARS` | 3 bars | event trigger (support bounce) |
| `EVENT_COOLOFF_DAYS` | 10 trading days per ticker | event table |
| `REGIMES` | 2011-16, 2017-18, 2019-20, 2021-22, 2023-24, holdout (from 2025-01-01) | event table, harness reports |
| `PURGE_DAYS` | 60 trading days | splitter |
| `VALIDATION_FRACTION` | 0.2 (the last 20% of a training window's trading days) | splitter |
| `THRESHOLD_STEP`, `THRESHOLD_MIN_TRADES` | 0.05 (candidates 0, 0.05, ..., 0.95), 30 validation trades | harness threshold choice |
| `BOOTSTRAP_DRAWS`, `BOOTSTRAP_LEVEL` | 2,000 draws, 95% interval | harness metrics |
| `EQUITY_RISK_PCT`, `EQUITY_MAX_OPEN` | 1% of equity per trade, 10 open trades | harness equity curve (drawdown only; not position sizing, D17) |
| `HOLDOUT_START` | 2025-01-01 | splitter |
| `TUNING_TRIALS`, `TUNING_HOURS` | 50, 2 | bake-off |
| `BAKEOFF_SAMPLE_CAP` | 5000 test events per fold, at most | bake-off sample (D31) |
| `NATIVE_HORIZONS` | 1 and 20 days | native forecast metrics (D40) |
| `SELECTION_INCUMBENT`, `SELECTION_BASELINE`, `SELECTION_MAX_WORSE_REGIMES`, `SELECTION_COMPLEXITY` | "xgb", "rule_baseline", 1, simplest first: rule_baseline, garch, ets, arima, xgb, lstm | selection rule (D41) |
| `XGB_DEFAULTS` | max_depth 4, learning_rate 0.05, n_estimators 300, subsample 0.8, scale_pos_weight 1.0 | XGBoost before tuning (D34) |
| `SIM_PATHS` | 2000 paths of `LABEL_WINDOW_DAYS` days per event | classical contenders' path simulation (D35) |
| `GARCH_DISTS`, `GARCH_DEFAULT_DIST` | ("normal", "t"), "normal" | GARCH contender's error distribution (D35) |
| `ARIMA_DEFAULTS`, `ARIMA_SEARCH` | max_p 3, max_q 3; each 1-5 | ARIMA order search bounds and their tuning ranges (D36) |
| `ETS_FORMS`, `ETS_DEFAULT_FORM`, `ETS_INTERVAL_LEVEL` | ("additive", "damped"), "additive", 80 | ETS trend form and the interval its spread is read from (D37) |
| `SEQUENCE_DAYS`, `SEQUENCE_FEATURES` | 60 days; 20 daily columns (returns 1/5/20, candle body and wicks, gap, close vs SMA 10/20/50, SMA 10/50 ratio, RSI 14, ATR% 14, realised vol 10/20, volume ratio 20, volume trend 5/20, distance from the 20-day high and low, 20-day range position) | LSTM input window (D38) |
| `LSTM_SEEDS`, `LSTM_EPOCHS`, `LSTM_BATCH_SIZE`, `LSTM_CLIP` | 3, 15, 256, 5.0 | LSTM training (D38) |
| `LSTM_DEFAULTS`, `LSTM_SEARCH` | layers 1, hidden 32, dropout 0.1, learning rate 0.001; layers 1-2, hidden 32-64, dropout 0-0.5, learning rate 0.0001-0.01 (log scale) | LSTM tuning (D38) |
| `XGB_SEARCH` | max_depth 2-8, learning_rate 0.01-0.3 (log scale), n_estimators 100-800, subsample 0.5-1.0, scale_pos_weight 0.5-3.0 | XGBoost tuning ranges (D34) |
| `MAX_CANDIDATES` | 5 | scanner |
| `WATCHLIST_TRIGGER_PCT` | 2% above the trigger level | scanner watchlist rule (D53) |
| `CHART_BARS`, `CHART_WIDTH`, `CHART_HEIGHT` | 250 bars, 1100 x 560 pixels | chart |
| `CHART_AFTER_BARS` | 20 bars after a trade's exit | chart visual check |
| `MIN_TARGET_PCT` | 12% | gate |
| `ANALOG_COUNT` | 200 nearest out-of-sample events | analogs (D49) |
| `CALIBRATION_MIN_STEP` | 100 events under every step of the isotonic map | calibration (D47) |
| `CALIBRATION_BUCKETS`, `CALIBRATION_MIN_TRADES`, `CALIBRATION_TOLERANCE_PCT` | 10 equal-width buckets; a bucket with at least 30 events must sit within 5 points of its realised rate | calibration check (D47) |
| `EVENT_VETO_HOURS` | 72 | stage 5 |
| `VETO_DE`, `VETO_PE` | 200, 150 | stage 5 |
| `FINANCIAL_EXEMPT_INDUSTRIES` | Yahoo's bank, credit-services, mortgage-finance, financial-conglomerate and insurance industries | stage 5 debt-to-equity exemption (D52) |
| `DRIFT_MIN_TRADES` | 30 | learning |
| `DATA_START` | 2011-01-01 | downloader, splitter |
| `SEED` | 42 | every seeded draw (bootstrap, samples, model fits) |
| `NSE_EQUITY_SERIES` | EQ, BE, BZ | universe |
| `BSE_EXCLUDED_GROUPS` | M, MT, MS (SME board) | universe |
| `BSE_BHAVCOPY_DAYS` | 5 | universe |
| `BENCHMARK_TICKER` | ^NSEI (NIFTY 50) | downloader, funnel stage 3 |
| `DOWNLOAD_BATCH_SIZE`, `DOWNLOAD_PAUSE_SECONDS` | 200, 2.0 | downloader |
| `QC_MIN_ROWS`, `QC_STALE_DAYS` | 250 rows, 10 days | quality gate check 1 |
| `QC_MAX_GAP_DAYS` | 7 | quality gate check 3 |
| `QC_OHLC_TOLERANCE_PCT` | 0.5% | quality gate check 4 |
| `QC_MAX_MOVE_PCT` | 50% | quality gate check 5 |
| `MARKET_OPEN`, `MARKET_CLOSE` | "09:15", "15:30" IST, both minutes included | calendar, monitors |

Import raises `ConfigError` when a parameter is missing, has the wrong type or is out of range (`MAX_CANDIDATES` must be exactly 5, `RR_MULTIPLE` at least 3), and when fifteen consistency rules fail: `RISK_MIN_PCT` ≤ `RISK_MAX_PCT`; `PURGE_DAYS` ≥ `LABEL_WINDOW_DAYS`; `HOLDOUT_START` after `DATA_START`; `MARKET_OPEN` before `MARKET_CLOSE`; `RR_MULTIPLE` × `RISK_MIN_PCT` ≥ `MIN_TARGET_PCT`; `SMC_CONFLICT_SCORE` < `SMC_CONFIRM_SCORE`; `TREND_SMA_SHORT` < `TREND_SMA_LONG`; `FUNNEL_RSI_MIN` < `FUNNEL_RSI_MAX`; `REGIMES` starts at `DATA_START` and ends with the holdout at `HOLDOUT_START`; `XGB_DEFAULTS` names the `XGB_SEARCH` parameters in order, each inside its range; `GARCH_DEFAULT_DIST` is one of `GARCH_DISTS`; `ARIMA_DEFAULTS` names the `ARIMA_SEARCH` parameters in order, each inside its range; `ETS_DEFAULT_FORM` is one of `ETS_FORMS`; `LSTM_DEFAULTS` names the `LSTM_SEARCH` parameters in order, each inside its range; `SELECTION_INCUMBENT` and `SELECTION_BASELINE` differ and both appear in `SELECTION_COMPLEXITY`. Percent parameters ending in `_PCT` are in percentage points. Paths (`LAKE_DIR`, `UNIVERSE_PATH`, `STATE_DB_PATH`, `EVENTS_PATH`, `REPORTS_DIR`, `REGISTRY_DIR`, `TRACKER_PATH`) also live in config. `config_hash()` is the SHA-256 of every parameter except the paths and the runtime settings (`RUNTIME_SPEC`, D84: thread intervals, poll, dashboard port), and is printed on every report.

### 5.2 Trade rule

`core/trade_rule.py` is the only place these rules exist. The label generator, the harness and the position monitor all call it.

1. **Signal** forms on the close of day t.
2. **Entry** is the open of day t+1, plus cost.
3. **Risk** is ATR(14) divided by entry, clipped to 4-5%. Stop = entry x (1 - risk). Target = entry x (1 + 3 x risk).
4. **Target** is hit when a day's high reaches the target; exit at the target price, or at the open if the day gaps above it.
5. **Stop** is hit when a day's close is at or below the stop; exit at the next open. A gap can make the loss larger than 1R, and the backtest records the real figure.
6. **Same day:** target is checked first, because an intraday high always comes before that day's close.
7. **Timeout** after 60 trading days: exit at the next open and record the realised R.
8. **Label** is 1 when the target is hit first, otherwise 0.

```python
def simulate_trade(ohlcv: pd.DataFrame, signal_date: pd.Timestamp) -> TradeResult:
    """Returns entry, stop, target, exit_date, exit_price, outcome, r_multiple, days_held."""
```

- **ATR** is Wilder's: true range is max(high - low, |high - previous close|, |low - previous close|); the first ATR is the mean of the first 14 true ranges, then ATR = (previous x 13 + TR) / 14. It is hand-coded in `core/trade_rule.wilder_atr` (D21) and reused by the features.
- **`TradeResult`** holds signal\_date, outcome, entry\_date, entry, risk\_pct, stop, target, exit\_date, exit\_price, return\_pct, r\_multiple, days\_held, and `label` (1 only on target).
- **Outcomes:** target, stop, timeout, `open` (the data ends before the trade resolves, including a signal whose next-day open is not known yet), and `no_trade` (fewer than 14 bars of history at the signal, so ATR does not exist).
- **Costs and R:** `entry` is the raw open of t+1. The cost is taken off the return on both sides: `return_pct` = (exit / entry - 1) x 100 - 2 x `COST_PER_SIDE_PCT`, so a round trip at an unchanged price loses exactly two costs (0.40%). `r_multiple` = `return_pct` / `risk_pct`, so a clean target is 3 - 0.40 / risk (about +2.91R at 4.5% risk) and a stop filled exactly at the stop is -1 - 0.40 / risk. `days_held` is the number of trading days from entry to exit (0 for a target on the entry day, 60 for a timeout).
- **Counting days:** the entry day is trading day 1, and it can hit the target. Timeout means no exit by the close of day 60; the exit is the open of day 61.
- **Waiting for a price:** a stop triggered on the last available close, or a timeout reached on the last available bar, stays `open` until the next open exists. This is what the live monitor sees, and it keeps a day-by-day replay identical to one run on the full series.
- **Replay:** `iter_replay(ohlcv, signal_date)` yields `simulate_trade` on the data up to each day from the signal onward and stops at the first result that is not `open`; `replay_trade` returns its last result. A property test over 500 seeded paths checks that it always equals one call on the full series, with every earlier day `open`. The position monitor (5.1) and the three-way agreement test (1.22) use it.

### 5.3 Model interface

Every contender implements this and nothing else is visible to the rest of the system.

```python
class SetupModel(Protocol):
    name: str

    def fit(self, events: pd.DataFrame, asof: pd.Timestamp) -> None: ...
    def predict_proba(self, events: pd.DataFrame) -> pd.Series: ...   # P(target before stop), one value per event
    def save(self, path: Path) -> None: ...

    @classmethod
    def load(cls, path: Path) -> "SetupModel": ...
```

- `events` has one row per (ticker, signal\_date) with the feature vector and, in training, the label.
- Models that need raw price history (ARIMA, ETS, GARCH, LSTM) call `get_ohlcv(ticker, end=signal_date)` themselves. The point-in-time guard applies to them like any other caller.
- `models/registry/champion.json` names the active model, its file, its threshold and its calibration file. The scanner reads only this.
- **Registry (D29).** `models/registry/__init__.py` lists the contenders by name in `CONTENDERS` (name to `module:Class`, imported only when asked for, so loading the registry imports no model library) and is the list the contract suite runs over. `save_model(model, version=None, *, root=None)` writes a new version through the model's own `save` to `REGISTRY_DIR/<name>/<version>/model` and returns the version: `v1`, `v2`, ..., never overwritten, removed again if the save fails, refused for an unregistered name. `load_model(name, version)` and `versions(name)` read them back. `Champion` holds exactly the section 14 fields; `write_champion` and `read_champion` validate them (registered model, `model_path` equal to `<name>/<version>/model`, threshold null or in [0, 1], `trained_through` a YYYY-MM-DD date, the full 64-character event-table hash, calibration path and quadrant medians null until Phase 3) and write sorted JSON with LF endings. `load_champion()` is the only way lanes 4-7 reach a model; a missing or malformed `champion.json` raises `RegistryError` with what to do. Saved model files are not committed; `champion.json` and the registry package are.
- `tests/test_import_rules.py` parses every project file outside `models/` and fails on an import of `xgboost`, `torch`, `statsforecast` or `arch`, whether by statement or by a literal `importlib.import_module` or `__import__` call.
- A test scans imports and fails if `xgboost`, `torch`, `statsforecast` or `arch` appears outside `models/`.

### 5.4 State store

`state.sqlite` in WAL mode replaces the v1 JSON files. Threads read freely and write only through `core/state.py`. Tables are listed in section 14. `system_status` keeps the v1 values RUNNING, SHUTDOWN, DOWNLOADING and MAINTENANCE; it is append-only and the newest row is the current status.

`StateStore` has one writer method per table, listed in `StateStore.WRITERS`; positions, scans, watchlist, heartbeats and news events are upserts on their key, so a close or an acknowledgement updates the same row. `query()` accepts SELECT statements only. Each thread keeps its own connection, and writers in one process queue on a lock before `BEGIN IMMEDIATE`; other processes wait through `busy_timeout`. JSON columns (`stage_counts`, `record`, `candidate_record`, `sources`, `impact`) are stored as text with sorted keys.

### 5.5 Constitution

`CLAUDE.md` lists every module, every public function signature in this section, and the rules that must not be reversed: price action originates, SMC/ICT only confirms, no autonomous execution, no model imports outside `models/`, no data read past the as-of date. Each coding session starts by reading it.

## 6. Data layer

All price data is daily OHLCV from Yahoo Finance, stored once in a Parquet lake and read through a single guarded function.

- **Universe.** `build_universe.py` merges NSE's `EQUITY_L.csv` with the union of the last `BSE_BHAVCOPY_DAYS` (5) BSE daily bhavcopies into `universe.csv`, one row per ISIN: `SYMBOL.NS` where listed on NSE and `SYMBOL.BO` (the BSE symbol, not the scrip code, which Yahoo does not resolve) for BSE-only names. Only equity shares are kept: ISIN starting `INE` with security type `01`, NSE series in `NSE_EQUITY_SERIES` (EQ, BE, BZ), BSE stock instruments outside the SME groups in `BSE_EXCLUDED_GROUPS` (D23). Columns: isin, ticker, exchange, listed\_on, nse\_symbol, bse\_symbol, bse\_code, name, as\_of. First build, 2026-11-13: 4,340 companies.
- **Download.** `downloader.py` fetches in batches of 200 with `auto_adjust=True`, pausing between batches, and writes one Parquet file per ticker (`date, open, high, low, close, volume`; `volume` is int64; rows with no prices are dropped). A ticker with no data is retried once on the other exchange: an NSE ticker on its BSE symbol from the universe, a BSE ticker on `.NS`; the file keeps the universe ticker's name. Files are written to a temporary name and renamed, so a failure never leaves a partial file, and a failed ticker keeps its previous file on a full refresh. Without `full`, tickers already in the lake are skipped, so an interrupted run resumes. `system_status` is DOWNLOADING during the run and restored afterwards (SHUTDOWN if there was none). NIFTY 50 (`^NSEI`) is downloaded with every sync. The Yahoo call is an injectable function (`download=`), as are the state store, lake folder and universe.
- **Read path.** `get_ohlcv(ticker, start, end, asof)` is the only way to read prices. It raises `LookaheadError` if `end` is later than `asof`, checked before anything else. In the harness `asof` is the simulated date; in live code it is today. Inside `simulated_asof(day)`, which the harness wraps around every fit and every simulated date, a read whose `asof` is after `day` raises `LookaheadError` too, so a model cannot pass its own later as-of; nested blocks keep the earlier date. It reads only the lake and never the network: a ticker with no file raises `UnknownTickerError`, a quarantined ticker raises `QuarantinedTickerError`, and a trimmed ticker never returns rows before its `usable_from` date, whatever `start` asks for. `raw=True` skips both and is used only by the quality gate and by the price top-up, which rewrites the whole file (D86). Rows come back sorted by date with duplicates removed, indexed by `date`. Each file is cached in memory by modification time and callers get a copy. `lake_tickers()` lists the lake. A source-scan test checks that no other module reads lake files.
- **Quality gate.** Five checks per ticker. Four find bad days: `nulls`, `gaps` (more than 7 calendar days between rows; the row after the gap is marked), `ohlc` (non-positive price, high below low, open or close more than 0.5% outside the bar, negative volume) and `moves` (a close-to-close move above 50%). A ticker with bad days is trimmed (D24): it is used only from the row after its last bad day, stored in the `data_trims` table. The fifth check, `history` (at least 250 rows, last row no more than 10 days old), is then applied to what is left, and a ticker that fails it is quarantined. `get_ohlcv` refuses quarantined tickers and starts trimmed ones at their `usable_from` date, so neither reaches the event table. Prices are never edited. Every run replaces both lists. Universe tickers with no lake file are listed in the report as missing. `reports/data_quality.txt` prints the survivorship note, the config hash, the counts, one line per quarantined ticker and one per trimmed ticker, and is byte-identical for the same inputs. First run on 2026-11-13: 3,690 usable (2,813 clean, 877 trimmed), 650 quarantined, 1 missing.
- **Refresh.** Adjusted prices change after every split or bonus, so an incremental append is not enough. The lake is refreshed in full weekly, and for any ticker whose last stored close no longer matches Yahoo. Between full refreshes the daily top-up (D86, `top_up_universe_data(tickers=None, *, now, download, store, lake_dir, universe, sleep) -> TopUpReport`) fetches the last `PRICE_TOP_UP_LOOKBACK_DAYS` for every file and adds the days it lacks only where every overlapping close agrees within `PRICE_TOP_UP_TOLERANCE_PCT`; a moved close, no overlap or no file sends that ticker to a full download, and a ticker Yahoo returns nothing for on either exchange is left for the quality gate. No download takes a day's bar before `PRICE_TOP_UP_AFTER` IST (`download_end(now)`), when its close has settled.
- **Research snapshot, exactly (D81).** Yahoo revises old prices (dividend re-adjustments, replaced histories), so research does not read the live lake. `python -m data.snapshot freeze --decision D<n>` (`data/snapshot.freeze(*, source=None, target=None, decision_id, report_path=None)`) copies every price file and `universe.csv` into `config.RESEARCH_LAKE_DIR`, runs the quality gate on the copy into `config.RESEARCH_QUALITY_PATH` (its report stays beside the copy), and writes `MANIFEST.json`: the last benchmark date, the file count, one SHA-256 over every file's name and SHA-256, the quality counts and the decision id; `reports/research_snapshot.md` records it. `verify` recomputes the digest. A snapshot is frozen once per decision; a new one keeps the old copy as `lake_research_<12 digest characters>`. `data.db.use_research_lake()` (and the `research_lake()` block) make every read that names no lake or store use the snapshot and its quality results, for the whole process; the `main` of `research.baseline`, `research.fold_runs`, `research.holdout`, `research.bakeoff`, `decision.smc_confirm` and `decision.analogs` calls it first, and `research.baseline` builds the table as of the snapshot's date. Only `data/snapshot.py` writes the copy; the downloader, the maintenance refresh, the scanner, the monitors and the retrain read the live lake.
- **Known limit.** Yahoo lists only currently traded companies. Every report prints: "Universe as of \<date>; delisted companies excluded; results are optimistic by an unknown amount."

```python
def get_ohlcv(ticker: str, start: date | None, end: date, asof: date) -> pd.DataFrame: ...
def sync_universe_data(tickers: list[str] | None = None, full: bool = False) -> SyncReport: ...
def run_quality_gate() -> QualityReport: ...
def use_research_lake(on: bool = True) -> None: ...   # D81
def freeze(*, source=None, target=None, decision_id: str, report_path=None) -> dict: ...   # data/snapshot.py
def verify(target=None) -> dict: ...
```

## 7. Features and the screening funnel

Features are computed per ticker per date using only data up to that date, and the funnel turns them into the event table that every model trains and tests on.

### 7.1 Feature modules

| Module | Output | Point-in-time note |
| --- | --- | --- |
| `price_action.py` | Swing highs and lows, support/resistance zones, candlestick patterns, trend state, the event trigger (support bounce) | A swing is only known k bars after it forms. The feature is dated at confirmation, not at the swing bar. This is the most common hidden lookahead in price-action code. |
| `smc_features.py` | Fair value gaps, order blocks, liquidity sweeps, BOS/CHoCH, premium/discount position | Same confirmation-date rule. |
| `ml_features.py` | 60 indicator columns (RSI, MACD, Bollinger, ADX, ATR, volume ratios and others) including a GARCH(1,1) 20-day volatility forecast | Rolling windows end at the signal date. The GARCH feature is refitted on a trailing window, never on the full series. The fit lives in `models/volatility.py` and is passed in as a function, so `features/` never imports `arch`. |

Definitions (D25). Each feature is dated at the bar where it becomes known.

- **Swings** (`find_swings`). A swing high at bar i has a high above each of the `SWING_BARS` (k) bars before it and at least as high as each of the k bars after it, so a flat double top gives one swing, at its first bar; swing lows mirror this. Each row has `kind`, `swing_bar`, `confirmed_at` (bar i + k) and `price`. Nothing downstream may treat `swing_bar` as the date the swing was known.
- **Zones** (`find_zones`, `zone_features`). Confirmed swings, highs and lows together, are taken in confirmation order; each joins the zone whose centre (mean member price) is nearest if that centre is within `ZONE_TOLERANCE_PCT`, otherwise it starts a new zone. Zones never merge. A zone exists once `ZONE_MIN_TOUCHES` swings have joined, and `known_at` is that swing's confirmation date. Each zone has `low` and `high` (lowest and highest member price), `touches` (members so far), `known_at`, `last_touch_at`, and `kind`: support when its midpoint is below the close at the as-of date, otherwise resistance. `zone_features` gives, per date, the nearest support below the close and the nearest resistance above it.
- **Candle patterns** (`candle_patterns`), flagged 0/1 on the pattern's last bar. Body = |close - open|, range = high - low, and a long candle has body ≥ `CANDLE_LONG_BODY` x range. Hammer: lower wick ≥ `CANDLE_WICK_MULTIPLE` x body, upper wick ≤ body, body > 0; shooting star mirrors it. Bullish engulfing: a bearish candle, then a long bullish candle whose body covers it (open ≤ previous close, close ≥ previous open) and is larger; bearish engulfing mirrors it. Morning star: a long bearish candle, a star with body ≤ `CANDLE_STAR_BODY` x the first body, then a long bullish candle closing above the first body's midpoint; evening star mirrors it. Doji are not a pattern: tiny-bodied noise must flag nothing.
- **Trend** (`trend_state`) is up, down or sideways per date, from the last two confirmed swing highs and the last two confirmed swing lows: up needs a higher high and a higher low, down a lower high and a lower low; anything else, including fewer than two swings of either kind, is sideways.
- **Fair value gaps** (`fair_value_gaps`). Bullish when bar i's low is above bar i-2's high, so the gap runs from that high (bottom) to that low (top); bearish mirrors it. The gap must be at least `FVG_MIN_GAP_PCT` of bar i-1's close, and is known at the close of bar i. It is filled at the first later bar that trades through it (a low at or below the bottom for a bullish gap, a high at or above the top for a bearish one); dipping into it is not a fill.
- **Order blocks** (`order_blocks`). An impulse is a candle whose body is at least `OB_IMPULSE_ATR` x the ATR(14) of the bar before it. A bullish block is the last bearish candle within `OB_LOOKBACK_BARS` before a bullish impulse, spanning that candle's low to high, and is known at the impulse's close; bearish mirrors it. It is broken at the first later close beyond it.
- **As-of fills and breaks.** With `asof`, a gap or block keeps its fill or break date only if that date is on or before `asof`.
- **Liquidity sweeps** (`liquidity_sweeps`). Bullish: a bar's low goes below the latest swing low confirmed before that bar and the bar closes back above it; bearish mirrors it on swing highs. A swing can be swept only while intact: its first sweep, or the first close beyond it, uses it up.
- **Structure breaks** (`structure_breaks`). An up break is a close above the latest swing high confirmed before that bar, a down break a close below the latest confirmed swing low; each swing is broken once. A break in the direction of the previous break (or the first break) is a BOS; the first break against it is a CHoCH.
- **Premium/discount** (`premium_discount`): per date, the close's position from the latest confirmed swing low (0) to the latest confirmed swing high (1); below `SMC_EQUILIBRIUM` is discount.
- **`smc_status(ticker, date)`** rates an event that already exists as confirm, neutral or conflict; nothing in `smc_features.py` produces events. It reads prices through `get_ohlcv` with asof = date. The score adds one point for each bullish item and takes one for each bearish one: the direction of the latest structure break; a sweep in the last `SMC_RECENT_BARS` bars; discount or premium; the close inside an unfilled gap or unbroken order block. A score of `SMC_CONFIRM_SCORE` or more confirms, `SMC_CONFLICT_SCORE` or less conflicts. Section 10 decides from backtest evidence whether the status moves the score at all.
- **Sequence features** (`sequence_features`, D38). The LSTM's daily inputs: the `SEQUENCE_FEATURES` columns, one row per date, built with the same builders and definitions as the indicator-vector columns of the same names. Registered in `FEATURE_FUNCTIONS`, so the lookahead suite checks it.
- **Indicator vector** (`indicator_vector`). The model feature columns are exactly `FEATURE_COLUMNS`, in order. Price action and SMC are not model inputs: they define the trigger (Task 1.14), the rule baseline and the confirmation step. Each name carries its own periods, and warm-up rows are NaN, never filled. A division by zero gives NaN. In the list below, c, o, h, l and v are close, open, high, low and volume; SMA and EMA are simple and exponential averages (EMA alpha 2/(n+1), started at the first value); Wilder means the ATR-style smoothing seeded with a plain mean; HH(n) and LL(n) are the highest high and lowest low of the last n bars including today.

| Column | Definition |
| --- | --- |
| `ret_n` | (c / c n bars ago - 1) x 100 |
| `close_sma_n`, `close_ema_n` | (c / SMA(n) or EMA(n) - 1) x 100 |
| `sma_ratio_a_b` | (SMA(a) / SMA(b) - 1) x 100 |
| `sma_slope_n_m` | (SMA(n) / SMA(n) m bars ago - 1) x 100 |
| `rsi_n` | 100 - 100 / (1 + Wilder(gains) / Wilder(losses)); 100 when there are no losses |
| `macd_line_f_s`, `macd_signal_f_s_g`, `macd_hist_f_s_g` | EMA(f) - EMA(s); its EMA(g); their difference; each in % of c |
| `bb_pctb_n_k`, `bb_width_n_k` | position of c in SMA(n) ± k x SD(n), population SD; band width in % of SMA(n) |
| `atr_pct_n` | `wilder_atr(n)` / c x 100 |
| `adx_n`, `plus_di_n`, `minus_di_n` | Wilder's directional movement: DI = 100 x Wilder(DM) / Wilder(TR); ADX = Wilder(DX) |
| `stoch_k_n`, `stoch_d_n_m` | 100 x (c - LL(n)) / (HH(n) - LL(n)); its SMA(m) |
| `willr_n` | -100 x (HH(n) - c) / (HH(n) - LL(n)) |
| `mfi_n` | money flow index on typical price (h + l + c) / 3 over n bars |
| `cmf_n` | sum of ((c - l) - (h - c)) / (h - l) x v over n bars, divided by the sum of v |
| `obv_ratio_n` | sum of sign(c change) x v over n bars, divided by the sum of v (-1 to 1) |
| `volume_ratio_n`, `volume_trend_a_b` | v / SMA(v, n); SMA(v, a) / SMA(v, b) |
| `log_traded_value_n` | log10 of the n-day average of c x v |
| `realized_vol_n` | standard deviation of daily log returns over n bars, x 100 |
| `range_pos_n` | (c - LL(n)) / (HH(n) - LL(n)) |
| `dist_high_n`, `dist_low_n` | (c / HH(n) - 1) x 100; (c / LL(n) - 1) x 100 |
| `body_pct`, `upper_wick_pct`, `lower_wick_pct` | signed body, upper wick and lower wick as % of h - l |
| `gap_pct` | (o / previous c - 1) x 100 |
| `breakout_n` | 1 when c is above the highest high of the n bars before today, else 0 |
| `up_days_n` | share of the last n closes that were above the close before |
| `aroon_up_n`, `aroon_down_n` | 100 x (n - bars since HH or LL of the last n + 1 bars) / n |
| `zscore_n` | (c - SMA(n)) / population SD(n) |
| `er_n` | efficiency ratio: abs(c - c n bars ago) / sum of abs daily changes over n bars |
| `garch_vol_h` | `models.volatility.garch_vol_forecast`: GARCH(1,1), constant mean, normal errors, fitted on the `GARCH_WINDOW` log returns ending at the date; square root of the summed h-day variance forecast, in %. Computed only for the dates asked for (event dates), because each value is a model fit. |

**Lookahead suite.** `features.FEATURE_FUNCTIONS` registers every public feature function with its shape. Frame functions (one row per date) must give the same rows up to t when the data after t is removed. List functions (swings, zones, gaps, blocks, sweeps, breaks) take `asof`, which filters the full-series result, fills and breaks included; on data ending at t they must equal the full series with `asof` = t. `tests/test_feature_invariance.py` runs every registered function on synthetic data in the fast suite, and on 20 real tickers with 5 seeded dates each (using the real GARCH fit) in the slow suite. A public function missing from the registry fails a test, as does a module in `features/` that is not listed.

### 7.2 Funnel stages

Stages 1-4 run identically in backtests and live scans. Stage 5 uses live-only data, so it runs in live scans only and backtest reports say so.

| Stage | Rule | Runs in backtest |
| --- | --- | --- |
| 1 Liquidity | 20-day average traded value at least Rs 1 crore, volume at least 50,000, price at least Rs 10 | Yes |
| 2 Trend | Close above the 200-day SMA, 50-day SMA above the 200-day SMA, higher highs and higher lows | Yes |
| 3 Relative strength | 6-month return above NIFTY 50's | Yes |
| 4 Volume | Rising volume or a breakout on above-average volume, no heavy selling, RSI between 20 and 80 | Yes |
| 5 Vetoes | Debt-to-equity above 200 (2x, as Yahoo reports it in percent; not applied to banks, NBFCs and insurers) or P/E above 150 rejects; a critical confirmed event in the last 72 hours rejects; quality figures (growth, ROE, debt, free cash flow) are shown, not scored | No |
| 6 Model score | Champion probability, calibrated, with SMC/ICT confirmation (section 10) | Yes |

**Exact rules (D26).** `features/funnel.py` splits each stage in two: `funnel_measures(ohlcv, benchmark)` computes the numbers a stage looks at, per date, from data up to that date (the NIFTY 50 close is aligned to the stock's dates by taking its last close on or before each date, never a later one); `funnel_stages` applies the thresholds from `config.py`. Every stage is judged on its own and returns pass or fail plus a reason: the comma-separated codes of the checks it failed, or `no_history` when a number it needs is not yet defined. `failed_stage` is the first stage that failed (0 when all pass) and `reason` repeats that stage's reason. `funnel_frame` returns both, one row per date.

| Stage | Check (passes when) | Reason code when it fails |
| --- | --- | --- |
| 1 | mean of close x volume over the last `LIQUIDITY_BARS` days ≥ `MIN_TRADED_VALUE` | `low_traded_value` |
| 1 | mean volume over the last `LIQUIDITY_BARS` days ≥ `MIN_VOLUME` | `low_volume` |
| 1 | close ≥ `MIN_PRICE` | `low_price` |
| 2 | close > SMA(`TREND_SMA_LONG`) | `below_sma_long` |
| 2 | SMA(`TREND_SMA_SHORT`) > SMA(`TREND_SMA_LONG`) | `sma_short_not_above_long` |
| 2 | higher highs and higher lows: `price_action.trend_state` is "up" | `no_hh_hl` |
| 3 | the stock's return over `RS_LOOKBACK_BARS` trading days > NIFTY 50's over the same two dates | `weak_relative_strength` |
| 4 | rising volume (mean volume of the last `VOLUME_RISING_BARS` days > mean of the `VOLUME_AVG_BARS` days before them) or a breakout on high volume (close > the highest high of the `BREAKOUT_BARS` days before today, on volume ≥ `VOLUME_SURGE_RATIO` x the mean of the `VOLUME_AVG_BARS` days before today) | `no_volume_signal` |
| 4 | no heavy selling: no day in the last `HEAVY_SELL_BARS` closed `HEAVY_SELL_DROP_PCT` or more below the day before on high volume (as defined above, for that day) | `heavy_selling` |
| 4 | `FUNNEL_RSI_MIN` ≤ RSI(`FUNNEL_RSI_PERIOD`) ≤ `FUNNEL_RSI_MAX`, the same RSI as the `rsi_n` feature columns | `rsi_out_of_band` |

`run_funnel(asof, tickers=None, *, reader=None) -> FunnelResult` judges every ticker on one date (default: the whole lake except the benchmark), reading prices through `get_ohlcv` with that as-of date. A quarantined ticker, or one missing from the lake, is excluded rather than judged; a ticker with no bar on the date fails stage 1 with `no_bar_on_asof`. `FunnelResult` holds `asof`, the sorted `survivors`, `stage_counts` (`input`, `excluded`, the count rejected at each of `stage1`-`stage4`, and `passed`; they add up to `input`), `verdicts` (each judged ticker's row) and `excluded` (ticker and why).

### 7.3 Event table

An event is a ticker-date that passes Stages 1-4 and shows a price-action trigger. `features/events.py` builds one row per event with its features and its label from the trade rule.

- **Trigger (D26): a confirmed support bounce,** `price_action.support_bounce`, true on day t when, with the nearest known support zone below the close (`zone_features`): a low in the last `TRIGGER_TOUCH_BARS` bars (t included) is at or below the zone's top plus `ZONE_TOLERANCE_PCT`; no close in those bars is below the zone's bottom; and t closes above its open, above the day before's close and above the zone's top. The uptrend comes from Stage 2. On the day a zone becomes known the bar after its second swing low is still in the window, so a confirmed double bottom can fire. It is registered in the lookahead suite like every other feature.
- **Regime** is the last entry of `REGIMES` starting on or before the signal date. A date before `DATA_START` raises.
- Columns, in order: `event_id` (ticker:YYYY-MM-DD), `ticker`, `signal_date`, `regime`, the `FEATURE_COLUMNS` (the indicator vector at the signal date, GARCH included when the caller passes the fit), then from `simulate_trade`: `label` (1 only on target), `r_multiple`, `days_held`, `outcome`, `entry_date`, `exit_date`, `risk_pct`, `return_pct`. Rows are sorted by signal date, then ticker.
- `r_multiple`, `days_held`, `risk_pct` and `return_pct` are float even for a ticker whose only events are still open, and tickers with no events are left out before the per-ticker tables are combined, so the dtypes and the hash do not depend on pandas' handling of empty entries (Task 1.23 review).
- Only resolved trades (target, stop or timeout) enter the table. An event whose trade is still open at the as-of date is left out until more data resolves it; it still starts a cool-off, so the event dates do not depend on how much later data exists.
- **Saved table stops at the last resolvable date (D30).** `research.baseline.build_events` keeps only signals before the trading day `LABEL_WINDOW_DAYS` + 1 before the benchmark calendar's last day (`resolvable(events, trading_days)`), the same bound as the holdout's test end. A later signal could be in the table only if it resolved quickly, so keeping it would tilt any later use of the table toward quick trades. `features/events.build_event_table` is unchanged; the cut is applied to what is saved.
- **Counts report (Task 2.2).** `python -m research.baseline` writes `reports/event_counts.md` with the table's hash and config hash, the calendar and the cut date, per-fold counts as `split_fold` sees them (training, fit, validation, test), the unscored holdout days (D28), and per-year counts by outcome. A fold with fewer than `THRESHOLD_MIN_TRADES` test events is flagged for the owner.
- Quarantined tickers and tickers missing from the lake are skipped; trimmed tickers start at their `usable_from` date (D24), all through `get_ohlcv`.
- The content hash is the SHA-256 of the column names, dtypes and every value in row order. `save_event_table` writes it and `config_hash()` into the Parquet metadata; `load_event_table` recomputes it and raises `EventTableError` on a mismatch.

- After an event, the same ticker cannot produce another for 10 trading days. Consecutive-day events on one stock are near-duplicates and would inflate the sample.
- The table is saved as Parquet with a content hash, so a bake-off result can always be tied to the exact events it used.

## 8. Backtest harness and validation protocol

The harness is written once in Phase 1 and frozen. Every model, including future challengers, is measured by the same code.

### 8.1 Folds

| Fold | Train on | Test on | Regime covered |
| --- | --- | --- | --- |
| 1 | 2011-2016 | 2017-2018 | 2018 correction |
| 2 | 2011-2018 | 2019-2020 | 2020 crash and recovery |
| 3 | 2011-2020 | 2021-2022 | 2022 drawdown |
| 4 | 2011-2022 | 2023-2024 | 2023-24 bull run |
| Holdout | 2011-2024 | 27 Mar 2025 - 17 Aug 2026 (D28) | Scored once |

- The last 60 trading days of every training window are dropped, because their labels look into the test period.
- Inside each training window, the final 20% by date is the validation slice for tuning and threshold choice.
- **Exact rules (D27).** `make_folds(trading_days=None, *, include_holdout=False, reader=None)` builds the folds from `REGIMES`; the holdout fold is returned only with `include_holdout=True`. Every window is half-open, [start, end). Trading days are the benchmark's dates, read through `get_ohlcv` unless a calendar is passed.
  - **Purge:** a training row has its signal before `train_end`, the trading day `PURGE_DAYS` before the first trading day of the test, so exactly the last 60 trading days are dropped. A row whose stored exit date is on or after the test start is dropped as well.
  - **Validation slice:** the last `VALIDATION_FRACTION` of the training window's trading days, from `validation_start` to `train_end`. The fit rows before it are purged against it the same way: signal before `fit_end`, `PURGE_DAYS` trading days before `validation_start`, and exit before `validation_start`.
  - `split_fold(events, fold)` returns `fit`, `validation`, `train` (fit, validation and the rows the inner purge drops) and `test`, each in the caller's row order.
  - **Holdout end (Task 1.23 review):** the holdout's test window ends `LABEL_WINDOW_DAYS` + 1 trading days before the calendar's last day (2026-08-17 on the data to 2026-11-13), so every signal it scores has its whole label window; without this, the table's resolved-only rule would keep quick trades and drop slow ones. The event table must be built to the same date as the calendar.
  - **Holdout scoring start (D28, review finding 3):** the holdout trains exactly as before, purged against `test_start` = `HOLDOUT_START` and fitted as of the day before it, but scores only signals from `score_start`, the trading day `LABEL_WINDOW_DAYS` after the first trading day on or after `HOLDOUT_START` (2025-03-27). A fold 4 trade signalled on the last day of 2024 can exit as late as that day's open, so the first holdout entry comes after every fold 4 outcome and no price is shared between tuning results and the holdout. For folds 1-4 `score_start` equals `test_start`. `make_folds` raises `ValueError` when the calendar leaves no scoring window.
- 2011-13 can only ever be training data in an expanding design. Reports say so and do not present it as a tested regime.

### 8.2 Simulation

- The harness steps through dates and sets `asof` on the data reader, so any read past the simulated date raises.
- **Steps per fold (D27),** identical for every model, with no branch on the model's name or type:
  1. `fit` on the fit rows, as of the day before `validation_start`.
  2. `predict_proba` on the validation slice, one signal date per call, inside `simulated_asof(date)`.
  3. `choose_threshold` on the validation predictions and their stored R: of the candidates 0, `THRESHOLD_STEP`, ... below 1, the one whose validation events with probability at or above it have the highest mean R, among those keeping at least `THRESHOLD_MIN_TRADES` events; a tie goes to the lower threshold, and with no eligible candidate the threshold is 0 (every event is taken).
  4. `fit` again on all training rows, as of the day before `test_start`.
  5. `predict_proba` on the test period, date by date as in step 2.
  6. Every test event at or above the threshold is a trade, settled by `simulate_trade` on prices read up to the event table's last exit date.
- Fits also run inside `simulated_asof(asof)`. `predict_proba` never receives the trade columns (label, R, outcome, dates), must return one value in [0, 1] per event indexed like its input, and otherwise raises `HarnessError`. The harness passes copies, so a model cannot change the caller's events.
- `run_backtest` takes a keyword-only `reader=` (default `get_ohlcv`) for the settlement reads; tests pass a fake.
- Trades follow `core/trade_rule.py` exactly, with costs on both sides.
- Per-trade statistics treat every event independently. A separate equity curve assumes 1% of capital at risk per trade and at most 10 open positions, for drawdown only.
- **Equity curve (D27).** `equity_curve(trades)` opens trades in entry-date order (then signal date, then input order). Each risks `EQUITY_RISK_PCT` of the closed-trade equity at its entry, starting from 1.0. A trade holds its slot from entry through its exit date, and a trade entering while `EQUITY_MAX_OPEN` are open is skipped. Profit (risk x R) is booked on the exit date. The curve starts at 1.0 on the first entry date; max drawdown is the largest fall from a running peak, in percent. Skipped trades still count in every per-trade metric.

### 8.3 Report

```python
def run_backtest(model: SetupModel, events: pd.DataFrame, folds: list[Fold]) -> PerformanceReport: ...
```

- **Exact metrics (D27).** `performance_summary(trades)` gives one row for all trades (`overall`), then one per regime that has trades, in `REGIMES` order, with columns `trades`, `win_rate`, `expectancy_r`, `mean_roi_pct`, `median_days_held`, `ci_low`, `ci_high`, `max_drawdown_pct` (from that row's trades' own equity curve). A win is a trade with R above zero, so a timeout counts by its realised R and a zero is not a win. Expectancy is the mean R; mean ROI% is the mean `return_pct`, both after costs.
- **Bootstrap.** `month_block_bootstrap` groups trades by the calendar month of their signal date. Each of `BOOTSTRAP_DRAWS` draws picks as many months as there are, with replacement, seeded by `SEED`, and takes the mean R of every trade in the months picked. The interval is the central `BOOTSTRAP_LEVEL` of the draws. Each regime row is bootstrapped on its own trades.
- **Written report.** `research/report.py`: `render_backtest(report, *, universe_date=None)` returns Markdown and `write_backtest_report(report, path=None, *, universe_date=None)` writes it (default `reports/backtest_<model>.md`, LF line endings). It prints the survivorship note (universe date from `universe.csv` unless given), the full event-table and config hashes, notes stating that 2011-13 (indeed all of 2011-16) is training data only and that Stage 5 is not in the backtest, a fold table (test window, purge and validation dates, row counts, threshold, trades), the overall table with outcome counts, and one table per tested regime. Numbers have fixed formats and there are no timestamps, so two runs on the same inputs give byte-identical files.
- `PerformanceReport` holds `model_name`, `folds` (per fold: the threshold and the fit, validation, train, test and taken counts), `predictions` (every validation and test event with its probability and whether it was taken), `trades` (each taken event's settled trade), `summary`, `event_table_hash` and `config_hash`.

`PerformanceReport` holds, overall and per regime: trade count, win rate, expectancy in R, mean ROI%, max drawdown, median days held, and the 95% bootstrap interval of expectancy. The bootstrap resamples by calendar month with 2,000 draws, because trades cluster in time. Every report prints the survivorship note, the event-table hash and the config hash.

### 8.4 Harness tests

| Test | Passes when |
| --- | --- |
| Lookahead injection | A feature deliberately shifted one day into the future makes the run fail. |
| Determinism | Two runs with the same inputs give byte-identical reports. |
| Purge | No training row has a label window that reaches the test start date. |
| Split type | A search of the code base finds no shuffled or random split. |
| Trade-rule agreement | Label, harness outcome and monitor replay match on 100 sampled trades. |
| Cost sanity | A strategy that buys and sells at the same price loses exactly two costs. |

## 9. Model bake-off specification

Each contender returns P(target before stop) for every event, and `research/bakeoff.py` runs them all through `run_backtest` on the same folds. The models differ only in how they get to that probability.

### 9.1 Contenders

| Model | Library | Input | How the probability is produced | Tuned |
| --- | --- | --- | --- | --- |
| Rule baseline | none | Price-action flags | Fires on a confirmed support bounce in an uptrend; probability is the training-window hit rate | Nothing |
| XGBoost | xgboost | Feature vector | `predict_proba` | Depth, learning rate, trees, subsampling, class weight |
| LSTM | PyTorch | Last 60 days of about 20 normalised features per event | Sigmoid output of one global model trained across all tickers; 3 seeds averaged | Layers (1-2), hidden size (32-64), dropout, learning rate |
| ARIMA | statsforecast AutoARIMA | Trailing 500 daily log returns of the ticker | Simulate 2,000 paths of 60 days: ARIMA mean, GARCH variance; share of paths that hit target before stop | Order search bounds |
| ETS | statsforecast AutoETS | Trailing 500 days of log price | Same simulation, using the model's own error variance | Model form (additive or damped trend) |
| GARCH(1,1) | arch | Trailing 500 daily log returns | Same simulation with zero drift and GARCH variance: a pure-volatility benchmark | Distribution (normal or Student-t) |

**XGBoost, exactly (D34).** `models/contenders/xgb.XGBContender(reader=None, *, use_garch=True, **params)` trains `xgboost.XGBClassifier` (binary logistic, histogram trees, one thread, `random_state=SEED`) on `FEATURE_COLUMNS` in config order, ignoring every other column; a missing feature column raises. It reads no prices. The tuned parameters are depth, learning rate, number of trees, row subsampling and class weight (`scale_pos_weight`), with defaults in `XGB_DEFAULTS` and ranges in `XGB_SEARCH`; any other parameter is refused. `use_garch=False` drops `garch_vol_20` and names the model `xgb_no_garch`, for the GARCH ablation (section 9.2). The booster is saved in UBJSON inside a JSON file with the parameters and the flag.

**Path simulation, exactly (D35).** `models/path_sim.hit_probability(sigma, up, down, *, mu=0.0, df=None, n_paths=None, n_days=None, seed=None)` simulates `SIM_PATHS` paths of `LABEL_WINDOW_DAYS` daily log returns, `mu + sigma x shock`, with `sigma` and `mu` given as numbers or one value per day, shocks standard normal or Student-t scaled to unit variance (`df` > 2), and `numpy.random.default_rng(SEED)` for every event, so an event's probability does not depend on the others. A path is a hit when a cumulative close reaches `up` before one reaches `-down`; a path that does neither is a timeout. `trade_barriers(ohlcv, signal_date)` gives `up = log(1 + RR_MULTIPLE x risk)` and `down = -log(1 - risk)`, with risk the trade rule's ATR over price clipped to [`RISK_MIN_PCT`, `RISK_MAX_PCT`] but on the signal close, because the next open is not known on the signal date; NaN before the ATR exists. `trailing_log_returns(ohlcv, signal_date, n)` is the last n close-to-close log returns ending on the signal date.

**Shared classical contender (D36).** `models/path_sim.PathContender` holds what ARIMA, ETS and GARCH share: it reads each event's prices up to the signal date, takes the model's history (by default the trailing `GARCH_WINDOW` log returns), asks the subclass's `path(history)` for the daily mean, daily volatility and Student-t degrees of freedom (or None), and returns `hit_probability`. `fit` stores the training hit rate, used whenever no path can be made (unreadable ticker, no bar, short history, no ATR, or a fit that raises `ValueError`, `ArithmeticError` or `LinAlgError`). Saving writes the name, parameters and hit rate as JSON. `models/base.suggest(trial, search)` turns a config search tuple into one trial's parameters for every contender.

**ARIMA, exactly (D36).** `models/contenders/arima.ArimaContender(reader=None, **params)` fits statsforecast's `AutoARIMA` (non-seasonal, stepwise, order search bounded by `max_p` and `max_q`) to the trailing 500 log returns ending at the signal date. Its 60-day mean forecast is the daily drift of the paths; the daily volatility is a zero-mean GARCH(1,1) forecast fitted to the ARIMA's in-sample residuals. `max_p` and `max_q` are tuned over `ARIMA_SEARCH`; any other parameter is refused.

**LSTM, exactly (D38).** `models/contenders/lstm.LstmContender(reader=None, **params)` is one model across all tickers. An event's input is the last `SEQUENCE_DAYS` rows of `sequence_features` ending on its signal date, from prices read up to that date (each ticker read once, up to its latest signal in the batch); a shorter history is padded with NaN at the start, and an unreadable ticker gives an empty window. Inputs are normalised per feature with the mean and standard deviation of the training events' windows, NaN set to 0, clipped to +-`LSTM_CLIP`. The network is a PyTorch LSTM (`layers`, `hidden`, `dropout`) whose last hidden state passes through dropout and a linear layer; it is trained with binary cross-entropy and Adam (`learning_rate`) for `LSTM_EPOCHS` epochs of `LSTM_BATCH_SIZE`, on the CPU. `LSTM_SEEDS` networks with seeds `SEED`, `SEED` + 1, ... are trained and their probabilities averaged. Saving writes the parameters, seeds, normalisation and network weights with `torch.save`.

**ETS, exactly (D37).** `models/contenders/ets.EtsContender(reader=None, *, form=None)` fits statsforecast's `AutoETS` with additive errors and an additive trend (`AAN`), plain or damped (`form`, tuned over `ETS_FORMS`), to the trailing 500 daily log closes ending at the signal date. The daily drift is the step-by-step change of the mean forecast from the last log close; the daily variance is the step-by-step change of the forecast variance, read off the model's own `ETS_INTERVAL_LEVEL`% interval as `((hi - mean) / z)^2`, with a negative step counted as zero. No GARCH is involved: ETS uses its own error variance, as section 9.1 says.

**GARCH, exactly (D35).** `models/contenders/garch.GarchContender(reader=None, *, dist=None)` reads each event's prices up to its signal date, fits a zero-mean GARCH(1,1) (`models/volatility.garch_variance_path`) to the trailing `GARCH_WINDOW` (500) log returns, forecasts the daily volatility for the next 60 days and returns `hit_probability` with zero drift and, for Student-t errors, the fitted degrees of freedom. `dist` is tuned between `GARCH_DISTS`. `fit` stores only the training hit rate, which is the probability when the ticker cannot be read, has no bar on the signal date, has fewer than 500 returns or no ATR yet, or the fit fails.

**Rule baseline, exactly (D27).** `models/contenders/rule_baseline.RuleBaseline` fires when `price_action.support_bounce` is true and `trend_state` is `up` on the signal date, computed from prices it reads itself up to that date (so the harness's as-of cap applies). Its probability is the share of targets among the events it was fitted on; it returns 0 where it does not fire, for a ticker it cannot read, or a date with no bar. Every event in the table is a support bounce in an uptrend by construction, so on real events it fires every time, its validation predictions are one constant and the threshold falls to 0: the floor is "take every event". A real event on which it does not fire means a flag came out differently with less data, which would be lookahead. `research/baseline.py` (`python -m research.baseline [--rebuild]`) builds the full event table with the GARCH fit, saves it to `events.parquet` unless one exists, runs the baseline through folds 1-4 and writes `reports/baseline.md`.

### 9.2 Things to state in the report

- **Path simulation uses closes.** Simulated paths have no intraday highs, so the three classical models check both barriers on closes. This understates target hits slightly and is noted beside their results.
- **GARCH has three roles.** It is a benchmark on its own, the variance engine for the ARIMA paths, and a feature for the ML models. The report includes an ablation: XGBoost with and without the GARCH feature.
- **Native metrics.** A side table gives 1-day and 20-day forecast MAE against a random walk for ARIMA and ETS, and QLIKE against realised volatility for GARCH. These answer "is it a good forecaster"; the main table answers "does it pick better trades".
- **Fold runs, exactly (D42).** `python -m research.fold_runs` (`research/fold_runs.run_folds(events, *, reader=None, folds=None, names=None, registry_root=None, sample_cap=None, scoring_asof=None)`): (1) tunes every registered contender on every fold, the holdout fold included, on its validation slice only (`tune_all`), saving each finished tuning at once to `reports/tuning_results.json` with the event-table, config and harness hashes, so a stopped run resumes and a checkpoint from other hashes is refused; (2) writes the best parameters per contender and fold to `models/registry/frozen_params.json` once (`registry.write_frozen_params`; a rerun must find the same parameters); (3) scores folds 1-4 with `run_bakeoff`, each contender built per fold with its frozen parameters, to `reports/bakeoff_results.parquet`; (4) saves each classical contender's native forecasts on the scored events, with that fold's parameters, to `reports/native_forecasts.parquet`; (5) runs the GARCH ablation on XGBoost's frozen parameters to `reports/ablation_results.parquet`; (6) writes `reports/tuning_log.md` (`research.report.render_tuning_log`). The holdout is not scored here. The tuner reuses the score of repeated parameters, so a two-choice space costs two fits; `TuningResult.to_dict` and `from_dict` carry results through the checkpoint.
- **Holdout lock, exactly (D43).** `python -m research.holdout [--decision D<n>]` (`research/holdout.run_holdout(events, *, reader=None, fold=None, registry_root=None, decision_id=None, names=None, now=None)`) refuses to start until `frozen_params.json` exists, and when the event table or the harness hash differs from the frozen ones. It builds every contender with its frozen holdout-fold parameters, runs them through `run_bakeoff` on the holdout fold (trained as of the day before `HOLDOUT_START`, scored from 2025-03-27 to the fold's end) and writes `reports/holdout_results.parquet`. Each run is appended to `reports/holdout_runs.json` and rendered to `reports/holdout_run_log.md`: run number, UTC timestamp, event-table, config, harness and frozen-parameter hashes, the frozen parameters, events scored and decision id. The first run needs no decision id; a later run is refused unless it names a decision-log row (`D` and a number).
- **Rebuilt table, exactly (D81).** `python -m research.fold_runs rebind --decision D<n>` (`research/fold_runs.rebind(events, *, decision_id, registry_root=None, path=None)`) moves the finished tuning to a rebuilt event table without retuning: it checks that the best parameters in `reports/tuning_results.json` equal `frozen_params.json`, then gives both files the new event-table, config and harness hashes and appends the old ones, with the decision id, under `rebound` (`registry.rebind_frozen_params`, refused without a decision id or under one already used). After it, `run_folds` finds every tuning done and only scores, and the holdout runs again only with its own decision id.
- **Native metrics and ablation, exactly (D40).** `research/native_metrics.forecast_rows(model, events, *, reader=None, scoring_asof=None)` asks a classical contender's own `path` at each signal date, from prices read with that date as the as-of date, and for each horizon in `NATIVE_HORIZONS` sums the first h daily means (forecast return) and daily variances (forecast variance); it scores them against the actual h-day log return from the signal close and the realised variance (sum of squared daily log returns over those days), read later. Events with too little history, a failed fit or too few later bars are left out. `native_table(rows)` gives per model and horizon the count, MAE, the zero-return random walk's MAE and their ratio, QLIKE (`RV/F - log(RV/F) - 1`, rows with no realised movement left out) and the QLIKE of a naive forecast (trailing 500-day sample variance times h). `garch_ablation(events, folds=None, *, reader=None, sample_cap=None, params=None)` runs `xgb` and `xgb_no_garch` through `run_bakeoff` with the same parameters per fold, so both are scored on the same events.

### 9.3 Compute plan

- Classical models are fitted per event, so each test fold uses a sample of at most 5,000 events, drawn with a fixed seed and stratified by month. Every model is scored on that same sample.
- Tuning budget per model per fold: 50 Optuna trials or 2 hours, whichever ends first. v1 gave XGBoost 150 trials; the equal budget matters more than its size.
- Each run writes `reports/bakeoff_results.parquet` with `event_id`, `model`, `fold`, `proba`, `label`, `r_multiple`, so tables can be rebuilt without refitting.
- **Runner, exactly (D31).** `research/bakeoff.run_bakeoff(models, events, folds=None, *, reader=None, sample_cap=None)` refuses an empty list or repeated model names and defaults to the four regime folds. For each fold it draws the test sample once with `sample_test_events(test, cap=None, seed=None)`: the whole test period when it has at most `BAKEOFF_SAMPLE_CAP` events; otherwise each calendar month gets its proportional share rounded down, the rows left over go to the months with the largest remainders (earlier month on a tie), and rows are drawn within each month with `numpy.random.default_rng(SEED)` in date and `event_id` order, so the draw does not depend on row order. Each model then runs through `run_backtest` on that fold alone, with the fold's unsampled test rows removed and nothing else, so they still train later folds. A thin wrapper times each model's `fit` and `predict_proba` calls; it passes nothing else on and the runner names no contender. The per-fold reports are joined into one `PerformanceReport` per model, carrying the full table's hash. `BakeoffResult` holds `results`, `reports`, `runtimes` (model, fold, fit, predict and total seconds), `samples` (fold to sorted event ids) and the table hash.
- **Timing run (D39, Checkpoint 2B).** `python -m research.bakeoff timing [--sample N] [--fold NAME]` runs every registered contender, untuned, through one fold (default fold 1) with at most N test events (default 500) and writes `reports/bakeoff_timing.md` (`research.report.render_timing`): fit, predict and total seconds per model, seconds per predicted event, and projections for an untuned full run and for the most tuning can take under the equal budget. It sizes the full run in Task 2.12; it is not a result.
- **Tuner, exactly (D32).** `research/tuning.tune(build, space, events, fold, *, n_trials=None, hours=None, clock=time.monotonic) -> TuningResult` gives every contender the same budget: at most `TUNING_TRIALS` trials or `TUNING_HOURS`, whichever ends first, with Optuna's TPE sampler seeded with `SEED`. The clock is read at the start and before each trial, so a trial that starts inside the budget finishes. Each trial builds `build(**params)`, fits it on the fold's fit rows as of the day before the validation slice and predicts the validation slice date by date with the trade columns hidden, through the harness's own fit and predict steps; the objective is the Brier score against the validation labels, minimised. Test events and purged rows never reach the model, and the harness still picks the threshold. A contender whose `search_space` is None is evaluated once. `TuningResult` holds `best_params`, `best_value`, `trials`, `seconds`, `stopped_by` (trials, time or no_space) and `history`.
- **Contender contract (D32).** Every class in `models.registry.CONTENDERS` has `name` equal to its key, a constructor `cls(reader=None, **params)`, and `search_space`: None or a function of an Optuna trial returning those keyword parameters. A contender that reads prices keeps its reader in `reader`, so a loaded model can be given one again. `tests/test_contender_contract.py` runs over the registry list and checks: one probability in [0, 1] per event, indexed like the input; save then load gives identical predictions; two fits on the same data give identical predictions; `fit` reads no price after its as-of date and `predict_proba` none after the signal date.
- **Per-fold models (D40).** An entry of `run_bakeoff`'s model list may be a `PerFold(name, build, params)`: `build(fold)` makes that fold's model (for tuned parameters), which must keep the name, and `params` (fold to parameters) is recorded in `BakeoffResult.params`.
- `write_results(result, path=None)` writes `reports/bakeoff_results.parquet` with the columns `event_id`, `model`, `fold`, `regime`, `signal_date`, `proba`, `threshold`, `taken`, `label`, `r_multiple` (test rows only), and in its metadata the event-table hash, the config hash, the harness hash (SHA-256 of `research/harness.py` and `core/trade_rule.py` with line endings normalised) and the runtimes; `load_results(path=None)` returns the frame and that metadata.

### 9.4 Report layout

1. Setup: event counts per fold, config hash, survivorship note.
2. Main table: expectancy, win rate, trade count and interval per model, overall.
3. One table per regime.
4. Probability quality: PR-AUC, Brier score, calibration plot per model.
5. Native forecasting metrics.
6. Runtime: fit and scoring time per model.
7. Holdout results.
8. Recommendation against the selection rule in PRD section 4.

**Selection rule, exactly (D41).** `research/selection.select_champion(results, holdout=None, *, runtimes=None, incumbent=None, baseline=None, complexity=None) -> Selection` is a pure function of the results rows (a trade is a row with `taken`), committed before any bake-off result existed. Every model other than the incumbent (`SELECTION_INCUMBENT`, XGBoost), the rule baseline included, is a challenger. It passes when (1) the `BOOTSTRAP_LEVEL` interval of its expectancy advantage over the incumbent lies above zero, from a paired month-block bootstrap (`paired_advantage`: the same months, drawn with `SEED`, for both models' trades in each of `BOOTSTRAP_DRAWS` draws); (2) its regime expectancy is below the incumbent's in at most `SELECTION_MAX_WORSE_REGIMES` tested regimes, a regime with no trade counting as worse; and (3) its holdout mean R is above the incumbent's, which fails while the holdout is unscored. Passing challengers are tied unless one is clearly better than another (their own paired interval above zero); among the tied the simplest in `SELECTION_COMPLEXITY` wins, then the fastest, then by name. With none passing, the incumbent stays. `Selection` holds the champion, each challenger's `Verdict` (advantage, interval, worse regimes, holdout advantage, reasons), the tied list, whether the champion clearly beats the baseline, and the findings "No model beats xgb." (no challenger other than the baseline passes) and "Nothing beats the rule baseline." (no other model's advantage over the baseline is clearly above zero).

**Report, exactly (D44).** `python -m research.fold_runs report` (`research.report.write_bakeoff_report`) builds `reports/bakeoff.md` from the saved files only (`bakeoff_results.parquet` and its metadata, `holdout_results.parquet`, `native_forecasts.parquet`, `ablation_results.parquet`, `tuning_results.json`, and the event table for each trade's return, days held and dates); nothing is fitted, predicted or tuned. `render_bakeoff` gives the eight sections above in order: setup (hashes, the selection-rule commit, counts per fold); the overall table per model (trades, win rate, expectancy with its interval, mean ROI, median days held, max drawdown), with the note that ARIMA, ETS and GARCH check both barriers on daily closes; one such table per regime; probability quality (scored events, base rate, PR-AUC, Brier score, precision at threshold, and a calibration table of mean predicted against observed target rate in five probability bands); native metrics (MAE and its random-walk ratio, QLIKE beside the naive forecast, the close-only note again, and the GARCH ablation with its paired interval); runtime (fit, predict and total seconds, tuning minutes and trials); the holdout table, or a line saying it has not been scored; and the recommendation, which is `select_champion`'s output: the champion, each challenger's advantage, interval, worse regimes, holdout advantage and reasons, the comparison with the rule baseline and the findings. Models are listed simplest first; rows are sorted before any sum, so the text is the same for the same files.

*Study PDFs, exactly (D95).* `python -m research.study_pdfs [--reports-dir PATH]` (`write_study_pdfs`) reads the same saved files (`bakeoff_results.parquet` and its metadata, `holdout_results.parquet`, the event table, the champion's name from `champion.json`) and writes `reports/bakeoff_metrics.md` (`render_metrics`), `reports/bakeoff_report.pdf` (`reports/bakeoff.md` laid out on A4 landscape pages) and `reports/bakeoff_metrics.pdf`. The metrics report has key points stated from the numbers, then for folds 1-4 and for the holdout: classification at each model's threshold (`classification_table`: positive class label 1, predicted positive a taken trade; accuracy, precision, recall, specificity, F1, balanced accuracy, MCC, lift over the base rate), the confusion matrix, threshold-free probability quality (`probability_table`: ROC-AUC, PR-AUC and its lift, Brier score and its skill over the base rate, log loss) and trading figures (`trading_table`: the harness's summary, a win being R above zero, plus total R, profit factor, average win and loss, payoff ratio and Sharpe per trade). Both PDFs open with a note that they are interim progress on the interim champion, to be rebuilt after the final training, and not a live track record. Nothing is refitted or rescored; the holdout rows are the ones scored once. `write_markdown_pdf(text, path, *, title)` lays out headings, paragraphs, bullets and tables (a table too wide shrinks its type and wraps long cells; one too long repeats its header on the next page) with matplotlib; the same text gives the same bytes.

### 9.5 After the bake-off

The winner is refitted on 2011-2024, calibrated (section 10), saved to `models/registry/` and named in `champion.json`. `python -m research.fold_runs champion` (`record_champion`) applies the selection rule to the saved fold and holdout results, refits the champion on the holdout fold's training rows as of 2024-12-31 with its frozen holdout-fold parameters, saves it as a new registry version and writes `champion.json` with `trained_through` 2024-12-31 and the event-table hash; calibration, threshold and quadrant medians stay null until Phase 3 (D44); `python -m research.fold_runs calibrate` then fills the calibration path (D47). Losing contenders stay in `models/contenders/` so the quarterly retrain can re-run any of them as a challenger.

*Interim (D50).* This refit is an interim champion. The bake-off selects the model; it is not the final training (section 9.6).

### 9.6 Final training (federated learning, reserved)

Reserved for the owner (D50). The champion's final training will use federated learning; the owner is designing it and this section is written when the design is handed over. Nothing here is specified or built before then. Two things are fixed: the final model is a `SetupModel` recorded in `champion.json` through `models/registry`, so lanes 4-7 are unchanged; and after it is recorded `python -m research.fold_runs calibrate`, `python -m decision.smc_confirm` and `python -m decision.analogs` are run again for it, replacing the interim calibration, SMC delta, threshold and quadrant medians. The Gate 3 calibration check (every checked bucket within `CALIBRATION_TOLERANCE_PCT` of its realised rate) must pass on the final model's map (D56).

*Feature influence study, exactly (D91, the first step the owner handed over).* `python -m research.feature_study [--fetch-fundamentals] [--out PATH]` reads the frozen research lake (D81) and writes `reports/feature_study.md`, `reports/feature_study.png`, `reports/feature_study.pdf` (a two-page summary in plain words for readers outside the project, every sentence generated from the numbers, `FEATURE_STUDY_AUTHOR` on the cover), `reports/feature_study_ic.parquet` and `reports/feature_study_weights.parquet`; it trains nothing the registry, the champion or the live system uses and writes no state. `size_table(tickers, *, reader, year, end)` takes NSE stocks with prices from the first trading day of `FEATURE_STUDY_SIZE_YEAR` to `FEATURE_STUDY_END` (quarantined ones left out) and records the year's median daily traded value and whether the stock passed funnel stage 1 that year (medians of the `LIQUIDITY_BARS`-day averages against `MIN_TRADED_VALUE` and `MIN_VOLUME`, median close against `MIN_PRICE`). `draw_stocks` ranks the eligible ones by that value, splits them into equal thirds (`FEATURE_STUDY_TIERS`) and draws `FEATURE_STUDY_STOCKS_PER_TIER` from each with `SEED`. `study_rows` gives one row per stock every `FEATURE_STUDY_SAMPLE_EVERY` trading days once a year of returns exists: the `FEATURE_COLUMNS` (`indicator_vector`, GARCH as in the event table) and `market_features` (`rel_ret_w`, `nifty_ret_w`, `nifty_vol_w` for each `FEATURE_STUDY_MARKET_WINDOWS`; `beta_b`, `corr_nifty_b` over `FEATURE_STUDY_BETA_DAYS`; NIFTY above its `TREND_SMA_LONG` average), and `fwd_h`, `end_h` for each `FEATURE_STUDY_HORIZONS`, missing when h days ahead falls after `FEATURE_STUDY_END`, which a cross-check keeps before `HOLDOUT_START`. Rows also carry `mkt_h` (NIFTY's return over the same days) and `xs_h` (the excess return). Picking and timing are measured apart, because every stock shares the market's move: `cross_section_ic` gives, per sample date with at least `FEATURE_STUDY_MIN_ROWS` stocks, each feature's rank correlation with the forward return across them (a market-wide feature, the same for every stock, gives none), and `by_month` averages the dates of each month and `ic_summary` gives the mean over months, a `BOOTSTRAP_DRAWS` whole-month interval at `BOOTSTRAP_LEVEL`, the share positive and the share of years keeping the overall sign (`stable` from `FEATURE_STUDY_STABLE_SHARE`). `stock_ic` gives, per stock with at least `FEATURE_STUDY_MIN_ROWS` dates, each feature's rank correlation with the stock's own forward return over the whole period, and `timing_summary` the mean over stocks and the share of stocks keeping its sign (`stable`). Chance baselines, `FEATURE_STUDY_NULL_DRAWS` draws each: `relabel_null` pairs each stock's returns with another stock's features on the same dates (picking), `shift_null` slides every stock's returns against its own features by the same share of its dates, at least a year's worth from no slide, keeping both series' autocorrelation and the stocks' common market moves (timing; sliding each stock by its own amount averaged the market away and made the baseline too narrow); `against_null` marks a figure `beyond_chance` when it lies outside every draw. Measuring timing within single years was tried and dropped: on random walks it gave slow features correlations near -0.4. `weightage(rows, features, horizon, folds, *, target)` uses `split_fold` on folds 1-4 (signal date the row's date, exit date `end_h`): `models.feature_importance.fit_regressor` (XGBoost on `FEATURE_STUDY_THREADS` CPU threads, fixed because the thread count changes the trees slightly; on this data the CPU is faster than the GPU; `XGB_DEFAULTS` shape, regression on the percentile rank of `fwd_h`, or of `xs_h` for the excess target) on the training rows, then `permutation_drops` on the test rows for each feature and each family (`FAMILIES`), `FEATURE_STUDY_PERMUTATION_REPEATS` shuffles; the drop in rank correlation, averaged over folds and floored at zero, is scaled to 100%, and reported only where the model's rank correlation on the test rows was positive in at least `FEATURE_STUDY_SIGNAL_FOLDS` folds. Everything runs for all stocks and for each tier. Fundamentals, a side study: `yahoo_statements` (annual income statement and balance sheet), saved once by `--fetch-fundamentals` to `FEATURE_STUDY_FUNDAMENTALS_PATH`; `fundamental_features` uses the latest year known `FEATURE_STUDY_FUNDAMENTAL_LAG_DAYS` after its end (return on equity, debt to equity, net margin, revenue and earnings growth, earnings yield, book to price); picking rank correlation only, all stocks together, next to the technical features over the same rows. The report states the survivorship note, the snapshot, `config_hash()`, and that every figure is an association, not a cause and not a live track record.

## 10. Decision engine and scoring

A scan turns funnel survivors into at most five candidates through six fixed steps. No step invents a number: each figure on a candidate card comes from the model, the trade rule or historical analogs.

1. **Raw score.** `p_raw = champion.predict_proba(event)`.
2. **Calibration.** `p_cal = isotonic(p_raw)`. The isotonic map is fitted on the champion's out-of-sample walk-forward predictions and saved beside the model.
   *Exactly (D47).* `python -m research.fold_runs calibrate` (`calibrate_champion`) fits `models.calibration.fit_calibration` on the champion's predictions in bake-off test folds 1-4 (`reports/bakeoff_results.parquet`, whose event-table hash must be the champion's; the holdout is refused), saves the map beside the model as `<name>/<version>/calibration.json` (its breakpoints, sorted JSON, loadable without scikit-learn) and records that path in `champion.json`. Every flat step of the map rests on at least `CALIBRATION_MIN_STEP` events: after the isotonic fit, the smallest step below the minimum is merged into the neighbour with the closer value until none is left, so no score maps to a rate measured on a handful of events. `transform` joins the breakpoints with straight lines and holds the end values beyond them. The check, `reports/calibration.md` and `reports/calibration.png`, puts the calibrated probability in `CALIBRATION_BUCKETS` equal-width buckets and compares each bucket's mean with its realised target rate, on two sets the map being checked never saw: folds 2-4, each calibrated by a map fitted on the folds before it (`forward_calibration`), and the holdout, calibrated with the final map. A bucket with at least `CALIBRATION_MIN_TRADES` events that sits more than `CALIBRATION_TOLERANCE_PCT` points away is flagged.
3. **SMC/ICT confirmation.** Each event gets a status of confirm, neutral or conflict. `p_adj = p_cal + delta[status]`, where delta is the measured out-of-sample difference in hit rate against neutral, capped at 0.05 either way. If the interval of that difference includes zero, delta is 0 and the status is display-only. SMC/ICT is evaluated only on events that already exist, so it cannot originate a signal.
   *Exactly (D48).* `python -m decision.smc_confirm` rates the champion's out-of-sample events in bake-off test folds 1-4 (never the holdout) with `smc_status`, each ticker's prices read once and cut at every event's date (`event_statuses`). Hit rate is the share of events whose trade reached its target. For confirm and conflict, `estimate_delta` takes the difference against neutral and its `BOOTSTRAP_LEVEL` interval from `BOOTSTRAP_DRAWS` paired month-block draws (`research.selection.paired_advantage`); delta is the difference capped at `SMC_DELTA_CAP`, or 0 when the interval includes zero or a side has no event. The deltas are saved beside the model as `<name>/<version>/smc_delta.json` and written to `reports/smc_delta.md`, which says whether SMC is scored or display-only. `SmcDelta.adjust(p_cal, status)` gives `p_adj`, held inside [0, 1].
4. **Gate.** A candidate passes when `p_adj` is at or above the champion's threshold, RR is at least 1:3, risk is at most 5% and the target is at least 12% above entry.
   *Exactly (D51).* `decision.gate.check_gate(p_adj=, rr=, risk_pct=, target_pct=, threshold=)` is pure and returns a `GateResult` (passed, and the failed checks in the order probability, rr, risk, target). The bounds are the champion's threshold, `RR_MULTIPLE`, `RISK_MAX_PCT` and `MIN_TARGET_PCT`; equality passes, and a value equal to its bound up to float rounding (`math.isclose` at its default tolerance) counts as equal, since the trade rule builds its levels on the bounds. NaN fails its check; a missing threshold raises. `trade_measures(entry, stop, target)` gives risk %, RR and target % from the levels.
5. **Analogs.** `analogs.py` takes the 200 nearest out-of-sample historical events by calibrated probability and setup type. Predicted ROI% is their mean realised return; expected days to target is the median days held among their winners.
   *Exactly (D49).* `python -m decision.analogs` builds the analog pool from the champion's out-of-sample events in bake-off test folds 1-4 (never the holdout), each with its raw, calibrated and adjusted probability and its realised trade, and saves it beside the model as `<name>/<version>/analog_pool.parquet`. `find_analogs(pool, p_cal, asof)` keeps events of the same setup type whose trade closed on or before the as-of date and takes the `ANALOG_COUNT` nearest by calibrated probability; ties go to the most recent. Every event so far comes from the support-bounce trigger, so the setup type is `support_bounce` for all; the filter is there for a second trigger. Expected days is NaN when no analog won. The same command writes the champion's threshold, chosen by the harness's `choose_threshold` on the pool's `p_adj` and R multiples, and the quadrant medians: each pool event's own predicted ROI% and expected days, from the analogs available on its signal date, and the median of each.
6. **Rank and cap.** Passing candidates are ranked by `p_adj`; the top 5 are Immediate. Events that pass on score but sit more than 2% above their trigger level go to the Watchlist with that level stored. If nothing passes, the scan returns Wait with the count rejected at each stage.
   *Exactly (D53).* `decision.scanner.scan(asof)` runs `run_funnel`, then `live_event` on each survivor: the event table's own rule (`select_events` on the funnel pass and `support_bounce`, with the cool-off) must select `asof` itself, and the features are `indicator_vector` at `asof` with the GARCH fit, so a live event equals its event-table row. Stage 5 (`stage5`) runs on events only, before the champion scores anything. The champion comes from `load_kit`, which reads `champion.json`, the model through `registry.load_champion`, the calibration map, the SMC delta and the analog pool, and refuses an incomplete champion. Card levels are the trade rule's as if entered at the `asof` close (`planned_levels`: `simulate_trade` on the data plus one flat bar at that close), since the next open is unknown. The trigger level is the top of the support zone the bounce came off; a passer whose close is more than `WATCHLIST_TRIGGER_PCT` above it goes to the watchlist (exactly 2% stays Immediate). Ranking is by `p_adj`, ties by ticker; passers past the cap are counted as `over_cap`. Wait means no Immediate candidate. `stage_counts` holds the funnel counts and `no_event`, `events`, `stage5`, `scored`, `gate` (with one `gate_<check>` count per failed check), `watchlist`, `over_cap`, `immediate`, `vetoed_since_scan`. A scan served from `scans` goes through `refresh_news` first (D67): a candidate whose stock has picked up an event veto since the scan is dropped and counted in `vetoed_since_scan`, `immediate`, `watchlist` and `wait` follow, and every other card gets its current active alerts. No model runs, a dropped Immediate slot stays empty, and the saved scan is not rewritten. Fundamentals are fetched live only when `asof` is today in IST; a past date uses the stored snapshot on or before it, or none (flagged). The scan is written to `scans` (id `<asof>:<model>/<version>`, `model_version` `<model>/<version>`), each candidate's record to `candidates`, and each watchlist name to `watchlist` with its trigger level and stop. Active alerts (`decision.vetoes.active_alerts`, D66) are the ticker's `news_events` rows the news pipeline sent as alerts (`alerted_at` set) and nobody has acknowledged; a stored row that was never sent, such as a routine story, is not an alert. Drivers are the setup type, the trigger level, the support zone's low and touches, and the funnel measures at `asof`.

**Quadrant label.** "Less time" means expected days to target at or below the historical median; "high ROI" means predicted ROI% at or above the historical median. Both medians are computed from out-of-sample events when the champion is calibrated and stored in the registry. Unknown expected days (no analog won) count as more time.

```python
def scan(asof: date) -> ScanResult: ...
# ScanResult: scan_id, asof, immediate (0-5 candidates), watchlist, wait (bool), stage_counts, model_name, model_version, cached

# Candidate: ticker, signal_date, entry, stop, target, risk_pct, rr, p_cal, p_adj, smc_status,
#            predicted_roi_pct, expected_days, quadrant, drivers, active_alerts
#            + p_raw, trigger_level, fundamentals (as_of, quality, flags) for the card (D53)
```

**Scan guard.** Only one scan runs at a time, and a finished scan for the same date and model version is served from the `scans` table instead of being recomputed.
*Exactly (D54).* `scan` first looks up the scan id `<asof>:<model>/<version>` for the current champion (`cached_scan`) and, when it exists, rebuilds the result from `scans` and `candidates` with `cached=True`; nothing is read or scored. Otherwise the scan runs under a process lock; a scan started while another runs raises `ScanBusyError` at once instead of queueing. The lock is released when a scan ends or fails, and a failed scan writes nothing, so it is never served from the cache. One process scans: scans are started from the dashboard, and the controller's single-instance lock (Task 5.10) keeps a second copy from running.

**Tests.** Boundary cases just above and below each gate value; a forced case with more than 5 passers; a forced Wait; a case where SMC status is confirm on a ticker with no event, which must return nothing.

**Timing and replay, exactly (D55).** `ScanResult.seconds` holds the wall time of each part of a scan (`SCAN_STAGES`: funnel, trigger, stage5, score, save). `python -m decision.scanner timing [--asof DATE]` scans the whole lake on its last trading day (or `--asof`) with a fresh state store, so the cache is not used, and fundamentals fetched live as on the day of a real scan, and writes `reports/scan_timing.md`. The replay test scans 50 past dates, a seeded draw from the 200 busiest event dates, each over that day's event tickers plus 20 others, and checks that every scan returns at most five Immediate candidates or Wait. A past-date scan run inside `simulated_asof` makes no read past its date. The replay checks what the scan reads, not what the model learned: the interim champion was trained through 2024, so replayed scores before 2025 are in-sample and say nothing about skill.

## 11. Event-risk agent and live overlays

The news agent keeps its v1 design: ingest from several trust tiers, verify, classify, estimate impact from analogs, alert. It never touches positions. Sentiment and fundamentals sit beside it as live-only context.

### 11.1 Pipeline

`news_agent.py` polls every 5 minutes and passes each item through `event_classifier.py`, `source_verifier.py`, `impact_assessor.py` and into the `news_events` table.

| Trust tier | Sources | Effect |
| --- | --- | --- |
| 0 Official | NSE/BSE announcements and filings, company investor-relations releases, and statements by regulators, courts, police and government (D57) | Enough alone for Confirmed |
| 1 Wire and major press | Reuters, Bloomberg, PTI, Economic Times, Moneycontrol, Business Standard (PTI added, D58) | Two independent sources give Confirmed; one gives Developing |
| 2 Aggregators and RSS | General news feeds, other news sites, TV channels, research firms | Two independent sources give Developing; one alone is Unconfirmed (D57) |
| 3 Social and forums | Social media, forums | Unconfirmed, watch only |

- **Entity linking** is limited to holdings and the watchlist.
- **De-duplication** clusters near-identical stories; the cluster size across independent outlets is the corroboration count.
- **States:** Unconfirmed (no impact estimate), Developing, Confirmed. A later official denial downgrades the state and logs the reversal.
- **Categories:** leadership change, executive death or tragedy, governance or scandal, corporate action, regulatory or legal, macro shock, operational disruption. The v1 classifier had an eighth category that cannot be recovered (D20), so the eighth is `other` for items that fit none of the seven. The list is held in config from Phase 4.
- **Impact estimate** needs Developing or better. It gives direction, a magnitude band, a confidence level and the historical analogs it rests on, never a single precise figure.
- **Alert record:** timestamp, ticker, category, state, confidence, sources, paraphrased summary, impact estimate. The suggested action is always "review".

*Labels, exactly (D57).* The categories, states, severities and tier names are `config.NEWS_CATEGORIES`, `NEWS_STATES`, `NEWS_SEVERITIES` (rising) and `NEWS_SOURCE_TIERS` (a source's tier is its position). The rules below were written before the labelled set was labelled and before any classifier code, and the classifier and verifier are scored against them.

- **Category** is the main event, meaning what happened on the story's date; earlier events mentioned as background do not count. Leadership change: someone joins, leaves or is removed from a top post (CEO, MD, CFO, chair, director). Executive death or tragedy: death, disappearance, serious illness or accident of a key person (promoter, chair, director, senior executive or large individual shareholder). Governance or scandal: alleged or found misconduct by the company or its insiders (fraud, fund diversion, accounting problems, manipulation, bribery, tax evasion). Corporate action: a change to ownership or capital (mergers, takeovers including talks, demergers, buybacks, bonus issues, splits, dividends, fund raising, stake sales, or a deal ending). Regulatory or legal: a regulator, court or government acting on named companies over something other than misconduct (business curbs, compliance findings, plant inspections, rulings in disputes, decisions on a company's dues). Macro shock: an economy-wide or sector-wide change from outside any one company (rates, taxes, duties, tariffs, budgets, wars, pandemics, commodity shocks). Operational disruption: something that stops or slows operations (fires, explosions, accidents, cyber attacks, outages, strikes, mass cancellations). Other: anything else (index changes, order wins, broker ratings, denials of rumours with no event behind them). Ties: misconduct is governance or scandal even when a regulator, court or tax authority acts; the death of a key person is executive death or tragedy, while workers killed in an accident are operational disruption; a resignation or appointment is leadership change even when a scandal caused it.
- **State** counts only sources that report the event themselves, one per outlet. A source that repeats another outlet's report (`repeats`) or only says a rumour is going around adds nothing, and an official source that does not name the company (`names_company: false`) does not count for it. Confirmed: a tier 0 source, or two tier 1 sources. Developing: one tier 1 source, or two tier 2 sources. Unconfirmed: anything less. The state rates whether the reported event happened (for example that a short seller published allegations), not whether the allegations are true.
- **Severity** is the size of the likely effect on the linked stock, good or bad (direction belongs to the impact estimate), for the most affected stock when several are linked, judged from what was known on the story's date. Low: routine, no reason to change a trading decision (index changes, orders small for the company, broker ratings, regular buybacks and dividends, bonus issues and splits, denials of rumours). Medium: material, but the business and its outlook stay broadly intact (a leadership change with a named or interim successor, or a departure an order already required; a curb on a small product line; a demerger; the death of a large shareholder with no management role; an outage the company expects to fix quickly; a moderate economy-wide policy change). High: could change the outlook or move the stock sharply, so a trader stands aside until it is digested (a sudden departure with no successor or tied to wrongdoing; the death or disappearance of a chair, MD or controlling promoter; a regulator stopping a major activity or warning a main plant; a takeover of the company, talks included, or the collapse of a major deal; a very large merger; misconduct allegations from short sellers, whistle-blowers or social media; accounting problems the company discloses; a fatal accident or long shutdown at a main plant; a cyber attack that halts production; mass disruption of core operations; a large surprise in rates, taxes, tariffs or war). Critical: threatens survival, the licence for the main business, or trust in the controlling shareholders or management (a regulator stopping the main business; a regulator's order, tax finding or criminal charge about misconduct by the company, its promoters or management; the death or disappearance of the controlling promoter of a company in a debt crisis; a court ruling or new demand that threatens solvency; a systemic crisis such as a market crash, banking crisis or pandemic lockdown).

*Labelled set, exactly (D57).* `tests/fixtures/news_labelled.jsonl` (`config.NEWS_LABELLED_PATH`) holds 52 real Indian market news events from 2018 to 2025, one JSON object per line: `id`, `date`, `tickers`, `headline`, `summary` (what was known that day, with no later price moves), `sources` (each with `name` and `tier`, and optional `note`, `repeats` and `names_company`), `link`, the labels `category`, `state` and `severity`, and a `note` naming the rule that decided them. Claude collected and labelled the set at the owner's request on 2026-11-19, and the owner can review every label on the labelling page. It holds at least `NEWS_EVAL_MIN_EVENTS` events and at least `NEWS_EVAL_MIN_PER_CATEGORY` in every category. The set is frozen: `agents.news_eval.load_labelled_set` refuses content whose canonical hash (sorted compact JSON per event, so line endings do not matter) is not `LABELLED_SET_HASH`.

*Runner, exactly (D57).* `score(events, predict, *, fields=None) -> EvalResult` passes each event's input fields (never its labels or note) to `predict`, which returns some of `category`, `state` and `severity`. An answer outside the allowed values, a missing answer and a predictor error each count as wrong. `EvalResult` holds, per field, the number correct, the accuracy, the confusion table (labelled by answered) and the misses. `python -m agents.news_eval [--classifier MODULE:FUNC] [--verifier MODULE:FUNC]` prints the tables, scoring a classifier on category and severity and a verifier on state; with no predictor it scores the majority baseline, the floor every news module must beat.

*Report, exactly (D69).* `python -m agents.news_eval --report [--out PATH]` writes `reports/news_eval.md` from four runs on the labelled set (`report_runs`): the majority baseline, the verifier on state, the rules alone and the rules with `NEWS_LLM_MODEL` on category and severity. The LLM run starts from a cold model (`event_classifier.unload_llm`, D64), so two reports are byte-identical. The report opens with the set hash, the config hash and `decision.scanner.OVERLAY_NOTE`, then a summary table and the target: category accuracy at or above `NEWS_CLASSIFICATION_TARGET_PCT` (93%, 49 of 52). When the better classifier falls short, a shortfall section lists its category misses with their headlines and leaves the next step to the owner. Then come the full verification and classification tables, with confusion tables and misses, and the baseline. It holds no timestamps. Every `ScanResult` carries `note = OVERLAY_NOTE` (sentiment and fundamentals carry no backtest claim), and `reports/scan_timing.md` prints it.

*Ingestion, exactly (D58).* `agents.news_agent` reads the feeds in `config.NEWS_FEEDS`, each an (outlet, tier, url): NSE announcements (tier 0), Economic Times and Business Standard (tier 1) and Mint (tier 2). Moneycontrol's RSS stopped updating in April 2024, so it has no feed. `fetch_feeds(feeds=None, *, fetch=None, now=None)` calls `fetch(feed)` for each feed (default `http_fetch`, a GET with `NEWS_FETCH_TIMEOUT_SECONDS`). A feed that raises or yields no items goes into `failures` and the rest carry on. Every item takes its feed's outlet and tier. A date without a zone (NSE's format) is read as IST, and an item with no date takes the fetch time. Items older than `NEWS_MAX_AGE_HOURS` are dropped, and an item that two feeds of one outlet carry (same link) is kept once. An item that credits another known press or wire outlet ("(PTI)", "according to Reuters", "Bloomberg reported") `repeats` that outlet; `NEWS_CREDITED_OUTLETS` gives the tiers of outlets without a feed. Official sources are never taken from a story's word: they count only through their own feed. `tracked_tickers(store)` returns the open positions and the watchlist rows still `watching`, and items are linked to those tickers only. `ticker_names` gives each ticker its listed name without the legal suffix, lower case (also without a trailing "India", unless that leaves "of" or similar at the end), plus exchange symbols at least `NEWS_MIN_SYMBOL_LENGTH` long. `NEWS_NAME_ALIASES` adds short names headlines use that the listed name does not give ("L&T", D90). `link_tickers` matches a name as whole words in any case and a symbol (or any name in capitals) as written, as a whole word (`named`). `cluster_stories` groups each ticker's items oldest first: an item joins the first story of that ticker that began at most `NEWS_DUPLICATE_HOURS` earlier and holds a headline whose word overlap (Jaccard, common words ignored) is at least `NEWS_DUPLICATE_SIMILARITY`; otherwise it starts a story. `Cluster.sources()` lists one entry per outlet in the labelled set's source shape. An outlet whose every item credits another gets `repeats`, and the credited outlet follows with a `note` when it has no item of its own. `corroboration` is the number of sources that do not repeat another. `ingest(tickers, *, feeds, fetch, names, now) -> IngestResult` (clusters, failures, `n_items`, `n_linked`) runs all of this. Matching on headline wording errs towards splitting: two differently worded reports of one event, or an exchange filing and a press story about it, stay separate stories, each rated on its own sources. So corroboration can be undercounted but is never inflated.

*Verifier, exactly (D59).* `agents.source_verifier.verify(sources) -> Verdict` (state, counted, denied_by) reads sources in the labelled set's shape, which is also `Cluster.sources()`. It counts one source per outlet at its best tier. A source that `repeats` another outlet adds nothing, and an official source with `names_company: false` does not count. The state is Confirmed with a tier 0 source or `NEWS_CONFIRM_MIN_SOURCES` tier 1 sources. It is Developing with one tier 1 source or `NEWS_DEVELOPING_MIN_SOURCES` sources of tier 2 or better. Otherwise it is Unconfirmed. An official source naming the company and marked `denies` does not count towards the state. Instead it lowers the state `NEWS_DENIAL_LEVELS` level(s), however many official sources deny: Confirmed falls to Developing, which takes it out of the event veto, and Developing falls to Unconfirmed, which drops its impact estimate. `apply_denial(event, denial, *, now) -> (event, Reversal | None)` adds the denial to a stored event's sources, re-derives the state and logs the reversal (event id, ticker, from and to states, source, time). The stored sources therefore always give the stored state again, and a repeated denial changes nothing. `is_denial(text)` recognises explicit denials only ("denies", "baseless", "factually incorrect", "no such ..."). An exchange asking a company for a clarification is not a denial. `predict(event)` is the verifier as a `news_eval` predictor, and it agrees with all 52 labelled states.

*Classifier, exactly (D60).* `agents.event_classifier.classify(headline, summary="") -> Classification` (category, severity, rule) uses keyword rules written from the category and severity definitions above. They name no company, ticker or story from the labelled set, and `test_classifier_has_no_text_from_the_labelled_set` checks this. The headline is read first, and the summary only when the headline names no category. Category rules are tried in this order: workers or other people killed (operational disruption); any other death, disappearance or serious illness (executive death or tragedy); an auditor resigning (governance or scandal); a leaving or joining word with a top role (leadership change); misconduct words (governance or scandal); fire, explosion, cyber attack, outage or strike (operational disruption); economy-wide words (macro shock); an authority acting (regulatory or legal); ownership or capital words (corporate action); shutdowns and halts (operational disruption); routine words (other). Anything left is `other`. Severity is read from the headline and summary together with the category's own rules, most severe first, then the category's default: leadership high, death high, governance high, corporate action medium, regulatory medium, operational high, macro medium, other low. `predict(event)` reads the headline and summary only. First and only scoring run on the labelled set, before any rule saw a miss: category 45 of 52 (86.5%), severity 36 of 52 (69.2%), against the majority floor of 19.2% and 51.9%. The test keeps those counts as a floor. Category is below the 93% target. The rules are not tuned on the misses, because that would fit them to the set; the owner decides the next step (Task 4.9, Open question 6).

*LLM for unsure stories, exactly (D61).* The owner chose the Qwen2.5 fallback. `classify(headline, summary="", *, llm=None)`: when `unsure(headline, summary)` holds and an `llm` is given, the story goes to the LLM. Unsure means that, in the text the rules read, either no category rule matches or rules for two different categories match. The workers-killed rule replaces the death rule rather than competing with it. The prompt (`build_prompt`) gives the category, tie and severity rules of this section word for word, then the headline and summary, and asks for JSON with `category` and `severity`. Those answers are used (`rule` "llm"). A failed call, unreadable JSON or a label outside config falls back to the rules' answer (`rule` "rules (llm ...)"), so the classifier works with Ollama stopped. `ollama_llm(prompt)` makes one call to `NEWS_LLM_URL` with `NEWS_LLM_MODEL` (qwen2.5:7b until D62), JSON format, temperature 0 and seed `SEED`, timing out after `NEWS_LLM_TIMEOUT_SECONDS`. `predict` stays the rules alone, and `predict_with_llm` adds Ollama. The scheme was fixed before scoring. First scoring run on the labelled set: 10 of 52 stories went to the LLM, giving category 48 of 52 (92.3%) and severity 37 of 52 (71.2%). A second run gave identical answers. Category is one story short of the 93% target (49 of 52). Three misses are stories the rules were sure of, and one is an LLM answer. A `network` test keeps the counts as a floor, and Task 4.9 writes up the shortfall for the owner.

*Model change (D62).* The owner replaced every local model with one, `qwen3.5:9b` (6.6 GB), chosen to fit the 8 GB RTX 4060. `ollama_llm` now also sends `think: false`, so the model answers directly instead of reasoning aloud first; the rest of the call is unchanged. The same scheme, scored once: the same 10 of 52 stories went to the model, giving category 47 of 52 (90.4%) and severity 39 of 52 (75.0%), against 48 and 37 with Qwen2.5. A second run gave identical answers. The owner kept Qwen3.5 and its counts are the new floor. Category is two stories short of the 93% target: three misses are stories the rules were sure of (as before), and two are leadership changes the model called governance. Nothing was tuned on these misses; Task 4.9 writes them up.

*Cold-start scoring (D64).* Ollama reuses the computed start of a prompt (the label rules, the same in every prompt) from earlier calls. One labelled story, S37, sits between medium and high severity. Its answer depends on which call first computed that shared start, so a model asked other questions beforehand can answer differently from a freshly loaded one. The 39 recorded under D62 came from a model that had first answered two test headlines. From a cold start (the model unloaded with `keep_alive: 0`, then the 52 stories scored in order) every run gives category 47 of 52 (90.4%) and severity 38 of 52 (73.1%), on Ollama 0.31.2 and 0.40.16 alike. The `network` scoring test therefore unloads the model before each of two runs, requires the two to give the same answers, and holds 47 and 38 as the floor. Ollama is kept at 0.40.16. In live use the model stays loaded, so a borderline story can come out either way; the alert shows the category and severity it got, and the owner reviews every alert.

*Impact estimate, exactly (D63).* `agents.impact_assessor` estimates from analogs, past news events of the same category and severity. The library (`past_events(*, store, labelled)`) holds the labelled set's Developing and Confirmed events on their first listed ticker (the one the labels rate), then the Developing and Confirmed rows of `news_events` whose `impact` carries a severity; the owner chose to start from the labelled set so estimates are useful from day one (the classifier and verifier are still scored on it; the impact estimate is not). `analog_moves(events, *, asof, reader=None)` gives each analog's move: the stock's return minus `BENCHMARK_TICKER`'s, in percent, from the last close before the news date to the close `NEWS_IMPACT_HORIZON_DAYS` trading days later. An analog on the benchmark itself (market-wide news) takes the benchmark's own return. Prices come only through the guarded reader (`data.db.get_ohlcv` by default) with the assessment's as-of date. An analog counts only when its window closed by then, and one whose ticker has no usable prices is skipped. `assess(event, *, asof, moves) -> Impact | None` returns None for an Unconfirmed event. Otherwise it takes the analogs of the same category and severity, widening to the same category when fewer than `NEWS_IMPACT_MIN_ANALOGS` share the severity. It keeps the `NEWS_IMPACT_MAX_ANALOGS` most recent and never counts the event itself. Direction is up or down when at least `NEWS_IMPACT_AGREEMENT` of the analogs moved that way, mixed otherwise, and unknown with none. The band is the median absolute move placed between the `NEWS_IMPACT_BANDS_PCT` edges (under 2%, 2-5%, 5-10%, over 10%). Confidence is low with fewer than `NEWS_IMPACT_MIN_ANALOGS` analogs or no direction, high for a Confirmed event with at least `NEWS_IMPACT_HIGH_ANALOGS` same-severity analogs, and medium otherwise. `Impact` holds direction, band, confidence, category, severity, match, horizon_days and analogs; `Impact.to_record()` is the JSON stored in the `impact` column, which the event veto reads for `severity`. The estimate itself carries labels only; each listed analog shows its own move. On the real data, 44 of the 49 usable labelled events have prices. The other five are on tickers missing from the lake.

*Cycle and alerts, exactly (D65).* `agents.news_agent.run_cycle(*, store, now, feeds, fetch, names, llm, reader, labelled, tickers) -> CycleResult` runs one cycle for `tracked_tickers(store)`, or for `tickers` when given (D71).
- **Ingest and match.** The cycle ingests the feeds, then matches each story to a stored `news_events` row of the same ticker that shares an item link. Each source carries its outlet's item `links`, so a story keeps its id across cycles however its items are ordered.
- **Unchanged stories.** A known story whose sources (name, tier, repeats) are unchanged is left alone, so it is not classified again.
- **New or changed stories.** These are classified (`classify` on the first item's headline and summary, with the LLM when unsure), verified (`verify`, keeping any stored denial) and assessed (`assess` with the cycle's analog moves).
- **What is written.** Each goes into `news_events`: id, timestamp (the first item, IST), ticker, category, state, confidence (the estimate's, empty when Unconfirmed), sources, summary, impact (`Impact.to_record()`, empty when Unconfirmed), acknowledged and `alerted_at`.
- **Summary.** The summary is written from the labels. Of the story itself it quotes only the headline, with the outlets that carried it; no model writes it, so it adds no number (rule 10).
- **Denials.** An official item that `is_denial` recognises calls `apply_denial` on the ticker's stories of the last `NEWS_MAX_AGE_HOURS` that no official source reported. The reversal is logged and returned, and the denial stays in the story's sources in later cycles.
- **Alerts.** After the stories, the cycle sends the alerts that are due. A story is due when it is in `NEWS_ALERT_STATES`, rated at least `NEWS_ALERT_MIN_SEVERITY`, not yet alerted, and at most `NEWS_MAX_AGE_HOURS` old. Low is routine by the D57 rules, so low stories are stored but not alerted. A due story is also kept back, stored and never alerted, when `alert_block` gives a reason (D90): its headline does not name the stock (`in_headline`: a name, a word of the listed name used by at most `NEWS_HEADLINE_WORD_MAX_NAMES` listed names, or the capitals of a three-word name), it is a broker's view or list (`NEWS_VIEW_PATTERNS`), or an alert went out on the stock for a story first seen within `NEWS_REPEAT_HOURS` whose headline, the stock's names left out, overlaps it by at least `NEWS_REPEAT_SIMILARITY` (an alert sent earlier in the same cycle counts). The alert review gives the reason for each story kept back. Due stories go out most serious first (state, then severity, then age) while fewer than `NEWS_ALERT_MAX_PER_TICKER` alerts for the ticker and `NEWS_ALERT_MAX_TOTAL` in all were sent in the last `NEWS_ALERT_WINDOW_HOURS`. The rest wait for a later cycle.
- **Repeat alerts.** A story whose state rises is due again and unseen again; one whose state stays or falls keeps its alert and acknowledgement.
- **Failures.** A story that raises is logged and listed in `errors`, and the cycle carries on.
- **Reading and acknowledging.** `alerts(store, *, unseen_only=True)` lists alerts sent (`Alert`: `ALERT_FIELDS`, with `suggested_action` always "review"), and `acknowledge(store, event_id)` marks one seen.
- **Positions.** The news modules call no `positions` writer, and a cycle leaves the `positions` table byte-identical.

*Live run, exactly (D71).* `python -m agents.news_agent cycle [--trial | --db PATH] [--tickers T,...] [--log PATH]` runs one cycle, writes the `news_agent` heartbeat (its `last_error` names failed feeds, failed stories or a failed cycle) and appends one JSON line to the cycle log: the time, the counts of tickers, stories written, alerts sent and held back, failed stories, the outlets whose feeds failed, the seconds taken, and the error when the cycle failed as a whole. `run_cycle` takes `tickers`, which replaces the held and watched tickers when given. `--trial` is the one-week live run of Task 4.10: `NEWS_TRIAL_TICKERS` (ten large NSE stocks) in its own store, `NEWS_TRIAL_DIR/state.sqlite`, with the log beside it, so the system's `state.sqlite` and its event veto are untouched. Windows Task Scheduler runs it every 30 minutes for `NEWS_TRIAL_DAYS` while the computer is on. `python -m agents.alert_volume --trial [--start DATE] [--days N] [--review PATH] [--out PATH]` then writes `reports/alert_volume_review.md`. `alert_volume_summary(store, *, start, days)` counts the alerts sent in the window per IST day and per ticker, and the most sent in any `NEWS_ALERT_WINDOW_HOURS` overall and per ticker (a send at t counts the sends in (t - window, t], as the limits do), against `NEWS_ALERT_MAX_TOTAL` and `NEWS_ALERT_MAX_PER_TICKER`. It lists the stories stored but not alerted, with the reason (state, severity, or held back), so missed alerts can be looked for. `read_cycles` adds the cycle count, the longest gap between cycles, the hours at either end of the window with no cycle (D88; up to `now` while the window is open), feed failures and the alerts sent by the log, which counts a repeat alert each time (`news_events` keeps a story's latest alert only). Which alerts were false and which stories were missed come from a review file (JSON), so the report is still written by code.
- **Older databases.** `StateStore` adds a column added to `SCHEMA` since (here `alerted_at`) to an older database when it opens.
- **First live cycle.** On 2026-11-20 it watched twelve large companies: 21 stories (16 Developing, 5 Unconfirmed), 3 alerts and no errors. One alert was a broker's stock list classified as regulatory, a classifier miss for Task 4.9.

### 11.2 Link to the scanner

A Confirmed event rated high or critical within the last 72 hours makes Stage 5 reject that ticker; the scan counts it under `stage5` (the window includes its 72-hour end, D66). Any active alert on a candidate or a held stock is attached to its card and passed to the explanation step.

*Exactly (D52).* `decision.vetoes.event_veto(ticker, *, store, now)` reads `news_events` rows of the ticker whose `state` is `confirmed`, whose `impact` JSON has `severity` high or critical, and whose `timestamp` (ISO, with its offset) lies in the `EVENT_VETO_HOURS` up to `now`, which must carry a timezone. The Phase 4 pipeline writes rows in that form.

### 11.3 Guardrails

- The four news modules have no import of, and no write function for, the `positions` table. A test checks both.
- Alerts are rate-limited per ticker and de-duplicated.
- Each alert must be acknowledged on the dashboard before it is marked seen.

### 11.4 Sentiment and fundamentals

- **Sentiment.** FinBERT scores recent headlines per ticker. The score is shown on the card and stored in `sentiment_log` with its timestamp. It is not part of the score. After six months of logged history it can be tested as a model feature through the normal challenger route.
  *Exactly (D68).* `agents.sentiment.log_sentiment(tickers, *, store, now, feeds, fetch, names, scorer, model_version)` reads the feeds through the news agent's `ingest`, scores each story's headline and writes one `sentiment_log` row per headline: ticker, the time it was scored, the headline as `source`, the score and the model version. The scorer is injectable; the default is `models.sentiment_model.finbert_scorer`, FinBERT (`FINBERT_MODEL`) at the pinned `FINBERT_REVISION` from the local Hugging Face cache, version `<model>@<first 7 of the revision>`. It lives in `models/` because `transformers` loads `torch`, and `transformers` joins the model libraries of rule 4. A headline's score is P(positive) minus P(negative), from -1 to +1. A scorer that fails is logged and writes nothing. `card_sentiment(ticker, *, store, now)` gives the card's figure: each distinct headline's latest score in the last `SENTIMENT_WINDOW_HOURS`, averaged, with the count, the model version and when the newest was scored; the label is neutral when the mean is within `SENTIMENT_NEUTRAL_BAND` of zero, positive or negative beyond it, and "unavailable" when there is no row. `attach_sentiment(record, *, store, now)` adds it to a candidate record under `sentiment` and changes nothing else. The scanner never reads `sentiment_log`, so a scan's candidates, scores and ranking are the same whatever the sentiment, and no file in `features/`, `models/`, `research/`, `data/`, `decision/` or `core/` (outside the table's writer) reads it.
- **Fundamentals.** A yfinance snapshot per ticker is stored in `fundamentals_snapshots` with `as_of` set to the fetch date. Stage 5 applies the two hard vetoes and shows the quality figures. From v2 onward these snapshots build a genuine point-in-time history.
  *Exactly (D52).* `data.fundamentals.get_fundamentals(ticker, as_of, *, store, fetch)` serves the day's snapshot from the store or fetches it (`fetch` injectable, default Yahoo `info`) and stores six metrics, `debt_to_equity`, `trailing_pe`, `return_on_equity`, `revenue_growth`, `earnings_growth`, `free_cashflow`, plus `financial_exempt`: 1 when Yahoo's industry is in `FINANCIAL_EXEMPT_INDUSTRIES`, 0 for another industry, empty when Yahoo gives none (the table holds numbers only). A failed or empty fetch stores nothing and returns None. `decision.vetoes.stage5(ticker, *, snapshot, store, now)` returns a `VetoResult`: rejected when debt-to-equity is above `VETO_DE` and the company is not exempt, when P/E is above `VETO_PE` (a negative P/E passes), or on the event veto; equality passes. Missing figures never veto and are flagged (`fundamentals_missing`, `debt_to_equity_missing` unless exempt, `pe_missing`, `industry_missing`). Growth, ROE, debt-to-equity and free cash flow come back as quality figures for the card and are never scored.

## 12. Operations, monitors and the learning loop

`ops/system_controller.py` is the single entry point. It takes the lock, runs the self-test, starts the dashboard and four background threads, and shuts down cleanly.

### 12.1 Boot and shutdown

1. Acquire the single-instance lock; a second launch exits at once and names the lock holder.
2. Start Streamlit so boot progress is visible from the first second.
3. Self-test: config validates, the lake is readable, `champion.json` loads and scores a fixture event, calibration loads, SQLite is writable, each news source responds, Ollama answers. Any failure stops the boot and shows the failed check.
4. Start the threads. Set `system_status` to RUNNING.
5. On SIGINT or SIGTERM: set SHUTDOWN, let each thread finish its current task, release the lock, exit.

*Lock, exactly (D82).* `python -m ops.system_controller [--lock PATH]` (`ops/system_controller.main(argv=None, *, boot=None)`) first takes `InstanceLock(path=None)`: a non-blocking operating-system lock on `config.LOCK_PATH` through filelock, hard locks only, so the system releases it when the process ends, however it ends. After taking it, the controller writes `<lock>.holder.json` (pid and IST start time); `release()` removes that file and then the lock. A launch that finds the lock taken raises `LockHeldError` (its `holder` is the holder file, or None when the file is unreadable), prints "another copy is already running (pid ..., started ...); lock file ..." and exits with `EXIT_LOCK_HELD` (1) without running anything. A holder file found under a free lock was left by a dead process: it is overwritten and returned as `InstanceLock.recovered`. `start_trading.bat` (D93, the desktop shortcut's target) runs `python -m ops.system_controller` and, in a hidden PowerShell, opens `http://localhost:<DASHBOARD_PORT>` once it answers; a launch refused by the lock (exit 1) says the system is already running and the page still opens. `boot(lock)` runs while the lock is held and the lock is released even when it raises; until Tasks 5.11-5.12 the default boot holds the lock until standard input closes or Ctrl+C.

*Self-test, exactly (D83).* `ops/selftest.run_selftest(*, store, now=None, reader=None, registry_root=None, feeds=None, fetch=None, get=None) -> SelfTestResult` runs `CHECKS` in order and stops at the first failure: `config` (`config.validate(vars(config))`), `lake` (the benchmark through `get_ohlcv` as of today, at least one bar), `champion` (`registry.load_champion` scores `ops/selftest_event.json`, one fixed event's `FEATURE_COLUMNS`, with a finite probability in [0, 1]), `calibration` (`decision.scanner.load_kit` loads, and the calibration and the neutral SMC adjustment of that probability stay in [0, 1]), `sqlite` (the `selftest` heartbeat is written and read back), `news` (`fetch_feeds` over every feed in `NEWS_FEEDS` with no failure) and `ollama` (`/api/tags` at the host of `NEWS_LLM_URL` lists `NEWS_LLM_MODEL`). Every exception becomes a failed `Check` (name, passed, detail); none escapes. `SelfTestResult` has `checks`, `passed`, `failed` (the name or None), `not_run()` and `summary()`. The result is written to the `selftest` heartbeat: `last_error` None after a pass, else "<check>: <detail>"; a store that refuses the write was already reported by the sqlite check. `python -m ops.selftest [--db PATH]` prints every check and exits 0 or 1.

*Threads and shutdown, exactly (D84).* `main` calls `boot(lock, *, store=None, dashboard=start_dashboard, stop_dashboard=stop_dashboard, selftest=None, workers=None, signals=True, poll=None, hold_on_failure=None) -> int` while the lock is held, and returns its exit code. `start_dashboard()` runs `streamlit run app.py` headless on `DASHBOARD_PORT` with `--browser.gatherUsageStats false`. The self-test runs next; a failure sets SHUTDOWN with the detail "self-test failed at <check>: <detail>", starts no thread and, while the dashboard is up, waits for a signal before returning `EXIT_SELFTEST_FAILED` (2). After a pass, `Controller(workers, *, store, poll=None, clock=None).start()` sets RUNNING (before the threads, so a status left by the last run cannot stop or pause them) and starts one daemon thread per `Worker(name, interval, task)`, named after the worker's heartbeat. `default_workers(store, *, reader=None, jobs=None)` gives `position_monitor` (`POSITION_MONITOR_INTERVAL_SECONDS`, passing the last run so the once-after-the-close cycle runs once), `watchlist_monitor` (`WATCHLIST_MONITOR_INTERVAL_SECONDS`), `news_agent` (`NEWS_CYCLE_INTERVAL_SECONDS`, through `news_cycle`, which writes the same heartbeat as `python -m agents.news_agent cycle`) and `maintenance` (`MAINTENANCE_INTERVAL_SECONDS`, `run_due`). Each cycle a thread reads `system_status`: SHUTDOWN or a shutdown request ends the thread; DOWNLOADING or MAINTENANCE skips the task and writes the heartbeat with no error; otherwise `task(now)` runs, and an exception is logged and written to the heartbeat as "<Type>: <message>" before the next cycle. Between cycles a thread waits in steps of `CONTROLLER_POLL_SECONDS`, looking for a shutdown at each. `signal_handlers` routes SIGINT, SIGTERM and SIGBREAK to `Controller.request_shutdown(name)`, which only sets a flag; `wait()` returns on that flag or on SHUTDOWN in `system_status` (the dashboard's way); `stop()` sets SHUTDOWN (detail "shutdown: <reason>"), joins every thread as it finishes its cycle, and sets SHUTDOWN again if a job put back the status it found. The dashboard is then stopped (`DASHBOARD_STOP_SECONDS` before it is killed) and `main` releases the lock. The runtime settings sit in `config.RUNTIME_SPEC`: validated on import, returned by `config.runtime_parameters()`, and outside `config_hash`.

*Run record and stability log, exactly (D92).* `boot` opens a `RunLog(store, *, recovered_pid=None, clock=None)` before the dashboard: one `runs` row with run_id `<pid>@<IST start>`, pid, `started_at`, `recovered_pid` (the pid in `lock.recovered`, else None) and `last_seen`. `Controller(..., run=None)` calls `run.running()` after starting the threads (`running_at`) and `run.seen()` on each wait step, which writes `last_seen` at most every `RUN_SEEN_SECONDS`. When `boot` returns or raises, `run.end(reason)` writes `ended_at` and `end_reason`: "shutdown: <reason>", "self-test failed at <check>: <detail>", or "error: <Type>: <message>" when an exception leaves the boot. Every write goes through `StateStore.write_run` (upsert on run_id); one that fails is logged and the system carries on. `ops/stability.py` (`python -m ops.stability [--db PATH] [--out PATH]`) reads the rows: `classify_runs(rows) -> (verdicts, incidents)` gives each run's ending (clean; crash: an "error:" end, or no end and the next start's `recovered_pid` is its pid; unexplained: no end and the next start did not find it dead; open: the latest run with no end) and the incidents in time order (a crash at the run's last sighting; a lock violation at a start before an earlier run's `ended_at` or right after an unexplained run). `day_table(verdicts, incidents, calendar, *, now)` has one row per NSE trading day (the position monitor's `market_calendar`) whose session has closed by `now`, from the first whose close is after the first start: `ran` when a run's threads were up (`running_at` to its end or last sighting) for part of `MARKET_OPEN`-`MARKET_CLOSE`, the crashes and violations after the previous trading day's close up to its own, and `clean` when it ran with neither. `streaks(days) -> (current, longest)`; the target is `STABILITY_DAYS` consecutive clean days. `weekly_table(days, *, store)` adds per week the alerts sent (`news_events.alerted_at`) and paper trades opened (`entry_date`) and closed (`exit_date`). `render_stability_log(*, store, now, calendar=None)` and `write_stability_log(*, store=None, now=None, calendar=None, path=None)` give `reports/stability_log.md`: summary, incidents, runs, weeks, trading days and the heartbeats now; it states it is no track record, prints `config_hash()`, and is the same text for the same state and `now`.

### 12.2 Background threads

| Thread | Interval | Job |
| --- | --- | --- |
| Position monitor | Every 5 minutes in NSE hours, once after the close | Checks every open paper position against the trade rule; closes on target, stop or timeout and writes the outcome. No cap on position count. |
| Watchlist monitor | Every 5 minutes in NSE hours | Promotes a watchlist name when price reaches its trigger level or its score rises above threshold; drops it when price hits its stored stop. |
| News agent | Every 5 minutes | Section 11. |
| Maintenance | Hourly check | Weekly lake refresh, monthly garbage collection, quarterly retrain, drift check after each closure. |

All four read `system_status` before each cycle and pause during DOWNLOADING and MAINTENANCE.

*Position monitor, exactly (D73).* `agents.position_monitor.take_paper_trade(candidate, *, store, model_version, scan_id=None, calendar=None) -> trade_id` opens a paper position for a candidate record: trade id `<ticker>@<signal date>` (taking it twice is refused), entry date the next trading day, the scan's planned entry, stop and target, status open, outcome open, the candidate as scored in `candidate_record`, the scan id and the champion version. Nothing is sized or sent (rule 3). `check_positions(*, store, now, reader=None) -> MonitorResult` reads each open position's full price history known at `now` (`data.db.get_ohlcv` with as-of the IST date) and calls `core.trade_rule.replay_trade` from its signal date. Once the entry bar exists the position takes the rule's own entry, stop, target and risk; when the rule closes it (target, stop, timeout, or no trade when the ATR is undefined) the row gets status closed, exit date and price, outcome, R, return and days held. The module compares no price with a level, so a paper trade ends exactly as the backtest label of the same signal would (rule 6). A position whose prices cannot be read goes into `errors` and the others carry on; there is no cap on the count. `due(now, *, last_run, calendar)` is true in NSE hours and once after the close on a trading day; `run_once(*, store, now, reader, calendar, last_run)` skips while `system_status` is DOWNLOADING or MAINTENANCE or the monitor is not due, and writes the `position_monitor` heartbeat every time, its `last_error` naming the positions that failed. `market_calendar()` builds the NSE calendar from the benchmark's history in the lake.

*Watchlist monitor, exactly (D74).* `agents.watchlist_monitor.check_watchlist(*, store, now, reader=None) -> WatchResult` looks at every watchlist row still `watching` and reads its latest close known at `now`. A close at or below the stored stop drops the name (the stop is a close, as in the trade rule). A close within `WATCHLIST_TRIGGER_PCT` of the trigger level, where the scan would have put it in Immediate, promotes it. Otherwise a scan dated after the name was added that ranks it Immediate promotes it: the watchlist names already passed the gate, so their score rising above the threshold means a newer scan passing score and price together. The row gets the new status, `changed_at` and a `reason`; promoted and dropped names are not looked at again. Promotion flags the name on the dashboard and opens no position. `run_once(*, store, now, reader, calendar)` runs in NSE hours only, pauses on DOWNLOADING or MAINTENANCE and writes the `watchlist_monitor` heartbeat.

### 12.3 Learning loop

1. **Log.** Every closure appends a row to `learning_log`: the candidate as scored, the outcome, realised R, days held, model version.
2. **Drift check.** Once at least 30 trades have closed under the current champion, compare their win rate with the 95% interval implied by the champion's out-of-sample win rate for that sample size. Below the interval raises a drift warning on the dashboard and queues a retrain.
3. **Retrain.** Quarterly, or when drift is flagged. The job rebuilds the event table to the latest date, refits the champion's model type as a challenger, and can include any other contender.
4. **Promotion.** The challenger replaces the champion only if its expectancy on the newest test fold is higher and its interval does not sit below the champion's. Either way a `retrain_log` row records both versions and their metrics, and the dashboard shows the comparison.

*Log and drift, exactly (D75).* The position monitor calls `agents.learning.record_closure(store, position)` for each position it closes, which appends one `learning_log` row per trade id (a later cycle never logs it twice): the candidate as scored, the outcome, R, days held and the position's champion version. After a cycle that closed anything, the monitor calls `check_drift(*, store, now)`. It counts the `learning_log` rows under the current champion (`<model>/<version>` from `champion.json`); below `DRIFT_MIN_TRADES` it does nothing. Otherwise the wins (outcome target, the label's 1) are compared with the central `DRIFT_INTERVAL_LEVEL` interval of Binomial(n, p0), where p0 is the champion's out-of-sample win rate, the hit rate of its analog pool's events (folds 1-4) at or above the threshold. The interval narrows as n grows. Every check is written to `drift_checks`; wins below the interval set `drifted`, and set `retrain_queued` unless a queued retrain has not run yet. `pending_retrain(store)` gives the oldest queued check and `mark_retrain_done(store, check, run_id=...)` links it to the `retrain_log` run.

*Retrain, exactly (D76).* `agents.learning.retrain(*, store, trigger, now, steps)` runs four steps (`BakeoffSteps` by default; tests pass stand-ins): rebuild the event table to today (`research.baseline.build_events` into `models/registry/retrain/events.parquet`, so the Phase 2 table is untouched); score the champion's saved out-of-sample results on the newest test fold (`reports/bakeoff_results.parquet`); refit the champion's model type as a challenger with that fold's frozen parameters through `research.bakeoff.run_bakeoff` on the same fold, then fit it with the frozen holdout-fold parameters on the rebuilt table as of yesterday and save it as a new registry version. Each side's metric is the mean R of its taken trades on the fold, with the month-block bootstrap interval (`score_trades`). `should_promote`: the challenger's expectancy is higher and its interval's low end is not below the champion's. Only then does `promote_challenger` name it in `champion.json` and run the Phase 3 steps on its fold results: calibration, SMC delta, analog pool with threshold and quadrant medians. Every run writes a `retrain_log` row with both versions and both expectancies, promoted or not; a run that fails is logged with what it reached and changes nothing. `run_pending_retrain` runs the retrain a drift check queued and links the check to the run. The module only reads `frozen_params.json` and never builds the holdout fold, so the holdout lock is untouched; `trigger` is quarterly, drift or manual.

*Paper versus backtest, exactly (D87).* `research.paper_report.write_paper_report(*, store, registry_root, path, universe_date) -> Path` (`python -m research.paper_report [--db PATH] [--out PATH]`) writes `reports/paper_vs_backtest.md`. `summarise(store, *, champion, p0, p0_events) -> PaperSummary` counts the closed positions that came from a scan (`scan_id` set) under the champion compared, and lists open trades, trades from no scan and trades under other champions apart. p0 is the drift check's out-of-sample win rate (`backtest_win_rate`, from the analog pool). A verdict needs `PAPER_MIN_TRADES` counted trades and `PAPER_MIN_MONTHS` from the first entry to the last exit; the wins are then inside, below or above `win_interval(n, p0)`, the central `PAPER_INTERVAL_LEVEL` Binomial interval. Otherwise the verdict is "too small" and the report says the sample is too small to judge. The report opens by saying it is not a live track record (D80), prints the survivorship note, the event-table hash and `config_hash()`, and is deterministic.

How the retrain works with federated final training (section 9.6) is settled when that design is handed over (D50).

### 12.4 Garbage collection

Monthly: drop duplicate and expired news items, prune scan caches older than 90 days, keep every closed trade, alert and retrain record permanently.

*Exactly (D77).* `agents.garbage_collector.collect(*, store, now) -> GcResult` drops Unconfirmed news events that never alerted and were first seen more than `GC_NEWS_EXPIRE_DAYS` ago (Developing and Confirmed ones are the impact assessor's analogs and stay), and second rows of one story: same ticker and headline, first seen within `NEWS_DUPLICATE_HOURS` of the kept row, which keeps the alerted copy or else the earliest. It prunes scans created more than `GC_SCAN_CACHE_DAYS` ago with their candidates. The deletes are `StateStore.prune_news_events`, which refuses any alert, and `StateStore.prune_scans`; nothing deletes positions, the learning log or the retrain log. `agents.maintenance.run_due(*, store, now, jobs, pending_retrain)` is the hourly check: outside market hours it runs `due_jobs`, which are `lake_refresh` after `MAINTENANCE_LAKE_REFRESH_DAYS` (sync and quality gate, under DOWNLOADING), `price_top_up` once a weekday from `PRICE_TOP_UP_AFTER` unless a full refresh is due or ran since that moment (`last_settled_close`; top-up and quality gate, under DOWNLOADING, D86; both jobs write the quality report to `LIVE_QUALITY_REPORT_PATH`, not the committed `reports/data_quality.txt`), `garbage_collection` in a new calendar month and `retrain` in a new calendar quarter (both under MAINTENANCE), then a retrain a drift check queued. Each job's last run is its heartbeat `maintenance.<job>`, with the error if it failed; the status before the job is restored afterwards, whatever happened. Before `AUTO_RETRAIN_HOLD_UNTIL` (D85, 2027-02-01) neither the quarterly retrain nor a drift-queued one runs; the queued one waits for the hold to end. `run_now(store, job, *, now, jobs) -> str | None` runs one job at once with the same status and heartbeat and returns its error: the dashboard's Update prices now button (D86).

## 13. Dashboard and reasoning layer

`app.py` is a Streamlit app that reads only from SQLite and the registry, so it can never hold state the rest of the system does not see.

| Page | Shows |
| --- | --- |
| Status | Boot and self-test results, thread heartbeats, how far the prices go with the last full download and top-up, an Update prices now button (D86; off while DOWNLOADING or MAINTENANCE), last scan, current champion and version |
| Scan | A button to start a scan; then up to 5 candidate cards, or the Wait message with rejection counts per stage |
| Candidate card | Entry, stop, target, RR, calibrated probability, predicted ROI%, expected days, quadrant, SMC status, sentiment, fundamentals, active alerts, chart, explanation, and a Take paper trade button |
| Watchlist | Names waiting on a trigger level, and anything promoted since the last visit |
| Positions | Open and closed paper trades with outcome and realised R |
| Alerts | News alerts with state, sources and impact band; each needs an acknowledgement |
| Learning | Closed-trade statistics against the backtest, drift status, retrain history with before and after metrics |

**Chart.** One Lightweight Charts component draws candles with swing markers, support/resistance zones, pattern markers and the entry, stop and target lines. The same component is used for visual checks in Phase 1.

- `charts/component.chart_payload(ohlcv, ticker, *, signal_date=None)` returns plain JSON for the last `CHART_BARS` bars: candles; markers for confirmed swings on their confirmation date (arrows; the swing price is kept in the payload), candle patterns on their bar and the signal; the zones known at the last bar that were touched inside the window and lie in its price range, drawn from the later of their `known_at` and the window start; and the entry, stop and target lines from `simulate_trade`, from entry to exit (or the last bar while open). Markers are sorted by date.
- `render_html(payload)` writes a self-contained page with Lightweight Charts v4.2.0 inlined from `charts/frontend/` (Apache 2.0, licence file alongside); no script or stylesheet is fetched from the network. `screenshot(html, png)` captures it with headless Edge or Chrome.
- Visual check: `python -m charts.component --sample 8` draws a seeded mix of targets, stops and timeouts from `events.parquet` into `reports/charts/`, each chart ending `CHART_AFTER_BARS` bars after the exit; `python -m charts.component TICKER:YYYY-MM-DD` draws chosen events.

**Explanation.** `agents/reasoning.py` sends the candidate record as JSON to Qwen3.5 9B (`NEWS_LLM_MODEL`, D62) through Ollama with an instruction to explain it and add no figure. After generation, a check extracts every number from the text and confirms each one appears in the input JSON. If any does not, the text is discarded and a fixed template is shown instead.

*Exactly (D78).* `explain(record, *, llm, kind)` sends `explain_input(record)`: the record plus `p_cal_pct` and `p_adj_pct` (the probabilities in percent, one decimal), because a reader expects 43% rather than 0.43 and those figures are then part of the input. `ollama_text` is the call: temperature 0, `SEED`, thinking off, plain text. `number_check(text, record)` takes every figure in the text that is not glued to a word before it ("Q2", "v1" and "TCS.NS" are not figures), drops thousands separators and percent signs, compares magnitudes, and accepts a figure when an input value rounded half up to the decimals the text shows equals it; numbers inside the input's text values (dates, tickers, bands) count as input. Any figure left over, an empty answer or a failed call gives `template(record)`, fixed words around the record's own fields, which passes the same check; an alert record gets the alert template. The answer says which it is (`source`: llm or template) and lists the rejected figures.


*Dashboard, exactly (D79).* `streamlit run app.py` opens one page at a time from the sidebar (Status, Scan, Watchlist, Positions, Alerts, Learning) with the chat box below it. Every page reads through `StateStore` on `config.STATE_DB_PATH` and `models.registry`; a source test checks that `app.py` and `ui/` import no `data` module and open no file, database or network connection themselves. Status shows the system status, the self-test heartbeat, the champion and version, the last lake refresh, the last scan and every heartbeat. Scan runs `scanner.scan(scanner.last_trading_day())` on the button and shows at most `MAX_CANDIDATES` cards, or Wait with the stage counts; the scan's `note` is printed. A card shows the record's fields, active alerts, sentiment (`card_sentiment`), fundamentals and `OVERLAY_NOTE`, a chart on request (`charts.component.card_html`), an explanation on request and Take paper trade, which calls `take_paper_trade` with the scan id and `<model>/<version>`. No position size appears anywhere. Watchlist lists what was promoted or dropped since the last visit (kept as the heartbeat `dashboard.watchlist_visit`, read once per browser session) and the names still watching. Positions lists open and closed paper trades with outcome, R, return and days held, and the closed win rate and mean R. Alerts lists every alert newest first with state, sources, impact band and summary; an unacknowledged one has an Acknowledge button (`news_agent.acknowledge`). Learning shows the champion's out-of-sample win rate (`learning.champion_oos`), the paper trades closed under it, the latest drift check and the retrain history with both versions and both metrics.

**Chat.** A simple box that filters current candidates by quadrant and answers questions about one candidate or one alert from its JSON record. It uses the same number check. It does not compare across past scans in v2.

*Exactly (D79).* `ui.chat.answer(question, record, *, llm, kind)` refuses a question that names an earlier, previous, past, other or yesterday's scan, or asks to compare scans, without calling the model. Otherwise it asks the model to answer from the record's `explain_input` JSON only; an answer that fails `number_check` is replaced by a fixed sentence and the record's template. `filter_by_quadrant` narrows the current scan's candidates (the session's scan, else the latest saved one); the box offers those candidates and the latest alerts as subjects.

## 14. Data schemas

Prices and research outputs are Parquet files; everything that changes at runtime is a table in `state.sqlite`.

| Store | Name | Key fields |
| --- | --- | --- |
| Parquet | `data/lake/<ticker>.parquet` | date, open, high, low, close, volume |
| Parquet | `events.parquet` | event\_id, ticker, signal\_date, regime, feature columns, label, r\_multiple, days\_held, outcome, entry\_date, exit\_date, risk\_pct, return\_pct; metadata: event\_table\_hash, config\_hash |
| Parquet | `reports/bakeoff_results.parquet` | event\_id, model, fold, regime, signal\_date, proba, threshold, taken, label, r\_multiple; metadata: event\_table\_hash, config\_hash, harness\_hash, runtimes (D31) |
| File | `models/registry/champion.json` | model\_name, version, model\_path, calibration\_path, threshold, quadrant medians, trained\_through, event\_table\_hash |
| SQLite | `system_status` | status, updated\_at, detail |
| SQLite | `heartbeats` | thread, last\_beat, last\_error |
| SQLite | `runs` | run\_id, pid, started\_at, recovered\_pid, running\_at, last\_seen, ended\_at, end\_reason (D92) |
| SQLite | `quarantine` | ticker, check\_failed, detail, since |
| SQLite | `scans` | scan\_id, asof, model\_version, stage\_counts, wait, created\_at |
| SQLite | `candidates` | scan\_id, ticker, bucket (immediate or watchlist), record (full candidate record as JSON) |
| SQLite | `watchlist` | ticker, trigger\_level, stop, added\_at, status (watching, promoted or dropped), changed\_at, reason (D74) |
| SQLite | `positions` | trade\_id, ticker, entry\_date, entry, stop, target, status (open or closed), exit\_date, exit\_price, outcome, r\_multiple, model\_version, signal\_date, scan\_id, candidate\_record, risk\_pct, return\_pct, days\_held, checked\_at (D73) |
| SQLite | `learning_log` | trade\_id, candidate\_record (as JSON), outcome, r\_multiple, days\_held, model\_version |
| SQLite | `retrain_log` | run\_id, trigger, champion\_version, challenger\_version, champion\_metric, challenger\_metric, promoted, timestamp |
| SQLite | `drift_checks` | checked\_at, model\_version, n, wins, expected, low, high, drifted, retrain\_queued, retrain\_run\_id (D75) |
| SQLite | `news_events` | id, timestamp, ticker, category, state, confidence, sources, summary, impact, acknowledged, alerted_at (D65) |
| SQLite | `sentiment_log` | ticker, timestamp, source, score, model\_version |
| SQLite | `fundamentals_snapshots` | ticker, as\_of, metric, value |
| SQLite | `data_trims` | ticker, usable\_from, reasons, since (D24) |

## 15. Test plan and technical exit criteria

Each PRD gate item maps to one row here. A phase is Complete when every row for it is green in `pytest` or has its report saved under `reports/`.

| Phase | Test or evidence | Proves |
| --- | --- | --- |
| 0 | `test_env_clean_install` | The pinned environment builds from scratch. |
| 0 | `test_reload_no_network` | A second `get_ohlcv` call makes zero network requests. |
| 0 | `test_config_validates` | A missing or out-of-range parameter fails on import. |
| 0 | `reports/data_quality.txt` | Quality gate ran; quarantine list reviewed. |
| 1 | `test_lookahead_injection` | The as-of guard catches a future-shifted feature. |
| 1 | `test_determinism` | Identical inputs give byte-identical reports. |
| 1 | `test_purge` | No training label window reaches the test start. |
| 1 | `test_trade_rule_agreement` | Label, harness and monitor replay agree on 100 trades. |
| 1 | `test_swing_confirmation_date` | Swing features are dated at confirmation. |
| 1 | `test_all_features_truncation_invariant` | Every registered feature gives the same value at a date whether or not later data exists, on 20 real tickers. |
| 1 | `reports/baseline.md`, chart screenshots | Baseline floor per regime; detections checked by eye. |
| 2 | `test_no_model_imports_outside_models` | The model slot is clean. |
| 2 | `test_no_random_split` | Only expanding time splits exist. |
| 2 | `test_same_events_all_models` | Every model was scored on the same event ids. |
| 2 | `reports/bakeoff.md`, holdout run log | Bake-off complete; holdout scored once. |
| 3 | `test_gate_boundaries`, `test_cap_five`, `test_wait` | Gate, cap and Wait behave at the edges. |
| 3 | `test_smc_cannot_originate` | SMC/ICT only acts on existing events. |
| 3 | `reports/calibration.png` | Buckets within 5 points of realised rates. |
| 4 | `reports/news_eval.md` | Verification and classification accuracy on the new labelled set of at least 45 events. |
| 4 | `test_news_no_position_write` | News modules cannot write to `positions`. |
| 4 | Alert-volume review note | One live week stayed under the alert limit. |
| 5 | `test_selftest_halts`, `test_duplicate_launch`, `test_shutdown_finishes_task` | Lifecycle safety. |
| 5 | `test_explanation_number_check` | An explanation with an invented number is rejected. |
| 5 | `test_retrain_logged` | Every retrain writes a `retrain_log` row with both versions. |
| 5 | `reports/paper_vs_backtest.md` | Paper trades so far against the backtest; a small sample is stated as such (D80). |
| 5 | `test_stability_log_detects_crash_or_lock_violation`, `reports/stability_log.md` | Crashes and lock violations are counted from the run record; 30 consecutive clean NSE trading days (D92). |
| 5E | Dropped (D93) | The paper-trading period and the go/no-go are not done; the reports stay buildable. |
| All | Docs check at each gate | PRD, TRD and flow diagram match the code as built. |
