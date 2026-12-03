"""Every parameter of the trading system, validated on import.

This file is the source of truth for every number (PRD section 12, rule 2). Each parameter
has a rule in PARAMETER_SPEC; importing this module raises ConfigError if any parameter is
missing, of the wrong type or out of range. Percent parameters ending in _PCT are in
percentage points (4.0 means 4%).
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Callable, Mapping


class ConfigError(Exception):
    """Raised on import when a parameter is missing, mistyped or out of range."""


# --- Universe (TRD 6) ----------------------------------------------------------------
NSE_EQUITY_SERIES = ("EQ", "BE", "BZ")   # NSE series kept: rolling, trade-for-trade, suspended
BSE_EXCLUDED_GROUPS = ("M", "MT", "MS")  # BSE SME board groups, left out like NSE's SME board (D23)
BSE_BHAVCOPY_DAYS = 5                       # BSE names = union of this many recent bhavcopies

# --- Download (TRD 6) ----------------------------------------------------------------
BENCHMARK_TICKER = "^NSEI"     # NIFTY 50, downloaded with every sync
DOWNLOAD_BATCH_SIZE = 200       # tickers per Yahoo request
DOWNLOAD_PAUSE_SECONDS = 2.0    # pause between batches, to stay under Yahoo's rate limit

# --- Quality gate (TRD 6) ------------------------------------------------------------
QC_MIN_ROWS = 250               # check 1: at least about a year of daily rows
QC_STALE_DAYS = 10              # check 1: last row at most this many days before the run
QC_MAX_GAP_DAYS = 7             # check 3: calendar days allowed between consecutive rows
QC_OHLC_TOLERANCE_PCT = 0.5     # check 4: rounding allowed outside the high-low range
QC_MAX_MOVE_PCT = 50.0          # check 5: largest believable close-to-close move

# --- Trade rule (TRD 5.2) -------------------------------------------------------------
LABEL_WINDOW_DAYS = 60          # trading days until timeout
RISK_MIN_PCT = 4.0              # ATR(14)/entry is clipped to [RISK_MIN_PCT, RISK_MAX_PCT]
RISK_MAX_PCT = 5.0
RR_MULTIPLE = 3                 # target = entry x (1 + RR_MULTIPLE x risk)
COST_PER_SIDE_PCT = 0.20        # brokerage, taxes and slippage, per side (D19)
ATR_PERIOD = 14                 # Wilder ATR used for risk = ATR / entry

# --- Price-action features (TRD 7.1, D25) -------------------------------------------
SWING_BARS = 3                  # a swing high beats the 3 bars each side; known 3 bars later
ZONE_TOLERANCE_PCT = 1.5        # a swing within this of a zone's centre joins the zone
ZONE_MIN_TOUCHES = 2            # swings needed before a zone exists
CANDLE_PATTERNS = ("hammer", "shooting_star", "bullish_engulfing", "bearish_engulfing",
                   "morning_star", "evening_star")
CANDLE_LONG_BODY = 0.5          # a "long" candle's body is at least half its high-low range
CANDLE_WICK_MULTIPLE = 2.0      # a hammer's lower wick (a shooting star's upper) vs its body
CANDLE_STAR_BODY = 0.3          # a star's body is at most this share of the first candle's

# --- SMC/ICT features, confirmation only (TRD 7.1, D25) -------------------------------
FVG_MIN_GAP_PCT = 0.2           # smallest fair value gap kept, as % of the middle bar's close
OB_IMPULSE_ATR = 1.5            # an impulse candle's body is at least 1.5 x the prior ATR(14)
OB_LOOKBACK_BARS = 5            # how far back from the impulse the order block is searched for
SMC_RECENT_BARS = 10            # a liquidity sweep counts toward smc_status for this many bars
SMC_EQUILIBRIUM = 0.5           # below this share of the swing range is discount, above premium
SMC_CONFIRM_SCORE = 2           # smc_status: score at or above this confirms
SMC_CONFLICT_SCORE = -1         # smc_status: score at or below this conflicts
SMC_DELTA_CAP = 0.05            # largest SMC adjustment to p_cal, either way (TRD 10 step 3)

# --- Indicator vector for the models (TRD 7.1, D25) -----------------------------------
# The model feature columns, in order. Each name carries its own periods (rsi_14 is RSI over
# 14 days, sma_ratio_50_200 compares the 50- and 200-day averages); TRD 7.1 defines each.
FEATURE_COLUMNS = (
    "ret_1", "ret_5", "ret_10", "ret_20", "ret_60", "ret_120", "ret_250",
    "close_sma_10", "close_sma_20", "close_sma_50", "close_sma_100", "close_sma_200",
    "close_ema_12", "close_ema_26", "sma_ratio_20_50", "sma_ratio_50_200",
    "sma_slope_20_5", "sma_slope_50_10",
    "rsi_7", "rsi_14", "rsi_21",
    "macd_line_12_26", "macd_signal_12_26_9", "macd_hist_12_26_9",
    "bb_pctb_20_2", "bb_width_20_2", "atr_pct_7", "atr_pct_14",
    "adx_14", "plus_di_14", "minus_di_14",
    "stoch_k_14", "stoch_d_14_3", "willr_14", "mfi_14", "cmf_20", "obv_ratio_20",
    "volume_ratio_20", "volume_ratio_50", "volume_trend_5_50", "log_traded_value_20",
    "realized_vol_20", "realized_vol_60",
    "range_pos_20", "range_pos_60", "range_pos_250", "dist_high_250", "dist_low_250",
    "body_pct", "upper_wick_pct", "lower_wick_pct", "gap_pct",
    "breakout_20", "breakout_55", "up_days_20", "aroon_up_25", "aroon_down_25",
    "zscore_20", "er_10",
    "garch_vol_20",
)
GARCH_WINDOW = 500              # trailing daily log returns per GARCH(1,1) fit (TRD 9.1)

# --- Funnel stage 1 (TRD 7.2) ---------------------------------------------------------
MIN_TRADED_VALUE = 10_000_000   # Rs 1 crore, 20-day average daily traded value
MIN_VOLUME = 50_000             # shares
MIN_PRICE = 10.0                # rupees
LIQUIDITY_BARS = 20             # days averaged for traded value and volume

# --- Funnel stage 2 (TRD 7.2) ---------------------------------------------------------
TREND_SMA_SHORT = 50            # close > SMA(long), SMA(short) > SMA(long), trend "up"
TREND_SMA_LONG = 200

# --- Funnel stages 3 and 4 (TRD 7.2, D26) ----------------------------------------------
RS_LOOKBACK_BARS = 126          # stage 3: about six months of trading days, stock vs NIFTY 50
VOLUME_RISING_BARS = 5          # rising volume: mean of the last 5 days above ...
VOLUME_AVG_BARS = 20            # ... the mean of the 20 days before them; also "average volume"
BREAKOUT_BARS = 20              # breakout: close above the highest high of the 20 days before
VOLUME_SURGE_RATIO = 1.5        # high volume: at least 1.5 x the 20 days before
HEAVY_SELL_BARS = 5             # heavy selling: in the last 5 days, a close down at least ...
HEAVY_SELL_DROP_PCT = 2.0       # ... 2% from the day before, on high volume
FUNNEL_RSI_PERIOD = 14
FUNNEL_RSI_MIN = 20.0           # RSI must lie in [MIN, MAX], both ends included
FUNNEL_RSI_MAX = 80.0

# --- Event table and validation (TRD 7.3, 8.1) ----------------------------------------
TRIGGER_TOUCH_BARS = 3          # support bounce: the zone touch is within the last 3 bars
EVENT_COOLOFF_DAYS = 10         # after an event, the ticker's next 10 trading days are blocked
PURGE_DAYS = 60                 # trading days dropped from the end of every training window
VALIDATION_FRACTION = 0.2       # last share of each training window, by trading days, for tuning
THRESHOLD_STEP = 0.05           # threshold candidates 0, 0.05, ..., 0.95 (chosen on validation)
THRESHOLD_MIN_TRADES = 30       # a candidate must keep at least this many validation trades
BOOTSTRAP_DRAWS = 2000          # month-block bootstrap of expectancy (TRD 8.3)
BOOTSTRAP_LEVEL = 0.95          # central interval reported
EQUITY_RISK_PCT = 1.0           # research equity curve, for drawdown only: risk per trade
EQUITY_MAX_OPEN = 10            # ... and at most this many trades open at once (TRD 8.2)
DATA_START = date(2011, 1, 1)   # first date downloaded into the lake
HOLDOUT_START = date(2025, 1, 1)  # locked holdout, scored once (D19)
# Regime of an event = the last regime starting on or before its signal date (TRD 8.1).
REGIMES = (
    ("2011-16", date(2011, 1, 1)),    # training only, in every fold
    ("2017-18", date(2017, 1, 1)),    # fold 1 test: 2018 correction
    ("2019-20", date(2019, 1, 1)),    # fold 2 test: 2020 crash and recovery
    ("2021-22", date(2021, 1, 1)),    # fold 3 test: 2022 drawdown
    ("2023-24", date(2023, 1, 1)),    # fold 4 test: 2023-24 bull run
    ("holdout", date(2025, 1, 1)),    # scored once
)

# --- Bake-off (TRD 9.3) ---------------------------------------------------------------
TUNING_TRIALS = 50              # per model per fold, or TUNING_HOURS, whichever ends first
TUNING_HOURS = 2
BAKEOFF_SAMPLE_CAP = 5000       # test events scored per fold, at most; stratified by month
NATIVE_HORIZONS = (1, 20)       # days ahead for the native forecast metrics (MAE, QLIKE)
# Selection rule (PRD 4), fixed before any results exist (D41).
SELECTION_INCUMBENT = "xgb"     # a challenger must beat this model to replace it
SELECTION_BASELINE = "rule_baseline"
SELECTION_MAX_WORSE_REGIMES = 1  # a challenger may be worse than the incumbent in at most this many
SELECTION_COMPLEXITY = ("rule_baseline", "garch", "ets", "arima", "xgb", "lstm")  # simplest first

# --- Contenders (TRD 9.1) ------------------------------------------------------------
# XGBoost: untuned defaults, and the tuner's search ranges (name, low, high, int | float | log).
XGB_DEFAULTS = (("max_depth", 4), ("learning_rate", 0.05), ("n_estimators", 300),
                ("subsample", 0.8), ("scale_pos_weight", 1.0))
XGB_SEARCH = (("max_depth", 2, 8, "int"), ("learning_rate", 0.01, 0.3, "log"),
              ("n_estimators", 100, 800, "int"), ("subsample", 0.5, 1.0, "float"),
              ("scale_pos_weight", 0.5, 3.0, "float"))
# Classical contenders: paths simulated per event (TRD 9.1, 9.2); history is GARCH_WINDOW returns.
SIM_PATHS = 2000                # simulated 60-day paths per event
GARCH_DISTS = ("normal", "t")   # GARCH contender's error distributions, tuned between
GARCH_DEFAULT_DIST = "normal"
# ARIMA: order search bounds for statsforecast AutoARIMA (non-seasonal), and their tuning ranges.
ARIMA_DEFAULTS = (("max_p", 3), ("max_q", 3))
ARIMA_SEARCH = (("max_p", 1, 5, "int"), ("max_q", 1, 5, "int"))
# ETS: additive-error, additive-trend AutoETS on log price; the trend is plain or damped (tuned).
ETS_FORMS = ("additive", "damped")
ETS_DEFAULT_FORM = "additive"
ETS_INTERVAL_LEVEL = 80         # % interval the forecast spread is read from (any level gives the same sd)
# LSTM: one global model on the last SEQUENCE_DAYS of SEQUENCE_FEATURES per event (TRD 9.1).
SEQUENCE_DAYS = 60
SEQUENCE_FEATURES = ("ret_1", "ret_5", "ret_20", "body_pct", "upper_wick_pct", "lower_wick_pct",
                     "gap_pct", "close_sma_10", "close_sma_20", "close_sma_50", "sma_ratio_10_50",
                     "rsi_14", "atr_pct_14", "realized_vol_10", "realized_vol_20",
                     "volume_ratio_20", "volume_trend_5_20", "dist_high_20", "dist_low_20",
                     "range_pos_20")
LSTM_SEEDS = 3                  # models trained with SEED, SEED + 1, ...; probabilities averaged
LSTM_EPOCHS = 15
LSTM_BATCH_SIZE = 256
LSTM_CLIP = 5.0                 # normalised inputs are clipped to [-LSTM_CLIP, LSTM_CLIP]
LSTM_DEFAULTS = (("layers", 1), ("hidden", 32), ("dropout", 0.1), ("learning_rate", 0.001))
LSTM_SEARCH = (("layers", 1, 2, "int"), ("hidden", 32, 64, "int"), ("dropout", 0.0, 0.5, "float"),
               ("learning_rate", 0.0001, 0.01, "log"))

# --- Scanner and gate (TRD 10) --------------------------------------------------------
MAX_CANDIDATES = 5              # D14
MIN_TARGET_PCT = 12.0           # target at least this far above entry
ANALOG_COUNT = 200              # nearest out-of-sample events behind predicted ROI% and days
WATCHLIST_TRIGGER_PCT = 2.0     # a passer closing more than this % above its trigger level waits on the watchlist

# --- Calibration (TRD 10 step 2, D47) -----------------------------------------------
CALIBRATION_BUCKETS = 10        # equal-width probability buckets for the calibration check
CALIBRATION_MIN_TRADES = 30     # a bucket is checked only when it holds this many events
CALIBRATION_TOLERANCE_PCT = 5.0  # ... and passes within this many points of its realised rate
CALIBRATION_MIN_STEP = 100      # every step of the isotonic map rests on at least this many events

# --- Stage 5 vetoes, live only (TRD 7.2, 11.2) ----------------------------------------
EVENT_VETO_HOURS = 72
VETO_DE = 200                   # debt-to-equity as Yahoo reports it (percent); D16
VETO_PE = 150
# Yahoo industries exempt from the debt-to-equity veto: banks, NBFCs and insurers (D16, D52)
FINANCIAL_EXEMPT_INDUSTRIES = ("Banks - Diversified", "Banks - Regional", "Credit Services",
                               "Financial Conglomerates", "Insurance - Diversified",
                               "Insurance - Life", "Insurance - Property & Casualty",
                               "Insurance - Reinsurance", "Insurance - Specialty",
                               "Mortgage Finance")

# --- News agent (TRD 11.1, D57) -------------------------------------------------------
# The seven TRD categories, plus "other" for items that fit none (D20, Open question 4)
NEWS_CATEGORIES = ("leadership change", "executive death or tragedy", "governance or scandal",
                   "corporate action", "regulatory or legal", "macro shock",
                   "operational disruption", "other")
NEWS_STATES = ("confirmed", "developing", "unconfirmed")
NEWS_SEVERITIES = ("low", "medium", "high", "critical")       # in rising order
# trust tiers in order: a source's tier is its position here (0 official ... 3 social)
NEWS_SOURCE_TIERS = ("official", "wire and major press", "aggregators and RSS",
                     "social and forums")
NEWS_EVAL_MIN_EVENTS = 45       # the labelled news set holds at least this many real events
NEWS_EVAL_MIN_PER_CATEGORY = 3  # ... and at least this many in every category
# Feeds polled by news_agent (D58): (outlet, tier, url). An outlet counts once however many
# of its feeds carry a story. Moneycontrol's RSS stopped updating in April 2024, so it is absent.
NEWS_FEEDS = (
    ("NSE", 0, "https://nsearchives.nseindia.com/content/RSS/Online_announcements.xml"),
    ("Economic Times", 1, "https://economictimes.indiatimes.com/markets/stocks/news/rssfeeds/2146842.cms"),
    ("Economic Times", 1, "https://economictimes.indiatimes.com/news/company/corporate-trends/rssfeeds/13357555.cms"),
    ("Business Standard", 1, "https://www.business-standard.com/rss/markets-106.rss"),
    ("Business Standard", 1, "https://www.business-standard.com/rss/companies-101.rss"),
    ("Mint", 2, "https://www.livemint.com/rss/markets"),
    ("Mint", 2, "https://www.livemint.com/rss/companies"),
)
# Outlets with no feed of their own that stories credit, e.g. "(PTI)" or "according to Reuters"
NEWS_CREDITED_OUTLETS = (("Reuters", 1), ("Bloomberg", 1), ("PTI", 1), ("IANS", 2))
NEWS_FETCH_TIMEOUT_SECONDS = 15
NEWS_MAX_AGE_HOURS = 72         # items older than this are dropped on reading (= EVENT_VETO_HOURS)
NEWS_DUPLICATE_SIMILARITY = 0.5  # headline word overlap (Jaccard) at which two items are one story
NEWS_DUPLICATE_HOURS = 24       # ... if the later one is within this many hours of the story's first
NEWS_MIN_SYMBOL_LENGTH = 3      # shorter exchange symbols are not matched in text (too many false hits)
# Verification (D57, D59): one official source confirms; so do this many independent tier 1 ...
NEWS_CONFIRM_MIN_SOURCES = 2
NEWS_DEVELOPING_MIN_SOURCES = 2  # ... one tier 1, or this many tier 2 or better, give developing
NEWS_DENIAL_LEVELS = 1          # an official denial lowers the state this many levels
# Local LLM for stories the classifier's rules are unsure of (D61); Ollama must be running
NEWS_LLM_MODEL = "qwen3.5:9b"     # fits the 8 GB RTX 4060 (D62)
NEWS_LLM_URL = "http://localhost:11434/api/generate"
NEWS_LLM_TIMEOUT_SECONDS = 120
NEWS_CLASSIFICATION_TARGET_PCT = 93.0   # category accuracy on the labelled set (PRD 4, v1 figure)
# Impact estimate from past news analogs (D63): a stock's move against BENCHMARK_TICKER from the
# close before the news to this many trading days later
NEWS_IMPACT_HORIZON_DAYS = 5
NEWS_IMPACT_MIN_ANALOGS = 3     # fewer same-severity analogs widen to the category; fewer still: low confidence
NEWS_IMPACT_HIGH_ANALOGS = 5    # this many same-severity analogs, agreeing, on a confirmed event: high
NEWS_IMPACT_MAX_ANALOGS = 20    # the most recent analogs kept
NEWS_IMPACT_AGREEMENT = 0.7     # share of analogs moving one way needed to name a direction
NEWS_IMPACT_BANDS_PCT = (2.0, 5.0, 10.0)   # band edges for the median absolute move, percent
# Alerts (D65): stories in these states alert once, and again when their state rises; at most
# this many alerts per ticker, and in all, in any NEWS_ALERT_WINDOW_HOURS (the rest wait)
NEWS_ALERT_STATES = ("confirmed", "developing")
NEWS_ALERT_MIN_SEVERITY = "medium"   # low is routine by the D57 rules: stored, not alerted
NEWS_ALERT_WINDOW_HOURS = 24
NEWS_ALERT_MAX_PER_TICKER = 3
NEWS_ALERT_MAX_TOTAL = 10
# Live run (Task 4.10, D71, D72): the news cycle on these tickers, in its own state file
NEWS_TRIAL_TICKERS = ("ADANIENT.NS", "BHARTIARTL.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
                      "ITC.NS", "LT.NS", "RELIANCE.NS", "SBIN.NS", "TCS.NS")
NEWS_TRIAL_DAYS = 3                # D72: three market days (was 7, D71)
# Sentiment (TRD 11.4, D9, D68): display-only, never scored. FinBERT from the local Hugging
# Face cache at a pinned revision; a card shows the mean score of the distinct headlines
# logged on the ticker in the last SENTIMENT_WINDOW_HOURS, labelled neutral within the band
FINBERT_MODEL = "ProsusAI/finbert"
FINBERT_REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
SENTIMENT_WINDOW_HOURS = 72     # = NEWS_MAX_AGE_HOURS, the age of the headlines read
SENTIMENT_NEUTRAL_BAND = 0.15   # |score| at or below this is neutral; the score runs -1 to +1

# --- Learning loop (TRD 12.3) ---------------------------------------------------------
DRIFT_MIN_TRADES = 30
DRIFT_INTERVAL_LEVEL = 0.95     # central Binomial interval of wins for the closed trades (D75)
# Maintenance and garbage collection (TRD 12.2, 12.4, D77)
MAINTENANCE_LAKE_REFRESH_DAYS = 7    # the weekly lake refresh
GC_SCAN_CACHE_DAYS = 90         # cached scans older than this are pruned, with their candidates
GC_NEWS_EXPIRE_DAYS = 30        # Unconfirmed stories that never alerted are dropped after this

# --- Chart (TRD 13) -------------------------------------------------------------------
CHART_BARS = 250                # bars drawn, ending at the last bar given
CHART_WIDTH = 1100              # pixels, page and screenshot
CHART_HEIGHT = 560
CHART_AFTER_BARS = 20           # visual check: bars drawn after a trade's exit

# --- Market hours, IST (TRD 2 change 11, 12.2) ---------------------------------------
MARKET_OPEN = "09:15"           # first minute the market is open
MARKET_CLOSE = "15:30"          # last minute the market is open

# --- Runtime (TRD 12.1-12.2, D84): how the running system is driven -------------------
# Validated like every parameter but listed in RUNTIME_SPEC, outside config_hash: they change
# no research result, so tuning them never touches the frozen record (D81).
POSITION_MONITOR_INTERVAL_SECONDS = 300    # TRD 12.2: every 5 minutes
WATCHLIST_MONITOR_INTERVAL_SECONDS = 300
NEWS_CYCLE_INTERVAL_SECONDS = 300
MAINTENANCE_INTERVAL_SECONDS = 3600        # the hourly check
CONTROLLER_POLL_SECONDS = 1.0     # how often a waiting thread looks for a shutdown
DASHBOARD_PORT = 8501             # Streamlit's port on localhost
DASHBOARD_STOP_SECONDS = 10       # wait for the dashboard to exit before killing it
# D85: no automatic retrain (quarterly or drift-queued) before this date, so the champion the
# January 2027 paper describes (xgb v2) stays in place; None lifts the hold. A manual retrain
# still runs.
AUTO_RETRAIN_HOLD_UNTIL = date(2027, 2, 1)
# D86: the daily price top-up, after each close and from the dashboard (data/downloader.py)
PRICE_TOP_UP_AFTER = "16:30"            # IST: a day's bar is taken, and the daily top-up due, from here
PRICE_TOP_UP_LOOKBACK_DAYS = 14          # calendar days re-fetched; the overlap is checked against the file
PRICE_TOP_UP_TOLERANCE_PCT = 0.01        # an overlapping close off by more: Yahoo re-adjusted, re-download
# Task 5.14 (PRD 8, D80): the paper-versus-backtest verdict; judges live paper trades only
PAPER_MIN_TRADES = 30             # closed paper trades before any verdict
PAPER_MIN_MONTHS = 3              # from the first entry to the last exit
PAPER_INTERVAL_LEVEL = 0.95       # central Binomial interval of wins at the backtest win rate
# D92 (Task 5.15): the stability log, ops/stability.py
RUN_SEEN_SECONDS = 60             # how often a running controller updates its run's last_seen
STABILITY_DAYS = 30               # PRD: consecutive clean NSE trading days the paper period needs
# D90: what a story due an alert must also pass (agents/news_agent.alert_block); alerts only,
# so outside the research record. The headline must name the stock; it is no broker view or
# list; it is no reworded repeat of an alert on the stock within NEWS_REPEAT_HOURS.
NEWS_NAME_ALIASES = (("LT.NS", ("L&T",)),)   # names headlines use that the listed name does not give
NEWS_VIEW_PATTERNS = (                        # regexes, any case, matched on the headline
    r":\s*(jefferies|jp ?morgan|morgan stanley|goldman sachs|clsa|nomura|macquarie|citi|bernstein"
    r"|ubs|hsbc|bofa|kotak institutional equities|motilal oswal|nuvama|emkay|ambit)\s*$",
    r"\b(bullish|bearish) on\b",
    r"\bstocks? to (buy|sell|watch)\b",
    r"\btop picks?\b",
    r"\b(target price|price target)\b",
    r"\b(buy|sell|hold|overweight|underweight) rating\b",
    r"\bshould you buy\b",
    r"\btime to buy\b",
    r"\bexperts? (say|advice|views?)\b",
)
NEWS_HEADLINE_WORD_MAX_NAMES = 9  # a word of the listed name used by at most this many listed
                                  # names ("Reliance", "HDFC") names the stock in a headline
NEWS_REPEAT_HOURS = 48            # an alerted story on the stock first seen this close
NEWS_REPEAT_SIMILARITY = 0.25     # headline word overlap, the stock's own names left out
# D91: the feature influence study (research/feature_study.py), isolated: it reads the frozen
# research lake, writes its own report and tables, and changes no model, champion or live state.
FEATURE_STUDY_TIERS = ("large", "mid", "small")   # thirds of the eligible stocks by 2011 traded value
FEATURE_STUDY_STOCKS_PER_TIER = 10
FEATURE_STUDY_SIZE_YEAR = 2011    # size and liquidity measured on this calendar year only (no hindsight)
FEATURE_STUDY_END = date(2024, 12, 31)   # last day any feature or forward return may use: before HOLDOUT_START
FEATURE_STUDY_HORIZONS = (5, 20, 60)     # trading days ahead: the forward returns studied
FEATURE_STUDY_SAMPLE_EVERY = 5    # one sample date per this many trading days, per stock
FEATURE_STUDY_MARKET_WINDOWS = (20, 60)  # trading days: returns relative to NIFTY, NIFTY return and volatility
FEATURE_STUDY_BETA_DAYS = 250     # trading days for beta and correlation with NIFTY
FEATURE_STUDY_MIN_ROWS = 8        # rows a rank correlation needs: stocks on one date, or one stock's dates in a year
FEATURE_STUDY_PERMUTATION_REPEATS = 5
FEATURE_STUDY_STABLE_SHARE = 0.6  # a feature whose yearly correlation keeps its overall sign in fewer
                                  # years than this is flagged unstable
FEATURE_STUDY_TOP = 15            # features listed per table
FEATURE_STUDY_NULL_DRAWS = 40     # chance baselines: returns re-paired across stocks (picking) or slid by
                                  # whole years within a stock (timing); beyond all of them counts
FEATURE_STUDY_SIGNAL_FOLDS = 3    # weightage is shown only where the model beat chance in this many folds
FEATURE_STUDY_AUTHOR = "Karthik K Prasad"   # the PDF summary's cover (owner, 2 Dec 2026); None for no name
FEATURE_STUDY_THREADS = 16        # CPU threads for the study's regressor (fixed: results depend on it);
                                  # some cores stay free for the running system
FEATURE_STUDY_FUNDAMENTAL_LAG_DAYS = 60   # annual results known this long after the year end (SEBI LODR)

# --- Reproducibility ------------------------------------------------------------------
SEED = 42

# --- Paths (machine-specific, not part of config_hash) --------------------------------
ROOT = Path(__file__).resolve().parent
LAKE_DIR = ROOT / "data" / "lake"
RESEARCH_LAKE_DIR = ROOT / "data" / "lake_research"   # the frozen copy research reads (D81)
RESEARCH_QUALITY_PATH = RESEARCH_LAKE_DIR / "quality.sqlite"   # its own quarantine and trims
UNIVERSE_PATH = ROOT / "data" / "universe.csv"
STATE_DB_PATH = ROOT / "state.sqlite"
LOCK_PATH = ROOT / "trading_v2.lock"   # the controller's single-instance lock (D82)
EVENTS_PATH = ROOT / "events.parquet"
REPORTS_DIR = ROOT / "reports"
# the running system's quality report (weekly refresh, daily top-up), not committed: the one in
# reports/ is Gate 0's evidence and changes only when the gate is run by hand (D86)
LIVE_QUALITY_REPORT_PATH = ROOT / "data" / "quality_live.txt"
FEATURE_STUDY_FUNDAMENTALS_PATH = ROOT / "data" / "feature_study" / "fundamentals.json"   # D91: fetched once
REGISTRY_DIR = ROOT / "models" / "registry"
TRACKER_PATH = ROOT / "tracker" / "phase_status.json"
NEWS_LABELLED_PATH = ROOT / "tests" / "fixtures" / "news_labelled.jsonl"   # frozen (D57)
NEWS_TRIAL_DIR = ROOT / "data" / "news_trial"   # the live run's state.sqlite and cycles.jsonl (D71)


# --- Validation -----------------------------------------------------------------------
def _int(lo: int | None = None, hi: int | None = None) -> Callable[[object], bool]:
    def check(v: object) -> bool:
        return (isinstance(v, int) and not isinstance(v, bool)
                and (lo is None or v >= lo) and (hi is None or v <= hi))
    return check


def _num(lo: float | None = None, hi: float | None = None, lo_open: bool = False):
    def check(v: object) -> bool:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        if lo is not None and (v <= lo if lo_open else v < lo):
            return False
        return hi is None or v <= hi
    return check


def _date(v: object) -> bool:
    return isinstance(v, date)


def _str_tuple(v: object) -> bool:
    return isinstance(v, tuple) and len(v) > 0 and all(isinstance(x, str) and x for x in v)


def _unique_names(v: object) -> bool:
    return _str_tuple(v) and len(set(v)) == len(v)


def _str(v: object) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _regimes(v: object) -> bool:
    if not (isinstance(v, tuple) and v and all(
            isinstance(r, tuple) and len(r) == 2 and _str(r[0]) and _date(r[1]) for r in v)):
        return False
    starts = [r[1] for r in v]
    return starts == sorted(set(starts)) and len({r[0] for r in v}) == len(v)


def _search(v: object) -> bool:
    """A tuple of (name, low, high, kind): unique names, numbers with low < high, kind int
    (both ends ints), float or log (low > 0)."""
    if not (isinstance(v, tuple) and v and all(isinstance(r, tuple) and len(r) == 4 for r in v)):
        return False
    names = [r[0] for r in v]
    if len(set(names)) != len(names) or not all(_str(n) for n in names):
        return False
    for _, lo, hi, kind in v:
        if not (_num()(lo) and _num()(hi) and lo < hi and kind in ("int", "float", "log")):
            return False
        if kind == "int" and not (_int()(lo) and _int()(hi)):
            return False
        if kind == "log" and lo <= 0:
            return False
    return True


def _defaults(v: object) -> bool:
    """A tuple of (name, number) pairs with unique names."""
    return (isinstance(v, tuple) and bool(v)
            and all(isinstance(r, tuple) and len(r) == 2 and _str(r[0]) and _num()(r[1]) for r in v)
            and len({r[0] for r in v}) == len(v))


def _inside(defaults, search) -> bool:
    ranges = {name: (lo, hi, kind) for name, lo, hi, kind in search}
    return ([d[0] for d in defaults] == list(ranges)
            and all(ranges[n][0] <= x <= ranges[n][1] and (ranges[n][2] != "int" or _int()(x))
                    for n, x in defaults))


def _feeds(v: object) -> bool:
    """A non-empty tuple of (outlet, tier, https url): distinct urls, one tier per outlet."""
    if not (isinstance(v, tuple) and v and all(
            isinstance(f, tuple) and len(f) == 3 and _str(f[0]) and _int(0)(f[1])
            and isinstance(f[2], str) and f[2].startswith("https://") for f in v)):
        return False
    tiers: dict[str, int] = {}
    return (len({f[2] for f in v}) == len(v)
            and all(tiers.setdefault(f[0], f[1]) == f[1] for f in v))


def _outlet_tiers(v: object) -> bool:
    """A tuple of (outlet, tier) pairs with distinct outlets (may be empty)."""
    return (isinstance(v, tuple)
            and all(isinstance(o, tuple) and len(o) == 2 and _str(o[0]) and _int(0)(o[1]) for o in v)
            and len({o[0] for o in v}) == len(v))


def _rising_pct(v: object) -> bool:
    """A non-empty tuple of positive numbers, strictly rising."""
    return (isinstance(v, tuple) and bool(v) and all(_num(0, lo_open=True)(x) for x in v)
            and all(a < b for a, b in zip(v, v[1:])))


def _hhmm(v: object) -> bool:
    if not isinstance(v, str) or len(v) != 5 or v[2] != ":":
        return False
    hh, mm = v[:2], v[3:]
    return hh.isdigit() and mm.isdigit() and int(hh) < 24 and int(mm) < 60


def _aliases(v: object) -> bool:
    """((ticker, (name, ...)), ...): distinct tickers, each with at least one non-empty name."""
    if not isinstance(v, tuple):
        return False
    tickers = []
    for pair in v:
        if not (isinstance(pair, tuple) and len(pair) == 2 and isinstance(pair[0], str) and pair[0]
                and isinstance(pair[1], tuple) and pair[1]
                and all(isinstance(n, str) and n.strip() for n in pair[1])):
            return False
        tickers.append(pair[0])
    return len(set(tickers)) == len(tickers)


def _regexes(v: object) -> bool:
    if not (isinstance(v, tuple) and all(isinstance(p, str) and p for p in v)):
        return False
    try:
        for p in v:
            re.compile(p)
    except re.error:
        return False
    return True


# name -> (rule, description shown in the error)
PARAMETER_SPEC: dict[str, tuple[Callable[[object], bool], str]] = {
    "NSE_EQUITY_SERIES": (_str_tuple, "a non-empty tuple of series codes"),
    "BSE_EXCLUDED_GROUPS": (_str_tuple, "a non-empty tuple of group codes"),
    "BSE_BHAVCOPY_DAYS": (_int(1, 30), "an int in [1, 30]"),
    "BENCHMARK_TICKER": (_str, "a non-empty string"),
    "DOWNLOAD_BATCH_SIZE": (_int(1, 1000), "an int in [1, 1000]"),
    "DOWNLOAD_PAUSE_SECONDS": (_num(0), "a number >= 0"),
    "QC_MIN_ROWS": (_int(1), "an int >= 1"),
    "QC_STALE_DAYS": (_int(1), "an int >= 1"),
    "QC_MAX_GAP_DAYS": (_int(1), "an int >= 1"),
    "QC_OHLC_TOLERANCE_PCT": (_num(0, 5), "a number in [0, 5]"),
    "QC_MAX_MOVE_PCT": (_num(0, lo_open=True), "a number > 0"),
    "LABEL_WINDOW_DAYS": (_int(1), "an int >= 1"),
    "ATR_PERIOD": (_int(2, 100), "an int in [2, 100]"),
    "RISK_MIN_PCT": (_num(0, 100, lo_open=True), "a number in (0, 100]"),
    "RISK_MAX_PCT": (_num(0, 100, lo_open=True), "a number in (0, 100]"),
    "RR_MULTIPLE": (_num(3), "a number >= 3 (PRD: minimum risk-reward 1:3)"),
    "COST_PER_SIDE_PCT": (_num(0, 5), "a number in [0, 5]"),
    "SWING_BARS": (_int(1, 20), "an int in [1, 20]"),
    "ZONE_TOLERANCE_PCT": (_num(0, 10, lo_open=True), "a number in (0, 10]"),
    "ZONE_MIN_TOUCHES": (_int(2), "an int >= 2"),
    "CANDLE_PATTERNS": (_str_tuple, "a non-empty tuple of pattern names"),
    "CANDLE_LONG_BODY": (_num(0, 1, lo_open=True), "a number in (0, 1]"),
    "CANDLE_WICK_MULTIPLE": (_num(0, lo_open=True), "a number > 0"),
    "CANDLE_STAR_BODY": (_num(0, 1, lo_open=True), "a number in (0, 1]"),
    "FVG_MIN_GAP_PCT": (_num(0), "a number >= 0"),
    "OB_IMPULSE_ATR": (_num(0, lo_open=True), "a number > 0"),
    "OB_LOOKBACK_BARS": (_int(1, 50), "an int in [1, 50]"),
    "SMC_RECENT_BARS": (_int(1, 250), "an int in [1, 250]"),
    "SMC_EQUILIBRIUM": (_num(0, 1, lo_open=True), "a number in (0, 1]"),
    "SMC_CONFIRM_SCORE": (_int(1, 4), "an int in [1, 4]"),
    "SMC_CONFLICT_SCORE": (_int(-4, -1), "an int in [-4, -1]"),
    "SMC_DELTA_CAP": (_num(0, 0.5), "a number in [0, 0.5]"),
    "FEATURE_COLUMNS": (_unique_names, "a non-empty tuple of unique column names"),
    "GARCH_WINDOW": (_int(50), "an int >= 50"),
    "MIN_TRADED_VALUE": (_num(0, lo_open=True), "a number > 0"),
    "MIN_VOLUME": (_int(1), "an int >= 1"),
    "MIN_PRICE": (_num(0, lo_open=True), "a number > 0"),
    "LIQUIDITY_BARS": (_int(1, 250), "an int in [1, 250]"),
    "TREND_SMA_SHORT": (_int(2), "an int >= 2"),
    "TREND_SMA_LONG": (_int(2), "an int >= 2"),
    "RS_LOOKBACK_BARS": (_int(1, 500), "an int in [1, 500]"),
    "VOLUME_RISING_BARS": (_int(1, 50), "an int in [1, 50]"),
    "VOLUME_AVG_BARS": (_int(1, 250), "an int in [1, 250]"),
    "BREAKOUT_BARS": (_int(1, 250), "an int in [1, 250]"),
    "VOLUME_SURGE_RATIO": (_num(1), "a number >= 1"),
    "HEAVY_SELL_BARS": (_int(1, 50), "an int in [1, 50]"),
    "HEAVY_SELL_DROP_PCT": (_num(0, 100, lo_open=True), "a number in (0, 100]"),
    "FUNNEL_RSI_PERIOD": (_int(2, 100), "an int in [2, 100]"),
    "FUNNEL_RSI_MIN": (_num(0, 100), "a number in [0, 100]"),
    "FUNNEL_RSI_MAX": (_num(0, 100), "a number in [0, 100]"),
    "TRIGGER_TOUCH_BARS": (_int(1, 20), "an int in [1, 20]"),
    "EVENT_COOLOFF_DAYS": (_int(0), "an int >= 0"),
    "PURGE_DAYS": (_int(1), "an int >= 1"),
    "VALIDATION_FRACTION": (_num(0, 0.5, lo_open=True), "a number in (0, 0.5]"),
    "THRESHOLD_STEP": (_num(0, 0.5, lo_open=True), "a number in (0, 0.5]"),
    "THRESHOLD_MIN_TRADES": (_int(1), "an int >= 1"),
    "BOOTSTRAP_DRAWS": (_int(100), "an int >= 100"),
    "BOOTSTRAP_LEVEL": (_num(0.5, 1, lo_open=True), "a number in (0.5, 1]"),
    "EQUITY_RISK_PCT": (_num(0, 10, lo_open=True), "a number in (0, 10]"),
    "EQUITY_MAX_OPEN": (_int(1), "an int >= 1"),
    "CHART_BARS": (_int(20, 2000), "an int in [20, 2000]"),
    "CHART_WIDTH": (_int(200, 4000), "an int in [200, 4000]"),
    "CHART_HEIGHT": (_int(200, 4000), "an int in [200, 4000]"),
    "CHART_AFTER_BARS": (_int(0, 250), "an int in [0, 250]"),
    "DATA_START": (_date, "a date"),
    "HOLDOUT_START": (_date, "a date"),
    "REGIMES": (_regimes, "a tuple of (unique name, date) pairs with rising dates"),
    "TUNING_TRIALS": (_int(1), "an int >= 1"),
    "TUNING_HOURS": (_num(0, lo_open=True), "a number > 0"),
    "BAKEOFF_SAMPLE_CAP": (_int(1), "an int >= 1"),
    "SELECTION_INCUMBENT": (_str, "a non-empty string"),
    "SELECTION_BASELINE": (_str, "a non-empty string"),
    "SELECTION_MAX_WORSE_REGIMES": (_int(0), "an int >= 0"),
    "SELECTION_COMPLEXITY": (_unique_names, "a non-empty tuple of unique model names"),
    "NATIVE_HORIZONS": (lambda v: isinstance(v, tuple) and bool(v) and all(_int(1)(h) for h in v)
                        and len(set(v)) == len(v), "a tuple of distinct ints >= 1"),
    "XGB_DEFAULTS": (_defaults, "a tuple of (name, number) pairs with unique names"),
    "XGB_SEARCH": (_search, "a tuple of (name, low, high, int | float | log) with low < high"),
    "SIM_PATHS": (_int(100), "an int >= 100"),
    "GARCH_DISTS": (lambda v: _unique_names(v) and set(v) <= {"normal", "t"},
                    "a tuple of distinct names from 'normal' and 't'"),
    "GARCH_DEFAULT_DIST": (_str, "a non-empty string"),
    "ARIMA_DEFAULTS": (_defaults, "a tuple of (name, number) pairs with unique names"),
    "ARIMA_SEARCH": (_search, "a tuple of (name, low, high, int | float | log) with low < high"),
    "ETS_FORMS": (lambda v: _unique_names(v) and set(v) <= {"additive", "damped"},
                  "a tuple of distinct names from 'additive' and 'damped'"),
    "ETS_DEFAULT_FORM": (_str, "a non-empty string"),
    "ETS_INTERVAL_LEVEL": (_int(1, 99), "an int in [1, 99]"),
    "SEQUENCE_DAYS": (_int(5), "an int >= 5"),
    "SEQUENCE_FEATURES": (_unique_names, "a non-empty tuple of unique column names"),
    "LSTM_SEEDS": (_int(1), "an int >= 1"),
    "LSTM_EPOCHS": (_int(1), "an int >= 1"),
    "LSTM_BATCH_SIZE": (_int(1), "an int >= 1"),
    "LSTM_CLIP": (_num(0, lo_open=True), "a number > 0"),
    "LSTM_DEFAULTS": (_defaults, "a tuple of (name, number) pairs with unique names"),
    "LSTM_SEARCH": (_search, "a tuple of (name, low, high, int | float | log) with low < high"),
    "MAX_CANDIDATES": (_int(5, 5), "exactly 5 (D14)"),
    "ANALOG_COUNT": (_int(10), "an int >= 10"),
    "CALIBRATION_BUCKETS": (_int(2, 100), "an int in [2, 100]"),
    "CALIBRATION_MIN_TRADES": (_int(1), "an int >= 1"),
    "CALIBRATION_TOLERANCE_PCT": (_num(0, 100, lo_open=True), "a number in (0, 100]"),
    "CALIBRATION_MIN_STEP": (_int(1), "an int >= 1"),
    "MIN_TARGET_PCT": (_num(0, lo_open=True), "a number > 0"),
    "WATCHLIST_TRIGGER_PCT": (_num(0, 100), "a number in [0, 100]"),
    "EVENT_VETO_HOURS": (_num(0, lo_open=True), "a number > 0"),
    "VETO_DE": (_num(0, lo_open=True), "a number > 0"),
    "VETO_PE": (_num(0, lo_open=True), "a number > 0"),
    "FINANCIAL_EXEMPT_INDUSTRIES": (_unique_names, "a non-empty tuple of distinct Yahoo industry names"),
    "NEWS_CATEGORIES": (lambda v: _unique_names(v) and "other" in v,
                        "a tuple of distinct category names that includes 'other'"),
    "NEWS_STATES": (lambda v: _unique_names(v) and "confirmed" in v,
                    "a tuple of distinct state names that includes 'confirmed'"),
    "NEWS_SEVERITIES": (_unique_names, "a non-empty tuple of distinct severity names, rising"),
    "NEWS_SOURCE_TIERS": (_unique_names, "a non-empty tuple of distinct tier names, tier 0 first"),
    "NEWS_EVAL_MIN_EVENTS": (_int(1), "an int >= 1"),
    "NEWS_EVAL_MIN_PER_CATEGORY": (_int(1), "an int >= 1"),
    "NEWS_FEEDS": (_feeds, "a non-empty tuple of (outlet, tier, https url) with distinct urls "
                           "and one tier per outlet"),
    "NEWS_CREDITED_OUTLETS": (_outlet_tiers, "a tuple of (outlet, tier) pairs with distinct outlets"),
    "NEWS_FETCH_TIMEOUT_SECONDS": (_num(0, lo_open=True), "a number > 0"),
    "NEWS_MAX_AGE_HOURS": (_num(0, lo_open=True), "a number > 0"),
    "NEWS_DUPLICATE_SIMILARITY": (_num(0, 1, lo_open=True), "a number in (0, 1]"),
    "NEWS_DUPLICATE_HOURS": (_num(0, lo_open=True), "a number > 0"),
    "NEWS_MIN_SYMBOL_LENGTH": (_int(1), "an int >= 1"),
    "NEWS_CONFIRM_MIN_SOURCES": (_int(2), "an int >= 2"),
    "NEWS_DEVELOPING_MIN_SOURCES": (_int(2), "an int >= 2"),
    "NEWS_DENIAL_LEVELS": (_int(1), "an int >= 1"),
    "NEWS_LLM_MODEL": (_str, "a non-empty Ollama model name"),
    "NEWS_CLASSIFICATION_TARGET_PCT": (_num(0, 100, lo_open=True), "a number in (0, 100]"),
    "NEWS_LLM_URL": (lambda v: _str(v) and v.startswith(("http://localhost", "http://127.0.0.1")),
                     "a local Ollama URL"),
    "NEWS_LLM_TIMEOUT_SECONDS": (_num(0, lo_open=True), "a number > 0"),
    "NEWS_IMPACT_HORIZON_DAYS": (_int(1), "an int >= 1"),
    "NEWS_IMPACT_MIN_ANALOGS": (_int(1), "an int >= 1"),
    "NEWS_IMPACT_HIGH_ANALOGS": (_int(1), "an int >= 1"),
    "NEWS_IMPACT_MAX_ANALOGS": (_int(1), "an int >= 1"),
    "NEWS_IMPACT_AGREEMENT": (_num(0.5, 1, lo_open=True), "a number in (0.5, 1]"),
    "NEWS_IMPACT_BANDS_PCT": (_rising_pct, "a non-empty tuple of rising percentages > 0"),
    "NEWS_ALERT_STATES": (_unique_names, "a non-empty tuple of distinct state names"),
    "NEWS_ALERT_MIN_SEVERITY": (_str, "a severity name"),
    "NEWS_ALERT_WINDOW_HOURS": (_num(0, lo_open=True), "a number > 0"),
    "NEWS_ALERT_MAX_PER_TICKER": (_int(1), "an int >= 1"),
    "NEWS_ALERT_MAX_TOTAL": (_int(1), "an int >= 1"),
    "NEWS_TRIAL_TICKERS": (lambda v: isinstance(v, tuple) and len(v) > 0 and len(set(v)) == len(v)
                           and all(isinstance(t, str) and t.endswith(".NS") and len(t) > 3 for t in v),
                           "a non-empty tuple of distinct .NS tickers"),
    "NEWS_TRIAL_DAYS": (_int(1), "an int >= 1"),
    "DRIFT_INTERVAL_LEVEL": (lambda v: _num(0, 1)(v) and 0 < v < 1, "a number in (0, 1)"),
    "MAINTENANCE_LAKE_REFRESH_DAYS": (_int(1), "an int >= 1"),
    "GC_SCAN_CACHE_DAYS": (_int(1), "an int >= 1"),
    "GC_NEWS_EXPIRE_DAYS": (_int(1), "an int >= 1"),
    "FINBERT_MODEL": (_str, "a non-empty Hugging Face model id"),
    "FINBERT_REVISION": (lambda v: isinstance(v, str) and len(v) == 40
                         and set(v) <= set("0123456789abcdef"), "a 40-character commit hash"),
    "SENTIMENT_WINDOW_HOURS": (_num(0, lo_open=True), "a number > 0"),
    "SENTIMENT_NEUTRAL_BAND": (lambda v: _num(0, 1)(v) and v < 1, "a number in [0, 1)"),
    "DRIFT_MIN_TRADES": (_int(1), "an int >= 1"),
    "MARKET_OPEN": (_hhmm, "an 'HH:MM' string"),
    "MARKET_CLOSE": (_hhmm, "an 'HH:MM' string"),
    "SEED": (_int(0), "an int >= 0"),
}

# Runtime settings (D84): validated with the parameters, never part of config_hash
RUNTIME_SPEC: dict[str, tuple[Callable[[object], bool], str]] = {
    "POSITION_MONITOR_INTERVAL_SECONDS": (_num(0, lo_open=True), "a number > 0"),
    "WATCHLIST_MONITOR_INTERVAL_SECONDS": (_num(0, lo_open=True), "a number > 0"),
    "NEWS_CYCLE_INTERVAL_SECONDS": (_num(0, lo_open=True), "a number > 0"),
    "MAINTENANCE_INTERVAL_SECONDS": (_num(0, lo_open=True), "a number > 0"),
    "CONTROLLER_POLL_SECONDS": (_num(0, lo_open=True), "a number > 0"),
    "DASHBOARD_PORT": (_int(1, 65535), "an int in [1, 65535]"),
    "DASHBOARD_STOP_SECONDS": (_num(0, lo_open=True), "a number > 0"),
    "AUTO_RETRAIN_HOLD_UNTIL": (lambda v: v is None or _date(v), "a date or None"),
    "PRICE_TOP_UP_AFTER": (_hhmm, "an 'HH:MM' string"),
    "PRICE_TOP_UP_LOOKBACK_DAYS": (_int(1), "an int >= 1"),
    "PRICE_TOP_UP_TOLERANCE_PCT": (_num(0, lo_open=True), "a number > 0"),
    "PAPER_MIN_TRADES": (_int(1), "an int >= 1"),
    "PAPER_MIN_MONTHS": (_int(1), "an int >= 1"),
    "PAPER_INTERVAL_LEVEL": (lambda v: _num(0, 1)(v) and 0 < v < 1, "a number in (0, 1)"),
    "RUN_SEEN_SECONDS": (_num(0, lo_open=True), "a number > 0"),
    "STABILITY_DAYS": (_int(1), "an int >= 1"),
    "NEWS_NAME_ALIASES": (_aliases, "a tuple of (ticker, tuple of names) with distinct tickers"),
    "NEWS_VIEW_PATTERNS": (_regexes, "a tuple of regular expressions"),
    "NEWS_HEADLINE_WORD_MAX_NAMES": (_int(1), "an int >= 1"),
    "NEWS_REPEAT_HOURS": (_num(0, lo_open=True), "a number > 0"),
    "NEWS_REPEAT_SIMILARITY": (_num(0, 1, lo_open=True), "a number in (0, 1]"),
    "FEATURE_STUDY_TIERS": (_str_tuple, "a non-empty tuple of tier names"),
    "FEATURE_STUDY_STOCKS_PER_TIER": (_int(1), "an int >= 1"),
    "FEATURE_STUDY_SIZE_YEAR": (_int(2000, 2100), "a year"),
    "FEATURE_STUDY_END": (_date, "a date"),
    "FEATURE_STUDY_HORIZONS": (lambda v: isinstance(v, tuple) and len(v) > 0 and len(set(v)) == len(v)
                               and all(_int(1)(h) for h in v), "a tuple of distinct ints >= 1"),
    "FEATURE_STUDY_SAMPLE_EVERY": (_int(1), "an int >= 1"),
    "FEATURE_STUDY_MARKET_WINDOWS": (lambda v: isinstance(v, tuple) and len(v) > 0
                                     and all(_int(2)(w) for w in v), "a tuple of ints >= 2"),
    "FEATURE_STUDY_BETA_DAYS": (_int(20), "an int >= 20"),
    "FEATURE_STUDY_MIN_ROWS": (_int(3), "an int >= 3"),
    "FEATURE_STUDY_PERMUTATION_REPEATS": (_int(1), "an int >= 1"),
    "FEATURE_STUDY_STABLE_SHARE": (_num(0, 1, lo_open=True), "a number in (0, 1]"),
    "FEATURE_STUDY_TOP": (_int(1), "an int >= 1"),
    "FEATURE_STUDY_NULL_DRAWS": (_int(10), "an int >= 10"),
    "FEATURE_STUDY_SIGNAL_FOLDS": (_int(1), "an int >= 1"),
    "FEATURE_STUDY_THREADS": (_int(1), "an int >= 1"),
    "FEATURE_STUDY_AUTHOR": (lambda v: v is None or (isinstance(v, str) and bool(v.strip())), "a name or None"),
    "FEATURE_STUDY_FUNDAMENTAL_LAG_DAYS": (_int(0), "an int >= 0"),
}

# (parameters involved, rule, description)
CROSS_CHECKS: list[tuple[tuple[str, ...], Callable[[Mapping], bool], str]] = [
    (("NEWS_ALERT_STATES", "NEWS_STATES"),
     lambda c: set(c["NEWS_ALERT_STATES"]) <= set(c["NEWS_STATES"]),
     "NEWS_ALERT_STATES must be states in NEWS_STATES"),
    (("NEWS_ALERT_MIN_SEVERITY", "NEWS_SEVERITIES"),
     lambda c: c["NEWS_ALERT_MIN_SEVERITY"] in c["NEWS_SEVERITIES"],
     "NEWS_ALERT_MIN_SEVERITY must be one of NEWS_SEVERITIES"),
    (("NEWS_ALERT_MAX_PER_TICKER", "NEWS_ALERT_MAX_TOTAL"),
     lambda c: c["NEWS_ALERT_MAX_PER_TICKER"] <= c["NEWS_ALERT_MAX_TOTAL"],
     "NEWS_ALERT_MAX_PER_TICKER must not exceed NEWS_ALERT_MAX_TOTAL"),
    (("NEWS_IMPACT_MIN_ANALOGS", "NEWS_IMPACT_HIGH_ANALOGS", "NEWS_IMPACT_MAX_ANALOGS"),
     lambda c: c["NEWS_IMPACT_MIN_ANALOGS"] <= c["NEWS_IMPACT_HIGH_ANALOGS"] <= c["NEWS_IMPACT_MAX_ANALOGS"],
     "NEWS_IMPACT_MIN_ANALOGS <= NEWS_IMPACT_HIGH_ANALOGS <= NEWS_IMPACT_MAX_ANALOGS must hold"),
    (("RISK_MIN_PCT", "RISK_MAX_PCT"),
     lambda c: c["RISK_MIN_PCT"] <= c["RISK_MAX_PCT"],
     "RISK_MIN_PCT must not exceed RISK_MAX_PCT"),
    (("PURGE_DAYS", "LABEL_WINDOW_DAYS"),
     lambda c: c["PURGE_DAYS"] >= c["LABEL_WINDOW_DAYS"],
     "PURGE_DAYS must cover the whole label window (LABEL_WINDOW_DAYS)"),
    (("HOLDOUT_START", "DATA_START"),
     lambda c: c["HOLDOUT_START"] > c["DATA_START"],
     "HOLDOUT_START must be after DATA_START"),
    (("FEATURE_STUDY_END", "HOLDOUT_START", "FEATURE_STUDY_SIZE_YEAR", "DATA_START"),
     lambda c: c["FEATURE_STUDY_END"] < c["HOLDOUT_START"]
     and c["DATA_START"].year <= c["FEATURE_STUDY_SIZE_YEAR"] < c["FEATURE_STUDY_END"].year,
     "FEATURE_STUDY_END must be before HOLDOUT_START (D91), and FEATURE_STUDY_SIZE_YEAR from DATA_START's year"),
    (("RR_MULTIPLE", "RISK_MIN_PCT", "MIN_TARGET_PCT"),
     lambda c: c["RR_MULTIPLE"] * c["RISK_MIN_PCT"] >= c["MIN_TARGET_PCT"],
     "RR_MULTIPLE x RISK_MIN_PCT must reach MIN_TARGET_PCT, or no trade can pass the gate"),
    (("SMC_CONFLICT_SCORE", "SMC_CONFIRM_SCORE"),
     lambda c: c["SMC_CONFLICT_SCORE"] < c["SMC_CONFIRM_SCORE"],
     "SMC_CONFLICT_SCORE must be below SMC_CONFIRM_SCORE"),
    (("TREND_SMA_SHORT", "TREND_SMA_LONG"),
     lambda c: c["TREND_SMA_SHORT"] < c["TREND_SMA_LONG"],
     "TREND_SMA_SHORT must be shorter than TREND_SMA_LONG"),
    (("FUNNEL_RSI_MIN", "FUNNEL_RSI_MAX"),
     lambda c: c["FUNNEL_RSI_MIN"] < c["FUNNEL_RSI_MAX"],
     "FUNNEL_RSI_MIN must be below FUNNEL_RSI_MAX"),
    (("REGIMES", "DATA_START", "HOLDOUT_START"),
     lambda c: c["REGIMES"][0][1] == c["DATA_START"]
     and c["REGIMES"][-1] == ("holdout", c["HOLDOUT_START"]),
     "REGIMES must start at DATA_START and end with ('holdout', HOLDOUT_START)"),
    (("XGB_DEFAULTS", "XGB_SEARCH"),
     lambda c: _inside(c["XGB_DEFAULTS"], c["XGB_SEARCH"]),
     "XGB_DEFAULTS must name the XGB_SEARCH parameters, in order, each inside its range"),
    (("ARIMA_DEFAULTS", "ARIMA_SEARCH"),
     lambda c: _inside(c["ARIMA_DEFAULTS"], c["ARIMA_SEARCH"]),
     "ARIMA_DEFAULTS must name the ARIMA_SEARCH parameters, in order, each inside its range"),
    (("LSTM_DEFAULTS", "LSTM_SEARCH"),
     lambda c: _inside(c["LSTM_DEFAULTS"], c["LSTM_SEARCH"]),
     "LSTM_DEFAULTS must name the LSTM_SEARCH parameters, in order, each inside its range"),
    (("ETS_DEFAULT_FORM", "ETS_FORMS"),
     lambda c: c["ETS_DEFAULT_FORM"] in c["ETS_FORMS"],
     "ETS_DEFAULT_FORM must be one of ETS_FORMS"),
    (("SELECTION_INCUMBENT", "SELECTION_BASELINE", "SELECTION_COMPLEXITY"),
     lambda c: {c["SELECTION_INCUMBENT"], c["SELECTION_BASELINE"]} <= set(c["SELECTION_COMPLEXITY"])
     and c["SELECTION_INCUMBENT"] != c["SELECTION_BASELINE"],
     "SELECTION_INCUMBENT and SELECTION_BASELINE must differ and both appear in SELECTION_COMPLEXITY"),
    (("GARCH_DEFAULT_DIST", "GARCH_DISTS"),
     lambda c: c["GARCH_DEFAULT_DIST"] in c["GARCH_DISTS"],
     "GARCH_DEFAULT_DIST must be one of GARCH_DISTS"),
    (("MARKET_OPEN", "MARKET_CLOSE"),
     lambda c: c["MARKET_OPEN"] < c["MARKET_CLOSE"],
     "MARKET_OPEN must be before MARKET_CLOSE"),
    (("MARKET_CLOSE", "PRICE_TOP_UP_AFTER"),
     lambda c: c["MARKET_CLOSE"] < c["PRICE_TOP_UP_AFTER"],
     "PRICE_TOP_UP_AFTER must be after MARKET_CLOSE"),
    (("NEWS_EVAL_MIN_EVENTS", "NEWS_EVAL_MIN_PER_CATEGORY", "NEWS_CATEGORIES"),
     lambda c: c["NEWS_EVAL_MIN_EVENTS"] >= c["NEWS_EVAL_MIN_PER_CATEGORY"] * len(c["NEWS_CATEGORIES"]),
     "NEWS_EVAL_MIN_EVENTS must leave room for NEWS_EVAL_MIN_PER_CATEGORY events in every category"),
    (("NEWS_FEEDS", "NEWS_CREDITED_OUTLETS", "NEWS_SOURCE_TIERS"),
     lambda c: all(t < len(c["NEWS_SOURCE_TIERS"])
                   for t in [f[1] for f in c["NEWS_FEEDS"]] + [o[1] for o in c["NEWS_CREDITED_OUTLETS"]]),
     "every NEWS_FEEDS and NEWS_CREDITED_OUTLETS tier must be a position in NEWS_SOURCE_TIERS"),
    (("NEWS_FEEDS", "NEWS_CREDITED_OUTLETS"),
     lambda c: not {f[0] for f in c["NEWS_FEEDS"]} & {o[0] for o in c["NEWS_CREDITED_OUTLETS"]},
     "an outlet in NEWS_CREDITED_OUTLETS must not also have a feed in NEWS_FEEDS"),
]


def validate(namespace: Mapping[str, object]) -> None:
    """Raises ConfigError listing every missing, mistyped or out-of-range parameter."""
    specs = {**PARAMETER_SPEC, **RUNTIME_SPEC}
    missing = [n for n in specs if n not in namespace]
    if missing:
        raise ConfigError(f"missing parameter(s): {', '.join(missing)}")
    bad = [f"{n} = {namespace[n]!r} (must be {desc})"
           for n, (rule, desc) in specs.items() if not rule(namespace[n])]
    if bad:
        raise ConfigError("invalid parameter(s): " + "; ".join(bad))
    broken = [f"{desc} (got {', '.join(f'{n}={namespace[n]!r}' for n in names)})"
              for names, rule, desc in CROSS_CHECKS if not rule(namespace)]
    if broken:
        raise ConfigError("inconsistent parameters: " + "; ".join(broken))


def parameters() -> dict[str, object]:
    """Every validated parameter and its value (paths excluded)."""
    return {name: globals()[name] for name in PARAMETER_SPEC}


def runtime_parameters() -> dict[str, object]:
    """The runtime settings (D84): validated, outside config_hash."""
    return {name: globals()[name] for name in RUNTIME_SPEC}


def _iso(v: object) -> str:
    if isinstance(v, date):
        return v.isoformat()
    raise TypeError(f"cannot hash a {type(v).__name__} parameter")


def config_hash(params: Mapping[str, object] | None = None) -> str:
    """SHA-256 of the parameters, printed on every report to tie results to a config."""
    params = parameters() if params is None else params
    canonical = json.dumps(dict(sorted(params.items())), sort_keys=True,
                           separators=(",", ":"), default=_iso)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


validate(globals())
