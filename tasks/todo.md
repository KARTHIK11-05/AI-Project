# Task List: Trading System v2

Plan: `tasks/plan.md`. Work one task at a time, top to bottom. Do not start a phase until the previous gate is fully ticked.

**Definition of done for every task**

- The listed tests were written first and seen failing, then pass.
- `pytest -m "not slow and not network"` is green.
- Changed interfaces, parameters or thresholds are reflected in the TRD, the PRD decision log and `CLAUDE.md` in the same session.
- Every file added, renamed or removed is reflected in `docs/FILE_GUIDE.md` in the same commit.
- One commit per task, with a clear message.

**At every checkpoint and gate**

- When every box is ticked: commit, then **stop and report** to the owner (what was built, test results, commits, differences from the plan, next sub-phase).
- Do not start the next sub-phase until the owner says so.

Sizes: S = 1-2 files, M = 3-5 files. Test names in **bold** are the gate tests named in TRD section 15.

---

# PRD Phase 0 — Foundation

## Sub-phase 0A: Skeleton and contracts

### - [x] Task 0.1: Repository skeleton and pinned environment
Create the folder layout from TRD section 4 (without `archive/v1/` and `capital_allocator.py`), a Python 3.11 virtual environment, `requirements.txt` with exact versions, and the pytest configuration with the markers from the plan.
- **Tests first:** `test_markers_registered` (pytest runs with `--strict-markers`); **`test_env_clean_install`** (`slow`: builds a fresh venv from `requirements.txt` and imports every pinned package).
- **Acceptance:** every pinned library in TRD section 3 installs on Python 3.11 on this machine; `pytest` collects with zero errors; `tests/conftest.py` holds the seeded synthetic OHLCV generator.
- **Verify:** `pytest -m "not network"`; `pip check` reports no conflicts.
- **Depends on:** none. **Files:** `requirements.txt`, `pyproject.toml`, `tests/conftest.py`, `.gitignore`, package `__init__.py` files. **Size:** M

### - [x] Task 0.2: `config.py` with import-time validation
Every parameter from TRD section 5.1 at its final default, plus seeds and paths. Validation runs on import.
- **Tests first:** **`test_config_validates`** (a missing parameter raises on import; an out-of-range one raises, for example `RISK_MIN_PCT > RISK_MAX_PCT`, `RR_MULTIPLE < 3`, `MAX_CANDIDATES != 5`); `test_config_hash_stable` (same values give the same hash, a changed value changes it).
- **Acceptance:** all TRD 5.1 parameters present with `VETO_DE = 200`, `HOLDOUT_START = 2025-01-01`, `COST_PER_SIDE_PCT = 0.20`; no allocator parameters; `config_hash()` exists for reports.
- **Verify:** `pytest tests/test_config.py`.
- **Depends on:** 0.1. **Files:** `config.py`, `tests/test_config.py`. **Size:** S

### - [x] Task 0.3: `CLAUDE.md` and document reconciliation
Write the constitution (TRD section 5.5) and bring the PRD and TRD in line with decisions P1-P4 in the plan.
- **Tests first:** `test_claude_md_lists_modules` (every module in the repo layout appears in `CLAUDE.md`; every non-reversible rule from TRD 5.5 is present).
- **Acceptance:** PRD decision log gains D19 (TRD defaults final) and D20 (no v1 salvage, full rebuild); the PRD open-decisions list is closed except the two mentor confirmations; PRD section 9 "Salvaged from v1" and the Phase 4 gate wording no longer refer to v1 assets; TRD "(confirm)" markers and `archive/v1/` are removed.
- **Verify:** `pytest tests/test_docs.py`; owner reads the diff of both documents.
- **Depends on:** 0.2. **Files:** `CLAUDE.md`, `docs/PRD v2 ...md`, `docs/TRD v2 ...md`, `tests/test_docs.py`. **Size:** M

### - [x] Task 0.4: `core/calendar.py`
NSE trading-day arithmetic and market hours (09:15-15:30 IST).
- **Tests first:** `test_add_trading_days_skips_weekends_and_holidays`; `test_is_market_open_boundaries` (09:14 closed, 09:15 open, 15:30 open, 15:31 closed, Saturday closed); `test_trading_days_between`.
- **Acceptance:** trading days come from a supplied date index (the NIFTY series once the lake exists) plus a holiday list for future dates; all times are timezone-aware IST.
- **Verify:** `pytest tests/test_calendar.py`.
- **Depends on:** 0.2. **Files:** `core/calendar.py`, `tests/test_calendar.py`. **Size:** S

### - [x] Task 0.5: `core/state.py` SQLite store
One database in WAL mode with every table in TRD section 14 (no `size` column on `positions`) and one writer function per table.
- **Tests first:** `test_schema_matches_trd` (tables and columns); `test_wal_mode_enabled`; `test_concurrent_writers_no_corruption` (four threads, 500 writes each, all rows present); `test_system_status_values` (only RUNNING, SHUTDOWN, DOWNLOADING, MAINTENANCE accepted); `test_single_writer_per_table` (source scan: no SQL write statement outside `core/state.py`).
- **Acceptance:** readers never block on a writer; a write of an invalid status raises; the database path comes from config.
- **Verify:** `pytest tests/test_state.py`.
- **Depends on:** 0.2. **Files:** `core/state.py`, `tests/test_state.py`. **Size:** M

### - [x] Task 0.6: Phase tracker
`tracker/phase_status.json` written only by code, with the status rules from PRD section 7.
- **Tests first:** `test_tracker_initial_state` (six phases, all "Not started"); `test_cannot_complete_without_evidence`; `test_cannot_start_phase_before_previous_complete`; `test_reopen_blocks_later_phases`.
- **Acceptance:** a small CLI (`python -m tracker`) sets status and attaches evidence paths; hand-edits that break the rules are detected by a test.
- **Verify:** `pytest tests/test_tracker.py`.
- **Depends on:** 0.2. **Files:** `tracker/__init__.py`, `tracker/__main__.py`, `tracker/phase_status.json`, `tests/test_tracker.py`. **Size:** S

### Checkpoint 0A
- [x] `pytest -m "not network"` is green, including `test_env_clean_install`.
- [x] Importing `config` with one parameter removed fails loudly (shown by the test, not by hand).
- [x] Owner has read the reconciled PRD and TRD (owner go-ahead, 2026-11-13).

## Sub-phase 0B: Data lake

### - [x] Task 0.7: `data/build_universe.py`
Merge the NSE equity list and the BSE active list into `data/universe.csv`, one row per ISIN, `.NS` preferred, `.BO` for BSE-only names.
- **Tests first:** `test_one_row_per_isin`; `test_nse_suffix_preferred_when_dual_listed`; `test_bse_only_gets_bo_suffix`; `test_non_equity_series_excluded` (all on small fixture lists).
- **Acceptance:** the real build runs and writes `universe.csv` with the build date; the row count is recorded and the documents are updated to it (Open question 1).
- **Verify:** `pytest tests/test_build_universe.py`; run the build once and inspect the count.
- **Depends on:** 0.2. **Files:** `data/build_universe.py`, `tests/test_build_universe.py`, `tests/fixtures/`. **Size:** M

### - [x] Task 0.8: `data/downloader.py`
Batched Yahoo download (200 per batch, `auto_adjust=True`), retry on the other exchange suffix, one Parquet file per ticker, NIFTY 50 as benchmark. The Yahoo call is an injectable function.
- **Tests first:** `test_batches_of_200`; `test_failed_ticker_retried_on_other_suffix`; `test_writes_one_parquet_per_ticker_with_schema`; `test_resume_skips_completed_tickers`; `test_sets_downloading_status_then_restores`; `test_sync_report_counts` (all with the fake download function).
- **Acceptance:** `sync_universe_data(tickers, full)` returns a `SyncReport` (downloaded, retried, failed); an interrupted run can be restarted without re-downloading finished tickers; a failed ticker never leaves a partial file.
- **Verify:** `pytest tests/test_downloader.py`; one `network` test downloads three real tickers.
- **Depends on:** 0.5, 0.7. **Files:** `data/downloader.py`, `tests/test_downloader.py`. **Size:** M

### - [x] Task 0.9: `data/db.py` guarded read path
`get_ohlcv(ticker, start, end, asof)` is the only way to read prices.
- **Tests first:** `test_raises_when_end_after_asof` (`LookaheadError`); `test_returns_only_rows_up_to_end`; **`test_reload_no_network`** (a second call for the same ticker makes zero calls to the download function); `test_unknown_ticker_raises`; `test_only_db_reads_lake` (source scan: no `read_parquet` on the lake outside `data/db.py`).
- **Acceptance:** rows are sorted by date with no duplicates; quarantined tickers raise unless explicitly allowed.
- **Verify:** `pytest tests/test_db.py`.
- **Depends on:** 0.8. **Files:** `data/db.py`, `tests/test_db.py`. **Size:** S

### - [x] Task 0.10: `data/quality_checker.py`
Five checks per ticker, a quarantine table with reasons, and a saved report.
- **Tests first:** one test per check on a deliberately broken synthetic series: `test_flags_short_history`, `test_flags_nulls`, `test_flags_gap_over_7_days`, `test_flags_high_below_low`, `test_flags_move_over_50pct`; `test_clean_ticker_passes`; `test_quarantine_row_has_reason`; `test_report_is_deterministic`.
- **Acceptance:** `run_quality_gate()` returns a `QualityReport` and writes `reports/data_quality.txt` with the universe date and one line per quarantined ticker.
- **Verify:** `pytest tests/test_quality_checker.py`.
- **Depends on:** 0.5, 0.9. **Files:** `data/quality_checker.py`, `tests/test_quality_checker.py`. **Size:** M

### - [x] Task 0.11: Full download and quality run
Operational task: download the whole universe from 2011, run the quality gate, review the quarantine list.
- **Tests first:** `test_lake_covers_universe` (`slow`: every non-quarantined universe ticker has a readable Parquet file starting no later than its first available date); `test_nifty_benchmark_present`.
- **Acceptance:** `reports/data_quality.txt` saved; every failed or quarantined ticker has a reason; the owner has reviewed the list.
- **Verify:** `pytest -m "phase0 and slow"`; read the report.
- **Depends on:** 0.8, 0.9, 0.10. **Files:** `data/lake/` (not committed), `reports/data_quality.txt`. **Size:** S (long-running)

### - [x] Task 0.12: Flow diagram as text in TRD section 1
The TRD held only a placeholder for the flow picture, so "docs match code" could not be checked. Draw the seven lanes as a text diagram and test it (owner chose option B, 2026-11-13).
- **Tests first:** `test_trd_flow_diagram_names_every_module` (every module in `docs/FILE_GUIDE.md` appears in the diagram; a package counts by its folder).
- **Acceptance:** placeholder replaced; removing any module from the diagram fails the test.
- **Verify:** `pytest tests/test_docs.py`; delete one module name from the diagram and see the test fail.
- **Depends on:** 0.11. **Files:** `docs/TRD v2 ...md`, `tests/test_docs.py`, `tasks/todo.md`. **Size:** S

### - [x] Task 0.13: Close Gate 0
Tick the remaining Gate 0 and Checkpoint 0A items, mark Phase 0 Complete in the PRD section 7 table, and set the tracker through the CLI.
- **Acceptance:** every Gate 0 box ticked; `python -m tracker status` shows Phase 0 Complete with `reports/data_quality.txt` and the TRD as evidence; `test_committed_tracker_file_obeys_rules` passes.
- **Verify:** `pytest -m "not slow and not network"`; `python -m tracker status`.
- **Depends on:** 0.12 and the owner's go-ahead. **Files:** `tasks/todo.md`, `tracker/phase_status.json`, `docs/PRD v2 ...md`. **Size:** S

### GATE 0 — Foundation
- [x] **`test_env_clean_install`**, **`test_reload_no_network`**, **`test_config_validates`** pass.
- [x] `pytest` (everything, including `slow` and `network`) is green.
- [x] `reports/data_quality.txt` saved and reviewed; quarantined tickers listed with reasons (owner chose option B, D24, 2026-11-13).
- [x] `CLAUDE.md` and `config.py` exist.
- [x] PRD, TRD and flow diagram match the code as built (diagram is text in TRD section 1, Task 0.12).
- [x] Tracker shows Phase 0 Complete with evidence linked, set through the tracker CLI.

---

# PRD Phase 1 — Features, trade rule, funnel and harness

## Sub-phase 1A: Trade rule

### - [x] Task 1.1: Trade-rule fixtures and entry, stop, target
`TradeResult`, plus entry at the next open, risk as ATR(14)/entry clipped to 4-5%, stop and target.
- **Tests first:** `test_entry_is_next_day_open`; `test_risk_clipped_low` (ATR 2% gives 4%); `test_risk_clipped_high` (ATR 9% gives 5%); `test_risk_unclipped_inside_band`; `test_target_is_three_times_risk`; `test_no_next_day_is_open_and_not_entered` (renamed from `test_no_next_day_returns_no_trade`: with no next-day bar the trade is pending, outcome `open`, which Task 1.4's replay needs; `no_trade` means too little history for ATR).
- **Acceptance:** hand-built price paths for every case in TRD section 5.2 are added to `tests/conftest.py` for reuse by later tasks.
- **Verify:** `pytest tests/test_trade_rule.py`.
- **Depends on:** Gate 0. **Files:** `core/trade_rule.py`, `tests/test_trade_rule.py`, `tests/conftest.py`. **Size:** S

### - [x] Task 1.2: Exit logic
Target on the high, stop on the close with exit at the next open, same-day ordering, timeout at 60 trading days, and outcome `open` when data ends first.
- **Tests first:** `test_target_hit_exits_at_target`; `test_gap_above_target_exits_at_open`; `test_close_below_stop_exits_next_open`; `test_intraday_low_below_stop_but_close_above_does_not_exit`; `test_gap_down_after_stop_loses_more_than_1R`; `test_same_day_target_checked_before_stop`; `test_timeout_exits_next_open_after_60_days`; `test_data_ends_before_resolution_is_open`; `test_label_is_1_only_on_target`.
- **Acceptance:** `simulate_trade(ohlcv, signal_date)` matches the TRD signature; no minimum hold is enforced (Open question 3).
- **Verify:** `pytest tests/test_trade_rule.py`.
- **Depends on:** 1.1. **Files:** `core/trade_rule.py`, `tests/test_trade_rule.py`. **Size:** S

### - [x] Task 1.3: Costs and R-multiple
Cost on both sides, realised R and `days_held`.
- **Tests first:** `test_cost_sanity` (buy and sell at the same price loses exactly two costs); `test_winner_r_is_3_minus_costs`; `test_loser_r_is_minus_1_minus_costs`; `test_timeout_r_is_realised`; `test_days_held_counts_trading_days`.
- **Acceptance:** all cost figures come from `config.COST_PER_SIDE_PCT`.
- **Verify:** `pytest tests/test_trade_rule.py`.
- **Depends on:** 1.2. **Files:** `core/trade_rule.py`, `tests/test_trade_rule.py`. **Size:** S

### - [x] Task 1.4: Replay equivalence
Prove the rule gives the same answer whether it is run once on full data or day by day as the monitor will.
- **Tests first:** `test_replay_matches_full_run` (property test over 500 seeded synthetic paths: feeding data one day at a time ends in the same `TradeResult` as one call on the full series, and every earlier call returns `open`).
- **Acceptance:** a `replay_trade` helper exists for the monitor and for Task 1.22.
- **Verify:** `pytest tests/test_trade_rule.py`.
- **Depends on:** 1.3. **Files:** `core/trade_rule.py`, `tests/test_trade_rule.py`. **Size:** S

### Checkpoint 1A
- [x] `pytest -m "not network"` is green.
- [x] Every numbered rule in TRD section 5.2 has at least one named test.
- [x] `core/trade_rule.py` reads no data itself and imports only `config` and pandas/numpy.

## Sub-phase 1B: Features

### - [x] Task 1.5: Swings with confirmation dating
Swing highs and lows, dated at the bar where they are confirmed.
- **Tests first:** **`test_swing_confirmation_date`** (a swing at bar i with k confirmation bars first appears at bar i+k); `test_no_swing_in_monotonic_series`; `test_swing_truncation_invariance`.
- **Acceptance:** output has both `swing_bar` and `confirmed_at`; nothing downstream may use `swing_bar` as an availability date.
- **Verify:** `pytest tests/test_price_action.py`.
- **Depends on:** Gate 0. **Files:** `features/price_action.py`, `tests/test_price_action.py`. **Size:** S

### - [x] Task 1.6: Support and resistance zones
Zones built from confirmed swings only.
- **Tests first:** `test_zone_from_clustered_swings`; `test_zone_not_known_before_swings_confirmed`; `test_zone_touch_count`; `test_zone_truncation_invariance`.
- **Acceptance:** each zone has price bounds, kind, touch count and the date it became known.
- **Verify:** `pytest tests/test_price_action.py`.
- **Depends on:** 1.5. **Files:** `features/price_action.py`, `tests/test_price_action.py`. **Size:** S

### - [x] Task 1.7: Candlestick patterns and trend state
- **Tests first:** one hand-built fixture per pattern (`test_detects_hammer`, `test_detects_bullish_engulfing`, and so on for the chosen set); `test_no_pattern_on_doji_noise`; `test_trend_up_requires_higher_highs_and_higher_lows`; `test_trend_truncation_invariance`.
- **Acceptance:** the pattern list is fixed in `config.py`; trend state is one of up, down, sideways.
- **Verify:** `pytest tests/test_price_action.py`.
- **Depends on:** 1.5. **Files:** `features/price_action.py`, `tests/test_price_action.py`, `config.py`. **Size:** M

### - [x] Task 1.8: SMC features, part 1 — fair value gaps and order blocks
- **Tests first:** `test_fvg_detected_on_three_bar_gap`; `test_fvg_marked_filled_when_price_returns`; `test_order_block_is_last_opposite_candle_before_impulse`; `test_fvg_and_ob_dated_at_confirmation`; truncation-invariance test.
- **Verify:** `pytest tests/test_smc_features.py`.
- **Depends on:** 1.5. **Files:** `features/smc_features.py`, `tests/test_smc_features.py`. **Size:** S

### - [x] Task 1.9: SMC features, part 2 — sweeps, BOS/CHoCH, premium/discount
- **Tests first:** `test_liquidity_sweep_wick_beyond_swing_then_close_back`; `test_bos_on_close_beyond_confirmed_swing`; `test_choch_on_first_break_against_trend`; `test_premium_discount_position_in_range`; truncation-invariance test.
- **Acceptance:** an `smc_status(ticker, date)` helper returns confirm, neutral or conflict for an existing event and has no function that produces events.
- **Verify:** `pytest tests/test_smc_features.py`.
- **Depends on:** 1.8. **Files:** `features/smc_features.py`, `tests/test_smc_features.py`. **Size:** S

### - [x] Task 1.10: Indicator vector and GARCH volatility feature
About 60 indicators, plus a 20-day GARCH(1,1) volatility forecast supplied by `models/volatility.py` and passed in as a function.
- **Tests first:** `test_rsi_matches_reference_values`, `test_atr_matches_reference_values`, `test_macd_matches_reference_values` (hand-checked numbers); `test_feature_columns_fixed_and_ordered`; `test_garch_feature_uses_trailing_window_only`; `test_features_package_does_not_import_arch`; `test_indicator_truncation_invariance`.
- **Acceptance:** the feature column list is frozen in `config.py`; warm-up rows are NaN, never forward-filled from the future.
- **Verify:** `pytest tests/test_ml_features.py tests/test_volatility.py`.
- **Depends on:** Gate 0. **Files:** `features/ml_features.py`, `models/volatility.py`, `tests/test_ml_features.py`, `tests/test_volatility.py`, `config.py`. **Size:** M

### - [x] Task 1.11: Universal truncation-invariance suite
One parametrised test that runs every public feature function through the lookahead check on 20 real tickers.
- **Tests first:** `test_all_features_truncation_invariant` (`slow`: for sampled dates t, features computed from data ending at t equal features at t from the full series); `test_every_public_feature_function_is_registered` (a new feature cannot be added without joining the suite).
- **Verify:** `pytest -m "phase1 and slow" tests/test_feature_invariance.py`.
- **Depends on:** 1.5-1.10. **Files:** `tests/test_feature_invariance.py`, `features/__init__.py`. **Size:** S

### Checkpoint 1B
- [x] `pytest -m "not network"` is green, including the invariance suite on real data (358 passed, 2026-11-13).
- [x] No module in `features/` imports `xgboost`, `torch`, `statsforecast` or `arch`.
- [x] Feature column list is frozen in config and recorded in the TRD.

## Sub-phase 1C: Funnel and event table

### - [x] Task 1.12: Funnel stages 1 and 2
Liquidity and trend filters, computed for any historical date.
- **Tests first:** boundary tests just above and below each threshold (`test_stage1_traded_value_boundary`, `test_stage1_volume_boundary`, `test_stage1_price_boundary`); `test_stage2_requires_close_above_sma200`; `test_stage2_requires_sma50_above_sma200`; `test_stage2_requires_hh_hl`; `test_funnel_point_in_time`.
- **Acceptance:** each stage returns pass or fail plus the reason; thresholds come from config.
- **Verify:** `pytest tests/test_funnel.py`.
- **Depends on:** 1.7. **Files:** `features/funnel.py`, `tests/test_funnel.py`. **Size:** S

### - [x] Task 1.13: Funnel stages 3 and 4
Relative strength against NIFTY 50, and the volume and RSI rules.
- **Tests first:** `test_stage3_six_month_return_vs_nifty_boundary`; `test_stage4_rising_volume_passes`; `test_stage4_breakout_on_high_volume_passes`; `test_stage4_heavy_selling_fails`; `test_stage4_rsi_band_boundaries` (19.9 fails, 20 passes, 80 passes, 80.1 fails); `test_stage_counts_reported`.
- **Acceptance:** `run_funnel(asof)` returns survivors and the count rejected at each stage; "rising volume" and "heavy selling" have exact definitions in config and the TRD.
- **Verify:** `pytest tests/test_funnel.py`.
- **Depends on:** 1.12, 1.10. **Files:** `features/funnel.py`, `tests/test_funnel.py`, `config.py`. **Size:** M

### - [x] Task 1.14: `features/events.py` event table
One row per funnel-pass ticker-date with a price-action trigger, its features, regime and label from the trade rule.
- **Tests first:** `test_event_requires_funnel_pass_and_trigger`; `test_cooloff_blocks_events_within_10_trading_days`; `test_label_comes_from_simulate_trade` (row values equal a direct call); `test_unresolved_events_excluded_from_labelled_table`; `test_regime_assigned_by_signal_date`; `test_content_hash_stable_and_sensitive`; `test_quarantined_tickers_excluded`.
- **Acceptance:** columns match TRD section 14; the table is saved as Parquet with its hash; the trigger definition (confirmed support bounce in an uptrend) is exact and documented.
- **Verify:** `pytest tests/test_events.py`; build the table for 50 tickers and inspect the row counts per year.
- **Depends on:** 1.4, 1.11, 1.13. **Files:** `features/events.py`, `tests/test_events.py`. **Size:** M

### Checkpoint 1C
- [x] `pytest -m "not network"` is green (426 passed, 2026-11-13).
- [x] A 50-ticker event table builds twice with the same hash (50 seeded tickers, 205 events, hash 278b1610730c04d4, 2026-11-13).
- [x] Event counts per year look plausible to the owner (no year empty, no year dominating). Owner, 2026-11-14, on the full table (11,975 events).

## Sub-phase 1D: Harness and baseline

### - [x] Task 1.15: Purged walk-forward splitter
Four expanding folds and the locked holdout from TRD section 8.1.
- **Tests first:** **`test_purge`** (no training row's 60-day label window reaches the test start); `test_folds_match_trd_table`; `test_validation_slice_is_last_20pct_by_date`; `test_train_always_before_test`; `test_holdout_not_returned_by_default`; **`test_no_random_split`** (source scan: no `shuffle=True`, `train_test_split`, `KFold` or random sampling of rows into train and test anywhere in the repo).
- **Verify:** `pytest tests/test_harness_split.py`.
- **Depends on:** 1.14. **Files:** `research/harness.py`, `tests/test_harness_split.py`. **Size:** S

### - [x] Task 1.16: `models/base.py` and the simulation loop with the as-of guard
The `SetupModel` protocol, and `run_backtest` stepping through dates with `asof` set on the reader.
- **Tests first:** **`test_lookahead_injection`** (a model or feature that reads one day past the simulated date makes the run raise `LookaheadError`); `test_fit_receives_only_training_events`; `test_predict_called_once_per_test_event`; `test_outcomes_equal_simulate_trade`; `test_threshold_chosen_on_validation_slice_only`.
- **Acceptance:** `run_backtest(model, events, folds)` matches the TRD signature and contains no branch on model name or type.
- **Verify:** `pytest tests/test_harness_sim.py`.
- **Depends on:** 1.15. **Files:** `models/base.py`, `research/harness.py`, `tests/test_harness_sim.py`. **Size:** M

### - [x] Task 1.17: Metrics and month-block bootstrap
Trade count, win rate, expectancy in R, mean ROI%, median days held, 95% interval, overall and per regime.
- **Tests first:** `test_expectancy_on_known_trades`; `test_win_rate_counts_timeouts_by_realised_r_not_as_wins`; `test_bootstrap_resamples_whole_months`; `test_bootstrap_deterministic_with_seed`; `test_interval_contains_point_estimate`; `test_per_regime_tables_sum_to_overall`.
- **Verify:** `pytest tests/test_harness_metrics.py`.
- **Depends on:** 1.16. **Files:** `research/harness.py`, `tests/test_harness_metrics.py`. **Size:** S

### - [x] Task 1.18: Equity curve and drawdown
The separate curve at 1% risk per trade with at most 10 open positions, used for drawdown only.
- **Tests first:** `test_max_10_open_positions`; `test_drawdown_on_known_sequence`; `test_skipped_trades_do_not_affect_per_trade_stats`.
- **Verify:** `pytest tests/test_harness_metrics.py`.
- **Depends on:** 1.17. **Files:** `research/harness.py`, `tests/test_harness_metrics.py`. **Size:** S

### - [x] Task 1.19: `research/report.py`
Deterministic Markdown reports from a `PerformanceReport`.
- **Tests first:** **`test_determinism`** (two runs on the same inputs give byte-identical report files); `test_report_prints_survivorship_note`; `test_report_prints_event_and_config_hashes`; `test_report_states_2011_13_is_training_only`; `test_report_states_stage5_not_in_backtest`.
- **Verify:** `pytest tests/test_report.py`.
- **Depends on:** 1.17. **Files:** `research/report.py`, `tests/test_report.py`. **Size:** S

### - [x] Task 1.20: Rule baseline contender and baseline report
The floor model, run through the harness on the full Phase 1 event table.
- **Tests first:** `test_baseline_fires_only_on_support_bounce_in_uptrend`; `test_baseline_probability_is_training_hit_rate`; `test_baseline_uses_no_test_period_data`; `test_baseline_save_load_roundtrip`.
- **Acceptance:** `reports/baseline.md` saved with one table per regime; the result is read by the owner before any other model is built.
- **Verify:** `pytest tests/test_rule_baseline.py`; open `reports/baseline.md`.
- **Depends on:** 1.19. **Files:** `models/contenders/rule_baseline.py`, `tests/test_rule_baseline.py`, `reports/baseline.md`. **Size:** M

### - [x] Task 1.21: Chart renderer and visual check
Lightweight Charts component drawing candles, swings, zones, patterns and entry, stop, target lines.
- **Tests first:** `test_chart_payload_has_candles_markers_zones_lines` (the JSON handed to the component); `test_markers_use_confirmation_dates`; `test_chart_library_is_self_hosted` (no CDN URL in the component).
- **Acceptance:** screenshots for 5-10 stocks saved under `reports/charts/`; the owner has checked detections by eye and noted any that look wrong.
- **Verify:** `pytest tests/test_chart.py`; open the screenshots.
- **Depends on:** 1.9. **Files:** `charts/component.py`, `charts/frontend/`, `tests/test_chart.py`, `reports/charts/`. **Size:** M

### - [x] Task 1.22: Three-way trade-rule agreement
- **Tests first:** **`test_trade_rule_agreement`** (`slow`: for 100 events sampled with a fixed seed from the real event table, the stored label, the harness outcome and a day-by-day monitor replay give the same exit date, exit price and R).
- **Verify:** `pytest -m "phase1 and gate" tests/test_trade_rule_agreement.py`.
- **Depends on:** 1.20. **Files:** `tests/test_trade_rule_agreement.py`. **Size:** S

### - [x] Task 1.23: Independent harness review
A separate review pass over `core/trade_rule.py`, `data/db.py`, `features/events.py` and `research/harness.py`, looking only for lookahead, leakage and off-by-one errors.
- **Tests first:** each finding becomes a failing test before it is fixed.
- **Acceptance:** `reports/harness_review.md` lists what was checked, what was found and the test added for each finding; the harness is then frozen.
- **Verify:** `pytest`; read the review.
- **Depends on:** 1.22. **Files:** `reports/harness_review.md`, tests as needed. **Size:** S

### GATE 1 — Features, trade rule, funnel and harness
- [x] **`test_lookahead_injection`**, **`test_determinism`**, **`test_purge`**, **`test_trade_rule_agreement`**, **`test_swing_confirmation_date`** pass (`pytest -m "phase1 and gate"`: 22 passed, 2026-11-14).
- [x] Cost-sanity and no-random-split tests pass.
- [x] `pytest` (everything) is green (547 passed, 2026-11-14).
- [x] `reports/baseline.md` saved, per regime (event table d11b253fc7823325, 7,633 test trades).
- [x] Chart screenshots saved (8 in `reports/charts/`); detections checked by eye on 5-10 stocks (owner, 2026-11-14: all 8 OK).
- [x] `reports/harness_review.md` written (finding 3 open for the owner).
- [x] PRD, TRD and flow diagram match the code as built.
- [x] Tracker shows Phase 1 Complete with evidence linked.

---

# PRD Phase 2 — Model bake-off (milestone M1)

## Sub-phase 2A: Model slot and bake-off runner

### - [x] Task 2.1: Model registry
Save and load models by name and version; `champion.json` with the fields in TRD section 14.
- **Tests first:** `test_registry_save_load_roundtrip`; `test_champion_json_schema`; `test_load_champion_returns_setup_model`; `test_missing_champion_raises_clear_error`; **`test_no_model_imports_outside_models`** (source scan for `xgboost`, `torch`, `statsforecast`, `arch`).
- **Verify:** `pytest tests/test_registry.py tests/test_import_rules.py`.
- **Depends on:** Gate 1. **Files:** `models/registry/__init__.py`, `tests/test_registry.py`, `tests/test_import_rules.py`. **Size:** S

### - [x] Task 2.2: Full event table from 2011
Operational task: build the complete event table with features, GARCH feature and labels.
- **Tests first:** `test_full_event_table_schema` (`slow`); `test_no_event_after_last_resolvable_date`; `test_event_hash_recorded_in_run_log`.
- **Acceptance:** `events.parquet` saved with its hash; event counts per fold written to `reports/event_counts.md`; if any fold has too few events for a stable estimate, stop and raise it with the owner.
- **Verify:** `pytest -m "phase2 and slow" tests/test_events_full.py`.
- **Depends on:** 2.1. **Files:** `events.parquet` (not committed), `reports/event_counts.md`, `tests/test_events_full.py`. **Size:** S (long-running)

### - [x] Task 2.3: `research/bakeoff.py` runner
Runs a list of contenders through `run_backtest` on the same folds and the same sampled events, and writes `reports/bakeoff_results.parquet`.
- **Tests first:** **`test_same_events_all_models`** (every model has exactly the same `event_id` set per fold); `test_sample_capped_at_5000_stratified_by_month_fixed_seed`; `test_results_parquet_schema`; `test_no_model_specific_branches` (source scan: `bakeoff.py` and `harness.py` contain no contender name); `test_runner_works_with_rule_baseline_end_to_end`.
- **Verify:** `pytest tests/test_bakeoff.py`.
- **Depends on:** 2.1. **Files:** `research/bakeoff.py`, `tests/test_bakeoff.py`. **Size:** M

### - [x] Task 2.4: Equal tuning budget and contender contract tests
A shared tuner (50 Optuna trials or 2 hours, whichever ends first, tuning on the validation slice only) and one parametrised contract suite every contender must pass.
- **Tests first:** `test_tuner_stops_at_trial_limit`; `test_tuner_stops_at_time_limit`; `test_tuner_never_sees_test_events`; and the contract suite `tests/test_contender_contract.py`, parametrised over all registered contenders: `predict_proba` returns one value per event in [0, 1]; save then load gives identical predictions; a fixed seed gives identical predictions; `fit` reads no data after `asof`; the class exposes `name`.
- **Acceptance:** the rule baseline passes the contract suite; adding a contender to the registry list automatically adds it to the suite.
- **Verify:** `pytest tests/test_tuning.py tests/test_contender_contract.py`.
- **Depends on:** 2.3. **Files:** `research/tuning.py`, `tests/test_tuning.py`, `tests/test_contender_contract.py`. **Size:** M

### Checkpoint 2A
- [x] `pytest -m "not network"` is green (644 passed, 2026-11-14).
- [x] The rule baseline runs through `bakeoff.py` on all four folds and reproduces `reports/baseline.md` (`test_bakeoff_reproduces_baseline_report`).
- [x] Mentor has confirmed the contender list and the common task (the two remaining PRD open decisions). If either changes, stop and re-plan 2B. Confirmed unchanged, D33.

## Sub-phase 2B: Contenders

Each contender must pass the contract suite from Task 2.4 in addition to its own tests.

### - [x] Task 2.5: XGBoost contender
- **Tests first:** `test_xgb_learns_separable_synthetic_events` (beats 0.9 AUC on a planted signal); `test_xgb_uses_only_frozen_feature_columns`; `test_xgb_search_space_matches_trd`; `test_xgb_with_and_without_garch_feature_flag` (for the ablation).
- **Verify:** `pytest tests/test_xgb.py tests/test_contender_contract.py`.
- **Depends on:** 2.4. **Files:** `models/contenders/xgb.py`, `tests/test_xgb.py`. **Size:** S

### - [x] Task 2.6: Path simulator and GARCH contender
A shared simulator (2,000 paths, 60 days, both barriers checked on closes) and the zero-drift GARCH(1,1) benchmark.
- **Tests first:** `test_simulator_zero_drift_zero_vol_never_hits`; `test_simulator_strong_drift_almost_always_hits_target`; `test_simulator_matches_closed_form_within_tolerance` (driftless random walk with symmetric barriers); `test_simulator_deterministic_with_seed`; `test_garch_uses_trailing_500_returns_ending_at_signal_date`; `test_garch_distribution_option_normal_or_student_t`.
- **Verify:** `pytest tests/test_path_sim.py tests/test_garch.py tests/test_contender_contract.py`.
- **Depends on:** 2.4, 1.10. **Files:** `models/path_sim.py`, `models/contenders/garch.py`, `tests/test_path_sim.py`, `tests/test_garch.py`. **Size:** M

### - [x] Task 2.7: ARIMA contender
AutoARIMA mean on trailing 500 log returns, GARCH variance, shared simulator.
- **Tests first:** `test_arima_recovers_positive_drift_on_synthetic_series`; `test_arima_uses_garch_variance`; `test_arima_reads_nothing_after_signal_date`; `test_arima_short_history_returns_fallback_probability`.
- **Verify:** `pytest tests/test_arima.py tests/test_contender_contract.py`.
- **Depends on:** 2.6. **Files:** `models/contenders/arima.py`, `tests/test_arima.py`. **Size:** S

### - [x] Task 2.8: ETS contender
AutoETS on trailing 500 days of log price, own error variance, shared simulator.
- **Tests first:** `test_ets_trend_series_gives_higher_probability_than_flat`; `test_ets_model_form_additive_or_damped`; `test_ets_reads_nothing_after_signal_date`; `test_ets_short_history_returns_fallback_probability`.
- **Verify:** `pytest tests/test_ets.py tests/test_contender_contract.py`.
- **Depends on:** 2.6. **Files:** `models/contenders/ets.py`, `tests/test_ets.py`. **Size:** S

### - [x] Task 2.9: LSTM contender
One global model on the last 60 days of about 20 normalised features per event, three seeds averaged.
- **Tests first:** `test_sequence_window_ends_at_signal_date`; `test_normalisation_fitted_on_training_events_only`; `test_lstm_learns_planted_sequence_signal`; `test_three_seeds_averaged`; `test_lstm_search_space_matches_trd`; `test_lstm_cpu_deterministic`.
- **Verify:** `pytest tests/test_lstm.py tests/test_contender_contract.py`.
- **Depends on:** 2.4. **Files:** `models/contenders/lstm.py`, `tests/test_lstm.py`. **Size:** M

### Checkpoint 2B
- [x] `pytest -m "not network"` is green; all six contenders pass the contract suite (763 passed, 2026-11-14).
- [x] `test_no_model_imports_outside_models` and `test_no_model_specific_branches` still pass.
- [x] Each contender completes fold 1 on a 500-event sample; fit and scoring times are recorded to size the full run (`reports/bakeoff_timing.md`, `python -m research.bakeoff timing`).

## Sub-phase 2C: Evaluation and champion

### - [x] Task 2.10: Native metrics and GARCH ablation
Forecast MAE against a random walk (1-day and 20-day) for ARIMA and ETS, QLIKE for GARCH, and XGBoost with and without the GARCH feature.
- **Tests first:** `test_mae_vs_random_walk_on_known_series`; `test_qlike_on_known_series`; `test_native_metrics_use_out_of_sample_forecasts_only`; `test_ablation_runs_on_same_event_ids`.
- **Verify:** `pytest tests/test_native_metrics.py`.
- **Depends on:** Checkpoint 2B. **Files:** `research/native_metrics.py`, `tests/test_native_metrics.py`. **Size:** S

### - [x] Task 2.11: Selection rule
The PRD section 4 rule as a pure function, written and tested before any real results exist.
- **Tests first:** `test_challenger_wins_when_all_three_conditions_hold`; `test_fails_when_interval_includes_zero`; `test_fails_when_worse_in_two_regimes`; `test_fails_when_advantage_absent_on_holdout`; `test_tie_goes_to_simpler_faster_model`; `test_reports_nothing_beats_baseline_as_valid_finding`.
- **Acceptance:** the function is committed before Task 2.12 runs; the commit hash is cited in the bake-off report.
- **Verify:** `pytest tests/test_selection_rule.py`.
- **Depends on:** 2.3. **Files:** `research/selection.py`, `tests/test_selection_rule.py`. **Size:** S

### - [x] Task 2.12: Fold runs
Operational task: tune and evaluate all contenders on folds 1-4.
- **Tests first:** `test_results_cover_all_models_and_folds` (`slow`, reads the results Parquet); `test_tuning_log_shows_equal_budget`; `test_results_carry_event_config_harness_hashes`.
- **Acceptance:** `reports/bakeoff_results.parquet` saved; all tuning is frozen and the frozen parameters are written to the registry before the holdout is touched.
- **Verify:** `pytest -m "phase2 and slow" tests/test_bakeoff_results.py`.
- **Depends on:** 2.10, 2.11, 2.2. **Files:** `reports/bakeoff_results.parquet`, `reports/tuning_log.md`, `tests/test_bakeoff_results.py`. **Size:** S (long-running)

### - [x] Task 2.13: Holdout, scored once
A lock that allows exactly one holdout run and logs it.
- **Tests first:** `test_holdout_refused_before_tuning_frozen`; `test_holdout_run_writes_log_row`; `test_second_holdout_run_refused_without_decision_id`; `test_holdout_events_never_reach_fit_or_tuner`.
- **Acceptance:** the holdout is run once on the real data; `reports/holdout_run_log.md` shows one run with timestamp, hashes and the frozen parameter set.
- **Verify:** `pytest tests/test_holdout_lock.py`; read the run log.
- **Depends on:** 2.12. **Files:** `research/holdout.py`, `tests/test_holdout_lock.py`, `reports/holdout_run_log.md`. **Size:** S

### - [x] Task 2.14: Bake-off report and champion
Build `reports/bakeoff.md` in the TRD section 9.4 layout, apply the selection rule, refit the winner on 2011-2024 and record it.
- **Tests first:** `test_bakeoff_report_has_all_eight_sections`; `test_report_rebuilds_from_parquet_without_refitting`; `test_report_notes_close_only_barriers_for_classical_models`; `test_report_recommendation_equals_selection_rule_output`; `test_bakeoff_report_deterministic`.
- **Acceptance:** mentor has reviewed the report; the champion is in the PRD decision log; the refitted model is saved in the registry (the calibration and threshold fields of `champion.json` are completed in Phase 3).
- **Verify:** `pytest tests/test_bakeoff_report.py`; read `reports/bakeoff.md`.
- **Depends on:** 2.13. **Files:** `research/report.py`, `tests/test_bakeoff_report.py`, `reports/bakeoff.md`, `docs/PRD v2 ...md`. **Size:** M

### GATE 2 — Model bake-off (M1)
- [x] **`test_no_model_imports_outside_models`**, **`test_no_random_split`**, **`test_same_events_all_models`** pass.
- [x] Every contender ran through the same harness call (`test_no_model_specific_branches` passes).
- [x] `pytest` (everything) is green; all Phase 0 and Phase 1 gate tests still pass.
- [x] Holdout scored exactly once; `reports/holdout_run_log.md` shows it.
- [x] `reports/bakeoff.md` saved with per-regime tables, intervals and runtimes.
- [x] Champion recorded in the decision log after mentor review (D46).
- [x] PRD, TRD and flow diagram match the code as built.
- [x] Tracker shows Phase 2 Complete with evidence linked.

---

# PRD Phase 3 — Decision engine and scanner

## Sub-phase 3A: Champion artefacts

### - [x] Task 3.1: Probability calibration
Isotonic map fitted on the champion's out-of-sample walk-forward predictions, saved beside the model.
- **Tests first:** `test_calibration_fitted_on_oos_predictions_only`; `test_calibrated_output_monotonic_and_in_unit_interval`; `test_calibration_save_load_roundtrip`; `test_bucket_report_flags_bucket_off_by_more_than_5_points`; `test_calibration_recovers_known_distortion` (synthetic).
- **Acceptance:** `reports/calibration.png` and a bucket table saved; every bucket with enough trades is within 5 points of its realised rate, or the gap is written up.
- **Verify:** `pytest tests/test_calibration.py`; open the plot.
- **Depends on:** Gate 2. **Files:** `models/calibration.py`, `tests/test_calibration.py`, `reports/calibration.png`. **Size:** S

### - [x] Task 3.2: SMC/ICT confirmation delta
Measure the out-of-sample hit-rate difference of confirm and conflict against neutral, cap it at 0.05, and set it to 0 when its interval includes zero.
- **Tests first:** `test_delta_capped_at_0_05`; `test_delta_zero_when_interval_includes_zero`; `test_delta_measured_on_oos_events_only`; `test_status_only_computed_for_existing_events`.
- **Acceptance:** the deltas and their intervals are saved to the registry and to `reports/smc_delta.md`; the report says whether SMC is scored or display-only.
- **Verify:** `pytest tests/test_smc_delta.py`.
- **Depends on:** 3.1. **Files:** `decision/smc_confirm.py`, `tests/test_smc_delta.py`, `reports/smc_delta.md`. **Size:** S

### - [x] Task 3.3: Analogs, quadrant medians and the complete `champion.json`
Predicted ROI% and expected days from the 200 nearest out-of-sample events; the two historical medians; the threshold.
- **Tests first:** `test_analogs_use_200_nearest_by_p_cal_and_setup_type`; `test_predicted_roi_is_mean_realised_return`; `test_expected_days_is_median_among_winners`; `test_analogs_exclude_events_after_asof`; `test_quadrant_labels_at_median_boundaries`; `test_champion_json_complete`.
- **Verify:** `pytest tests/test_analogs.py tests/test_registry.py`.
- **Depends on:** 3.1. **Files:** `decision/analogs.py`, `models/registry/champion.json`, `tests/test_analogs.py`. **Size:** M

### Checkpoint 3A
- [x] `pytest -m "not network"` is green (855 passed).
- [x] `champion.json` loads and scores a fixture event end to end: raw score, calibrated score, adjusted score, analogs, quadrant.
- [ ] `reports/calibration.png` reviewed by the owner.

## Sub-phase 3B: Scanner

### - [x] Task 3.4: Decision gate
A pure function applying the four gate conditions.
- **Tests first:** **`test_gate_boundaries`** (just below and just above each of: `p_adj` at threshold, RR at 3, risk at 5%, target at 12% above entry; equality passes where the TRD says "at least" or "at most").
- **Verify:** `pytest tests/test_gate.py`.
- **Depends on:** 3.3. **Files:** `decision/gate.py`, `tests/test_gate.py`. **Size:** S

### - [x] Task 3.5: Fundamentals snapshots and Stage 5 vetoes
Fetch and store yfinance fundamentals with their fetch time; apply the debt-to-equity and P/E vetoes with the financial-sector exemption; expose the event-veto hook that reads `news_events`.
- **Tests first:** `test_de_veto_boundary_at_200`; `test_pe_veto_boundary_at_150`; `test_banks_nbfcs_insurers_exempt_from_de_veto`; `test_missing_fundamentals_does_not_veto_and_is_flagged`; `test_snapshot_stored_with_as_of`; `test_event_veto_rejects_confirmed_high_event_within_72h`; `test_event_veto_ignores_developing_or_older_events`; `test_fundamentals_never_imported_by_features_models_research` (source scan).
- **Acceptance:** the fetch function is injectable; quality figures are returned for display and never scored.
- **Verify:** `pytest tests/test_stage5.py`.
- **Depends on:** 3.4. **Files:** `decision/vetoes.py`, `data/fundamentals.py`, `tests/test_stage5.py`. **Size:** M

### - [x] Task 3.6: `scan()` orchestration
Stages 1-6, gate, rank, cap, watchlist rule, Wait, and persistence to `scans` and `candidates`.
- **Tests first:** **`test_cap_five`** (eight passers give five Immediate, ranked by `p_adj`); **`test_wait`** (no passers gives `wait=True` with rejection counts per stage); **`test_smc_cannot_originate`** (SMC status confirm on a ticker with no event returns nothing); `test_watchlist_when_more_than_2pct_above_trigger`; `test_candidate_has_every_field` (all fields in TRD section 10); `test_vetoes_run_before_model_scoring`; `test_scanner_does_not_import_model_libraries`.
- **Acceptance:** `scan(asof)` returns a `ScanResult` matching the TRD; it loads the model only through the registry.
- **Verify:** `pytest tests/test_scanner.py`.
- **Depends on:** 3.5, 3.2. **Files:** `decision/scanner.py`, `tests/test_scanner.py`. **Size:** M

### - [x] Task 3.7: Scan guard and cache
- **Tests first:** `test_second_concurrent_scan_refused`; `test_same_date_and_model_version_served_from_cache`; `test_new_model_version_recomputes`; `test_crashed_scan_releases_guard`.
- **Verify:** `pytest tests/test_scanner.py`.
- **Depends on:** 3.6. **Files:** `decision/scanner.py`, `tests/test_scanner.py`. **Size:** S

### - [x] Task 3.8: Full-universe scan and historical replay
Operational task: time a real scan and replay scans on past dates.
- **Tests first:** `test_historical_scans_never_exceed_five` (`slow`: scans on 50 past dates, each returns at most five Immediate candidates or Wait); `test_scan_at_past_date_reads_nothing_after_it`.
- **Acceptance:** `reports/scan_timing.md` records the full-universe scan time and the time per stage.
- **Verify:** `pytest -m "phase3 and slow"`; read the timing report.
- **Depends on:** 3.7. **Files:** `tests/test_scanner_replay.py`, `reports/scan_timing.md`. **Size:** S

### GATE 3 — Decision engine and scanner
- [x] **`test_gate_boundaries`**, **`test_cap_five`**, **`test_wait`**, **`test_smc_cannot_originate`** pass.
- [x] `pytest` (everything) is green; all earlier gate tests still pass.
- [ ] `reports/calibration.png` saved; each bucket within 5 points of its realised rate. **Deferred to final training (D56):** plot saved; one forward-check bucket is 8.2 points off on the interim champion.
- [x] `reports/scan_timing.md` saved.
- [x] PRD, TRD and flow diagram match the code as built.
- [x] Tracker shows Phase 3 Complete with evidence linked.

---

# PRD Phase 4 — Event risk and live overlays

## Sub-phase 4A: News pipeline

### - [x] Task 4.1: Labelled news set and evaluation runner
Collect at least 45 real news events labelled for category, expected verification state and severity, before any classifier code exists. Done (D57): 52 events, labelled by Claude at the owner's request under fixed rules written first (TRD 11.1), frozen by `LABELLED_SET_HASH`.
- **Tests first:** `test_labelled_set_schema`; `test_labelled_set_has_at_least_45_events`; `test_every_category_has_at_least_3_examples`; `test_eval_runner_scores_a_dummy_classifier_correctly`.
- **Acceptance:** the set is committed and then frozen; the category list (seven plus "other", Open question 4) is in `config.py`; `python -m agents.news_eval` produces accuracy tables for any classifier and verifier.
- **Verify:** `pytest tests/test_news_eval.py`.
- **Depends on:** Gate 3. **Files:** `tests/fixtures/news_labelled.jsonl`, `agents/news_eval.py`, `tests/test_news_eval.py`, `config.py`. **Size:** M

### - [x] Task 4.2: Ingestion and de-duplication
Fetch from tiered sources (injectable), link items to held and watched tickers only, cluster near-identical stories. Done (D58): NSE, Economic Times, Business Standard and Mint feeds in `config.NEWS_FEEDS`; credited outlets count instead of their carriers; headline-overlap clusters per ticker.
- **Tests first:** `test_source_tier_assigned_from_config`; `test_entity_linking_limited_to_holdings_and_watchlist`; `test_near_duplicate_stories_cluster`; `test_corroboration_counts_independent_outlets_only`; `test_feed_failure_does_not_stop_other_feeds`.
- **Verify:** `pytest tests/test_news_ingest.py`.
- **Depends on:** 4.1. **Files:** `agents/news_agent.py`, `tests/test_news_ingest.py`, `config.py`. **Size:** M

### - [x] Task 4.3: `source_verifier.py`
Done (D59): the D57 trust rules with the counts in config; an official denial lowers the state one level and logs the reversal; agrees with all 52 labelled states.
- **Tests first:** `test_official_source_alone_is_confirmed`; `test_two_independent_tier1_is_confirmed`; `test_one_tier1_is_developing`; `test_tier2_with_corroboration_is_developing`; `test_social_only_is_unconfirmed`; `test_official_denial_downgrades_and_logs_reversal`.
- **Verify:** `pytest tests/test_source_verifier.py`.
- **Depends on:** 4.2. **Files:** `agents/source_verifier.py`, `tests/test_source_verifier.py`. **Size:** S

### - [x] Task 4.4: `event_classifier.py`
Done (D60): keyword rules; first and only scoring run 86.5% category (45 of 52), 69.2% severity (36 of 52); below the 93% target, next step for the owner. Owner chose the Qwen2.5 fallback (D61): rules plus Ollama for the 10 unsure stories give 92.3% category (48 of 52), 71.2% severity (37 of 52), one story short of 93%; written up in Task 4.9. Owner switched to Qwen3.5 9B as the only local model (D62): 90.4% category (47 of 52), 75.0% severity (39 of 52); new floor. D64: that 39 came from a warm model; from a cold start every run gives 47 and 38 of 52, the floor now, on Ollama 0.40.16.
Rules first; local Qwen2.5 zero-shot fallback only if the rules miss the target on the labelled set (Open question 6).
- **Tests first:** one test per category on a clear example; `test_unrelated_headline_is_other`; `test_classifier_deterministic`; `test_severity_levels_assigned`; `test_classifier_has_no_text_from_the_labelled_set` (no company name, ticker, id or headline phrase from the set appears in the classifier's code, D57).
- **Acceptance:** accuracy on the labelled set is measured with the Task 4.1 runner and recorded; the labelled set itself is not edited to raise the score.
- **Verify:** `pytest tests/test_event_classifier.py`; `python -m agents.news_eval`.
- **Depends on:** 4.1. **Files:** `agents/event_classifier.py`, `tests/test_event_classifier.py`. **Size:** M

### - [x] Task 4.5: `impact_assessor.py`
Direction, magnitude band, confidence and supporting analogs for events that are Developing or better. Done (D63): analogs from the labelled set (owner's choice) plus stored events, same category and severity (widened to category under 3); move against the Nifty over 5 trading days through the guarded reader; labels only; 44 of 49 usable labelled events have prices.
- **Tests first:** `test_unconfirmed_event_gets_no_estimate`; `test_estimate_is_a_band_never_a_single_figure`; `test_estimate_lists_its_analogs`; `test_analog_returns_read_through_guarded_reader`; `test_no_analogs_gives_low_confidence`.
- **Verify:** `pytest tests/test_impact_assessor.py`.
- **Depends on:** 4.3, 4.4. **Files:** `agents/impact_assessor.py`, `tests/test_impact_assessor.py`. **Size:** S

### - [x] Task 4.6: News pipeline, alerts and guardrails
One cycle: ingest, classify, verify, assess, write `news_events`; rate limits; acknowledgement. Done (D65): stories keep their id through their links; official denials applied; alerts for Developing or Confirmed rated medium or worse, at most 3 per ticker and 10 in all per 24 hours, the rest held back; new `alerted_at` column; first live cycle 21 stories, 3 alerts, no errors.
- **Tests first:** **`test_news_no_position_write`** (the four news modules neither import nor call any `positions` writer; a run of the pipeline leaves the `positions` table byte-identical); `test_alert_record_has_all_fields`; `test_suggested_action_is_always_review`; `test_rate_limit_per_ticker_and_total`; `test_duplicate_alert_not_repeated`; `test_alert_unseen_until_acknowledged`; `test_cycle_survives_one_bad_item`.
- **Verify:** `pytest tests/test_news_pipeline.py`.
- **Depends on:** 4.5. **Files:** `agents/news_agent.py`, `core/state.py`, `tests/test_news_pipeline.py`, `config.py`. **Size:** M

### Checkpoint 4A
- [x] `pytest -m "not network"` is green (1028 passed, 47 min).
- [x] One live cycle against the real feeds writes sensible rows to `news_events` (`network` test plus a read of the rows): 21 stories (16 Developing, 5 Unconfirmed), 3 alerts, no errors on 2026-11-20; one alert was a classifier miss (a broker's stock list called regulatory), for Task 4.9.
- [x] First accuracy figures on the labelled set recorded: verifier 52 of 52 on state (D59); rules alone 45 category, 36 severity (D60); rules with Qwen3.5 9B from a cold start 47 category (90.4%), 38 severity (73.1%) (D62, D64).

## Sub-phase 4B: Scanner link, sentiment and evaluation

### - [x] Task 4.7: Event veto and alerts wired into the scanner
- **Tests first:** `test_scan_rejects_ticker_with_confirmed_critical_event_end_to_end` (pipeline writes the event, the scan vetoes it at Stage 5 and counts it); `test_active_alerts_attached_to_candidate`; `test_veto_expires_after_72_hours`.
- **Verify:** `pytest tests/test_scanner_news.py`.
- **Depends on:** 4.6. **Files:** `decision/scanner.py`, `decision/vetoes.py`, `tests/test_scanner_news.py`. **Size:** S
Done (D66): the news cycle on fake feeds writes a Confirmed critical event and the scan vetoes and counts it; cards carry only alerts that were sent and not acknowledged (`active_alerts`), no longer every stored row; the veto lifts after 72 hours.
Owner follow-up (D67): a same-day rescan served from `scans` drops stocks vetoed since the scan (`vetoed_since_scan`) and refreshes the alerts on its cards; no model runs.

### - [x] Task 4.8: FinBERT sentiment log
Score recent headlines per ticker, store in `sentiment_log`, attach to cards as display-only context.
- **Tests first:** `test_sentiment_logged_with_timestamp_and_model_version`; `test_sentiment_does_not_change_p_adj_or_ranking` (same scan with extreme positive and extreme negative sentiment gives identical candidates and scores); `test_sentiment_not_imported_by_features_models_research` (source scan); `test_sentiment_missing_is_shown_as_unavailable`.
- **Acceptance:** the FinBERT call is injectable; one `slow` test runs the real checkpoint on three headlines.
- **Verify:** `pytest tests/test_sentiment.py`.
- **Depends on:** 4.7. **Files:** `agents/sentiment.py`, `tests/test_sentiment.py`. **Size:** S
Done (D68): FinBERT scorer in `models/sentiment_model.py` (rule 4 now covers `transformers`), ProsusAI/finbert pinned at `0bc2ac1` from the local cache; one `sentiment_log` row per headline; cards show the 72-hour mean or "unavailable"; the same scan at +1 and -1 sentiment gives identical candidates. The real checkpoint scored a profit headline +0.81, a fraud headline -0.88 and a board-meeting notice near 0.

### - [x] Task 4.9: News evaluation report
- **Tests first:** `test_news_eval_report_has_classification_and_verification_tables`; `test_news_eval_report_deterministic`; `test_no_backtest_claim_statement_present` (the report and the scan output both state that sentiment and fundamentals carry no backtest claim).
- **Acceptance:** `reports/news_eval.md` saved; classification accuracy at or above 93% on the new set (Open question 5), or the shortfall is written up with the confusion table and the owner decides.
- **Verify:** `pytest tests/test_news_eval.py`; read the report.
- **Depends on:** 4.6. **Files:** `agents/news_eval.py`, `reports/news_eval.md`, `tests/test_news_eval.py`. **Size:** S
Done (D69): `python -m agents.news_eval --report` wrote `reports/news_eval.md`; two runs byte-identical. Verification 52 of 52; category 45 (rules) and 47 (rules + Qwen3.5 9B, 90.4%); severity 36 and 38. Two stories short of the 93% target (49 of 52): the five misses are written up. Owner accepted 47 of 52 as the floor (D70). Every scan carries `OVERLAY_NOTE` (no backtest claim for sentiment and fundamentals).

### - [x] Task 4.10: One-week live run
Operational task: run the news agent for three days (D72; seven in the first plan) on a small watched list.
- **Tests first:** `test_alert_volume_summary_from_news_events` (the summary query used for the review).
- **Acceptance:** `reports/alert_volume_review.md` shows alerts per day and per ticker against the configured limit, with any missed or false alert noted.
- **Verify:** read the review note.
- **Depends on:** 4.6. **Files:** `reports/alert_volume_review.md`, `tests/test_alert_volume.py`. **Size:** S (three days elapsed, D72)
Started 2026-11-25 (D71): `python -m agents.news_agent cycle --trial` on the ten `NEWS_TRIAL_TICKERS`, every 30 minutes from the Windows task "TradingV2 news week" until 2026-11-28 (cut from 2026-12-02 by D72); the first cycle (07:51 IST) stored 9 stories and sent 1 alert. After the week: review the alerts, then `python -m agents.alert_volume --trial` writes the report.
Done (D88, D89): the computer shut down at 16:10 on 27 Nov, so 114 cycles ran to 15:52 (no cycle failed); the owner accepted the 2 days 8 hours. `reports/alert_volume_review.md` (two runs byte-identical): 11 alerts, within the limits (busiest 24 hours 7 of 10; most on one ticker 3 of 3); 7 false (a mention-only link, broker views, a reworded repeat, NSE filings whose headline is only the company name), none missed. Review file `data/news_trial/review.json` (not committed).
Then (D90, owner, 2 Dec): the alert rules that remove the noise; replayed on the trial's alerts, the 4 right ones still alert and 5 of the 7 false ones do not.

### GATE 4 — Event risk and live overlays
- [x] **`test_news_no_position_write`** passes (`pytest -m "phase4 and gate"`; marked gate on 27 Nov).
- [x] `pytest` (everything) is green; all earlier gate tests still pass: the full suite on 2 Dec 2026 after the last code change (1adb81c, D90): 1,234 passed in 43.1 min (`reports/test_results.md`); `pytest -m "phase4 and gate"` 1 passed.
- [x] `reports/news_eval.md` saved with verification and classification accuracy on the labelled set (verification 52 of 52; category 47 of 52, the floor accepted under D70).
- [x] `reports/alert_volume_review.md` saved; the run stayed under the limit (11 alerts; busiest 24 hours 7 of 10, most on one ticker 3 of 3; window accepted at 2 days 8 hours, D89).
- [x] Reports and scan output state that sentiment and fundamentals carry no backtest claim (`OVERLAY_NOTE`, tested in `tests/test_news_eval.py` and `tests/test_app_scan.py`).
- [x] PRD, TRD and flow diagram match the code as built (27 Nov, by script: all 1,162 backticked module, function and config names in the PRD and TRD resolve in the code; every config value they state matches `config.py`; CLAUDE.md's 244 public names match; the flow diagram test passes).
- [x] Tracker shows Phase 4 Complete with evidence linked (owner signed off on 2 Dec 2026; evidence: `reports/news_eval.md`, `reports/alert_volume_review.md`, `reports/test_results.md`).

---

# PRD Phase 5 — Operations, dashboard and paper-trading gate

## Sub-phase 5A: Monitors and the learning loop

### - [x] Task 5.1: Paper trades and `position_monitor.py`
Take a candidate as a paper trade; check every open position against the trade rule; close on target, stop or timeout.
- **Tests first:** `test_take_paper_trade_writes_position_with_model_version`; `test_monitor_closes_on_target_stop_and_timeout` (replayed prices); `test_monitor_outcome_equals_simulate_trade`; `test_monitor_handles_200_open_positions`; `test_monitor_runs_only_in_market_hours_and_once_after_close`; `test_monitor_pauses_during_downloading_and_maintenance`; `test_monitor_writes_heartbeat`.
- **Acceptance:** the monitor contains no exit logic of its own; it calls `replay_trade`.
- **Verify:** `pytest tests/test_position_monitor.py`.
- **Depends on:** Gate 4. **Files:** `agents/position_monitor.py`, `core/state.py`, `tests/test_position_monitor.py`. **Size:** M
Done (D73): positions gain signal date, scan id, the candidate as scored, risk, return, days held and last check; the monitor calls `replay_trade` and nothing else decides an exit. Built before Gate 4 closed, by D72.

### - [x] Task 5.2: `watchlist_monitor.py`
- **Tests first:** `test_promotes_when_price_reaches_trigger`; `test_promotes_when_score_rises_above_threshold`; `test_drops_when_price_hits_stored_stop`; `test_promotion_never_opens_a_position`; `test_watchlist_pauses_on_status`.
- **Verify:** `pytest tests/test_watchlist_monitor.py`.
- **Depends on:** 5.1. **Files:** `agents/watchlist_monitor.py`, `tests/test_watchlist_monitor.py`. **Size:** S
Done (D74): drop on a close at the stop; promote near the trigger or on a newer Immediate scan; `watchlist` gains `changed_at` and `reason`.

### - [x] Task 5.3: Learning log and drift check
- **Tests first:** `test_every_closure_writes_learning_log_row` (close N positions, expect N rows with the candidate as scored); `test_no_drift_check_below_30_trades`; `test_drift_flagged_when_win_rate_below_interval`; `test_no_drift_when_inside_interval`; `test_drift_counts_only_trades_under_current_champion`; `test_drift_queues_retrain`.
- **Verify:** `pytest tests/test_learning.py`.
- **Depends on:** 5.1. **Files:** `agents/learning.py`, `tests/test_learning.py`. **Size:** S
Done (D75): closures logged once from the monitor; drift against the Binomial interval around the analog pool's hit rate; `drift_checks` holds every check and the queued retrain.

### - [x] Task 5.4: Retrain job and promotion
Quarterly or on drift: rebuild the event table, refit the champion's model type as a challenger through `bakeoff.py`, promote only if it beats the champion.
- **Tests first:** **`test_retrain_logged`** (every run writes a `retrain_log` row with both versions and both metrics, promoted or not); `test_challenger_promoted_only_when_expectancy_higher_and_interval_not_below`; `test_champion_json_unchanged_when_not_promoted`; `test_promotion_recalibrates_and_updates_medians`; `test_retrain_goes_through_registry_and_bakeoff_only` (source scan: `learning.py` imports no model library); `test_retrain_never_touches_holdout_lock`.
- **Verify:** `pytest tests/test_retrain.py`.
- **Depends on:** 5.3. **Files:** `agents/learning.py`, `tests/test_retrain.py`. **Size:** M
Done (D76): challenger refitted through `run_bakeoff` on the newest test fold; promoted only on a higher expectancy with the interval's low end not below; every run in `retrain_log`. The default steps run only in a real retrain (hours); tests use stand-ins for them.

### - [x] Task 5.5: `garbage_collector.py` and the maintenance schedule
- **Tests first:** `test_gc_drops_duplicate_and_expired_news`; `test_gc_prunes_scan_cache_older_than_90_days`; `test_gc_never_deletes_closed_trades_alerts_or_retrain_rows`; `test_maintenance_schedule_weekly_monthly_quarterly`; `test_maintenance_sets_and_restores_status`.
- **Verify:** `pytest tests/test_maintenance.py`.
- **Depends on:** 5.4. **Files:** `agents/garbage_collector.py`, `agents/maintenance.py`, `tests/test_maintenance.py`. **Size:** M
Done (D77): expired (Unconfirmed, never alerted, 30 days) and duplicate news, scans after 90 days; jobs outside market hours with the status restored.

### Checkpoint 5A
- [x] `pytest -m "not network"` is green (reported in 7bc17c3; again in the full suite on 27 Nov 2026 after the last code change (e086be9): 1,213 passed (`reports/test_results.md`)).
- [x] Integration test passes: take five paper trades, replay prices, all close, five learning-log rows, statistics match the trade rule (`test_five_paper_trades_close_and_match_the_trade_rule`).
- [x] No agent module imports a model library (`test_no_model_imports_outside_models`).

## Sub-phase 5B: Reasoning and dashboard

### - [x] Task 5.6: `agents/reasoning.py`
Candidate JSON to Qwen3.5 9B (D62) through Ollama, with the number check and the template fallback.
- **Tests first:** **`test_explanation_number_check`** (text containing a number absent from the input JSON is discarded and the template is shown); `test_explanation_with_only_input_numbers_passes`; `test_number_formats_handled` (percent signs, thousands separators, rounding to the precision shown); `test_ollama_down_falls_back_to_template`; `test_template_contains_only_input_numbers`.
- **Acceptance:** the Ollama call is injectable; one `network` test calls the real local model.
- **Verify:** `pytest tests/test_reasoning.py`.
- **Depends on:** Gate 4. **Files:** `agents/reasoning.py`, `tests/test_reasoning.py`. **Size:** S
Done (D78): number check with rounding to the decimals shown; template fallback; the network test's real Qwen3.5 9B explanation passed the check.

### - [x] Task 5.7: Dashboard — Status, Scan and candidate card
- **Tests first** (Streamlit `AppTest`): `test_status_page_shows_champion_and_heartbeats`; `test_scan_button_shows_at_most_five_cards`; `test_wait_message_shows_rejection_counts`; `test_card_shows_every_candidate_field_and_no_position_size`; `test_take_paper_trade_button_writes_position`; `test_card_states_overlays_have_no_backtest_claim`; `test_app_reads_only_sqlite_and_registry` (source scan).
- **Verify:** `pytest tests/test_app_scan.py`; open the app and run one scan by hand.
- **Depends on:** 5.6, 5.1, 1.21. **Files:** `app.py`, `ui/pages_scan.py`, `tests/test_app_scan.py`. **Size:** M
Done (D79): AppTest covers each page element; the owner's hand-run scan is Checkpoint 5B.

### - [x] Task 5.8: Dashboard — Watchlist, Positions, Alerts and Learning
- **Tests first:** `test_watchlist_page_shows_promotions_since_last_visit`; `test_positions_page_shows_open_and_closed_with_r`; `test_alert_requires_acknowledgement`; `test_learning_page_shows_drift_status_and_retrain_history_with_before_after_metrics`.
- **Verify:** `pytest tests/test_app_pages.py`; click through each page by hand.
- **Depends on:** 5.7, 5.4. **Files:** `ui/pages_monitor.py`, `tests/test_app_pages.py`. **Size:** M
Done (D79): last watchlist visit kept in SQLite; alerts acknowledged from the page.

### - [x] Task 5.9: Chat box
Quadrant filter and questions about one candidate or one alert, answered from its JSON with the number check.
- **Tests first:** `test_chat_filters_candidates_by_quadrant`; `test_chat_answer_passes_number_check_or_falls_back`; `test_chat_refuses_cross_scan_comparison`.
- **Verify:** `pytest tests/test_chat.py`.
- **Depends on:** 5.7. **Files:** `ui/chat.py`, `tests/test_chat.py`. **Size:** S
Done (D79): refusal before any model call; fallback to the template on a failed number check.

### Checkpoint 5B
- [x] `pytest -m "not network"` is green.
- [x] Owner has run a real scan in the dashboard and read one real Qwen explanation.
- [x] No page shows a number that is not in SQLite, the registry or the candidate record.
Done 26 Nov 2026: 1,131 passed on the rebuilt D81 record; the owner ran the scan with the xgb v2 champion and signed off ("5B OK").

## Sub-phase 5C: Controller

### - [x] Task 5.10: Single-instance lock
- **Tests first:** **`test_duplicate_launch`** (a second real process exits at once with a message naming the lock holder); `test_stale_lock_from_dead_process_is_recovered`; `test_lock_released_on_exit`.
- **Verify:** `pytest tests/test_controller_lock.py`.
- **Depends on:** Checkpoint 5B. **Files:** `ops/system_controller.py`, `tests/test_controller_lock.py`. **Size:** S
Done (D82): an operating-system lock, so a dead process never leaves it behind; the holder file names the pid; real child processes in the tests.

### - [x] Task 5.11: Boot self-test
- **Tests first:** **`test_selftest_halts`** (parametrised: breaking each one of config, lake, champion load and fixture score, calibration, SQLite write, a news source, Ollama stops the boot and names the failed check); `test_selftest_all_pass_continues`; `test_selftest_results_written_for_status_page`.
- **Verify:** `pytest tests/test_selftest.py`.
- **Depends on:** 5.10. **Files:** `ops/selftest.py`, `tests/test_selftest.py`. **Size:** M
Done (D83): stops at the first failure; a fixed event (`ops/selftest_event.json`) scored by the champion; the `selftest` heartbeat for the Status page; a real run on this machine passed all seven checks in 9 seconds. The boot runs it in Task 5.12.

### - [x] Task 5.12: Threads and graceful shutdown
Start the dashboard and four threads; shut down through `system_status = SHUTDOWN`, with signal handlers that only set that status.
- **Tests first:** **`test_shutdown_finishes_task`** (a shutdown issued mid-task lets the task complete and its write land before exit); `test_all_four_threads_heartbeat`; `test_threads_pause_during_downloading_and_maintenance`; `test_thread_exception_is_recorded_and_thread_keeps_running`; `test_status_running_after_boot`.
- **Verify:** `pytest tests/test_controller_threads.py`.
- **Depends on:** 5.11, 5.5, 5.2, 4.6. **Files:** `ops/system_controller.py`, `tests/test_controller_threads.py`. **Size:** M
Done (D84): the signal handler only sets a flag and the main thread writes SHUTDOWN; RUNNING before the threads start; SHUTDOWN set again after a job restores its status; a failed self-test keeps the dashboard up until Ctrl+C. Intervals and port are runtime settings outside `config_hash`, so the D81 record's hash is unchanged. The lock tests' child processes now hold the lock with `wait_for_stop` and never boot.

### - [x] Task 5.13: End-to-end smoke test
- **Tests first:** `test_e2e_boot_scan_trade_close_learn` (`slow`: boot with fakes at the network boundary, run a scan, take a paper trade, replay prices until it closes, find the learning-log row, shut down cleanly with the lock released).
- **Verify:** `pytest -m "phase5 and slow" tests/test_e2e.py`; one real boot by hand.
- **Depends on:** 5.12. **Files:** `tests/test_e2e.py`. **Size:** S
Done. Test written and passing (ORICONENT.NS 2025-03-24 from the frozen snapshot: Immediate, closed on target, learning-log row, clean shutdown). Real boot by hand, 27 Nov 2026 09:15 IST (owner: the 25 Nov full download recorded as the last lake refresh, so none ran at boot): self-test passed all seven checks, dashboard answered, all four threads beat with no error, a second launch exited 1 naming the holder, and a stop through `system_status` ended the controller, the dashboard and both venv-launcher children and released the lock. The boot showed Streamlit listening on every interface; `start_dashboard` now passes `--server.address localhost` (tested), and the rebooted dashboard listens on 127.0.0.1 only.

### - [x] Task 5.13b: Daily price top-up (D86, owner, 27 Nov 2026)
- **Tests first:** `tests/test_price_top_up.py` (new days only; re-adjusted, no-overlap and missing files downloaded in full; late bars; other exchange; no unsettled bar, the full download too); `test_price_top_up_due_once_after_each_settled_close`, `test_run_now_runs_one_job_at_once_and_records_it` and the job's own test in `tests/test_maintenance.py`; the Update prices now button in `tests/test_app_scan.py`.
- **Verify:** a real top-up on a copy of the lake: 4,340 files in 186 s (962 got 26 Nov, 40 re-adjusted and downloaded in full), quality gate 36 s with 641 quarantined (645 before).
- **Files:** `data/downloader.py`, `agents/maintenance.py`, `ui/pages_scan.py`, `config.py`, tests. **Size:** M
Open: at 10:00 on 27 Nov Yahoo still had no 26 Nov bar for 1,900 NSE stocks. The 14-day window fills late bars on the next run; how late they come decides whether a morning run is needed too (measured during Checkpoint 5C). Measured 2 Dec 2026: the 16:59 run gave 4,079 of 4,340 files the same day's bar and 258 ended on 1 Dec; the next run's 14-day window fills those, so no morning run is added.

### Checkpoint 5C
- [x] `pytest` (everything) is green: the full suite on 2 Dec 2026 after the last code change (1adb81c, D90): 1,234 passed in 43.1 min (`reports/test_results.md`).
- [x] A real boot on this machine passes the self-test, shows the dashboard and survives a 24-hour run with heartbeats from all four threads: booted 1 Dec 2026 19:59 IST (self-test passed), still RUNNING at 20:05 on 2 Dec with no restart; position monitor, watchlist monitor and news agent beat at 20:04, maintenance at 19:59, none with an error; the 2 Dec price top-up ran at 16:59. Restarted at 20:11 on 2 Dec so the D90 alert rules load; self-test passed again.
- [x] A real second launch exits citing the lock: 27 Nov 2026 09:16, exit code 1, "another copy is already running (pid 58212, started 2026-11-27T09:15:16+05:30)".

## Sub-phase 5D: Paper report (D80)

### - [x] Task 5.14: Paper-versus-backtest report
- **Tests first:** `test_paper_report_needs_30_closed_trades_and_3_months`; `test_paper_win_rate_checked_against_backtest_interval_for_sample_size`; `test_paper_report_excludes_trades_not_from_v2_scans`; `test_paper_report_deterministic`.
- **Verify:** `pytest tests/test_paper_report.py`.
- **Depends on:** 5.13. **Files:** `research/paper_report.py`, `tests/test_paper_report.py`. **Size:** S
Done (D87). `reports/paper_vs_backtest.md` written from this machine's state: no paper trades yet, so the sample is too small to judge; the backtest figure is xgb v2's out-of-sample 40.5% (617 events). Ten mutations, all caught.

### GATE 5 — Operations, dashboard and paper-trading gate
- [x] **`test_selftest_halts`**, **`test_duplicate_launch`**, **`test_shutdown_finishes_task`**, **`test_explanation_number_check`**, **`test_retrain_logged`** pass (`pytest -m "phase5 and gate"`: 14 passed; marked gate on 27 Nov).
- [x] `pytest` (everything) is green; every gate test from Phases 0-4 still passes: the full suite on 2 Dec 2026 after the last code change (c0ecfc3, D91 feature study): 1,252 passed in 44.2 min (`reports/test_results.md`); 3 warnings, all an empty-legend notice from the feature study chart on noise test data. Rerun if code changes before the gate closes.
- [x] Position monitor handles any number of open positions (`test_monitor_handles_200_open_positions`).
- [x] Every closure appears in the learning log; every model swap shows before and after metrics (`test_five_paper_trades_close_and_match_the_trade_rule`, `test_retrain_logged`).
- [x] `reports/paper_vs_backtest.md` saved from the paper trades so far, stating when the sample is too small (D80): none yet, too small to judge (c555d59).
- [x] PRD, TRD and flow diagram match the code as built (27 Nov, same check as Gate 4; one argument name fixed in e086be9).
- [x] Tracker shows Phase 5 Complete with evidence linked: owner signed off Gate 5 on 2 Dec 2026; evidence `reports/test_results.md`, `reports/paper_vs_backtest.md`. Sub-phase 5E follows the January submission (D80).

## Sub-phase 5E: Paper-trading period (after the January 2027 submission, D80)

The system keeps running and logging paper trades; these follow the submission and need no new code.

### - [ ] Task 5.15: Paper-trading period
Operational task: at least three months and at least 30 closed paper trades on new data.
- **Tests first:** `test_stability_log_detects_crash_or_lock_violation` (the query behind the stability figure).
- **Acceptance:** a weekly check of heartbeats, alerts and the learning page is logged; any crash or failing test reopens the phase it belongs to; 30 consecutive days with no crash and no lock violation are recorded.
- **Verify:** `pytest` weekly; read `reports/stability_log.md`.
- **Depends on:** 5.14. **Files:** `ops/stability.py`, `core/state.py` (`runs`), `ops/system_controller.py` (`RunLog`), `reports/stability_log.md`, `tests/test_stability.py`. **Size:** S (three months elapsed)
Code built 3 Dec 2026 (D92): the controller records each run; `python -m ops.stability` writes the log. Only NSE trading days count; a stop without a clean shutdown, a power cut included, is a crash. The three months themselves follow the submission.

### - [ ] Task 5.16: Go/no-go
- **Acceptance:** `reports/paper_vs_backtest.md` generated; any gap outside the interval investigated and written up; the go/no-go decision is written in the PRD decision log.
- **Verify:** read the report and the decision.
- **Depends on:** 5.15. **Files:** `reports/paper_vs_backtest.md`, `docs/PRD v2 ...md`. **Size:** S

### Checkpoint 5E
- [ ] At least 30 closed paper trades over at least 3 months.
- [ ] `reports/paper_vs_backtest.md` saved; any gap outside tolerance investigated.
- [ ] 30 consecutive days with no crash and no lock violation.
- [ ] Go/no-go decision written down.

---

# Reserved — Final training (federated learning), owner (D50)

The bake-off chose the model; this is where its final training goes. The owner is designing it with federated learning. **Do not start or plan tasks here until the owner hands over the design.** Phases 3-5 run on the interim champion `xgb` v1.

Already fixed:
- The final model enters through `SetupModel` and `champion.json`, so nothing downstream changes.
- After it is recorded: re-run `python -m research.fold_runs calibrate`, `python -m decision.smc_confirm` and `python -m decision.analogs`, and re-check the calibration and threshold.
- The Gate 3 calibration item deferred by D56 must pass here: every checked bucket within 5 points of its realised rate.

Tasks: to be written from the owner's design, as the owner hands each step over.

### - [x] Task FT.1: Feature influence study (D91, owner, 2 Dec 2026)
The first step the owner handed over: which features go with later price moves, for the report.
- **Tests first:** `tests/test_feature_study.py` (stocks by 2011 size only, no lookahead, nothing past 2024, the planted feature found, weightage sums to 100%, fundamentals after their lag, deterministic report, isolation).
- **Acceptance:** `reports/feature_study.md` and `.png` saved from `python -m research.feature_study --fetch-fundamentals`; the owner has read them.
- **Files:** `research/feature_study.py`, `models/feature_importance.py`, `tests/test_feature_study.py`, `reports/feature_study*`, `data/feature_study/fundamentals.json`.
Done 2 Dec 2026; the owner read the report and signed it off on 3 Dec 2026: 258 eligible, 30 drawn; 19,200 rows 2012-2024. Picking: trend, volatility and volume carry the weight at 5 and 20 days (short-term reversal beyond chance), none at 60 days; timing: the market family dominates; tiers differ. Fundamentals side study: only book-to-price beyond chance. Two method errors were found and fixed before the owner saw a report (pooled months; within-year timing), each with a test.
