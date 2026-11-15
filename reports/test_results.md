# Test results

- Command: `pytest` (everything)
- Result: **all passed** (pytest exit code 0)
- Config hash: `3f01de999f5594108b5dd828d33584ac814c41231bd9cd812a407a8db2d43ae6`
- Times are wall-clock seconds and vary from run to run; counts do not.

## 1. Summary

| Tests | Passed | Failed | Skipped | Errors | Run time |
| --- | --- | --- | --- | --- | --- |
| 831 | 831 | 0 | 0 | 0 | 35.7 min |

## 2. By phase

Each test counts under its phase marker; `none` is a test with no phase marker.

| Phase | Tests | Passed | Failed | Skipped | Errors | Gate tests |
| --- | --- | --- | --- | --- | --- | --- |
| phase0 | 49 | 49 | 0 | 0 | 0 | 46 |
| phase1 | 192 | 192 | 0 | 0 | 0 | 23 |
| phase2 | 267 | 267 | 0 | 0 | 0 | 1 |
| none | 323 | 323 | 0 | 0 | 0 | 0 |

## 3. Gate tests

| Test | Phase | Result | Seconds |
| --- | --- | --- | --- |
| `tests/test_config.py::test_config_validates[BOOTSTRAP_DRAWS-10-BOOTSTRAP_DRAWS]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[BOOTSTRAP_LEVEL-1.5-BOOTSTRAP_LEVEL]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[CHART_BARS-5-CHART_BARS]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[COST_PER_SIDE_PCT--0.1-COST_PER_SIDE_PCT]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[EQUITY_MAX_OPEN-0-EQUITY_MAX_OPEN]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[EQUITY_RISK_PCT-0-EQUITY_RISK_PCT]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[EVENT_COOLOFF_DAYS-True-EVENT_COOLOFF_DAYS]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[FUNNEL_RSI_MIN-80.0-FUNNEL_RSI_MIN]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[HOLDOUT_START-date(2010, 1, 1)-HOLDOUT_START]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[LABEL_WINDOW_DAYS-0-LABEL_WINDOW_DAYS]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[MARKET_CLOSE-'09:00'-MARKET_CLOSE]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[MARKET_OPEN-'9:15'-MARKET_OPEN]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[MAX_CANDIDATES-3-MAX_CANDIDATES]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[MAX_CANDIDATES-6-MAX_CANDIDATES]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[PURGE_DAYS-30-PURGE_DAYS]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[RISK_MIN_PCT-6.0-RISK_MIN_PCT]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[RR_MULTIPLE-2-RR_MULTIPLE]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[THRESHOLD_MIN_TRADES-0-THRESHOLD_MIN_TRADES]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[THRESHOLD_STEP-0-THRESHOLD_STEP]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[TREND_SMA_SHORT-200-TREND_SMA_SHORT]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[VALIDATION_FRACTION-0.0-VALIDATION_FRACTION]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[VALIDATION_FRACTION-0.6-VALIDATION_FRACTION]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[VETO_DE-'200'-VETO_DE]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates[VOLUME_SURGE_RATIO-0.9-VOLUME_SURGE_RATIO]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[COST_PER_SIDE_PCT]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[DRIFT_MIN_TRADES]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[EVENT_COOLOFF_DAYS]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[EVENT_VETO_HOURS]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[HOLDOUT_START]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[LABEL_WINDOW_DAYS]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[MAX_CANDIDATES]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[MIN_PRICE]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[MIN_TARGET_PCT]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[MIN_TRADED_VALUE]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[MIN_VOLUME]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[PURGE_DAYS]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[RISK_MAX_PCT]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[RISK_MIN_PCT]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[RR_MULTIPLE]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[TUNING_HOURS]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[TUNING_TRIALS]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[VETO_DE]` | phase0 | passed | 0.0 |
| `tests/test_config.py::test_config_validates_missing[VETO_PE]` | phase0 | passed | 0.0 |
| `tests/test_db.py::test_reload_no_network` | phase0 | passed | 0.0 |
| `tests/test_env.py::test_env_clean_install` | phase0 | passed | 515.3 |
| `tests/test_lake.py::test_nifty_benchmark_present` | phase0 | passed | 0.0 |
| `tests/test_feature_invariance.py::test_all_features_truncation_invariant[ml_features.indicator_vector]` | phase1 | passed | 8.0 |
| `tests/test_feature_invariance.py::test_all_features_truncation_invariant[ml_features.sequence_features]` | phase1 | passed | 1.5 |
| `tests/test_feature_invariance.py::test_all_features_truncation_invariant[price_action.candle_patterns]` | phase1 | passed | 0.3 |
| `tests/test_feature_invariance.py::test_all_features_truncation_invariant[price_action.find_swings]` | phase1 | passed | 0.8 |
| `tests/test_feature_invariance.py::test_all_features_truncation_invariant[price_action.find_zones]` | phase1 | passed | 7.6 |
| `tests/test_feature_invariance.py::test_all_features_truncation_invariant[price_action.support_bounce]` | phase1 | passed | 7.4 |
| `tests/test_feature_invariance.py::test_all_features_truncation_invariant[price_action.trend_state]` | phase1 | passed | 0.5 |
| `tests/test_feature_invariance.py::test_all_features_truncation_invariant[price_action.zone_features]` | phase1 | passed | 7.5 |
| `tests/test_feature_invariance.py::test_all_features_truncation_invariant[smc_features.fair_value_gaps]` | phase1 | passed | 1.3 |
| `tests/test_feature_invariance.py::test_all_features_truncation_invariant[smc_features.liquidity_sweeps]` | phase1 | passed | 1.9 |
| `tests/test_feature_invariance.py::test_all_features_truncation_invariant[smc_features.order_blocks]` | phase1 | passed | 0.7 |
| `tests/test_feature_invariance.py::test_all_features_truncation_invariant[smc_features.premium_discount]` | phase1 | passed | 0.6 |
| `tests/test_feature_invariance.py::test_all_features_truncation_invariant[smc_features.structure_breaks]` | phase1 | passed | 1.4 |
| `tests/test_funnel.py::test_funnel_point_in_time` | phase1 | passed | 0.1 |
| `tests/test_harness_sim.py::test_lookahead_injection` | phase1 | passed | 0.1 |
| `tests/test_harness_sim.py::test_lookahead_injection_through_a_shifted_feature` | phase1 | passed | 0.0 |
| `tests/test_harness_split.py::test_no_random_split` | phase1 | passed | 0.0 |
| `tests/test_harness_split.py::test_purge` | phase1 | passed | 0.0 |
| `tests/test_price_action.py::test_swing_confirmation_date` | phase1 | passed | 0.0 |
| `tests/test_report.py::test_determinism` | phase1 | passed | 2.7 |
| `tests/test_trade_rule.py::test_cost_sanity` | phase1 | passed | 0.0 |
| `tests/test_trade_rule_agreement.py::test_sample_spans_outcomes_and_folds` | phase1 | passed | 0.0 |
| `tests/test_trade_rule_agreement.py::test_trade_rule_agreement` | phase1 | passed | 5.8 |
| `tests/test_import_rules.py::test_no_model_imports_outside_models` | phase2 | passed | 0.1 |

## 4. By file

| File | Tests | Passed | Failed | Skipped | Errors | Seconds | Slowest test (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `tests/test_arima.py` | 10 | 10 | 0 | 0 | 0 | 3.7 | `test_arima_reads_nothing_after_signal_date` (2.7) |
| `tests/test_bakeoff.py` | 22 | 22 | 0 | 0 | 0 | 1256.1 | `test_bakeoff_reproduces_baseline_report` (1204.7) |
| `tests/test_bakeoff_report.py` | 9 | 9 | 0 | 0 | 0 | 5.6 | `test_bakeoff_report_has_all_eight_sections` (1.4) |
| `tests/test_bakeoff_results.py` | 10 | 10 | 0 | 0 | 0 | 125.9 | `test_native_forecasts_and_ablation_are_saved` (111.4) |
| `tests/test_baseline.py` | 3 | 3 | 0 | 0 | 0 | 9.7 | `test_run_baseline_writes_the_report` (9.2) |
| `tests/test_build_universe.py` | 18 | 18 | 0 | 0 | 0 | 0.1 | `test_written_csv_round_trips_and_is_deterministic` (0.0) |
| `tests/test_calendar.py` | 15 | 15 | 0 | 0 | 0 | 0.0 | `test_accepts_datetime_index` (0.0) |
| `tests/test_chart.py` | 17 | 17 | 0 | 0 | 0 | 0.5 | `test_save_chart_window_ends_after_the_exit` (0.2) |
| `tests/test_config.py` | 85 | 85 | 0 | 0 | 0 | 1.7 | `test_config_validates_missing[MIN_PRICE]` (0.0) |
| `tests/test_contender_contract.py` | 43 | 43 | 0 | 0 | 0 | 19.3 | `test_fixed_seed_gives_identical_predictions[arima]` (3.2) |
| `tests/test_db.py` | 19 | 19 | 0 | 0 | 0 | 0.4 | `test_only_db_reads_lake` (0.2) |
| `tests/test_docs.py` | 10 | 10 | 0 | 0 | 0 | 0.0 | `test_claude_md_lists_modules` (0.0) |
| `tests/test_downloader.py` | 15 | 15 | 0 | 0 | 0 | 9.7 | `test_real_yahoo_three_tickers` (7.3) |
| `tests/test_env.py` | 3 | 3 | 0 | 0 | 0 | 515.3 | `test_env_clean_install` (515.3) |
| `tests/test_ets.py` | 9 | 9 | 0 | 0 | 0 | 0.1 | `test_ets_reads_nothing_after_signal_date` (0.1) |
| `tests/test_events.py` | 22 | 22 | 0 | 0 | 0 | 3.0 | `test_events_on_prices_pass_funnel_and_trigger` (0.6) |
| `tests/test_events_full.py` | 10 | 10 | 0 | 0 | 0 | 1.0 | `test_build_events_applies_the_cut` (0.8) |
| `tests/test_feature_invariance.py` | 29 | 29 | 0 | 0 | 0 | 40.2 | `test_all_features_truncation_invariant[ml_features.indicator_vector]` (8.0) |
| `tests/test_funnel.py` | 27 | 27 | 0 | 0 | 0 | 0.6 | `test_funnel_point_in_time` (0.1) |
| `tests/test_garch.py` | 12 | 12 | 0 | 0 | 0 | 0.7 | `test_probability_is_the_zero_drift_simulation[t]` (0.3) |
| `tests/test_harness_metrics.py` | 22 | 22 | 0 | 0 | 0 | 2.1 | `test_report_carries_the_summary` (1.9) |
| `tests/test_harness_sim.py` | 24 | 24 | 0 | 0 | 0 | 4.8 | `test_threshold_chosen_on_validation_slice_only` (1.8) |
| `tests/test_harness_split.py` | 24 | 24 | 0 | 0 | 0 | 0.1 | `test_default_calendar_is_the_benchmark_read_through_the_reader` (0.0) |
| `tests/test_holdout_lock.py` | 7 | 7 | 0 | 0 | 0 | 14.1 | `test_second_holdout_run_refused_without_decision_id` (2.9) |
| `tests/test_import_rules.py` | 11 | 11 | 0 | 0 | 0 | 0.1 | `test_no_model_imports_outside_models` (0.1) |
| `tests/test_lake.py` | 3 | 3 | 0 | 0 | 0 | 34.6 | `test_lake_covers_universe` (34.6) |
| `tests/test_lstm.py` | 12 | 12 | 0 | 0 | 0 | 8.9 | `test_lstm_learns_planted_sequence_signal` (2.6) |
| `tests/test_ml_features.py` | 12 | 12 | 0 | 0 | 0 | 0.7 | `test_indicator_truncation_invariance` (0.4) |
| `tests/test_native_metrics.py` | 9 | 9 | 0 | 0 | 0 | 4.0 | `test_ablation_runs_on_same_event_ids` (2.9) |
| `tests/test_path_sim.py` | 11 | 11 | 0 | 0 | 0 | 0.5 | `test_simulator_matches_closed_form_within_tolerance` (0.4) |
| `tests/test_price_action.py` | 42 | 42 | 0 | 0 | 0 | 0.5 | `test_zone_truncation_invariance` (0.1) |
| `tests/test_quality_checker.py` | 20 | 20 | 0 | 0 | 0 | 0.4 | `test_rerun_clears_fixed_tickers` (0.1) |
| `tests/test_registry.py` | 44 | 44 | 0 | 0 | 0 | 0.3 | `test_champion_json_rejected_when_malformed[<lambda>-fields0]` (0.0) |
| `tests/test_report.py` | 11 | 11 | 0 | 0 | 0 | 3.9 | `test_determinism` (2.7) |
| `tests/test_rule_baseline.py` | 8 | 8 | 0 | 0 | 0 | 16.1 | `test_baseline_uses_no_test_period_data` (15.3) |
| `tests/test_selection_rule.py` | 13 | 13 | 0 | 0 | 0 | 0.5 | `test_clearly_better_challenger_beats_a_simpler_one` (0.2) |
| `tests/test_skeleton.py` | 5 | 5 | 0 | 0 | 0 | 0.3 | `test_package_layout_exists` (0.3) |
| `tests/test_smc_features.py` | 31 | 31 | 0 | 0 | 0 | 1.3 | `test_smc_status_values` (0.6) |
| `tests/test_state.py` | 29 | 29 | 0 | 0 | 0 | 0.4 | `test_concurrent_writers_no_corruption` (0.1) |
| `tests/test_suite_report.py` | 7 | 7 | 0 | 0 | 0 | 0.9 | `test_run_tests_records_outcomes_markers_and_durations` (0.5) |
| `tests/test_tracker.py` | 17 | 17 | 0 | 0 | 0 | 0.5 | `test_cli_status_and_start` (0.3) |
| `tests/test_trade_rule.py` | 44 | 44 | 0 | 0 | 0 | 5.4 | `test_replay_matches_full_run` (5.3) |
| `tests/test_trade_rule_agreement.py` | 2 | 2 | 0 | 0 | 0 | 5.8 | `test_trade_rule_agreement` (5.8) |
| `tests/test_tuning.py` | 11 | 11 | 0 | 0 | 0 | 3.8 | `test_tuner_minimises_validation_brier` (1.3) |
| `tests/test_volatility.py` | 7 | 7 | 0 | 0 | 0 | 0.2 | `test_plugs_into_the_indicator_vector` (0.1) |
| `tests/test_xgb.py` | 17 | 17 | 0 | 0 | 0 | 9.1 | `test_each_parameter_reaches_the_trees[max_depth-2-7]` (1.2) |

## 5. Tests that did not pass

Every selected test passed.
