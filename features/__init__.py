"""Point-in-time features, the funnel and the event table.

`FEATURE_FUNCTIONS` registers every public feature function with its shape, so the universal
lookahead suite (`tests/test_feature_invariance.py`, Task 1.11) runs each one; a test fails
if a public function in a feature module is missing from it.

- "frame": one row per date. The rows up to t must not change when the data after t is
  removed.
- "asof": a list known at the end of the data, with an `asof` argument that filters the
  full-series result. On data ending at t it must equal the full series with asof=t.
"""
from features import ml_features, price_action, smc_features

FRAME, ASOF = "frame", "asof"

FEATURE_MODULES = ("price_action", "smc_features", "ml_features")

FEATURE_FUNCTIONS = {
    "price_action.find_swings": (price_action.find_swings, ASOF),
    "price_action.find_zones": (price_action.find_zones, ASOF),
    "price_action.zone_features": (price_action.zone_features, FRAME),
    "price_action.candle_patterns": (price_action.candle_patterns, FRAME),
    "price_action.trend_state": (price_action.trend_state, FRAME),
    "price_action.support_bounce": (price_action.support_bounce, FRAME),
    "smc_features.fair_value_gaps": (smc_features.fair_value_gaps, ASOF),
    "smc_features.order_blocks": (smc_features.order_blocks, ASOF),
    "smc_features.liquidity_sweeps": (smc_features.liquidity_sweeps, ASOF),
    "smc_features.structure_breaks": (smc_features.structure_breaks, ASOF),
    "smc_features.premium_discount": (smc_features.premium_discount, FRAME),
    "ml_features.indicator_vector": (ml_features.indicator_vector, FRAME),
    "ml_features.sequence_features": (ml_features.sequence_features, FRAME),
}

# Public functions in feature modules that are not features, and why the suite skips them.
NOT_FEATURES = {
    "smc_features.smc_status": "rates one existing event by ticker; it reads prices through "
                               "get_ohlcv with asof = date and cuts any data passed in at the "
                               "date (tests/test_smc_features.py)",
}

# Modules in features/ that are not feature modules; each adds its own point-in-time tests.
OTHER_MODULES: dict[str, str] = {
    "funnel": "stage verdicts per date, built on the registered features; "
              "tests/test_funnel.py::test_funnel_point_in_time checks them",
    "events": "the event table: funnel pass plus trigger per date, labels from the trade "
              "rule; tests/test_events.py checks features against data cut at the date",
}
