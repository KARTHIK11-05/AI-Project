"""Task 0.2: config.py holds every parameter and validates itself on import."""
import importlib.util
import re
from datetime import date
from pathlib import Path

import pytest

import config

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "config.py").read_text(encoding="utf-8")

# TRD section 5.1, at the final defaults agreed in tasks/plan.md (P3, P4).
TRD_DEFAULTS = {
    "LABEL_WINDOW_DAYS": 60,
    "RISK_MIN_PCT": 4.0,
    "RISK_MAX_PCT": 5.0,
    "RR_MULTIPLE": 3,
    "COST_PER_SIDE_PCT": 0.20,
    "MIN_TRADED_VALUE": 10_000_000,
    "MIN_VOLUME": 50_000,
    "MIN_PRICE": 10.0,
    "EVENT_COOLOFF_DAYS": 10,
    "PURGE_DAYS": 60,
    "HOLDOUT_START": date(2025, 1, 1),
    "TUNING_TRIALS": 50,
    "TUNING_HOURS": 2,
    "MAX_CANDIDATES": 5,
    "MIN_TARGET_PCT": 12.0,
    "EVENT_VETO_HOURS": 72,
    "VETO_DE": 200,
    "VETO_PE": 150,
    "DRIFT_MIN_TRADES": 30,
}

MARKET_HOURS = {"MARKET_OPEN": "09:15", "MARKET_CLOSE": "15:30"}


def _exec_variant(tmp_path: Path, source: str):
    """Imports a modified copy of config.py as a fresh module."""
    path = tmp_path / "config_variant.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("config_variant", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _replace_assignment(name: str, new_value: str) -> str:
    pattern = re.compile(rf"^{name}\s*(:[^=]+)?=.*$", re.MULTILINE)
    assert len(pattern.findall(SOURCE)) == 1, f"{name} must be assigned exactly once"
    return pattern.sub(f"{name} = {new_value}", SOURCE)


def _remove_assignment(name: str) -> str:
    pattern = re.compile(rf"^{name}\s*(:[^=]+)?=.*$\n", re.MULTILINE)
    assert len(pattern.findall(SOURCE)) == 1, f"{name} must be assigned exactly once"
    return pattern.sub("", SOURCE)


def _assert_config_error(tmp_path, source, match):
    with pytest.raises(Exception, match=match) as info:
        _exec_variant(tmp_path, source)
    assert type(info.value).__name__ == "ConfigError"


@pytest.mark.parametrize("name,value", TRD_DEFAULTS.items())
def test_trd_defaults(name, value):
    assert getattr(config, name) == value


@pytest.mark.parametrize("name,value", MARKET_HOURS.items())
def test_market_hours(name, value):
    assert getattr(config, name) == value


def test_unmodified_config_imports(tmp_path):
    module = _exec_variant(tmp_path, SOURCE)
    assert module.MAX_CANDIDATES == 5


def test_no_allocator_parameters():
    names = [n for n in dir(config) if n.isupper()]
    sizing = re.compile(r"ALLOC|CAPITAL|POSITION_SIZE|SIZING|LOT_SIZE|KELLY")   # D17
    assert not [n for n in names if sizing.search(n)]


@pytest.mark.phase0
@pytest.mark.gate
@pytest.mark.parametrize("name", list(TRD_DEFAULTS))
def test_config_validates_missing(tmp_path, name):
    _assert_config_error(tmp_path, _remove_assignment(name), name)


@pytest.mark.phase0
@pytest.mark.gate
@pytest.mark.parametrize(
    "name,bad_value,match",
    [
        ("RISK_MIN_PCT", "6.0", "RISK_MIN_PCT"),
        ("RR_MULTIPLE", "2", "RR_MULTIPLE"),
        ("MAX_CANDIDATES", "6", "MAX_CANDIDATES"),
        ("MAX_CANDIDATES", "3", "MAX_CANDIDATES"),
        ("COST_PER_SIDE_PCT", "-0.1", "COST_PER_SIDE_PCT"),
        ("LABEL_WINDOW_DAYS", "0", "LABEL_WINDOW_DAYS"),
        ("PURGE_DAYS", "30", "PURGE_DAYS"),
        ("HOLDOUT_START", "date(2010, 1, 1)", "HOLDOUT_START"),
        ("VETO_DE", "'200'", "VETO_DE"),
        ("EVENT_COOLOFF_DAYS", "True", "EVENT_COOLOFF_DAYS"),
        ("MARKET_OPEN", "'9:15'", "MARKET_OPEN"),
        ("MARKET_CLOSE", "'09:00'", "MARKET_CLOSE"),
        ("TREND_SMA_SHORT", "200", "TREND_SMA_SHORT"),
        ("FUNNEL_RSI_MIN", "80.0", "FUNNEL_RSI_MIN"),
        ("VOLUME_SURGE_RATIO", "0.9", "VOLUME_SURGE_RATIO"),
        ("VALIDATION_FRACTION", "0.0", "VALIDATION_FRACTION"),
        ("VALIDATION_FRACTION", "0.6", "VALIDATION_FRACTION"),
        ("THRESHOLD_STEP", "0", "THRESHOLD_STEP"),
        ("THRESHOLD_MIN_TRADES", "0", "THRESHOLD_MIN_TRADES"),
        ("BOOTSTRAP_DRAWS", "10", "BOOTSTRAP_DRAWS"),
        ("BOOTSTRAP_LEVEL", "1.5", "BOOTSTRAP_LEVEL"),
        ("EQUITY_RISK_PCT", "0", "EQUITY_RISK_PCT"),
        ("EQUITY_MAX_OPEN", "0", "EQUITY_MAX_OPEN"),
        ("CHART_BARS", "5", "CHART_BARS"),
    ],
)
def test_config_validates(tmp_path, name, bad_value, match):
    _assert_config_error(tmp_path, _replace_assignment(name, bad_value), match)


@pytest.mark.parametrize("value", [
    "(('a', date(2011, 1, 1)), ('holdout', date(2024, 1, 1)))",     # holdout date differs
    "(('a', date(2012, 1, 1)), ('holdout', date(2025, 1, 1)))",     # starts after DATA_START
    "(('a', date(2011, 1, 1)), ('a', date(2012, 1, 1)), ('holdout', date(2025, 1, 1)))",
    "(('a', date(2011, 1, 1)), ('b', date(2011, 1, 1)), ('holdout', date(2025, 1, 1)))",
    "(('a', date(2011, 1, 1)), ('end', date(2025, 1, 1)))",          # last is not 'holdout'
    "('a', date(2011, 1, 1))",
])
def test_regimes_validated(tmp_path, value):
    """REGIMES spans several lines, so the bad value is assigned again just before
    validation runs."""
    source = SOURCE.replace("\nvalidate(globals())", f"\nREGIMES = {value}\nvalidate(globals())")
    assert source != SOURCE
    _assert_config_error(tmp_path, source, "REGIMES")


def test_every_parameter_is_validated():
    """A new parameter cannot be added to config.py without a validation rule."""
    params = {n for n in dir(config) if n.isupper() and not n.endswith(("_DIR", "_PATH"))}
    params -= {"ROOT", "PARAMETER_SPEC", "RUNTIME_SPEC", "CROSS_CHECKS"}
    assert params == set(config.PARAMETER_SPEC) | set(config.RUNTIME_SPEC)
    assert not set(config.PARAMETER_SPEC) & set(config.RUNTIME_SPEC)


def test_runtime_settings_are_validated_but_not_hashed():
    """D84: the controller's intervals and port change no research result, so the frozen
    record's config hash does not move with them; a bad value still fails validation."""
    runtime = config.runtime_parameters()
    assert set(runtime) == set(config.RUNTIME_SPEC) and "DASHBOARD_PORT" in runtime
    assert not set(runtime) & set(config.parameters())
    namespace = dict(vars(config), CONTROLLER_POLL_SECONDS=0)
    with pytest.raises(config.ConfigError, match="CONTROLLER_POLL_SECONDS"):
        config.validate(namespace)
    del namespace["CONTROLLER_POLL_SECONDS"]
    with pytest.raises(config.ConfigError, match="missing.*CONTROLLER_POLL_SECONDS"):
        config.validate(namespace)


def test_config_hash_stable():
    params = config.parameters()
    assert config.config_hash() == config.config_hash()
    assert config.config_hash(dict(params)) == config.config_hash()
    assert re.fullmatch(r"[0-9a-f]{64}", config.config_hash())
    changed = dict(params, COST_PER_SIDE_PCT=0.25)
    assert config.config_hash(changed) != config.config_hash()


def test_config_hash_ignores_machine_paths():
    assert all(not isinstance(v, Path) for v in config.parameters().values())


def test_paths_live_under_repo_root():
    for name in ("LAKE_DIR", "UNIVERSE_PATH", "STATE_DB_PATH", "REPORTS_DIR",
                 "REGISTRY_DIR", "TRACKER_PATH", "EVENTS_PATH", "RESEARCH_LAKE_DIR",
                 "RESEARCH_QUALITY_PATH", "LOCK_PATH"):
        path = getattr(config, name)
        assert isinstance(path, Path)
        assert path.is_relative_to(config.ROOT), name


@pytest.mark.parametrize("name, value, match", [
    ("XGB_SEARCH", "(('max_depth', 8, 2, 'int'),)", "XGB_SEARCH"),                  # low > high
    ("XGB_SEARCH", "(('max_depth', 2.5, 8, 'int'),)", "XGB_SEARCH"),                # int range
    ("XGB_SEARCH", "(('learning_rate', 0.0, 0.3, 'log'),)", "XGB_SEARCH"),          # log of 0
    ("XGB_SEARCH", "(('max_depth', 2, 8, 'cubic'),)", "XGB_SEARCH"),
    ("XGB_SEARCH", "(('a', 1, 2, 'int'), ('a', 1, 2, 'int'))", "XGB_SEARCH"),
    ("XGB_DEFAULTS", "(('max_depth', 'four'),)", "XGB_DEFAULTS"),
    ("XGB_DEFAULTS", "(('max_depth', 4), ('learning_rate', 0.05), ('n_estimators', 300),"
                     " ('subsample', 0.8), ('scale_pos_weight', 9.0))", "XGB_DEFAULTS"),  # outside
    ("XGB_DEFAULTS", "(('max_depth', 4.5), ('learning_rate', 0.05), ('n_estimators', 300),"
                     " ('subsample', 0.8), ('scale_pos_weight', 1.0))", "XGB_DEFAULTS"),  # not int
    ("XGB_DEFAULTS", "(('learning_rate', 0.05), ('max_depth', 4), ('n_estimators', 300),"
                     " ('subsample', 0.8), ('scale_pos_weight', 1.0))", "XGB_DEFAULTS"),  # order
])
def test_xgb_search_validated(tmp_path, name, value, match):
    """Multi-line tuples are assigned again just before validation runs (Task 2.5)."""
    source = SOURCE.replace("\nvalidate(globals())", f"\n{name} = {value}\nvalidate(globals())")
    assert source != SOURCE
    _assert_config_error(tmp_path, source, match)
