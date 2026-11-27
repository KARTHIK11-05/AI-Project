"""Task 5.11: the boot self-test (TRD 12.1 step 3, D83).

Each check is broken for real where it can be: a bad config value, a lake that cannot be
read, a registry with a file removed, a state store that refuses writes, a feed that fails,
an Ollama that does not answer. The registry is a tiny real one built in tmp_path: an
XGBoost model fitted on made-up events, its calibration, SMC delta and analog pool.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

import config
from agents.news_agent import Feed
from core.calendar import IST
from core.state import StateStore
from data.db import UnknownTickerError
from decision.analogs import POOL_COLUMNS, complete_champion
from decision.smc_confirm import DELTA_FILE, STATUSES, estimate_delta
from models import registry
from models.calibration import fit_calibration
from models.contenders.xgb import XGBContender
from ops import selftest as stt

pytestmark = pytest.mark.phase5

NOW = datetime(2026, 11, 26, 9, 0, tzinfo=IST)
HASH = "0" * 64
RSS = (b"<?xml version='1.0'?><rss version='2.0'><channel><title>t</title>"
       b"<item><title>Company wins order</title><link>https://example.com/a</link>"
       b"<pubDate>Thu, 26 Nov 2026 03:00:00 GMT</pubDate></item></channel></rss>")
FEEDS = (Feed("Outlet A", 1, "https://a.example/rss"), Feed("Outlet B", 1, "https://b.example/rss"))


def _tiny_registry(root):
    rng = np.random.default_rng(config.SEED)
    n = 300
    events = pd.DataFrame(rng.normal(size=(n, len(config.FEATURE_COLUMNS))),
                          columns=list(config.FEATURE_COLUMNS))
    events["label"] = rng.integers(0, 2, n)
    model = XGBContender(n_estimators=10)
    model.fit(events, pd.Timestamp("2024-12-31"))
    version = registry.save_model(model, root=root)
    folder = root / "xgb" / version
    proba = model.predict_proba(events)
    fit_calibration(proba, events["label"], min_step=30).save(folder / "calibration.json")
    dates = pd.date_range("2017-01-02", periods=n, freq="B")
    status = np.array(STATUSES * n)[:n]
    estimate_delta(events["label"], status, dates).save(folder / DELTA_FILE)
    registry.write_champion(registry.Champion(
        model_name="xgb", version=version, model_path=f"xgb/{version}/model",
        calibration_path=f"xgb/{version}/calibration.json", threshold=None, quadrant_medians=None,
        trained_through="2024-12-31", event_table_hash=HASH), root=root)
    pool = pd.DataFrame({
        "event_id": [f"T{i}.NS:{d.date()}" for i, d in enumerate(dates)],
        "ticker": [f"T{i}.NS" for i in range(n)], "signal_date": dates,
        "exit_date": dates + pd.Timedelta(days=10), "setup_type": "support_bounce",
        "p_raw": proba.to_numpy(), "p_cal": proba.to_numpy(), "p_adj": proba.to_numpy(),
        "label": events["label"].to_numpy(),
        "r_multiple": np.where(events["label"] == 1, 2.0, -1.0),
        "return_pct": np.where(events["label"] == 1, 4.0, -2.0), "days_held": 8,
    })[list(POOL_COLUMNS)]
    complete_champion(pool, registry_root=root)


def _bench_reader(ticker, start, end, asof):
    days = pd.DatetimeIndex(pd.bdate_range("2026-11-02", "2026-11-25"), name="date")
    return pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1},
                        index=days)


class _Response:
    def __init__(self, models):
        self._models = models

    def raise_for_status(self):
        pass

    def json(self):
        return {"models": [{"name": m} for m in self._models]}


class ReadOnlyStore:
    """A state store whose writes fail the way a locked or read-only SQLite file does."""

    def __init__(self, store):
        self._store = store

    def write_heartbeat(self, *args, **kwargs):
        raise sqlite3.OperationalError("attempt to write a readonly database")

    def __getattr__(self, name):
        return getattr(self._store, name)


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("registry")
    _tiny_registry(root)
    return root


@pytest.fixture
def env(tmp_path, tiny_root):
    import shutil
    root = tmp_path / "registry"
    shutil.copytree(tiny_root, root)
    return {"store": StateStore(tmp_path / "state.sqlite"), "now": NOW, "reader": _bench_reader,
            "registry_root": root, "feeds": FEEDS, "fetch": lambda feed: RSS,
            "get": lambda url, timeout: _Response([config.NEWS_LLM_MODEL])}


def _break_config(env, monkeypatch):
    monkeypatch.setattr(config, "SIM_PATHS", 5)                  # must be an int >= 100


def _break_lake(env, monkeypatch):
    def reader(ticker, start, end, asof):
        raise UnknownTickerError(f"{ticker}: no file in the lake")
    env["reader"] = reader


def _break_champion(env, monkeypatch):
    (env["registry_root"] / "xgb" / "v1" / "model").unlink()


def _break_calibration(env, monkeypatch):
    (env["registry_root"] / "xgb" / "v1" / "calibration.json").unlink()


def _break_sqlite(env, monkeypatch):
    env["store"] = ReadOnlyStore(env["store"])


def _break_news(env, monkeypatch):
    def fetch(feed):
        if feed.outlet == "Outlet B":
            raise ConnectionError("feed down")
        return RSS
    env["fetch"] = fetch


def _break_ollama(env, monkeypatch):
    def get(url, timeout):
        raise ConnectionError("connection refused")
    env["get"] = get


BREAKERS = {"config": _break_config, "lake": _break_lake, "champion": _break_champion,
            "calibration": _break_calibration, "sqlite": _break_sqlite, "news": _break_news,
            "ollama": _break_ollama}


def test_every_check_has_a_breaker():
    assert tuple(BREAKERS) == stt.CHECKS


@pytest.mark.parametrize("name", stt.CHECKS)
@pytest.mark.gate
def test_selftest_halts(name, env, monkeypatch):
    BREAKERS[name](env, monkeypatch)
    result = stt.run_selftest(**env)
    assert not result.passed
    assert result.failed == name
    ran = [c.name for c in result.checks]
    assert ran == list(stt.CHECKS[:stt.CHECKS.index(name) + 1])      # stops at the failure
    assert all(c.passed for c in result.checks[:-1]) and not result.checks[-1].passed
    assert result.checks[-1].detail
    assert f"{name}: FAILED" in result.summary()
    assert result.not_run() == stt.CHECKS[stt.CHECKS.index(name) + 1:]


def test_failed_check_details_name_the_cause(env, monkeypatch):
    _break_news(env, monkeypatch)
    result = stt.run_selftest(**env)
    assert result.failed == "news"
    assert "Outlet B" in result.checks[-1].detail and "Outlet A" not in result.checks[-1].detail
    env["fetch"] = lambda feed: RSS
    env["get"] = lambda url, timeout: _Response(["some-other-model"])
    result = stt.run_selftest(**env)                                 # Ollama up, model missing
    assert result.failed == "ollama"
    assert config.NEWS_LLM_MODEL in result.checks[-1].detail
    assert "some-other-model" in result.checks[-1].detail


@pytest.mark.parametrize("score", [1.5, -0.1, float("nan")])
def test_champion_score_outside_zero_to_one_fails(score, env, monkeypatch):
    class Broken:
        def predict_proba(self, events):
            return pd.Series([score] * len(events), index=events.index)

    monkeypatch.setattr(registry, "load_champion", lambda root=None: Broken())
    result = stt.run_selftest(**env)
    assert result.failed == "champion" and "[0, 1]" in result.checks[-1].detail


def test_selftest_all_pass_continues(env):
    result = stt.run_selftest(**env)
    assert result.passed and result.failed is None
    assert [c.name for c in result.checks] == list(stt.CHECKS)
    assert all(c.passed and c.detail for c in result.checks)
    assert "2026-11-25" in result.checks[1].detail                   # the lake's last bar


def test_selftest_results_written_for_status_page(env, monkeypatch):
    from ui.pages_scan import _beat
    store = env["store"]
    stt.run_selftest(**env)
    beat = _beat(store, stt.SELFTEST_THREAD)
    assert beat["last_error"] is None and beat["last_beat"] == NOW.isoformat(timespec="seconds")

    _break_lake(env, monkeypatch)
    stt.run_selftest(**env)
    beat = _beat(store, stt.SELFTEST_THREAD)
    assert beat["last_error"].startswith("lake: ")
    assert "no file in the lake" in beat["last_error"]


def test_unwritable_store_is_reported_not_raised(env, monkeypatch):
    _break_sqlite(env, monkeypatch)
    result = stt.run_selftest(**env)                                 # no exception escapes
    assert result.failed == "sqlite" and "readonly" in result.checks[-1].detail


def test_fixture_event_has_exactly_the_feature_columns():
    event = stt.fixture_event()
    assert len(event) == 1
    assert [c for c in event.columns if c in config.FEATURE_COLUMNS] == list(config.FEATURE_COLUMNS)
    assert event[list(config.FEATURE_COLUMNS)].notna().all(axis=None)


def test_main_prints_each_check_and_exits_nonzero_on_failure(env, monkeypatch, capsys, tmp_path):
    _break_calibration(env, monkeypatch)
    failed = stt.run_selftest(**env)
    monkeypatch.setattr(stt, "run_selftest", lambda **kwargs: failed)
    assert stt.main(["--db", str(tmp_path / "s.sqlite")]) == stt.EXIT_FAILED
    out = capsys.readouterr().out
    assert "champion: ok" in out and "calibration: FAILED" in out and "not run: sqlite, news, ollama" in out


@pytest.mark.integration
def test_real_champion_and_lake_pass(tmp_path):
    """The committed champion scores the fixture event; network checks are stood in for."""
    result = stt.run_selftest(store=StateStore(tmp_path / "state.sqlite"), feeds=FEEDS,
                              fetch=lambda feed: RSS,
                              get=lambda url, timeout: _Response([config.NEWS_LLM_MODEL]))
    assert result.passed, result.summary()
