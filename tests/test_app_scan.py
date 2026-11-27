"""Task 5.7: the dashboard's Status and Scan pages and the candidate card (TRD 13, D79).

The app runs in Streamlit's AppTest with a fresh state file and registry; the scan, the
explanation model and the trading calendar are stand-ins.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import config
from agents import position_monitor, reasoning
from core.calendar import NSECalendar
from core.state import StateStore
from decision import scanner
from models import registry
from ui import pages_scan

pytestmark = pytest.mark.phase5

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")
CHAMPION = registry.Champion(model_name="xgb", version="v1", model_path="xgb/v1/model",
                             calibration_path="xgb/v1/calibration.json", threshold=0.4,
                             quadrant_medians={"expected_days": 10.0, "predicted_roi_pct": 0.7},
                             trained_through="2024-12-31", event_table_hash="a" * 64)


def record(ticker, i=0):
    return {"ticker": ticker, "signal_date": "2026-11-20", "entry": 100.0 + i, "stop": 96.0 + i,
            "target": 112.0 + i, "risk_pct": 4.0, "rr": 3.0, "p_raw": 0.4, "p_cal": 0.43 + i / 100,
            "p_adj": 0.45 + i / 100, "smc_status": "confirm", "predicted_roi_pct": 1.8,
            "expected_days": 9.0, "quadrant": "less time, high ROI", "drivers": {},
            "active_alerts": ["n1"] if i == 0 else [], "trigger_level": 99.0,
            "fundamentals": {"pe": 21.5}}


def result(n=7, wait=False):
    cands = [SimpleNamespace(ticker=f"T{i}.NS", to_record=(lambda i=i: record(f"T{i}.NS", i)))
             for i in range(n)]
    return scanner.ScanResult(scan_id="2026-11-20:xgb/v1", asof="2026-11-20", immediate=cands,
                              watchlist=[], wait=wait,
                              stage_counts={"input": 4000, "stage1_rejected": 3000, "passed": 0, "events": 0},
                              model_name="xgb", model_version="v1")


@pytest.fixture
def env(tmp_path, monkeypatch):
    db = tmp_path / "state.sqlite"
    root = tmp_path / "registry"
    registry.write_champion(CHAMPION, root=root)
    monkeypatch.setattr(config, "STATE_DB_PATH", db)
    monkeypatch.setattr(config, "REGISTRY_DIR", root)
    monkeypatch.setattr(reasoning, "ollama_text", lambda prompt: "It bounced off support.")
    monkeypatch.setattr(position_monitor, "market_calendar",
                        lambda **kw: NSECalendar(pd.bdate_range("2026-11-02", "2026-11-30")))
    store = StateStore(db)
    yield SimpleNamespace(store=store, db=db, monkeypatch=monkeypatch)
    store.close()


def run(page="Status"):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.sidebar.radio(key="page").set_value(page).run()
    return at


def text(at) -> str:
    parts = []
    for kind in ("title", "subheader", "markdown", "caption", "info", "warning", "success", "metric"):
        for el in getattr(at, kind):
            parts.append(str(getattr(el, "value", "")) + " " + str(getattr(el, "label", "")))
    return "\n".join(parts)


def test_status_page_shows_champion_and_heartbeats(env):
    env.store.set_system_status("RUNNING")
    env.store.write_heartbeat("position_monitor", at="2026-11-25T10:00:00+05:30")
    at = run("Status")
    assert not at.exception
    body = text(at)
    assert "xgb v1" in body and "2024-12-31" in body and "RUNNING" in body
    frame = at.dataframe[0].value
    assert "position_monitor" in list(frame["thread"])


def test_update_prices_button_runs_the_top_up(env):
    """D86: the Status page says how far the prices go and tops them up on request."""
    ran = []
    env.monkeypatch.setattr(pages_scan.scanner, "last_trading_day", lambda: pd.Timestamp("2026-11-25").date())
    env.monkeypatch.setattr(pages_scan.maintenance, "run_now",
                            lambda store, job: ran.append(job) or None)
    env.store.set_system_status("RUNNING")
    at = run("Status")
    assert "Prices to 2026-11-25" in text(at)
    at.button(key="update_prices").click().run()
    assert not at.exception and ran == ["price_top_up"]
    assert "Prices updated" in text(at)


def test_update_prices_button_waits_for_a_download_already_running(env):
    env.monkeypatch.setattr(pages_scan.scanner, "last_trading_day", lambda: pd.Timestamp("2026-11-25").date())
    env.store.set_system_status("DOWNLOADING", detail="top-up of 4340 tickers")
    at = run("Status")
    assert at.button(key="update_prices").disabled


def test_scan_button_shows_at_most_five_cards(env):
    env.monkeypatch.setattr(pages_scan, "run_scan", lambda store: result(7))
    at = run("Scan")
    at.button(key="run_scan").click().run()
    assert not at.exception
    takes = [b for b in at.button if str(b.key).startswith("take:")]
    assert len(takes) == config.MAX_CANDIDATES
    assert scanner.OVERLAY_NOTE in text(at)


def test_wait_message_shows_rejection_counts(env):
    env.monkeypatch.setattr(pages_scan, "run_scan", lambda store: result(0, wait=True))
    at = run("Scan")
    at.button(key="run_scan").click().run()
    assert "Wait" in text(at)
    frame = at.dataframe[0].value
    assert dict(zip(frame["stage"], frame["count"]))["stage1_rejected"] == 3000


def test_card_shows_every_candidate_field_and_no_position_size(env):
    env.monkeypatch.setattr(pages_scan, "run_scan", lambda store: result(1))
    at = run("Scan")
    at.button(key="run_scan").click().run()
    labels = {m.label for m in at.metric}
    assert {label for label, _, _ in pages_scan.FIELDS} <= labels
    body = text(at)
    for shown in ("Active alerts: n1", "Sentiment:", "Fundamentals: pe 21.5", "100.00", "112.00"):
        assert shown in body, shown
    assert at.toggle(key="chart:2026-11-20:xgb/v1:T0.NS") is not None
    at.button(key="btn-explain:2026-11-20:xgb/v1:T0.NS").click().run()
    assert "It bounced off support." in text(at)
    assert not re.search(r"\b(position size|quantity|shares to buy|lot size|capital)\b", body, re.I)


def test_take_paper_trade_button_writes_position(env):
    env.monkeypatch.setattr(pages_scan, "run_scan", lambda store: result(2))
    at = run("Scan")
    at.button(key="run_scan").click().run()
    at.button(key="take:2026-11-20:xgb/v1:T1.NS").click().run()
    rows = env.store.query("SELECT * FROM positions")
    assert [r["ticker"] for r in rows] == ["T1.NS"]
    assert rows[0]["model_version"] == "xgb/v1" and rows[0]["scan_id"] == "2026-11-20:xgb/v1"
    assert "No order is placed" in text(at)


def test_card_states_overlays_have_no_backtest_claim(env):
    env.monkeypatch.setattr(pages_scan, "run_scan", lambda store: result(1))
    at = run("Scan")
    at.button(key="run_scan").click().run()
    assert "no backtest claim" in text(at)


ALLOWED = {"streamlit", "pandas", "config", "core", "models", "decision", "agents", "ui", "charts",
           "json", "re", "datetime", "typing", "__future__"}


def test_app_reads_only_sqlite_and_registry():
    """Source scan: the dashboard reaches data only through the state store, the registry and
    the modules that own their files; it opens no file and reads no lake or network itself."""
    files = [ROOT / "app.py", *sorted((ROOT / "ui").glob("*.py"))]
    for path in files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                assert name.split(".")[0] in ALLOWED, (path.name, name)
                assert not name.startswith("data"), (path.name, name)
        for banned in ("open(", "read_parquet", "read_csv", "sqlite3", "requests", "get_ohlcv"):
            assert banned not in source, (path.name, banned)
