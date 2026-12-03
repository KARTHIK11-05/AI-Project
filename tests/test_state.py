"""Task 0.5: the SQLite state store (TRD sections 5.4 and 14)."""
import re
import sqlite3
import threading
import time
from pathlib import Path

import pytest

import config
from conftest import repo_python_files
from core.state import StateError, StateStore, SystemStatus

ROOT = Path(__file__).resolve().parents[1]

# TRD section 14, SQLite rows, copied by hand so the test is independent of the code.
TRD_TABLES = {
    "system_status": ["status", "updated_at", "detail"],
    "heartbeats": ["thread", "last_beat", "last_error"],
    "runs": ["run_id", "pid", "started_at", "recovered_pid", "running_at", "last_seen",
             "ended_at", "end_reason"],                                        # D92
    "quarantine": ["ticker", "check_failed", "detail", "since"],
    "scans": ["scan_id", "asof", "model_version", "stage_counts", "wait", "created_at"],
    "candidates": ["scan_id", "ticker", "bucket", "record"],
    "watchlist": ["ticker", "trigger_level", "stop", "added_at", "status",
                  "changed_at", "reason"],                                     # D74
    "positions": ["trade_id", "ticker", "entry_date", "entry", "stop", "target", "status",
                  "exit_date", "exit_price", "outcome", "r_multiple", "model_version",
                  "signal_date", "scan_id", "candidate_record", "risk_pct", "return_pct",
                  "days_held", "checked_at"],                                  # D73
    "learning_log": ["trade_id", "candidate_record", "outcome", "r_multiple", "days_held",
                     "model_version"],
    "retrain_log": ["run_id", "trigger", "champion_version", "challenger_version",
                    "champion_metric", "challenger_metric", "promoted", "timestamp"],
    "drift_checks": ["checked_at", "model_version", "n", "wins", "expected", "low", "high",
                     "drifted", "retrain_queued", "retrain_run_id"],                # D75
    "news_events": ["id", "timestamp", "ticker", "category", "state", "confidence", "sources",
                    "summary", "impact", "acknowledged", "alerted_at"],   # alerted_at: D65
    "sentiment_log": ["ticker", "timestamp", "source", "score", "model_version"],
    "fundamentals_snapshots": ["ticker", "as_of", "metric", "value"],
    "data_trims": ["ticker", "usable_from", "reasons", "since"],      # D24
}

pytestmark = pytest.mark.integration


@pytest.fixture
def store(tmp_path):
    return StateStore(tmp_path / "state.sqlite")


def _columns(path, table):
    conn = sqlite3.connect(path)
    try:
        return [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
    finally:
        conn.close()


def test_schema_matches_trd(store):
    conn = sqlite3.connect(store.path)
    try:
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
    finally:
        conn.close()
    assert tables == set(TRD_TABLES)
    for table, cols in TRD_TABLES.items():
        assert _columns(store.path, table) == cols, table
    assert "size" not in _columns(store.path, "positions")


def test_wal_mode_enabled(store):
    conn = sqlite3.connect(store.path)
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    finally:
        conn.close()


def test_default_path_comes_from_config():
    assert StateStore.default_path() == config.STATE_DB_PATH


def test_reopen_existing_database_keeps_rows(tmp_path):
    StateStore(tmp_path / "s.sqlite").set_system_status(SystemStatus.RUNNING, "boot")
    again = StateStore(tmp_path / "s.sqlite")
    assert again.get_system_status()["status"] == "RUNNING"


@pytest.mark.parametrize("status", ["RUNNING", "SHUTDOWN", "DOWNLOADING", "MAINTENANCE"])
def test_system_status_values(store, status):
    store.set_system_status(status, detail="x")
    current = store.get_system_status()
    assert current["status"] == status and current["detail"] == "x"


@pytest.mark.parametrize("bad", ["STOPPED", "running", "", None])
def test_invalid_system_status_raises(store, bad):
    with pytest.raises(StateError):
        store.set_system_status(bad)


def test_invalid_status_rejected_by_database_too(store):
    conn = sqlite3.connect(store.path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO system_status VALUES ('STOPPED', '2026-01-01', '')")
    finally:
        conn.close()


def test_latest_system_status_wins(store):
    store.set_system_status(SystemStatus.DOWNLOADING)
    store.set_system_status(SystemStatus.RUNNING)
    assert store.get_system_status()["status"] == "RUNNING"


def test_no_status_yet_returns_none(store):
    assert store.get_system_status() is None


def test_heartbeat_upserts(store):
    store.write_heartbeat("news", last_error=None)
    store.write_heartbeat("news", last_error="timeout")
    rows = store.query("SELECT * FROM heartbeats")
    assert len(rows) == 1 and rows[0]["last_error"] == "timeout"


def test_run_upserts_by_run_id(store):
    """D92: a run is written at the start and updated as it runs and ends."""
    store.write_run({"run_id": "7@t0", "pid": 7, "started_at": "t0"})
    store.write_run({"run_id": "7@t0", "pid": 7, "started_at": "t0", "running_at": "t1",
                     "last_seen": "t2", "ended_at": "t3", "end_reason": "shutdown: SIGINT"})
    rows = store.query("SELECT * FROM runs")
    assert len(rows) == 1 and rows[0]["ended_at"] == "t3" and rows[0]["recovered_pid"] is None


def test_replace_quarantine_replaces_whole_list(store):
    store.replace_quarantine([("AAA.NS", "nulls", "3 nulls", "2026-11-01"),
                              ("BBB.NS", "gap", "9 days", "2026-11-01")])
    store.replace_quarantine([("BBB.NS", "gap", "9 days", "2026-11-01")])
    assert [r["ticker"] for r in store.query("SELECT ticker FROM quarantine")] == ["BBB.NS"]


def test_replace_data_trims_replaces_whole_list(store):
    store.replace_data_trims([("AAA.NS", "2015-03-06", "moves: 1 move", "2026-11-13"),
                              ("BBB.NS", "2020-01-02", "ohlc: 1 bar", "2026-11-13")])
    store.replace_data_trims([("BBB.NS", "2020-01-02", "ohlc: 1 bar", "2026-11-13")])
    rows = store.query("SELECT ticker, usable_from FROM data_trims")
    assert rows == [{"ticker": "BBB.NS", "usable_from": "2020-01-02"}]


def test_position_upsert_opens_then_closes(store):
    base = dict(trade_id="t1", ticker="AAA.NS", entry_date="2026-11-02", entry=100.0,
                stop=95.0, target=115.0, status="open", model_version="v1")
    store.write_position(base)
    store.write_position(dict(base, status="closed", exit_date="2026-11-20",
                              exit_price=115.0, outcome="target", r_multiple=2.92))
    (row,) = store.query("SELECT * FROM positions")
    assert row["status"] == "closed" and row["r_multiple"] == pytest.approx(2.92)


def test_unknown_column_rejected(store):
    with pytest.raises(StateError):
        store.write_position({"trade_id": "t1", "size": 10})


def test_json_fields_round_trip(store):
    store.write_scan(dict(scan_id="s1", asof="2026-11-13", model_version="v1",
                          stage_counts={"stage1": 900}, wait=False))
    store.write_candidates("s1", [("AAA.NS", "immediate", {"p_cal": 0.4})])
    assert store.get_json("scans", "stage_counts", scan_id="s1") == {"stage1": 900}
    (cand,) = store.query("SELECT * FROM candidates WHERE scan_id = ?", ("s1",))
    assert cand["bucket"] == "immediate"


def test_candidate_bucket_values_checked(store):
    store.write_scan(dict(scan_id="s1", asof="2026-11-13", model_version="v1",
                          stage_counts={}, wait=True))
    with pytest.raises(StateError):
        store.write_candidates("s1", [("AAA.NS", "maybe", {})])


def test_query_is_read_only(store):
    with pytest.raises(StateError):
        store.query("DELETE FROM positions")


def test_query_cannot_write_through_a_cte(store):
    store.write_heartbeat("news")
    with pytest.raises(StateError):
        store.query("WITH t AS (SELECT 1) DELETE FROM heartbeats")
    assert len(store.query("SELECT * FROM heartbeats")) == 1


def test_rejected_write_rolls_back_and_store_stays_usable(store):
    store.write_scan(dict(scan_id="s1", asof="2026-11-13", model_version="v1",
                          stage_counts={}, wait=False))
    store.write_candidates("s1", [("AAA.NS", "immediate", {})])
    with pytest.raises(StateError):   # deletes the old rows, then fails on the bad bucket
        store.write_candidates("s1", [("BBB.NS", "maybe", {})])
    assert [r["ticker"] for r in store.query("SELECT ticker FROM candidates")] == ["AAA.NS"]
    store.write_heartbeat("news")     # the same thread's connection is not left mid-transaction
    assert store.query("SELECT thread FROM heartbeats") == [{"thread": "news"}]


def test_every_table_has_a_writer(store):
    assert set(StateStore.WRITERS) == set(TRD_TABLES)
    for table, method in StateStore.WRITERS.items():
        assert callable(getattr(store, method)), table


def test_reader_not_blocked_by_open_write(store):
    store.set_system_status(SystemStatus.RUNNING)
    writer = sqlite3.connect(store.path, isolation_level=None)
    try:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("INSERT INTO system_status VALUES ('SHUTDOWN', '2099-01-01', '')")
        started = time.perf_counter()
        assert store.get_system_status()["status"] == "RUNNING"   # sees committed data only
        assert time.perf_counter() - started < 1.0
    finally:
        writer.execute("ROLLBACK")
        writer.close()


def test_concurrent_writers_no_corruption(store):
    errors = []

    def work(worker):
        try:
            for i in range(500):
                store.write_sentiment(ticker=f"T{worker}", timestamp=f"{i:04d}",
                                      source="test", score=0.0, model_version="m")
        except Exception as exc:     # reported by the assert below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(w,)) for w in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    counts = store.query("SELECT ticker, COUNT(*) AS n FROM sentiment_log GROUP BY ticker")
    assert {r["ticker"]: r["n"] for r in counts} == {f"T{w}": 500 for w in range(4)}
    conn = sqlite3.connect(store.path)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        conn.close()


WRITE_SQL = re.compile(
    r"\b(INSERT\s+(OR\s+\w+\s+)?INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|REPLACE\s+INTO|"
    r"DROP\s+TABLE|ALTER\s+TABLE|CREATE\s+TABLE)\b",
    re.IGNORECASE,
)


def test_single_writer_per_table():
    """No SQL write statement exists anywhere except core/state.py."""
    offenders = [rel for rel, path in repo_python_files(exclude=("tests/",))
                 if rel != "core/state.py" and WRITE_SQL.search(path.read_text(encoding="utf-8"))]
    assert offenders == []
