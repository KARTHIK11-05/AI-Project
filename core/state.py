"""The SQLite state store: every piece of runtime state, in one WAL-mode database.

Threads read freely through `StateStore.query` and write only through the writer methods
below, one per table (`StateStore.WRITERS`). No other module may contain an SQL write
statement; a test scans the code base for one.

A store object can be shared between threads. Each thread gets its own connection, and
writers in this process take a lock per database file before `BEGIN IMMEDIATE`, so they
queue instead of backing off in SQLite's busy handler; other processes are covered by
`busy_timeout`. In WAL mode readers never wait for a writer.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import config
from core.calendar import IST


class StateError(Exception):
    """An invalid write or query against the state store."""


class SystemStatus(str, Enum):
    RUNNING = "RUNNING"
    SHUTDOWN = "SHUTDOWN"
    DOWNLOADING = "DOWNLOADING"
    MAINTENANCE = "MAINTENANCE"


_STATUSES = ", ".join(f"'{s.value}'" for s in SystemStatus)

# TRD section 14. Column order is part of the contract.
SCHEMA: dict[str, str] = {
    "system_status": f"""
        status      TEXT NOT NULL CHECK (status IN ({_STATUSES})),
        updated_at  TEXT NOT NULL,
        detail      TEXT NOT NULL DEFAULT ''""",
    "heartbeats": """
        thread      TEXT PRIMARY KEY,
        last_beat   TEXT NOT NULL,
        last_error  TEXT""",
    # D92: one row per controller start (ops/system_controller.py), read by ops/stability.py.
    # recovered_pid is the dead holder the lock found; running_at is None when the boot
    # stopped at the self-test; an end that never came marks a run that did not stop cleanly.
    "runs": """
        run_id        TEXT PRIMARY KEY,
        pid           INTEGER NOT NULL,
        started_at    TEXT NOT NULL,
        recovered_pid INTEGER,
        running_at    TEXT,
        last_seen     TEXT,
        ended_at      TEXT,
        end_reason    TEXT""",
    "quarantine": """
        ticker       TEXT NOT NULL,
        check_failed TEXT NOT NULL,
        detail       TEXT NOT NULL,
        since        TEXT NOT NULL,
        PRIMARY KEY (ticker, check_failed)""",
    "scans": """
        scan_id       TEXT PRIMARY KEY,
        asof          TEXT NOT NULL,
        model_version TEXT NOT NULL,
        stage_counts  TEXT NOT NULL,
        wait          INTEGER NOT NULL CHECK (wait IN (0, 1)),
        created_at    TEXT NOT NULL""",
    "candidates": """
        scan_id  TEXT NOT NULL REFERENCES scans (scan_id),
        ticker   TEXT NOT NULL,
        bucket   TEXT NOT NULL CHECK (bucket IN ('immediate', 'watchlist')),
        record   TEXT NOT NULL,
        PRIMARY KEY (scan_id, ticker)""",
    "watchlist": """
        ticker        TEXT PRIMARY KEY,
        trigger_level REAL NOT NULL,
        stop          REAL NOT NULL,
        added_at      TEXT NOT NULL,
        status        TEXT NOT NULL,
        changed_at    TEXT,
        reason        TEXT""",
    "positions": """
        trade_id      TEXT PRIMARY KEY,
        ticker        TEXT NOT NULL,
        entry_date    TEXT NOT NULL,
        entry         REAL NOT NULL,
        stop          REAL NOT NULL,
        target        REAL NOT NULL,
        status        TEXT NOT NULL CHECK (status IN ('open', 'closed')),
        exit_date     TEXT,
        exit_price    REAL,
        outcome       TEXT,
        r_multiple    REAL,
        model_version TEXT NOT NULL,
        signal_date   TEXT,
        scan_id       TEXT,
        candidate_record TEXT,
        risk_pct      REAL,
        return_pct    REAL,
        days_held     INTEGER,
        checked_at    TEXT""",
    "learning_log": """
        trade_id         TEXT PRIMARY KEY,
        candidate_record TEXT NOT NULL,
        outcome          TEXT NOT NULL,
        r_multiple       REAL NOT NULL,
        days_held        INTEGER NOT NULL,
        model_version    TEXT NOT NULL""",
    "retrain_log": """
        run_id             TEXT PRIMARY KEY,
        "trigger"          TEXT NOT NULL,
        champion_version   TEXT,
        challenger_version TEXT,
        champion_metric    REAL,
        challenger_metric  REAL,
        promoted           INTEGER NOT NULL CHECK (promoted IN (0, 1)),
        timestamp          TEXT NOT NULL""",
    # D75: each drift check on the closures under a champion; a drifted one queues a retrain
    "drift_checks": """
        checked_at     TEXT NOT NULL,
        model_version  TEXT NOT NULL,
        n              INTEGER NOT NULL,
        wins           INTEGER NOT NULL,
        expected       REAL NOT NULL,
        low            INTEGER NOT NULL,
        high           INTEGER NOT NULL,
        drifted        INTEGER NOT NULL CHECK (drifted IN (0, 1)),
        retrain_queued INTEGER NOT NULL CHECK (retrain_queued IN (0, 1)),
        retrain_run_id TEXT,
        PRIMARY KEY (model_version, checked_at)""",
    "news_events": """
        id           TEXT PRIMARY KEY,
        timestamp    TEXT NOT NULL,
        ticker       TEXT NOT NULL,
        category     TEXT NOT NULL,
        state        TEXT NOT NULL,
        confidence   TEXT,
        sources      TEXT NOT NULL,
        summary      TEXT NOT NULL,
        impact       TEXT,
        acknowledged INTEGER NOT NULL DEFAULT 0 CHECK (acknowledged IN (0, 1)),
        alerted_at   TEXT""",
    "sentiment_log": """
        ticker        TEXT NOT NULL,
        timestamp     TEXT NOT NULL,
        source        TEXT NOT NULL,
        score         REAL NOT NULL,
        model_version TEXT NOT NULL""",
    "fundamentals_snapshots": """
        ticker  TEXT NOT NULL,
        as_of   TEXT NOT NULL,
        metric  TEXT NOT NULL,
        value   REAL,
        PRIMARY KEY (ticker, as_of, metric)""",
    # D24: a ticker with bad days is read only from the day after its last bad day.
    "data_trims": """
        ticker       TEXT PRIMARY KEY,
        usable_from  TEXT NOT NULL,
        reasons      TEXT NOT NULL,
        since        TEXT NOT NULL""",
}

# Columns stored as JSON text.
_JSON_COLUMNS = {
    ("scans", "stage_counts"), ("candidates", "record"), ("learning_log", "candidate_record"),
    ("news_events", "sources"), ("news_events", "impact"),
    ("positions", "candidate_record"),
}
_BOOL_COLUMNS = {("scans", "wait"), ("retrain_log", "promoted"), ("news_events", "acknowledged"),
                 ("drift_checks", "drifted"), ("drift_checks", "retrain_queued")}
_READ_ONLY_SQL = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
_COLUMN_LINE = re.compile(r'^\s*"?(\w+)"?\s+(TEXT|REAL|INTEGER)\b', re.MULTILINE)


def _columns(table: str) -> list[str]:
    return [name for name, _type in _COLUMN_LINE.findall(SCHEMA[table])]


COLUMNS: dict[str, list[str]] = {t: _columns(t) for t in SCHEMA}


def _now() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


_WRITE_LOCKS: dict[Path, threading.Lock] = {}
_WRITE_LOCKS_GUARD = threading.Lock()


def _write_lock(path: Path) -> threading.Lock:
    """One lock per database file, shared by every store object in this process."""
    with _WRITE_LOCKS_GUARD:
        return _WRITE_LOCKS.setdefault(path, threading.Lock())


class StateStore:
    """Access to `state.sqlite`. Create one per process and share it between threads."""

    # table -> the only method that writes it
    WRITERS: dict[str, str] = {
        "system_status": "set_system_status",
        "heartbeats": "write_heartbeat",
        "runs": "write_run",
        "quarantine": "replace_quarantine",
        "scans": "write_scan",
        "candidates": "write_candidates",
        "watchlist": "write_watchlist",
        "positions": "write_position",
        "learning_log": "write_learning",
        "retrain_log": "write_retrain",
        "drift_checks": "write_drift_check",
        "news_events": "write_news_event",
        "sentiment_log": "write_sentiment",
        "fundamentals_snapshots": "write_fundamentals",
        "data_trims": "replace_data_trims",
    }

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else self.default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._lock = _write_lock(self.path.resolve())
        with self._lock:
            self._conn().execute("PRAGMA journal_mode = WAL")
        with self._write() as conn:
            for table, body in SCHEMA.items():
                conn.execute(f"CREATE TABLE IF NOT EXISTS {table} ({body}\n)")
            self._add_missing_columns(conn)

    @staticmethod
    def _add_missing_columns(conn: sqlite3.Connection) -> None:
        """An older database gains columns added to SCHEMA since (D65). Only a column that
        may be empty or has a default can be added this way."""
        for table, body in SCHEMA.items():
            have = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            for line in body.strip().splitlines():
                name = line.split()[0].strip('"')
                if name in COLUMNS[table] and name not in have:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {line.strip().rstrip(',')}")

    @staticmethod
    def default_path() -> Path:
        return config.STATE_DB_PATH

    # -- connections ------------------------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        """This thread's connection, opened on first use and kept for reuse."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 30000")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA foreign_keys = ON")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        """Closes this thread's connection; the next call on this thread opens a new one."""
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        conn = self._conn()
        with self._lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except BaseException as exc:
                if conn.in_transaction:      # also covers a COMMIT that failed
                    conn.execute("ROLLBACK")
                if isinstance(exc, sqlite3.IntegrityError):
                    raise StateError(str(exc)) from exc
                raise

    # -- reads ------------------------------------------------------------------------
    def query(self, sql: str, params: Sequence[Any] = ()) -> list[dict]:
        """Runs a SELECT (or WITH ... SELECT) and returns rows as dicts."""
        if not _READ_ONLY_SQL.match(sql):
            raise StateError("query() accepts SELECT statements only; use a writer method")
        conn = self._conn()
        conn.execute("PRAGMA query_only = ON")   # also stops writes hidden behind WITH
        try:
            return [dict(row) for row in conn.execute(sql, params)]
        except sqlite3.OperationalError as exc:
            raise StateError(f"query failed: {exc}") from exc
        finally:
            conn.execute("PRAGMA query_only = OFF")

    def get_system_status(self) -> dict | None:
        rows = self.query("SELECT * FROM system_status ORDER BY rowid DESC LIMIT 1")
        return rows[0] if rows else None

    def get_json(self, table: str, column: str, **where: Any) -> Any:
        """Reads one JSON column from the single row matching `where`."""
        if (table, column) not in _JSON_COLUMNS:
            raise StateError(f"{table}.{column} is not a JSON column")
        self._check_columns(table, where)
        clause = " AND ".join(f"{k} = ?" for k in where)
        rows = self.query(f"SELECT {column} FROM {table} WHERE {clause}", tuple(where.values()))
        if len(rows) != 1:
            raise StateError(f"expected one row in {table} for {where}, found {len(rows)}")
        return json.loads(rows[0][column])

    # -- helpers ----------------------------------------------------------------------
    @staticmethod
    def _check_columns(table: str, row: Mapping[str, Any]) -> None:
        unknown = set(row) - set(COLUMNS[table])
        if unknown:
            raise StateError(f"unknown column(s) for {table}: {', '.join(sorted(unknown))}")

    @staticmethod
    def _encode(table: str, row: Mapping[str, Any]) -> dict[str, Any]:
        out = {}
        for col, value in row.items():
            if (table, col) in _JSON_COLUMNS and value is not None and not isinstance(value, str):
                value = json.dumps(value, sort_keys=True)
            elif (table, col) in _BOOL_COLUMNS and isinstance(value, bool):
                value = int(value)
            out[col] = value
        return out

    def _insert(self, conn: sqlite3.Connection, table: str, row: Mapping[str, Any],
                upsert_key: Sequence[str] | None = None) -> None:
        self._check_columns(table, row)
        row = self._encode(table, row)
        cols = list(row)
        quoted = ", ".join(f'"{c}"' for c in cols)
        marks = ", ".join("?" for _ in cols)
        sql = f"INSERT INTO {table} ({quoted}) VALUES ({marks})"
        if upsert_key:
            updates = [c for c in cols if c not in upsert_key]
            key = ", ".join(upsert_key)
            if updates:
                sets = ", ".join(f'"{c}" = excluded."{c}"' for c in updates)
                sql += f" ON CONFLICT ({key}) DO UPDATE SET {sets}"
            else:
                sql += f" ON CONFLICT ({key}) DO NOTHING"
        conn.execute(sql, [row[c] for c in cols])

    # -- writers, one per table -------------------------------------------------------
    def set_system_status(self, status: SystemStatus | str, detail: str = "") -> None:
        try:
            value = SystemStatus(status).value
        except ValueError:
            raise StateError(f"invalid system status {status!r}; "
                             f"allowed: {[s.value for s in SystemStatus]}") from None
        with self._write() as conn:
            self._insert(conn, "system_status",
                         {"status": value, "updated_at": _now(), "detail": detail})

    def write_heartbeat(self, thread: str, last_error: str | None = None,
                        at: str | None = None) -> None:
        with self._write() as conn:
            self._insert(conn, "heartbeats",
                         {"thread": thread, "last_beat": at or _now(), "last_error": last_error},
                         upsert_key=["thread"])

    def write_run(self, run: Mapping[str, Any]) -> None:
        """Adds a controller run, or updates it (threads started, last seen, ended), by run_id."""
        with self._write() as conn:
            self._insert(conn, "runs", run, upsert_key=["run_id"])

    def replace_quarantine(self, rows: Iterable[tuple[str, str, str, str]]) -> None:
        """Replaces the whole quarantine list with (ticker, check_failed, detail, since) rows."""
        rows = list(rows)
        with self._write() as conn:
            conn.execute("DELETE FROM quarantine")
            for ticker, check_failed, detail, since in rows:
                self._insert(conn, "quarantine", {"ticker": ticker, "check_failed": check_failed,
                                                  "detail": detail, "since": since})

    def replace_data_trims(self, rows: Iterable[tuple[str, str, str, str]]) -> None:
        """Replaces the whole trim list with (ticker, usable_from, reasons, since) rows."""
        rows = list(rows)
        with self._write() as conn:
            conn.execute("DELETE FROM data_trims")
            for ticker, usable_from, reasons, since in rows:
                self._insert(conn, "data_trims", {"ticker": ticker, "usable_from": usable_from,
                                                  "reasons": reasons, "since": since})

    def write_scan(self, scan: Mapping[str, Any]) -> None:
        row = {"created_at": _now(), **scan}
        with self._write() as conn:
            self._insert(conn, "scans", row, upsert_key=["scan_id"])

    def write_candidates(self, scan_id: str,
                         rows: Iterable[tuple[str, str, Mapping[str, Any]]]) -> None:
        """Replaces the candidates of one scan with (ticker, bucket, record) rows."""
        rows = list(rows)
        with self._write() as conn:
            conn.execute("DELETE FROM candidates WHERE scan_id = ?", (scan_id,))
            for ticker, bucket, record in rows:
                self._insert(conn, "candidates", {"scan_id": scan_id, "ticker": ticker,
                                                  "bucket": bucket, "record": record})

    def write_watchlist(self, entry: Mapping[str, Any]) -> None:
        with self._write() as conn:
            self._insert(conn, "watchlist", {"added_at": _now(), **entry}, upsert_key=["ticker"])

    def write_position(self, position: Mapping[str, Any]) -> None:
        """Opens a position, or updates it (for example on close), keyed by trade_id."""
        with self._write() as conn:
            self._insert(conn, "positions", position, upsert_key=["trade_id"])

    def write_learning(self, entry: Mapping[str, Any]) -> None:
        with self._write() as conn:
            self._insert(conn, "learning_log", entry)

    def write_retrain(self, entry: Mapping[str, Any]) -> None:
        with self._write() as conn:
            self._insert(conn, "retrain_log", {"timestamp": _now(), **entry})

    def write_drift_check(self, check: Mapping[str, Any]) -> None:
        """Adds a drift check, or updates it (the retrain it queued has run), keyed by
        model version and time."""
        with self._write() as conn:
            self._insert(conn, "drift_checks", check, upsert_key=["model_version", "checked_at"])

    def write_news_event(self, event: Mapping[str, Any]) -> None:
        """Adds a news event, or updates it (state change, acknowledgement), keyed by id."""
        with self._write() as conn:
            self._insert(conn, "news_events", event, upsert_key=["id"])

    def prune_news_events(self, ids: Iterable[str]) -> None:
        """Garbage collection (D77): deletes news events by id. An alert is kept permanently,
        so a list that names one is refused whole."""
        ids = list(ids)
        if not ids:
            return
        marks = ", ".join("?" for _ in ids)
        with self._write() as conn:
            alerted = [r[0] for r in conn.execute(
                f"SELECT id FROM news_events WHERE alerted_at IS NOT NULL AND id IN ({marks})", ids)]
            if alerted:
                raise ValueError(f"alerts are kept permanently; refusing to delete {alerted}")
            conn.execute(f"DELETE FROM news_events WHERE id IN ({marks})", ids)

    def prune_scans(self, scan_ids: Iterable[str]) -> None:
        """Garbage collection (D77): deletes cached scans and their candidates."""
        scan_ids = list(scan_ids)
        if not scan_ids:
            return
        marks = ", ".join("?" for _ in scan_ids)
        with self._write() as conn:
            conn.execute(f"DELETE FROM candidates WHERE scan_id IN ({marks})", scan_ids)
            conn.execute(f"DELETE FROM scans WHERE scan_id IN ({marks})", scan_ids)

    def write_sentiment(self, *, ticker: str, timestamp: str, source: str, score: float,
                        model_version: str) -> None:
        with self._write() as conn:
            self._insert(conn, "sentiment_log", {"ticker": ticker, "timestamp": timestamp,
                                                 "source": source, "score": score,
                                                 "model_version": model_version})

    def write_fundamentals(self, rows: Iterable[tuple[str, str, str, float | None]]) -> None:
        """Stores (ticker, as_of, metric, value) snapshot rows."""
        rows = list(rows)
        with self._write() as conn:
            for ticker, as_of, metric, value in rows:
                self._insert(conn, "fundamentals_snapshots",
                             {"ticker": ticker, "as_of": as_of, "metric": metric, "value": value},
                             upsert_key=["ticker", "as_of", "metric"])
