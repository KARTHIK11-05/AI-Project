"""The single entry point (TRD 12.1): `python -m ops.system_controller [--lock PATH]`.

Step 1, the single-instance lock (Task 5.10, D82). The lock is an operating-system lock on
`config.LOCK_PATH` (filelock, hard locks only), so it is released the moment its process
ends, however it ends: a lock left by a dead process cannot block a launch. The file beside
it, `<lock>.holder.json`, names the holder (pid and start time) and is only ever read to
say who holds the lock; a holder file found under a free lock was left by a dead process and
is reported as recovered. A second launch exits at once with `EXIT_LOCK_HELD` and a message
naming the holder and the lock file.

Steps 2-5, the boot (Task 5.12, D84), run while the lock is held: start the dashboard
(Streamlit) so progress is visible from the first second; run the self-test (D83), and on a
failure start nothing, set SHUTDOWN naming the failed check and, with the dashboard up, wait
for Ctrl+C so the Status page can show it; otherwise set RUNNING and start the four threads.
Each thread runs one `Worker` every interval, skips its cycle while `system_status` is
DOWNLOADING or MAINTENANCE (a heartbeat still shows it alive), and records an exception in
its heartbeat and carries on. A shutdown comes from SIGINT, SIGTERM or SIGBREAK, or from
SHUTDOWN written to `system_status`. The signal handler only records the request (no
database write inside a handler); the main thread then sets SHUTDOWN, each thread finishes
the cycle it is in and starts no other, the dashboard is stopped and the lock released.

The run record (Task 5.15, D92): each boot writes one `runs` row (pid, start, the dead holder
the lock found), marks when the threads start, updates `last_seen` every `RUN_SEEN_SECONDS`
while it waits, and writes the end and its reason ("shutdown: ...", "self-test failed at
...", or "error: ..." when an exception leaves the boot). A run with no end did not stop
cleanly; `ops/stability.py` reads the rows. A failed write is logged and never stops the run.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterator, Sequence

import filelock

import config
from core.calendar import IST
from core.state import StateStore, SystemStatus

log = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_LOCK_HELD = 1
EXIT_SELFTEST_FAILED = 2
HOLDER_SUFFIX = ".holder.json"
PAUSED = (SystemStatus.DOWNLOADING.value, SystemStatus.MAINTENANCE.value)
SIGNALS = ("SIGINT", "SIGTERM", "SIGBREAK")       # SIGBREAK is Ctrl+Break on Windows


class LockHeldError(Exception):
    """Another process holds the lock; `holder` is its holder file, or None if unreadable."""

    def __init__(self, path: Path, holder: dict | None):
        self.path, self.holder = path, holder
        who = (f"pid {holder['pid']}, started {holder.get('started_at', 'unknown')}"
               if holder else "holder unknown")
        super().__init__(f"another copy is already running ({who}); lock file {path}")


def holder_path(lock_path: Path | str) -> Path:
    lock_path = Path(lock_path)
    return lock_path.with_name(lock_path.name + HOLDER_SUFFIX)


def read_holder(lock_path: Path | str) -> dict | None:
    """The holder file beside `lock_path`, or None when it is missing or unreadable."""
    try:
        data = json.loads(holder_path(lock_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("pid"), int):
        return None
    return data


def _write_holder(lock_path: Path, holder: dict) -> None:
    path = holder_path(lock_path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(holder, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class InstanceLock:
    """The controller's lock. `acquire()` returns self or raises `LockHeldError`; also a
    context manager. `recovered` is the holder file a dead process left, if there was one."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else Path(config.LOCK_PATH)
        self.recovered: dict | None = None
        self._lock: filelock.BaseFileLock | None = None

    def acquire(self) -> "InstanceLock":
        if self._lock is not None:
            raise RuntimeError(f"{self.path} is already held by this InstanceLock")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = filelock.FileLock(self.path, blocking=False, thread_local=False,
                                 fallback_to_soft=False)
        try:
            lock.acquire()
        except filelock.Timeout:
            raise LockHeldError(self.path, read_holder(self.path)) from None
        try:
            self.recovered = read_holder(self.path)     # free lock + holder file: a dead holder
            _write_holder(self.path, {"pid": os.getpid(),
                                      "started_at": datetime.now(IST).isoformat(timespec="seconds")})
        except BaseException:
            lock.release()
            raise
        self._lock = lock
        return self

    def release(self) -> None:
        if self._lock is None:
            return
        try:
            holder_path(self.path).unlink(missing_ok=True)
        finally:
            self._lock.release()
            self._lock = None

    def __enter__(self) -> "InstanceLock":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


def wait_for_stop(lock: InstanceLock) -> None:
    """Holds the lock without booting until standard input closes or Ctrl+C (the lock tests'
    stand-in boot)."""
    print("press Ctrl+C to stop", flush=True)
    try:
        sys.stdin.read()
    except KeyboardInterrupt:
        pass


# --- The run record (Task 5.15, D92) ---------------------------------------------------

class RunLog:
    """This process's `runs` row. Every write is evidence only: one that fails is logged."""

    def __init__(self, store, *, recovered_pid: int | None = None,
                 clock: Callable[[], datetime] | None = None):
        self.store = store
        self.clock = clock or (lambda: datetime.now(IST))
        started = self._now()
        self.row = {"run_id": f"{os.getpid()}@{started}", "pid": os.getpid(),
                    "started_at": started, "recovered_pid": recovered_pid, "last_seen": started}
        self._seen = time.monotonic()
        self._write()

    def _now(self) -> str:
        return self.clock().astimezone(IST).isoformat(timespec="seconds")

    def _write(self, **changes) -> None:
        self.row.update(changes)
        try:
            self.store.write_run(dict(self.row))
        except Exception:                  # noqa: BLE001 - the record must not stop the system
            log.exception("the run record could not be written")

    def running(self) -> None:
        now = self._now()
        self._write(running_at=now, last_seen=now)

    def seen(self) -> None:
        """Updates last_seen at most every RUN_SEEN_SECONDS."""
        if time.monotonic() - self._seen >= config.RUN_SEEN_SECONDS:
            self._seen = time.monotonic()
            self._write(last_seen=self._now())

    def end(self, reason: str) -> None:
        now = self._now()
        self._write(last_seen=now, ended_at=now, end_reason=reason)


# --- Threads and shutdown (Task 5.12, D84) ---------------------------------------------

@dataclass(frozen=True)
class Worker:
    name: str                              # the thread's name and its heartbeat
    interval: float                        # seconds from the start of one cycle to the next
    task: Callable[[datetime], object]     # one cycle at `now`; writes its own heartbeat


def _status(store) -> dict | None:
    try:
        return store.get_system_status()
    except Exception:                      # noqa: BLE001 - a failed read must not end a thread
        log.exception("system_status could not be read")
        return None


def _is_shutdown(status: dict | None) -> bool:
    return bool(status) and status["status"] == SystemStatus.SHUTDOWN.value


class Controller:
    """Runs one thread per worker until a shutdown. `request_shutdown` is safe inside a signal
    handler: it only sets a flag. `wait()` returns once a shutdown is asked for, by that flag or
    by SHUTDOWN in `system_status`; `stop()` sets SHUTDOWN and joins every thread."""

    def __init__(self, workers: Sequence[Worker], *, store, poll: float | None = None,
                 clock: Callable[[], datetime] | None = None, run: RunLog | None = None):
        self.workers = tuple(workers)
        self.store = store
        self.run = run
        self.poll = config.CONTROLLER_POLL_SECONDS if poll is None else poll
        self.clock = clock or (lambda: datetime.now(IST))
        self.threads: list[threading.Thread] = []
        self.reason: str | None = None
        self._asked = threading.Event()
        self._stopped = False

    def start(self) -> None:
        # RUNNING first: a SHUTDOWN or DOWNLOADING left by the last run would stop or pause them
        self.store.set_system_status(SystemStatus.RUNNING,
                                     detail="threads: " + ", ".join(w.name for w in self.workers))
        for worker in self.workers:
            thread = threading.Thread(target=self._run, args=(worker,), name=worker.name, daemon=True)
            self.threads.append(thread)
            thread.start()
        if self.run is not None:
            self.run.running()

    def request_shutdown(self, reason: str) -> None:
        if self.reason is None:
            self.reason = reason
        self._asked.set()

    def shutdown_requested(self) -> bool:
        if self._asked.is_set():
            return True
        status = _status(self.store)
        if _is_shutdown(status):
            self.request_shutdown(f"system_status ({status['detail'] or 'no detail'})")
            return True
        return False

    def wait(self, *, watch_status: bool = True) -> None:
        """Blocks until a shutdown is asked for. A timed wait, so the main thread still runs
        signal handlers."""
        while not (self.shutdown_requested() if watch_status else self._asked.is_set()):
            if self.run is not None:
                self.run.seen()
            self._asked.wait(self.poll)

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._asked.set()
        detail = f"shutdown: {self.reason or 'stopped'}"
        self._ensure_shutdown(detail)
        for thread in self.threads:
            if thread.is_alive():
                print(f"waiting for {thread.name} to finish its task", flush=True)
            while thread.is_alive():
                thread.join(self.poll)
        self._ensure_shutdown(detail)      # a job may have put back the status it found

    def _ensure_shutdown(self, detail: str) -> None:
        if not _is_shutdown(_status(self.store)):
            self.store.set_system_status(SystemStatus.SHUTDOWN, detail=detail)

    def _stopping(self) -> bool:
        return self._asked.is_set() or _is_shutdown(_status(self.store))

    def _run(self, worker: Worker) -> None:
        while not self._stopping():
            started = time.monotonic()
            now = self.clock()
            status = _status(self.store)
            try:
                if status and status["status"] in PAUSED:
                    self.store.write_heartbeat(worker.name, at=now.isoformat())   # alive, paused
                else:
                    worker.task(now)
            except Exception as exc:       # noqa: BLE001 - recorded; the next cycle runs anyway
                log.exception("thread %s: the cycle failed", worker.name)
                try:
                    self.store.write_heartbeat(worker.name, last_error=f"{type(exc).__name__}: {exc}",
                                               at=now.isoformat())
                except Exception:          # noqa: BLE001
                    log.exception("thread %s: the heartbeat could not be written", worker.name)
            while not self._stopping():
                left = worker.interval - (time.monotonic() - started)
                if left <= 0:
                    break
                self._asked.wait(min(self.poll, left))


def news_cycle(store, *, now: datetime, **kwargs) -> dict:
    """One news cycle and the `news_agent` heartbeat, as `python -m agents.news_agent cycle`
    writes them; a crash is recorded, never raised."""
    from agents import news_agent
    start, result, error = time.perf_counter(), None, None
    try:
        result = news_agent.run_cycle(store=store, now=now, **kwargs)
    except Exception as exc:               # noqa: BLE001
        log.exception("news cycle failed")
        error = f"{type(exc).__name__}: {exc}"
    record = news_agent.cycle_record(result, at=now, seconds=time.perf_counter() - start, error=error)
    problems = [f"feeds failed: {', '.join(record['failures'])}"] if record["failures"] else []
    problems += [f"{record['errors']} stories failed"] if record["errors"] else []
    problems += [f"cycle failed: {error}"] if error else []
    store.write_heartbeat(news_agent.HEARTBEAT, last_error="; ".join(problems) or None,
                          at=now.isoformat())
    return record


def default_workers(store, *, reader=None, jobs=None) -> tuple[Worker, ...]:
    """The four threads of TRD 12.2: position monitor, watchlist monitor, news agent and
    maintenance. `reader` and `jobs` stand in for the lake and the maintenance jobs in tests."""
    from agents import maintenance, news_agent, position_monitor, watchlist_monitor
    last = {"positions": None}

    def positions(now):
        if position_monitor.run_once(store=store, now=now, reader=reader,
                                     last_run=last["positions"]) is not None:
            last["positions"] = now        # the once-after-the-close run needs the last one

    def watchlist(now):
        watchlist_monitor.run_once(store=store, now=now, reader=reader)

    def news(now):
        news_cycle(store, now=now, reader=reader)

    def upkeep(now):
        maintenance.run_due(store=store, now=now, jobs=jobs)

    return (Worker(position_monitor.HEARTBEAT, config.POSITION_MONITOR_INTERVAL_SECONDS, positions),
            Worker(watchlist_monitor.HEARTBEAT, config.WATCHLIST_MONITOR_INTERVAL_SECONDS, watchlist),
            Worker(news_agent.HEARTBEAT, config.NEWS_CYCLE_INTERVAL_SECONDS, news),
            Worker(maintenance.HEARTBEAT, config.MAINTENANCE_INTERVAL_SECONDS, upkeep))


def start_dashboard(*, port: int | None = None, popen=subprocess.Popen):
    """Streamlit on localhost only (Streamlit's default listens on every interface), headless,
    with its usage statistics off."""
    return popen([sys.executable, "-m", "streamlit", "run", str(config.ROOT / "app.py"),
                  "--server.headless", "true", "--server.address", "localhost",
                  "--server.port", str(port or config.DASHBOARD_PORT),
                  "--browser.gatherUsageStats", "false"], cwd=config.ROOT)


def stop_dashboard(proc) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=config.DASHBOARD_STOP_SECONDS)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


@contextmanager
def signal_handlers(on_signal: Callable[[str], None]) -> Iterator[None]:
    """SIGINT, SIGTERM and SIGBREAK call `on_signal(name)`; the old handlers come back after."""
    previous = {}

    def handler(signum, frame):
        on_signal(signal.Signals(signum).name)

    try:
        for name in SIGNALS:
            sig = getattr(signal, name, None)
            if sig is not None:
                previous[sig] = signal.signal(sig, handler)
        yield
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)


def boot(lock: InstanceLock | None, *, store=None, dashboard=start_dashboard,
         stop_dashboard: Callable = stop_dashboard, selftest: Callable | None = None,
         workers: Sequence[Worker] | None = None, signals: bool = True, poll: float | None = None,
         hold_on_failure: bool | None = None) -> int:
    """TRD 12.1 steps 2-5 while `lock` is held. Returns EXIT_OK after a clean shutdown, or
    EXIT_SELFTEST_FAILED when the self-test stopped the boot. `selftest(store)` and the
    workers stand in for the real ones in tests."""
    store = store if store is not None else StateStore()
    recovered = getattr(lock, "recovered", None)
    run = RunLog(store, recovered_pid=recovered.get("pid") if recovered else None)
    controller = Controller(workers if workers is not None else default_workers(store),
                            store=store, poll=poll, run=run)
    proc = None
    ended = None
    try:
        proc = dashboard() if dashboard is not None else None
        with signal_handlers(controller.request_shutdown) if signals else nullcontext():
            if proc is not None:
                print(f"dashboard: http://localhost:{config.DASHBOARD_PORT}", flush=True)
            print("self-test ...", flush=True)
            if selftest is None:
                from ops.selftest import run_selftest
                result = run_selftest(store=store)
            else:
                result = selftest(store)
            print(result.summary(), flush=True)
            if not result.passed:
                failed = result.checks[-1]
                ended = f"self-test failed at {failed.name}: {failed.detail}"
                store.set_system_status(SystemStatus.SHUTDOWN, detail=ended)
                print(f"self-test FAILED at {failed.name}: nothing was started", flush=True)
                hold = proc is not None if hold_on_failure is None else hold_on_failure
                if hold:
                    print("the dashboard stays up to show it; press Ctrl+C to stop", flush=True)
                    controller.wait(watch_status=False)
                return EXIT_SELFTEST_FAILED
            controller.start()
            print(f"RUNNING: {', '.join(t.name for t in controller.threads)}; press Ctrl+C to stop",
                  flush=True)
            controller.wait()
            print(f"shutting down ({controller.reason}): each thread finishes its current task",
                  flush=True)
            controller.stop()
            ended = f"shutdown: {controller.reason or 'stopped'}"
            print("stopped cleanly", flush=True)
            return EXIT_OK
    except BaseException as exc:
        ended = f"error: {type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            if controller.threads:
                controller.stop()          # does nothing after a clean stop
            if proc is not None:
                stop_dashboard(proc)
        finally:
            run.end(ended or "error: the boot ended without a reason")


_default_boot = boot


def main(argv=None, *, boot: Callable[[InstanceLock], int | None] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ops.system_controller",
                                     description="Start the trading system (one copy at a time).")
    parser.add_argument("--lock", type=Path, default=None,
                        help=f"lock file (default {config.LOCK_PATH})")
    args = parser.parse_args(argv)
    lock = InstanceLock(args.lock)
    try:
        lock.acquire()
    except LockHeldError as exc:
        print(exc, file=sys.stderr)
        return EXIT_LOCK_HELD
    try:
        print(f"holding the lock as pid {os.getpid()}: {lock.path}", flush=True)
        if lock.recovered:
            print(f"recovered a stale lock left by pid {lock.recovered['pid']}", flush=True)
        code = (boot or _default_boot)(lock)
    finally:
        lock.release()
    return EXIT_OK if code is None else code


if __name__ == "__main__":
    raise SystemExit(main())
