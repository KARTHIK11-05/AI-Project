"""Task 5.12: the threads and graceful shutdown (TRD 12.1 steps 2-5, 12.2, D84).

The controller's threads run real `Worker`s on a real state store in tmp_path, with short
intervals. A shutdown is asked for the three ways the running system sees one: a signal (a
real SIGINT raised in this process), `Controller.request_shutdown`, and SHUTDOWN written to
`system_status` (as the dashboard would).
"""
from __future__ import annotations

import _thread
import signal
import threading
import time
from datetime import datetime

import pandas as pd
import pytest

from agents import maintenance, news_agent, position_monitor, watchlist_monitor
from core.calendar import IST
from core.state import StateStore, SystemStatus
from ops import system_controller as sc
from ops.selftest import CHECKS, Check, SelfTestResult

pytestmark = pytest.mark.phase5

WAIT = 30            # seconds any single wait in these tests may take before it fails
POLL = 0.01
NOW = datetime(2026, 11, 26, 11, 0, tzinfo=IST)        # a Thursday, market open
PASSED = SelfTestResult(tuple(Check(name, True, "ok") for name in CHECKS))
FAILED = SelfTestResult((Check("config", True, "ok"), Check("lake", False, "no prices")))


def _until(condition, what):
    deadline = time.monotonic() + WAIT
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(POLL)


def _status(store):
    return store.get_system_status()["status"]


def _beat(store, thread):
    rows = store.query("SELECT * FROM heartbeats WHERE thread = ?", (thread,))
    return rows[0] if rows else None


@pytest.fixture
def store(tmp_path):
    return StateStore(tmp_path / "state.sqlite")


@pytest.fixture
def clean_wakeup_fd():
    """An event loop in an earlier test can leave Python's signal wakeup pointed at a socket it
    has closed; a real signal then reports an error writing to it. The controller sets no
    wakeup, so these tests start without one and put the old one back."""
    old = signal.set_wakeup_fd(-1)
    yield
    try:
        signal.set_wakeup_fd(old)
    except (ValueError, OSError):
        pass


class Counting:
    """A task that counts its cycles and writes its heartbeat, as the agents do."""

    def __init__(self, store, name="counting", fail_first=0):
        self.store, self.name, self.fail_first = store, name, fail_first
        self.calls = 0

    def __call__(self, now):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise RuntimeError(f"boom {self.calls}")
        self.store.write_heartbeat(self.name, at=now.isoformat())


class Blocking:
    """A task that holds the thread mid-cycle until released, then writes its result."""

    def __init__(self, store):
        self.store = store
        self.entered, self.release = threading.Event(), threading.Event()
        self.calls = 0

    def __call__(self, now):
        self.calls += 1
        self.entered.set()
        assert self.release.wait(WAIT), "never released"
        self.store.write_heartbeat("blocking.result", last_error=f"call {self.calls}")


def _controller(store, *workers):
    return sc.Controller(workers, store=store, poll=POLL)


@pytest.mark.gate
def test_shutdown_finishes_task(store):
    """A shutdown issued mid-task lets the task complete and its write land before exit."""
    task = Blocking(store)
    controller = _controller(store, sc.Worker("blocking", 0.01, task))
    controller.start()
    assert task.entered.wait(WAIT)
    controller.request_shutdown("SIGINT")                 # what the signal handler does
    stopper = threading.Thread(target=lambda: (controller.wait(), controller.stop()))
    stopper.start()
    time.sleep(0.2)
    assert stopper.is_alive()                              # waiting on the task, not killing it
    assert _beat(store, "blocking.result") is None
    task.release.set()
    stopper.join(WAIT)
    assert not stopper.is_alive()
    assert _beat(store, "blocking.result")["last_error"] == "call 1"      # the write landed
    assert task.calls == 1                                 # and no new cycle started
    assert not any(t.is_alive() for t in controller.threads)
    status = store.get_system_status()
    assert status["status"] == "SHUTDOWN" and "SIGINT" in status["detail"]


def test_a_real_signal_shuts_the_boot_down(store, clean_wakeup_fd):
    """SIGINT raised in this process reaches the boot's handler; the boot returns 0, the
    task in progress finishes, and the old handler is put back."""
    task = Blocking(store)
    before = signal.getsignal(signal.SIGINT)

    def interrupt():
        task.entered.wait(WAIT)                        # sent anyway, so a bug fails, never hangs
        _thread.interrupt_main(signal.SIGINT)          # delivered to the main thread as a signal
        time.sleep(0.2)
        task.release.set()

    threading.Thread(target=interrupt, daemon=True).start()
    code = sc.boot(None, store=store, dashboard=None, selftest=lambda s: PASSED,
                   workers=[sc.Worker("blocking", 0.01, task)], poll=POLL)
    assert task.entered.is_set() and code == sc.EXIT_OK
    assert _beat(store, "blocking.result") is not None and task.calls == 1
    assert _status(store) == "SHUTDOWN" and "SIGINT" in store.get_system_status()["detail"]
    assert signal.getsignal(signal.SIGINT) is before


def test_all_four_threads_heartbeat(store, monkeypatch):
    """The default workers run the real agents: each writes its own heartbeat, with no error."""
    days = pd.DatetimeIndex(pd.bdate_range("2026-01-01", NOW.date()), name="date")
    bench = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1},
                         index=days)
    reader = lambda ticker, start, end, asof: bench               # noqa: E731
    workers = sc.default_workers(store, reader=reader, jobs={})
    assert [w.name for w in workers] == [position_monitor.HEARTBEAT, watchlist_monitor.HEARTBEAT,
                                         news_agent.HEARTBEAT, maintenance.HEARTBEAT]
    workers = [sc.Worker(w.name, 0.05, w.task) for w in workers]
    controller = sc.Controller(workers, store=store, poll=POLL, clock=lambda: NOW)
    controller.start()
    try:
        _until(lambda: all(_beat(store, w.name) for w in workers), "four heartbeats")
    finally:
        controller.request_shutdown("test")
        controller.stop()
    assert [t.name for t in controller.threads] == [w.name for w in workers]
    for w in workers:
        beat = _beat(store, w.name)
        assert beat["last_beat"] == NOW.isoformat() and beat["last_error"] is None, beat


@pytest.mark.parametrize("paused", [SystemStatus.DOWNLOADING, SystemStatus.MAINTENANCE])
def test_threads_pause_during_downloading_and_maintenance(store, paused):
    task = Counting(store)
    controller = _controller(store, sc.Worker("counting", 0.01, task))
    controller.start()
    try:
        _until(lambda: task.calls >= 2, "two cycles")
        store.set_system_status(paused, detail="lake_refresh")
        time.sleep(0.1)                                    # a cycle in progress may finish
        frozen = task.calls
        beats = _beat(store, "counting")["last_beat"]
        time.sleep(0.3)
        assert task.calls == frozen                        # no cycle while paused
        assert _beat(store, "counting")["last_beat"] != beats    # but the thread is alive
        assert all(t.is_alive() for t in controller.threads)
        store.set_system_status(SystemStatus.RUNNING)
        _until(lambda: task.calls > frozen, "the thread to resume")
    finally:
        controller.request_shutdown("test")
        controller.stop()


def test_thread_exception_is_recorded_and_thread_keeps_running(store, caplog):
    task = Counting(store, fail_first=2)
    controller = _controller(store, sc.Worker("counting", 0.01, task))
    controller.start()
    try:
        _until(lambda: task.calls >= 4, "cycles after the failures")
        assert all(t.is_alive() for t in controller.threads)
        _until(lambda: _beat(store, "counting")["last_error"] is None, "a clean heartbeat")
    finally:
        controller.request_shutdown("test")
        controller.stop()
    logged = [r for r in caplog.records if r.exc_info and "boom" in str(r.exc_info[1])]
    assert len(logged) == 2 and all("counting" in r.getMessage() for r in logged)


def test_failure_heartbeat_names_the_exception(store):
    seen = []

    def task(now):
        seen.append(now)
        if len(seen) == 1:
            raise ValueError("bad price file")

    controller = sc.Controller([sc.Worker("flaky", 60, task)], store=store, poll=POLL,
                               clock=lambda: NOW)
    controller.start()
    try:
        _until(lambda: _beat(store, "flaky"), "the failure heartbeat")
    finally:
        controller.request_shutdown("test")
        controller.stop()
    beat = _beat(store, "flaky")
    assert beat["last_error"] == "ValueError: bad price file" and beat["last_beat"] == NOW.isoformat()
    assert len(seen) == 1                                  # a 60 s interval: no second cycle yet


def test_status_running_after_boot(store):
    task = Counting(store)
    calls = []

    def dashboard():
        calls.append("dashboard")
        return "proc"

    def selftest(s):
        calls.append("selftest")
        return PASSED

    def stop_dashboard(proc):
        calls.append(("stopped", proc))

    result = {}
    boot = threading.Thread(target=lambda: result.setdefault("code", sc.boot(
        None, store=store, dashboard=dashboard, stop_dashboard=stop_dashboard, selftest=selftest,
        workers=[sc.Worker("counting", 0.01, task)], signals=False, poll=POLL)), daemon=True)
    boot.start()
    try:
        _until(lambda: task.calls >= 1, "the first cycle")
        assert _status(store) == "RUNNING"
        assert calls == ["dashboard", "selftest"]           # dashboard first (TRD 12.1 step 2)
    finally:
        store.set_system_status(SystemStatus.SHUTDOWN, detail="dashboard")  # shutdown from outside
    boot.join(WAIT)
    assert not boot.is_alive() and result["code"] == sc.EXIT_OK
    assert calls[-1] == ("stopped", "proc")


def test_boot_clears_a_status_left_by_the_last_run(store):
    """A run that died mid-refresh leaves DOWNLOADING, and a clean one SHUTDOWN: either would
    pause or stop the new threads, so the boot sets RUNNING before starting them."""
    for left in (SystemStatus.DOWNLOADING, SystemStatus.SHUTDOWN):
        store.set_system_status(left)
        task = Counting(store)
        controller = _controller(store, sc.Worker("counting", 0.01, task))
        controller.start()
        try:
            _until(lambda: task.calls >= 1, f"a cycle after {left.value}")
        finally:
            controller.request_shutdown("test")
            controller.stop()


def test_selftest_failure_stops_the_boot(store):
    task = Counting(store)
    stopped = []
    code = sc.boot(None, store=store, dashboard=lambda: "proc", stop_dashboard=stopped.append,
                   selftest=lambda s: FAILED, workers=[sc.Worker("counting", 0.01, task)],
                   signals=False, poll=POLL, hold_on_failure=False)
    assert code == sc.EXIT_SELFTEST_FAILED
    assert task.calls == 0                                 # no thread started
    status = store.get_system_status()
    assert status["status"] == "SHUTDOWN" and "lake" in status["detail"]
    assert stopped == ["proc"]


def test_selftest_failure_keeps_the_dashboard_until_asked_to_stop(store, clean_wakeup_fd):
    """With the dashboard up, a failed boot waits for Ctrl+C so the owner can read the
    failed check on the Status page."""
    stopped, asked = [], threading.Event()

    def interrupt():
        time.sleep(0.3)
        asked.set()
        _thread.interrupt_main(signal.SIGINT)

    threading.Thread(target=interrupt, daemon=True).start()
    code = sc.boot(None, store=store, dashboard=lambda: "proc", stop_dashboard=stopped.append,
                   selftest=lambda s: FAILED, workers=[], poll=POLL)
    assert asked.is_set()                                  # it waited for the signal
    assert code == sc.EXIT_SELFTEST_FAILED and stopped == ["proc"]


def test_shutdown_survives_a_job_that_restores_the_status(store):
    """Maintenance puts back the status it found when its job ends; a shutdown asked for during
    the job must still stop the thread and leave SHUTDOWN."""
    entered, release = threading.Event(), threading.Event()

    def job(now):
        before = store.get_system_status()
        store.set_system_status(SystemStatus.MAINTENANCE, detail="retrain")
        entered.set()
        release.wait(WAIT)
        store.set_system_status(before["status"], detail=before["detail"])

    controller = _controller(store, sc.Worker("maintenance", 0.01, job))
    controller.start()
    assert entered.wait(WAIT)
    controller.request_shutdown("SIGTERM")
    stopper = threading.Thread(target=lambda: (controller.wait(), controller.stop()), daemon=True)
    stopper.start()
    try:
        _until(lambda: _status(store) == "SHUTDOWN", "stop() to write SHUTDOWN")
    finally:
        release.set()                                      # the job now puts back RUNNING
    stopper.join(WAIT)
    assert not stopper.is_alive()
    assert not any(t.is_alive() for t in controller.threads)
    status = store.get_system_status()
    assert status["status"] == "SHUTDOWN" and "SIGTERM" in status["detail"]


def test_dashboard_command(monkeypatch):
    seen = {}

    def popen(args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        return "proc"

    assert sc.start_dashboard(popen=popen) == "proc"
    args = seen["args"]
    assert args[1:4] == ["-m", "streamlit", "run"] and args[4].endswith("app.py")
    assert "--server.headless" in args and str(sc.config.DASHBOARD_PORT) in args
    assert args[args.index("--browser.gatherUsageStats") + 1] == "false"     # no telemetry
    assert args[args.index("--server.address") + 1] == "localhost"   # not reachable from the network


def test_main_returns_the_boot_code(tmp_path):
    assert sc.main(["--lock", str(tmp_path / "t.lock")], boot=lambda lock: sc.EXIT_SELFTEST_FAILED) \
        == sc.EXIT_SELFTEST_FAILED
    assert sc.main(["--lock", str(tmp_path / "t.lock")], boot=lambda lock: None) == sc.EXIT_OK
