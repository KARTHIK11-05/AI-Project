"""Task 5.10: the single-instance lock (TRD 12.1 step 1, D82).

The lock is an operating-system file lock, so it dies with its process; the file beside it
only names the holder. The launches here are real child processes running the controller's
`main` with `wait_for_stop` as the boot (the lock without the self-test or threads), each
with its own lock path under tmp_path. On Windows
the venv's python.exe is a launcher with a pid of its own, so a child's pid is read from what
it prints, never from `Popen.pid`.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import pytest

import config
from ops import system_controller as sc

pytestmark = pytest.mark.phase5

LAUNCH_TIMEOUT = 120      # seconds a child may take to start Python and import the controller

# Takes the lock, prints its pid, then dies hard: no release and no clean-up of any file.
DIE_HOLDING = "\n".join([
    "import os, signal, sys",
    "from ops.system_controller import InstanceLock",
    "lock = InstanceLock(sys.argv[1]).acquire()",
    "print(os.getpid(), flush=True)",
    "os.kill(os.getpid(), signal.SIGTERM)",
])


# The controller's command line with a boot that only holds the lock until stdin closes.
HOLD = "\n".join([
    "import sys",
    "from ops import system_controller as sc",
    "raise SystemExit(sc.main(sys.argv[1:], boot=sc.wait_for_stop))",
])


def _launch(lock_path):
    return [sys.executable, "-c", HOLD, "--lock", str(lock_path)]


def _controller(lock_path):
    return subprocess.Popen(_launch(lock_path),
                            cwd=config.ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def _holding_pid(proc) -> int:
    """The pid the controller says it holds the lock as, from its first line."""
    line = proc.stdout.readline()
    found = re.search(r"pid (\d+)", line)
    assert found, (line, proc.stderr.read() if proc.poll() is not None else "")
    return int(found.group(1))


def _finish(proc):
    proc.stdin.close()
    return proc.wait(timeout=LAUNCH_TIMEOUT)


@pytest.mark.gate
def test_duplicate_launch(tmp_path):
    lock_path = tmp_path / "trading.lock"
    first = _controller(lock_path)
    try:
        pid = _holding_pid(first)
        second = subprocess.run(_launch(lock_path),
                                cwd=config.ROOT, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                                timeout=LAUNCH_TIMEOUT)
        assert second.returncode == sc.EXIT_LOCK_HELD
        assert "already running" in second.stderr
        assert f"pid {pid}" in second.stderr
        assert str(lock_path) in second.stderr
        assert first.poll() is None                     # the first copy is untouched
    finally:
        assert _finish(first) == 0


def test_second_lock_in_the_same_process_is_refused(tmp_path):
    lock_path = tmp_path / "trading.lock"
    with sc.InstanceLock(lock_path):
        with pytest.raises(sc.LockHeldError, match=f"pid {os.getpid()}") as info:
            sc.InstanceLock(lock_path).acquire()
        assert info.value.holder["pid"] == os.getpid()


def test_stale_lock_from_dead_process_is_recovered(tmp_path):
    lock_path = tmp_path / "trading.lock"
    dead = subprocess.run([sys.executable, "-c", DIE_HOLDING, str(lock_path)], cwd=config.ROOT,
                          capture_output=True, text=True, timeout=LAUNCH_TIMEOUT)
    dead_pid = int(dead.stdout.split()[0])
    assert json.loads(sc.holder_path(lock_path).read_text(encoding="utf-8"))["pid"] == dead_pid

    lock = sc.InstanceLock(lock_path).acquire()
    try:
        assert lock.recovered["pid"] == dead_pid
        assert sc.read_holder(lock_path)["pid"] == os.getpid()
    finally:
        lock.release()


def test_lock_released_on_exit(tmp_path):
    lock_path = tmp_path / "trading.lock"
    with sc.InstanceLock(lock_path) as lock:
        assert sc.read_holder(lock_path)["pid"] == os.getpid()
        assert lock.recovered is None
    assert sc.read_holder(lock_path) is None
    sc.InstanceLock(lock_path).acquire().release()      # free again

    proc = _controller(lock_path)                       # a real launch that exits normally
    _holding_pid(proc)
    assert _finish(proc) == 0
    assert sc.read_holder(lock_path) is None
    sc.InstanceLock(lock_path).acquire().release()


def test_lock_released_when_boot_fails(tmp_path):
    lock_path = tmp_path / "trading.lock"

    def boot(lock):
        raise RuntimeError("boot broke")

    with pytest.raises(RuntimeError, match="boot broke"):
        sc.main(["--lock", str(lock_path)], boot=boot)
    assert sc.read_holder(lock_path) is None
    sc.InstanceLock(lock_path).acquire().release()


def test_main_reports_the_holder_and_runs_nothing(tmp_path, capsys):
    lock_path = tmp_path / "trading.lock"
    ran = []
    with sc.InstanceLock(lock_path):
        assert sc.main(["--lock", str(lock_path)], boot=ran.append) == sc.EXIT_LOCK_HELD
    assert ran == []
    err = capsys.readouterr().err
    assert "already running" in err and f"pid {os.getpid()}" in err


def test_main_hands_the_held_lock_to_boot(tmp_path):
    lock_path = tmp_path / "trading.lock"
    seen = []
    assert sc.main(["--lock", str(lock_path)], boot=lambda lock: seen.append(sc.read_holder(lock_path))) == 0
    assert seen[0]["pid"] == os.getpid()
    assert sc.read_holder(lock_path) is None


def test_unreadable_holder_file_is_reported_not_trusted(tmp_path):
    lock_path = tmp_path / "trading.lock"
    sc.holder_path(lock_path).write_text("not json", encoding="utf-8")
    assert sc.read_holder(lock_path) is None
    with sc.InstanceLock(lock_path) as lock:            # a damaged file never blocks a launch
        assert lock.recovered is None
        with pytest.raises(sc.LockHeldError, match=f"pid {os.getpid()}"):
            sc.InstanceLock(lock_path).acquire()


def test_default_lock_lives_in_the_repository():
    assert config.LOCK_PATH.is_relative_to(config.ROOT)
    assert sc.InstanceLock().path == config.LOCK_PATH
