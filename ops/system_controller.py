"""The single entry point (TRD 12.1): `python -m ops.system_controller [--lock PATH]`.

Step 1, the single-instance lock (Task 5.10, D82). The lock is an operating-system lock on
`config.LOCK_PATH` (filelock, hard locks only), so it is released the moment its process
ends, however it ends: a lock left by a dead process cannot block a launch. The file beside
it, `<lock>.holder.json`, names the holder (pid and start time) and is only ever read to
say who holds the lock; a holder file found under a free lock was left by a dead process and
is reported as recovered. A second launch exits at once with `EXIT_LOCK_HELD` and a message
naming the holder and the lock file.

The self-test (Task 5.11) and the threads and shutdown (Task 5.12) are the boot that runs
while the lock is held; until they exist the controller holds the lock until its input
closes or Ctrl+C.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable

import filelock

import config
from core.calendar import IST

EXIT_OK = 0
EXIT_LOCK_HELD = 1
HOLDER_SUFFIX = ".holder.json"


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
    """Holds the lock until standard input closes or Ctrl+C (replaced by Tasks 5.11-5.12)."""
    print("press Ctrl+C to stop", flush=True)
    try:
        sys.stdin.read()
    except KeyboardInterrupt:
        pass


def main(argv=None, *, boot: Callable[[InstanceLock], None] | None = None) -> int:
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
        (boot or wait_for_stop)(lock)
    finally:
        lock.release()
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
