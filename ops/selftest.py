"""The boot self-test (TRD 12.1 step 3, Task 5.11, D83): `python -m ops.selftest [--db PATH]`.

The checks run in `CHECKS` order and stop at the first failure, which stops the boot:

- config:      `config.validate` passes on the values in memory.
- lake:        the benchmark's prices read through `data.db.get_ohlcv`.
- champion:    `champion.json` loads its model, which scores `ops/selftest_event.json` (a
               fixed event's features) with a probability in [0, 1].
- calibration: the rest of the scoring kit loads (`decision.scanner.load_kit`: calibration,
               SMC delta, analog pool, threshold, medians) and calibrates that probability.
- sqlite:      the state store takes a write and reads it back.
- news:        every feed in `config.NEWS_FEEDS` answers with items.
- ollama:      Ollama answers and has `config.NEWS_LLM_MODEL`.

The result goes to the `selftest` heartbeat, which the Status page shows: `last_error` is
None after a pass, else "<check>: <detail>". A store that refuses that write was already
reported by the sqlite check, so the self-test never raises.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

import pandas as pd

import config
from core.calendar import IST
from core.state import StateStore

CHECKS = ("config", "lake", "champion", "calibration", "sqlite", "news", "ollama")
SELFTEST_THREAD = "selftest"
FIXTURE_PATH = Path(__file__).with_name("selftest_event.json")
EXIT_OK = 0
EXIT_FAILED = 1


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class SelfTestResult:
    checks: tuple[Check, ...]          # in CHECKS order, up to and including the first failure

    @property
    def passed(self) -> bool:
        return len(self.checks) == len(CHECKS) and all(c.passed for c in self.checks)

    @property
    def failed(self) -> str | None:
        return next((c.name for c in self.checks if not c.passed), None)

    def not_run(self) -> tuple[str, ...]:
        return CHECKS[len(self.checks):]

    def summary(self) -> str:
        lines = [f"{c.name}: {'ok' if c.passed else 'FAILED'} ({c.detail})" for c in self.checks]
        if self.not_run():
            lines.append("not run: " + ", ".join(self.not_run()))
        return "\n".join(lines)


def fixture_event() -> pd.DataFrame:
    """The fixed event the champion scores: one row, ticker, signal_date and the features."""
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    row = {"ticker": data["ticker"], "signal_date": pd.Timestamp(data["signal_date"]),
           **{c: data["features"][c] for c in config.FEATURE_COLUMNS}}
    return pd.DataFrame([row])


def _probability(value) -> float:
    p = float(value)
    if not (math.isfinite(p) and 0.0 <= p <= 1.0):
        raise ValueError(f"probability {p!r} is not in [0, 1]")
    return p


def run_selftest(*, store: StateStore, now: datetime | None = None, reader=None,
                 registry_root: Path | None = None, feeds=None, fetch=None,
                 get: Callable | None = None) -> SelfTestResult:
    """Runs the checks (the network ones through `fetch` and `get` when given) and writes
    the `selftest` heartbeat."""
    now = now or datetime.now(IST)
    state: dict = {}

    def check_config() -> str:
        config.validate(vars(config))
        return f"{len(config.PARAMETER_SPEC)} parameters valid"

    def check_lake() -> str:
        from data.db import get_ohlcv
        day = now.date()
        bars = (reader or get_ohlcv)(config.BENCHMARK_TICKER, None, day, day)
        if bars.empty:
            raise ValueError(f"{config.BENCHMARK_TICKER} has no prices")
        return f"{config.BENCHMARK_TICKER} prices to {bars.index[-1].date()}"

    def check_champion() -> str:
        from models import registry
        champion = registry.read_champion(root=registry_root)
        model = registry.load_champion(root=registry_root)
        state["p_raw"] = _probability(model.predict_proba(fixture_event()).iloc[0])
        return f"{champion.model_name} {champion.version} scores the fixture event {state['p_raw']:.3f}"

    def check_calibration() -> str:
        from decision.scanner import load_kit
        kit = load_kit(registry_root)
        p_cal = _probability(kit.calibration.transform([state["p_raw"]])[0])
        _probability(kit.delta.adjust(p_cal, "neutral"))
        return f"calibrated {p_cal:.3f}; threshold {kit.threshold}, {len(kit.pool)} analogs"

    def check_sqlite() -> str:
        at = now.isoformat(timespec="seconds")
        store.write_heartbeat(SELFTEST_THREAD, "self-test running", at=at)
        rows = store.query("SELECT last_beat FROM heartbeats WHERE thread = ?", (SELFTEST_THREAD,))
        if not rows or rows[0]["last_beat"] != at:
            raise RuntimeError("the write did not read back")
        return f"writable: {getattr(store, 'path', 'state store')}"

    def check_news() -> str:
        from agents.news_agent import feed_list, fetch_feeds
        listed = feed_list() if feeds is None else tuple(feeds)
        result = fetch_feeds(listed, fetch=fetch, now=now)
        if result.failures:
            raise RuntimeError("; ".join(f"{f.outlet}: {f.reason}" for f in result.failures))
        return f"{len(listed)} feeds answered"

    def check_ollama() -> str:
        if get is None:
            import requests
            fetch_get = requests.get
        else:
            fetch_get = get
        parts = urlsplit(config.NEWS_LLM_URL)
        resp = fetch_get(f"{parts.scheme}://{parts.netloc}/api/tags",
                         timeout=config.NEWS_LLM_TIMEOUT_SECONDS)
        resp.raise_for_status()
        models = {m.get("name") for m in resp.json().get("models", [])}
        if config.NEWS_LLM_MODEL not in models:
            raise RuntimeError(f"Ollama answers but has no {config.NEWS_LLM_MODEL} "
                               f"(has {', '.join(sorted(m for m in models if m)) or 'none'})")
        return f"Ollama has {config.NEWS_LLM_MODEL}"

    steps = {"config": check_config, "lake": check_lake, "champion": check_champion,
             "calibration": check_calibration, "sqlite": check_sqlite, "news": check_news,
             "ollama": check_ollama}
    done: list[Check] = []
    for name in CHECKS:
        try:
            done.append(Check(name, True, steps[name]()))
        except Exception as exc:          # noqa: BLE001 - every failure is reported, none raised
            done.append(Check(name, False, f"{type(exc).__name__}: {exc}"))
            break
    result = SelfTestResult(tuple(done))
    failed = None if result.passed else f"{done[-1].name}: {done[-1].detail}"
    try:
        store.write_heartbeat(SELFTEST_THREAD, failed, at=now.isoformat(timespec="seconds"))
    except Exception:                     # noqa: BLE001 - the sqlite check has reported it
        pass
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ops.selftest",
                                     description="Run the boot self-test once and print each check.")
    parser.add_argument("--db", type=Path, default=None,
                        help=f"state store (default {config.STATE_DB_PATH})")
    args = parser.parse_args(argv)
    result = run_selftest(store=StateStore(args.db))
    print(result.summary())
    print("self-test passed" if result.passed else f"self-test FAILED at {result.failed}")
    return EXIT_OK if result.passed else EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
