"""Task 1.20: the Phase 1 baseline run (event table build, harness run, report)."""
import pandas as pd
import pytest

import config
from conftest import FakeReader
from features.events import load_event_table
from research import baseline
from test_events import frames as event_frames  # noqa: F401  (fixture: synthetic universe)
from test_rule_baseline import N_BARS, events, flags, frames  # noqa: F401  (fixtures)

pytestmark = pytest.mark.phase1


def _trailing_std(returns, horizon):
    return float(returns.std() * horizon ** 0.5 * 100)


def test_run_baseline_writes_the_report(tmp_path, frames, events):  # noqa: F811
    days = pd.bdate_range("2011-01-03", periods=N_BARS)
    path = tmp_path / "baseline.md"
    sample = events.iloc[::6]                                  # fewer events: a faster run
    report = baseline.run_baseline(sample, reader=FakeReader(frames), report_path=path,
                                   universe_date="2026-11-13", trading_days=days)
    text = path.read_text(encoding="utf-8")
    assert report.model_name == "rule_baseline"
    assert text.startswith("# Backtest: rule_baseline\n")
    assert [f.fold.name for f in report.folds] == ["fold1", "fold2", "fold3", "fold4"]
    for regime in report.summary.index.drop("overall"):
        assert f"### {regime}\n" in text
    assert report.event_table_hash in text


def test_build_events_saves_a_verified_table(tmp_path, event_frames, monkeypatch):  # noqa: F811
    monkeypatch.setattr(baseline, "garch_vol_forecast", _trailing_std)
    tickers = [t for t in event_frames if t != config.BENCHMARK_TICKER]
    path = tmp_path / "events.parquet"
    table, digest = baseline.build_events(path, tickers=tickers, asof=pd.Timestamp("2018-12-31"),
                                          reader=FakeReader(event_frames))
    loaded, stored = load_event_table(path)
    assert stored == digest and len(loaded) == len(table) > 0
    assert table["garch_vol_20"].notna().any()


def test_main_builds_only_when_asked_or_missing(tmp_path, monkeypatch, stub_snapshot):
    calls = []
    monkeypatch.setattr(config, "EVENTS_PATH", tmp_path / "events.parquet")
    monkeypatch.setattr(baseline, "build_events",
                        lambda path, asof=None: calls.append(("build", path, asof)) or (pd.DataFrame(), "h"))
    monkeypatch.setattr(baseline, "load_event_table",
                        lambda path: calls.append(("load", path)) or (pd.DataFrame(), "h"))

    class Report:
        model_name = "rule_baseline"
        summary = pd.DataFrame({"trades": [0], "expectancy_r": [float("nan")]}, index=["overall"])

    monkeypatch.setattr(baseline, "run_baseline", lambda events: calls.append(("run",)) or Report())
    monkeypatch.setattr(baseline, "write_event_counts",
                        lambda events, digest: calls.append(("counts", digest)))
    assert baseline.main([]) == 0                                 # no table yet: build it
    (tmp_path / "events.parquet").write_bytes(b"")
    assert baseline.main([]) == 0                                 # table exists: load it
    assert baseline.main(["--rebuild"]) == 0
    assert [c[0] for c in calls] == ["build", "counts", "run", "load", "counts", "run",
                                     "build", "counts", "run"]
    assert all(c[2] == "2026-11-25" for c in calls if c[0] == "build")   # the snapshot's date
    assert stub_snapshot == [True] * 3                            # research reads the snapshot
