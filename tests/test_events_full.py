"""Task 2.2: the full event table from 2011 and its counts report (TRD 7.3, 9.4, D30)."""
import numpy as np
import pandas as pd
import pytest

import config
from conftest import FakeReader
from features.events import EVENT_COLUMNS, LABELLED_OUTCOMES, event_table_hash, load_event_table
from research import baseline
from research.harness import make_folds, split_fold
from research.report import render_event_counts, write_event_counts
from test_events import frames as event_frames  # noqa: F401  (fixture: synthetic universe)

pytestmark = pytest.mark.phase2

DAYS = pd.bdate_range("2011-01-03", "2026-10-30", name="date")


def _trailing_std(returns, horizon):
    return float(returns.std() * horizon ** 0.5 * 100)


def _events(days=DAYS, step=3):
    """One event every `step` trading days, exits 1 to LABEL_WINDOW_DAYS + 1 days later."""
    pos = np.arange(0, len(days) - config.LABEL_WINDOW_DAYS - 2, step)
    hold = 1 + pos % (config.LABEL_WINDOW_DAYS + 1)
    outcome = np.array(["target", "stop", "stop", "timeout"])[pos % 4]
    return pd.DataFrame({
        "event_id": [f"T{p % 5}:{d:%Y-%m-%d}" for p, d in zip(pos, days[pos])],
        "ticker": [f"T{p % 5}.NS" for p in pos],
        "signal_date": days[pos],
        "exit_date": days[pos + hold],
        "outcome": outcome,
        "label": (outcome == "target").astype("int64"),
        "r_multiple": np.where(outcome == "target", 2.9, -1.1),
    })


# --- the cut at the last resolvable date ------------------------------------------------

def test_no_event_after_last_resolvable_date():
    """A signal on or after the trading day LABEL_WINDOW_DAYS + 1 before the calendar's end
    cannot have its whole label window, so only its quick outcomes could be in the table;
    the saved table leaves all of them out. The bound is the holdout's test end."""
    events = pd.DataFrame({"event_id": [f"T:{d:%Y-%m-%d}" for d in DAYS], "signal_date": DAYS})
    kept = baseline.resolvable(events, DAYS)
    bound = DAYS[-(config.LABEL_WINDOW_DAYS + 1)]
    assert kept["signal_date"].max() == DAYS[-(config.LABEL_WINDOW_DAYS + 2)]
    assert (kept["signal_date"] < bound).all()
    assert len(events) - len(kept) == int((events["signal_date"] >= bound).sum()) > 0
    assert bound == make_folds(DAYS, include_holdout=True)[-1].test_end
    # the last kept signal's longest trade exits on the calendar's last day
    last = DAYS.searchsorted(kept["signal_date"].max())
    assert last + 1 + config.LABEL_WINDOW_DAYS == len(DAYS) - 1
    assert list(kept.index) == list(events.index[:len(kept)])        # order and rows kept


def test_resolvable_uses_the_sorted_calendar():
    events = _events()
    assert baseline.resolvable(events, DAYS[::-1]).equals(baseline.resolvable(events, DAYS))


def test_build_events_applies_the_cut(tmp_path, event_frames, monkeypatch):  # noqa: F811
    """The saved table is the frozen build minus unresolvable signals, against the
    benchmark calendar read with the same as-of."""
    monkeypatch.setattr(baseline, "garch_vol_forecast", _trailing_std)
    tickers = [t for t in event_frames if t != config.BENCHMARK_TICKER]
    reader = FakeReader(event_frames)
    bench = event_frames[config.BENCHMARK_TICKER]
    asof = bench.index[700]                                  # mid-series: later data exists
    raw = baseline.build_event_table(tickers, asof=asof, reader=reader,
                                     vol_forecast=_trailing_std)
    table, digest = baseline.build_events(tmp_path / "e.parquet", tickers=tickers, asof=asof,
                                          reader=reader)
    days = bench.index[bench.index <= asof]
    bound = days[-(config.LABEL_WINDOW_DAYS + 1)]
    assert (raw["signal_date"] >= bound).any()               # the synthetic data has a tail
    expected = raw[raw["signal_date"] < bound].reset_index(drop=True)
    pd.testing.assert_frame_equal(table, expected)
    assert digest == event_table_hash(expected) == load_event_table(tmp_path / "e.parquet")[1]


# --- the counts report (the build's run log) ---------------------------------------------

def test_event_hash_recorded_in_run_log(tmp_path):
    events = _events()
    digest = event_table_hash(events)
    path = write_event_counts(events, digest, tmp_path / "event_counts.md", trading_days=DAYS,
                              universe_date="2026-11-13")
    text = path.read_text(encoding="utf-8")
    assert f"- Event table hash: `{digest}`" in text
    assert f"- Config hash: `{config.config_hash()}`" in text
    assert "2026-11-13" in text                                # survivorship note
    assert b"\r\n" not in path.read_bytes()


def test_counts_report_matches_the_splitter(tmp_path):
    events = _events()
    text = render_event_counts(events, event_table_hash(events), trading_days=DAYS,
                               universe_date="2026-11-13")
    for fold in make_folds(DAYS, include_holdout=True):
        split = split_fold(events, fold)
        row = (f"| {fold.name} | {fold.score_start.date()} to {fold.test_end.date()} "
               f"| {len(split.train)} | {len(split.fit)} | {len(split.validation)} "
               f"| {len(split.test)} |")
        assert row in text, row
    holdout = make_folds(DAYS, include_holdout=True)[-1]
    gap = int(((events["signal_date"] >= holdout.test_start)
               & (events["signal_date"] < holdout.score_start)).sum())
    assert f"not scored (D28): {gap}" in text


def test_counts_report_per_year(tmp_path):
    events = _events()
    text = render_event_counts(events, event_table_hash(events), trading_days=DAYS,
                               universe_date="2026-11-13")
    for year, rows in events.groupby(events["signal_date"].dt.year):
        n = rows["outcome"].value_counts()
        line = (f"| {year} | {len(rows)} | {n.get('target', 0)} | {n.get('stop', 0)} "
                f"| {n.get('timeout', 0)} | {rows['label'].mean() * 100:.1f}% |")
        assert line in text, line
    total = f"| Total | {len(events)} |"
    assert total in text


def test_counts_report_is_deterministic():
    events = _events()
    digest = event_table_hash(events)
    first = render_event_counts(events, digest, trading_days=DAYS, universe_date="2026-11-13")
    again = render_event_counts(events.iloc[::-1], digest, trading_days=DAYS[::-1],
                                universe_date="2026-11-13")
    assert first == again


def test_counts_report_flags_a_thin_fold():
    """A fold whose test period has fewer than THRESHOLD_MIN_TRADES events is flagged for
    the owner (Task 2.2 acceptance)."""
    events = _events()
    fold2 = make_folds(DAYS)[1]
    thin = events[~((events["signal_date"] >= fold2.test_start)
                    & (events["signal_date"] < fold2.test_end))
                  | (events.index % 50 == 0)]
    text = render_event_counts(thin, event_table_hash(thin), trading_days=DAYS,
                               universe_date="2026-11-13")
    assert "**Too few:** fold2" in text
    ok = render_event_counts(events, event_table_hash(events), trading_days=DAYS,
                             universe_date="2026-11-13")
    assert "Too few" not in ok


def test_main_writes_the_counts_report(tmp_path, monkeypatch, stub_snapshot):
    calls = []
    monkeypatch.setattr(config, "EVENTS_PATH", tmp_path / "events.parquet")
    monkeypatch.setattr(baseline, "build_events", lambda path, asof=None: (pd.DataFrame(), "h"))
    monkeypatch.setattr(baseline, "write_event_counts",
                        lambda events, digest: calls.append(("counts", digest)))

    class Report:
        model_name = "rule_baseline"
        summary = pd.DataFrame({"trades": [0], "expectancy_r": [float("nan")]}, index=["overall"])

    monkeypatch.setattr(baseline, "run_baseline", lambda events: Report())
    assert baseline.main([]) == 0
    assert calls == [("counts", "h")]


# --- the real table (needs the lake and events.parquet) ----------------------------------

@pytest.mark.slow
def test_full_event_table_schema():
    assert config.EVENTS_PATH.exists(), "build the event table first: python -m research.baseline --rebuild"
    events, digest = load_event_table()
    assert list(events.columns) == list(EVENT_COLUMNS)
    assert events["event_id"].is_unique
    assert events["signal_date"].is_monotonic_increasing
    assert events["signal_date"].min().year == 2011
    assert set(events["outcome"]) <= set(LABELLED_OUTCOMES)
    assert set(events["label"]) == {0, 1}
    assert (events["label"] == (events["outcome"] == "target")).all()
    assert (events["exit_date"] > events["signal_date"]).all()
    assert events[list(config.FEATURE_COLUMNS)].notna().mean().min() > 0.5
    holdout = make_folds(include_holdout=True)[-1]
    assert events["signal_date"].max() < holdout.test_end
    for fold in make_folds(include_holdout=True):
        assert len(split_fold(events, fold).test) >= config.THRESHOLD_MIN_TRADES, fold.name
    text = (config.REPORTS_DIR / "event_counts.md").read_text(encoding="utf-8")
    assert f"- Event table hash: `{digest}`" in text
