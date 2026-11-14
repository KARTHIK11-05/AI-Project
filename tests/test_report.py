"""Task 1.19: deterministic Markdown backtest reports (TRD 8.3)."""
import re

import pandas as pd
import pytest

import config
from conftest import FakeReader
from research.harness import performance_summary, run_backtest
from research.report import render_backtest, write_backtest_report
from test_harness_sim import Recorder, events, folds, frames, run  # noqa: F401  (fixtures)

pytestmark = pytest.mark.phase1

UNIVERSE_DATE = "2026-11-13"


@pytest.fixture(scope="module")
def text(run):
    return render_backtest(run[1], universe_date=UNIVERSE_DATE)


@pytest.mark.gate
def test_determinism(tmp_path, frames, events, folds):
    """Two runs on the same inputs give byte-identical report files."""
    paths = []
    for k in (1, 2):
        report = run_backtest(Recorder(), events, folds, reader=FakeReader(frames))
        paths.append(write_backtest_report(report, tmp_path / f"run{k}.md",
                                           universe_date=UNIVERSE_DATE))
    assert paths[0].read_bytes() == paths[1].read_bytes()
    assert b"\r\n" not in paths[0].read_bytes()


def test_report_prints_survivorship_note(text):
    assert (f"Universe as of {UNIVERSE_DATE}; delisted companies excluded; "
            "results are optimistic by an unknown amount.") in text


def test_report_prints_event_and_config_hashes(text, run):
    report = run[1]
    assert report.event_table_hash in text
    assert config.config_hash() in text


def test_report_states_2011_13_is_training_only(text):
    assert "2011-13 can only ever be training data" in text
    assert "### 2011-16" not in text


def test_report_states_stage5_not_in_backtest(text):
    assert "Stage 5" in text and "not in the backtest" in text


def test_report_has_one_table_per_tested_regime(text, run):
    summary = run[1].summary
    regimes = [r for r in summary.index if r != "overall"]
    assert regimes
    for regime in regimes:
        section = text.split(f"### {regime}\n", 1)[1].split("\n### ", 1)[0]
        n = summary.loc[regime, "trades"]
        assert f"| {n} |" in section


def test_report_lists_every_fold_with_its_threshold(text, run):
    for result in run[1].folds:
        line = next(l for l in text.splitlines() if l.startswith(f"| {result.fold.name} |"))
        assert f"{result.threshold:.2f}" in line
        assert f"| {result.n_taken} |" in line


def test_report_overall_numbers_match_the_summary(text, run):
    row = run[1].summary.loc["overall"]
    overall = text.split("## Overall\n", 1)[1].split("\n## ", 1)[0]
    for value in (f"{row['expectancy_r']:+.3f}", f"{row['win_rate'] * 100:.1f}%",
                  f"{row['ci_low']:+.3f} to {row['ci_high']:+.3f}",
                  f"{row['max_drawdown_pct']:.1f}%"):
        assert value in overall


def test_report_has_no_timestamps(text):
    assert not re.search(r"\d{1,2}:\d{2}", text)


def test_report_of_no_trades_says_so(frames, events, folds):
    class Never(Recorder):
        def predict_proba(self, events):
            return pd.Series(0.0, index=events.index)

    report = run_backtest(Never(), events, folds[:1], reader=FakeReader(frames))
    report.trades = report.trades.iloc[0:0]
    report.summary = performance_summary(report.trades)
    text = render_backtest(report, universe_date=UNIVERSE_DATE)
    assert "n/a" in text and "No trades." in text


def test_default_path_and_universe_date(tmp_path, monkeypatch, run):
    universe = tmp_path / "universe.csv"
    universe.write_text("isin,ticker,exchange,listed_on,nse_symbol,bse_symbol,bse_code,name,as_of\n"
                        "INE000000001,A.NS,NSE,NSE,A,,,A LTD,2026-10-01\n", encoding="utf-8")
    monkeypatch.setattr(config, "UNIVERSE_PATH", universe)
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    path = write_backtest_report(run[1])
    assert path == tmp_path / "reports" / "backtest_recorder.md"
    assert "Universe as of 2026-10-01;" in path.read_text(encoding="utf-8")
