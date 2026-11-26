"""D81: the frozen research copy of the price lake and the switch that makes research read it."""
from __future__ import annotations

import ast
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

import config
import data.downloader as downloader
from conftest import synthetic_ohlcv
from data import db, snapshot
from data.build_universe import UNIVERSE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
ASOF = date(2026, 11, 13)


def prices(seed=11, n=400):
    df = synthetic_ohlcv(n=n, seed=seed, start="2025-06-01")
    df.index = pd.bdate_range(end=ASOF, periods=n, name="date")
    return df


@pytest.fixture
def lakes(tmp_path, monkeypatch):
    live = tmp_path / "lake"
    for ticker, df in (("GOOD.NS", prices()), ("SHORT.NS", prices(n=50)),
                       (config.BENCHMARK_TICKER, prices(seed=3))):
        downloader.write_atomic(df.rename_axis("date").reset_index(), downloader.lake_path(ticker, live))
    universe = tmp_path / "universe.csv"
    pd.DataFrame([{c: "" for c in UNIVERSE_COLUMNS} | {"ticker": t, "as_of": "2026-11-13"}
                  for t in ("GOOD.NS", "SHORT.NS")]).to_csv(universe, index=False)
    research = tmp_path / "lake_research"
    monkeypatch.setattr(config, "LAKE_DIR", live)
    monkeypatch.setattr(config, "UNIVERSE_PATH", universe)
    monkeypatch.setattr(config, "RESEARCH_LAKE_DIR", research)
    monkeypatch.setattr(config, "RESEARCH_QUALITY_PATH", research / "quality.sqlite")
    yield live, research, tmp_path / "research_snapshot.md"
    db.use_research_lake(False)


def test_freeze_copies_the_lake_and_runs_the_gate_on_the_copy(lakes):
    live, research, report = lakes
    m = snapshot.freeze(decision_id="D81", report_path=report)
    assert m["asof"] == "2026-11-13" and m["files"] == 4             # 3 price files + universe
    assert m["quality"]["quarantined"] == 1 and m["quality"]["clean"] == 2   # GOOD and NIFTY
    assert sorted(p.name for p in research.glob("*.parquet")) == sorted(p.name for p in live.glob("*.parquet"))
    assert snapshot.verify(research) == m
    assert m["lake_digest"] in report.read_text(encoding="utf-8")


def test_verify_detects_a_changed_file(lakes):
    live, research, report = lakes
    snapshot.freeze(decision_id="D81", report_path=report)
    df = prices(seed=99)
    downloader.write_atomic(df.rename_axis("date").reset_index(), research / "GOOD.NS.parquet")
    with pytest.raises(snapshot.SnapshotError, match="changed"):
        snapshot.verify(research)


def test_replacing_a_snapshot_needs_a_new_decision_and_keeps_the_old_copy(lakes):
    live, research, report = lakes
    with pytest.raises(snapshot.SnapshotError, match="decision"):
        snapshot.freeze(decision_id=None, report_path=report)
    first = snapshot.freeze(decision_id="D81", report_path=report)
    with pytest.raises(snapshot.SnapshotError, match="already frozen under D81"):
        snapshot.freeze(decision_id="D81", report_path=report)
    df = prices(seed=5, n=420)
    downloader.write_atomic(df.rename_axis("date").reset_index(), live / "GOOD.NS.parquet")
    second = snapshot.freeze(decision_id="D90", report_path=report)
    assert second["replaces"] == first["lake_digest"] != second["lake_digest"]
    kept = research.with_name(f"lake_research_{first['lake_digest'][:12]}")
    assert snapshot.verify(kept) == first and snapshot.verify(research) == second


def test_research_switch_reads_the_snapshot_and_its_quality_results(lakes):
    live, research, report = lakes
    snapshot.freeze(decision_id="D81", report_path=report)
    frozen = db.get_ohlcv("GOOD.NS", None, ASOF, ASOF, store=None, lake_dir=live)
    downloader.write_atomic(prices(seed=7).rename_axis("date").reset_index(), live / "GOOD.NS.parquet")
    with db.research_lake():
        assert db.research_lake_active()
        pd.testing.assert_frame_equal(db.get_ohlcv("GOOD.NS", None, ASOF, ASOF), frozen)
        with pytest.raises(db.QuarantinedTickerError):          # the copy's own quality results
            db.get_ohlcv("SHORT.NS", None, ASOF, ASOF)
        assert "GOOD.NS" in db.lake_tickers()
    assert not db.research_lake_active()
    live_read = db.get_ohlcv("GOOD.NS", None, ASOF, ASOF, lake_dir=live, store=None)
    assert not live_read.equals(frozen)


def test_switch_refuses_without_a_snapshot(lakes):
    with pytest.raises(LookupError, match="freeze one first"):
        db.use_research_lake()


def _calls_switch_in_main(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            return any(isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", ""))
                       == "use_research_lake" for n in ast.walk(node))
    return False


RESEARCH_ENTRY_POINTS = ("research/baseline.py", "research/fold_runs.py", "research/holdout.py",
                         "research/bakeoff.py", "decision/smc_confirm.py", "decision/analogs.py")


@pytest.mark.parametrize("module", RESEARCH_ENTRY_POINTS)
def test_research_entry_points_read_the_snapshot(module):
    assert _calls_switch_in_main(ROOT / module), module


def test_only_the_snapshot_module_writes_the_research_lake():
    """The downloader, the quality gate and maintenance never name the research copy."""
    for path in [*(ROOT / "data").glob("*.py"), *(ROOT / "agents").glob("*.py"), *(ROOT / "ops").glob("*.py")]:
        if path.name in ("snapshot.py", "db.py"):
            continue
        assert "RESEARCH_LAKE_DIR" not in path.read_text(encoding="utf-8"), path.name


@pytest.mark.integration
def test_real_research_snapshot_is_intact():
    m = snapshot.verify()
    assert f"`{m['lake_digest']}`" in (ROOT / "reports" / "research_snapshot.md").read_text(encoding="utf-8")
