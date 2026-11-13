"""Task 0.1: repository skeleton, pytest configuration and the shared OHLCV generator."""
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_MARKERS = {
    "integration", "slow", "network", "gate",
    "phase0", "phase1", "phase2", "phase3", "phase4", "phase5",
}

PACKAGES = [
    "core", "data", "features", "models", "models/contenders", "research",
    "decision", "agents", "ops", "ui", "charts", "tracker",
]


def _pytest_config() -> dict:
    with open(ROOT / "pyproject.toml", "rb") as fh:
        return tomllib.load(fh)["tool"]["pytest"]["ini_options"]


def test_markers_registered():
    cfg = _pytest_config()
    assert "--strict-markers" in cfg["addopts"]
    names = {m.split(":")[0].strip() for m in cfg["markers"]}
    assert names == EXPECTED_MARKERS


def test_package_layout_exists():
    for pkg in PACKAGES:
        assert (ROOT / pkg / "__init__.py").is_file(), pkg
    assert not (ROOT / "archive").exists()
    assert not list(ROOT.rglob("capital_allocator.py"))


def test_generated_data_is_gitignored():
    ignored = (ROOT / ".gitignore").read_text().splitlines()
    for entry in ("data/lake/", "*.sqlite", "events.parquet", ".venv/"):
        assert entry in ignored, entry


def test_synthetic_ohlcv_is_seeded(make_ohlcv):
    a = make_ohlcv(n=300, seed=7)
    b = make_ohlcv(n=300, seed=7)
    c = make_ohlcv(n=300, seed=8)
    assert a.equals(b)
    assert not a.equals(c)


def test_synthetic_ohlcv_is_well_formed(make_ohlcv):
    df = make_ohlcv(n=400, seed=1)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.name == "date"
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert (df.index.dayofweek < 5).all()
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
    assert (df["low"] > 0).all()
    assert (df["volume"] > 0).all() and np.issubdtype(df["volume"].dtype, np.integer)
    assert not df.isna().any().any()
