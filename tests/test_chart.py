"""Task 1.21: the chart payload and the self-hosted Lightweight Charts renderer."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

import config
from charts import component
from charts.component import chart_payload, render_html, screenshot
from conftest import synthetic_ohlcv
from core.trade_rule import simulate_trade
from features.price_action import candle_patterns, find_swings, find_zones

pytestmark = pytest.mark.phase1

FRONTEND = Path(component.__file__).parent / "frontend"


@pytest.fixture(scope="module")
def ohlcv():
    return synthetic_ohlcv(n=600, seed=11, start="2020-01-01", drift=0.0006)


@pytest.fixture(scope="module")
def signal(ohlcv):
    return ohlcv.index[-120]


@pytest.fixture(scope="module")
def payload(ohlcv, signal):
    return chart_payload(ohlcv, "TEST.NS", signal_date=signal)


def test_chart_payload_has_candles_markers_zones_lines(payload, ohlcv, signal):
    window = ohlcv.iloc[-config.CHART_BARS:]
    assert payload["ticker"] == "TEST.NS"
    assert [c["time"] for c in payload["candles"]] == [f"{d:%Y-%m-%d}" for d in window.index]
    first = payload["candles"][0]
    assert first == {"time": f"{window.index[0]:%Y-%m-%d}", "open": window["open"].iloc[0],
                     "high": window["high"].iloc[0], "low": window["low"].iloc[0],
                     "close": window["close"].iloc[0]}
    kinds = {m["kind"] for m in payload["markers"]}
    assert {"swing_high", "swing_low", "signal"} <= kinds
    assert payload["zones"] and {z["kind"] for z in payload["zones"]} <= {"support", "resistance"}
    t = simulate_trade(ohlcv, signal)
    lines = {l["name"]: l for l in payload["lines"]}
    assert set(lines) == {"entry", "stop", "target"}
    assert (lines["entry"]["price"], lines["stop"]["price"], lines["target"]["price"]) == (
        t.entry, t.stop, t.target)
    assert lines["entry"]["from"] == f"{t.entry_date:%Y-%m-%d}"
    assert lines["entry"]["to"] == f"{t.exit_date:%Y-%m-%d}"
    assert payload["trade"]["outcome"] == t.outcome


def test_markers_use_confirmation_dates(payload, ohlcv):
    swings = find_swings(ohlcv)
    confirmed = {(f"{r.confirmed_at:%Y-%m-%d}", r.price) for r in swings.itertuples()}
    swing_markers = [m for m in payload["markers"] if m["kind"].startswith("swing")]
    assert swing_markers
    for m in swing_markers:
        assert (m["time"], m["price"]) in confirmed
    formed = {f"{r.swing_bar:%Y-%m-%d}" for r in swings.itertuples()}
    assert any(m["time"] not in formed for m in swing_markers)


def test_pattern_markers_on_the_pattern_bar(payload, ohlcv):
    patterns = candle_patterns(ohlcv).iloc[-config.CHART_BARS:]
    expected = sorted((f"{d:%Y-%m-%d}", name) for name in config.CANDLE_PATTERNS
                      for d in patterns.index[patterns[name].to_numpy() == 1])
    got = sorted((m["time"], m["text"]) for m in payload["markers"] if m["kind"] == "pattern")
    assert got == [(t, component.PATTERN_LABELS[n]) for t, n in expected]


def test_zones_are_those_known_in_the_window(payload, ohlcv):
    zones = find_zones(ohlcv)
    last = ohlcv.index[-1]
    window = ohlcv.iloc[-config.CHART_BARS:]
    expected = zones[(zones["known_at"] <= last) & (zones["last_touch_at"] >= window.index[0])
                     & (zones["high"] >= window["low"].min()) & (zones["low"] <= window["high"].max())]
    assert len(payload["zones"]) == len(expected)
    first_shown = ohlcv.index[-config.CHART_BARS]
    for z in payload["zones"]:
        assert z["to"] == f"{last:%Y-%m-%d}"
        assert z["from"] >= f"{first_shown:%Y-%m-%d}"


def test_markers_inside_the_window_and_sorted(payload):
    times = [c["time"] for c in payload["candles"]]
    marker_times = [m["time"] for m in payload["markers"]]
    assert marker_times == sorted(marker_times)
    assert set(marker_times) <= set(times)


def test_payload_without_signal_has_no_trade(ohlcv):
    payload = chart_payload(ohlcv, "TEST.NS")
    assert payload["lines"] == [] and payload["trade"] is None
    assert "signal" not in {m["kind"] for m in payload["markers"]}


def test_open_trade_lines_run_to_the_last_bar(ohlcv):
    signal = ohlcv.index[-3]
    payload = chart_payload(ohlcv, "TEST.NS", signal_date=signal)
    assert payload["trade"]["outcome"] == "open"
    assert {l["to"] for l in payload["lines"]} == {f"{ohlcv.index[-1]:%Y-%m-%d}"}


def test_payload_is_plain_json(payload):
    assert json.loads(json.dumps(payload)) == payload


def test_chart_library_is_self_hosted(payload):
    """The page carries the library inline: no script or stylesheet comes from the network."""
    html = render_html(payload)
    source = Path(component.__file__).read_text(encoding="utf-8")
    for text in (html, source):
        assert not re.search(r"<script[^>]+src=", text)
        assert not re.search(r"<link[^>]+href=\"?https?:", text)
        assert not re.search(r"unpkg|jsdelivr|cdnjs|googleapis|cdn\.", text)
    library = (FRONTEND / "lightweight-charts.standalone.production.js").read_text(encoding="utf-8")
    assert library in html
    assert (FRONTEND / "LICENSE").exists()
    assert component.LIBRARY_VERSION in library[:200]


def test_render_html_is_deterministic(payload):
    assert render_html(payload) == render_html(payload)
    assert json.dumps(payload, sort_keys=True) in render_html(payload)


def test_screenshot_runs_a_headless_browser(tmp_path):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        Path(next(a.split("=", 1)[1] for a in cmd if a.startswith("--screenshot="))).write_bytes(b"png")

    html = tmp_path / "c.html"
    html.write_text("<html></html>", encoding="utf-8")
    out = screenshot(html, tmp_path / "c.png", browser="browser.exe", run=fake_run)
    assert out.read_bytes() == b"png"
    cmd = calls[0]
    assert cmd[0] == "browser.exe" and "--headless=new" in cmd
    assert f"--window-size={config.CHART_WIDTH},{config.CHART_HEIGHT}" in cmd
    assert cmd[-1] == html.resolve().as_uri()


def test_screenshot_fails_loudly_without_output(tmp_path):
    html = tmp_path / "c.html"
    html.write_text("<html></html>", encoding="utf-8")
    with pytest.raises(RuntimeError, match="screenshot"):
        screenshot(html, tmp_path / "c.png", browser="browser.exe", run=lambda cmd, **kw: None)


def test_zone_selection_rules(ohlcv, monkeypatch):
    window = ohlcv.iloc[-config.CHART_BARS:]
    first, last = window.index[0], window.index[-1]
    mid = float(window["close"].median())
    early, inside = ohlcv.index[10], window.index[20]
    zones = pd.DataFrame({
        "kind": ["support", "support", "resistance", "resistance"],
        "low": [mid - 1, mid - 2, mid + 1, window["high"].max() + 50],
        "high": [mid, mid - 1.5, mid + 2, window["high"].max() + 51],
        "touches": [2, 3, 2, 2],
        "known_at": [early, early, inside, early],
        "last_touch_at": [inside, early, inside, inside],   # the second was last touched before
    })
    monkeypatch.setattr(component, "find_zones", lambda o: zones)
    got = chart_payload(ohlcv, "TEST.NS")["zones"]
    assert [(z["low"], z["from"], z["to"]) for z in got] == [
        (mid - 1, f"{first:%Y-%m-%d}", f"{last:%Y-%m-%d}"),      # known before: from the window
        (mid + 1, f"{inside:%Y-%m-%d}", f"{last:%Y-%m-%d}")]     # known inside: from known_at


# --- saving charts for the visual check ---------------------------------------------

from conftest import FakeReader  # noqa: E402


def test_save_chart_window_ends_after_the_exit(tmp_path, ohlcv, monkeypatch):
    shots = []
    monkeypatch.setattr(component, "screenshot",
                        lambda html, png: shots.append((html.read_text(encoding="utf-8"), png)) or png)
    signal = ohlcv.index[-200]
    t = simulate_trade(ohlcv, signal)
    path = component.save_chart("TEST.NS", signal, tmp_path, reader=FakeReader({"TEST.NS": ohlcv}))
    assert path == tmp_path / f"TEST.NS_{signal:%Y-%m-%d}.png"
    html, _ = shots[0]
    end = ohlcv.index[ohlcv.index.get_loc(t.exit_date) + config.CHART_AFTER_BARS]
    assert f'"time": "{end:%Y-%m-%d}"' in html
    after = ohlcv.index[ohlcv.index.get_loc(end) + 1]
    assert f'"time": "{after:%Y-%m-%d}"' not in html
    assert not list(tmp_path.glob("*.html"))                       # only the PNG is kept


def test_sample_events_mixes_outcomes_and_is_seeded():
    events = pd.DataFrame({"event_id": [f"T{i}.NS:2020-01-{i + 1:02d}" for i in range(30)],
                           "ticker": [f"T{i}.NS" for i in range(30)],
                           "signal_date": pd.date_range("2020-01-01", periods=30),
                           "outcome": ["target"] * 10 + ["stop"] * 15 + ["timeout"] * 5})
    picked = component.sample_events(events, 8)
    assert picked.equals(component.sample_events(events, 8))
    assert len(picked) == 8
    assert set(picked["outcome"]) == {"target", "stop", "timeout"}


def test_sample_events_ignores_other_outcomes_and_small_tables():
    events = pd.DataFrame({"ticker": ["A", "B", "C"], "signal_date": pd.date_range("2020-01-01", periods=3),
                           "outcome": ["target", "open", "stop"]})
    assert list(component.sample_events(events, 8)["ticker"]) == ["A", "C"]


def test_main_draws_named_and_sampled_events(monkeypatch):
    drawn = []
    monkeypatch.setattr(component, "save_chart", lambda t, d: drawn.append((t, str(d)[:10])) or "p")
    events = pd.DataFrame({"ticker": ["A.NS", "B.NS"], "signal_date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
                           "outcome": ["target", "stop"]})
    monkeypatch.setattr(component, "load_event_table", lambda: (events, "h"))
    assert component.main(["X.NS:2021-05-04", "--sample", "2"]) == 0
    assert drawn == [("X.NS", "2021-05-04"), ("A.NS", "2020-01-02"), ("B.NS", "2020-01-03")]
