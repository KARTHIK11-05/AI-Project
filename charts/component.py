"""The chart: one Lightweight Charts component for the dashboard and the Phase 1 visual
check (TRD 13).

`chart_payload` turns prices into plain JSON: candles for the last CHART_BARS bars, markers
for confirmed swings (on their confirmation date, when the system knows them), candle
patterns and the signal, the support and resistance zones known at the last bar that were
touched inside the window and lie in its price range, and the entry, stop and target lines from `simulate_trade`.

`render_html` writes a self-contained page: the library from `charts/frontend/` (Apache 2.0,
TradingView Lightweight Charts) is inlined, so nothing is fetched from the network.
`screenshot` captures that page with a headless Chromium-family browser (Edge or Chrome).

Visual check (Task 1.21): `python -m charts.component --sample 8` draws a seeded mix of
targets, stops and timeouts from the saved event table into `reports/charts/`, each ending
CHART_AFTER_BARS bars after the trade's exit; `python -m charts.component TICKER:YYYY-MM-DD`
draws chosen events.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import config
from core.trade_rule import simulate_trade
from data.db import get_ohlcv
from features.events import load_event_table
from features.price_action import candle_patterns, find_swings, find_zones

FRONTEND = Path(__file__).parent / "frontend"
LIBRARY = FRONTEND / "lightweight-charts.standalone.production.js"
LIBRARY_VERSION = "v4.2.0"
BROWSERS = (Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"))

PATTERN_LABELS = {"hammer": "H", "shooting_star": "SS", "bullish_engulfing": "BE+",
                  "bearish_engulfing": "BE-", "morning_star": "MS", "evening_star": "ES"}
BULLISH = {"hammer", "bullish_engulfing", "morning_star"}
COLORS = {"swing_high": "#d32f2f", "swing_low": "#2e7d32", "bull": "#1565c0", "bear": "#6a1b9a",
          "signal": "#000000", "support": "#2e7d32", "resistance": "#d32f2f",
          "entry": "#1565c0", "stop": "#d32f2f", "target": "#2e7d32"}


def _day(ts) -> str:
    return f"{pd.Timestamp(ts):%Y-%m-%d}"


def chart_payload(ohlcv: pd.DataFrame, ticker: str, *, signal_date=None) -> dict:
    """The chart's data as plain JSON-ready values (see the module docstring)."""
    window = ohlcv.iloc[-config.CHART_BARS:]
    first, last = window.index[0], window.index[-1]
    candles = [{"time": _day(d), "open": float(r.open), "high": float(r.high),
                "low": float(r.low), "close": float(r.close)} for d, r in zip(window.index, window.itertuples())]

    markers = []
    swings = find_swings(ohlcv)
    for s in swings[swings["confirmed_at"] >= first].itertuples():
        high = s.kind == "high"
        markers.append({"time": _day(s.confirmed_at), "kind": f"swing_{s.kind}",
                        "position": "aboveBar" if high else "belowBar",
                        "shape": "arrowDown" if high else "arrowUp",
                        "color": COLORS[f"swing_{s.kind}"],
                        "text": "", "price": float(s.price)})
    patterns = candle_patterns(window)
    for name in config.CANDLE_PATTERNS:
        for d in patterns.index[patterns[name].to_numpy() == 1]:
            bull = name in BULLISH
            markers.append({"time": _day(d), "kind": "pattern",
                            "position": "belowBar" if bull else "aboveBar", "shape": "circle",
                            "color": COLORS["bull" if bull else "bear"],
                            "text": PATTERN_LABELS[name]})

    zones = find_zones(ohlcv)
    zones = zones[(zones["known_at"] <= last) & (zones["last_touch_at"] >= first)
                  & (zones["high"] >= window["low"].min()) & (zones["low"] <= window["high"].max())]
    zone_rows = [{"kind": z.kind, "low": float(z.low), "high": float(z.high),
                  "touches": int(z.touches), "from": _day(max(z.known_at, first)), "to": _day(last)}
                 for z in zones.itertuples()]

    lines, trade = [], None
    if signal_date is not None:
        t = simulate_trade(ohlcv, pd.Timestamp(signal_date))
        trade = {"signal_date": _day(t.signal_date), "outcome": t.outcome,
                 "r_multiple": t.r_multiple, "exit_date": _day(t.exit_date) if t.exit_date is not None else None}
        if pd.Timestamp(signal_date) >= first:
            markers.append({"time": _day(signal_date), "kind": "signal", "position": "belowBar",
                            "shape": "square", "color": COLORS["signal"], "text": "signal"})
        if t.entry_date is not None:
            start = _day(max(t.entry_date, first))
            end = _day(t.exit_date if t.exit_date is not None else last)
            lines = [{"name": name, "price": float(price), "from": start, "to": end,
                      "color": COLORS[name]}
                     for name, price in (("entry", t.entry), ("stop", t.stop), ("target", t.target))]
    order = {"swing_high": 0, "swing_low": 1, "pattern": 2, "signal": 3}
    markers.sort(key=lambda m: (m["time"], order[m["kind"]], m["text"]))
    return {"ticker": ticker, "candles": candles, "markers": markers, "zones": zone_rows,
            "lines": lines, "trade": trade}


_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>body{{margin:0;background:#fff;font-family:sans-serif}}
#title{{position:absolute;left:8px;top:4px;z-index:2;font-size:14px}}</style></head>
<body><div id="title">{title}</div><div id="chart"></div>
<script>{library}</script>
<script>
const data = {data};
const chart = LightweightCharts.createChart(document.getElementById("chart"),
  {{width: {width}, height: {height}, layout: {{background: {{color: "#ffffff"}}}},
   timeScale: {{rightOffset: 2}}}});
const candles = chart.addCandlestickSeries();
candles.setData(data.candles);
for (const z of data.zones) {{
  for (const price of [z.low, z.high]) {{
    const s = chart.addLineSeries({{color: z.kind === "support" ? "{support}" : "{resistance}",
      lineWidth: 1, lineStyle: 2, priceLineVisible: false, lastValueVisible: false}});
    s.setData([{{time: z.from, value: price}}, {{time: z.to, value: price}}]);
  }}
}}
for (const l of data.lines) {{
  const s = chart.addLineSeries({{color: l.color, lineWidth: 2, priceLineVisible: false,
    lastValueVisible: false, title: l.name}});
  s.setData(l.from === l.to ? [{{time: l.from, value: l.price}}]
                            : [{{time: l.from, value: l.price}}, {{time: l.to, value: l.price}}]);
}}
candles.setMarkers(data.markers.map(m => ({{time: m.time, position: m.position, shape: m.shape,
  color: m.color, text: m.text}})));
chart.timeScale().fitContent();
</script></body></html>
"""


def render_html(payload: dict) -> str:
    """A self-contained page drawing `payload`, with the library inlined."""
    title = payload["ticker"]
    if payload.get("trade"):
        t = payload["trade"]
        title += f" | signal {t['signal_date']} | {t['outcome']}"
        if t["r_multiple"] is not None:
            title += f" {t['r_multiple']:+.2f}R"
    return _PAGE.format(title=title, library=LIBRARY.read_text(encoding="utf-8"),
                        data=json.dumps(payload, sort_keys=True), width=config.CHART_WIDTH,
                        height=config.CHART_HEIGHT, support=COLORS["support"],
                        resistance=COLORS["resistance"])


def _browser() -> str:
    for path in BROWSERS:
        if path.exists():
            return str(path)
    raise RuntimeError("screenshot: no Edge or Chrome found")


def screenshot(html_path: Path, png_path: Path, *, browser: str | None = None,
               run=subprocess.run) -> Path:
    """Captures the page at `html_path` as a PNG with a headless browser."""
    png_path = Path(png_path).resolve()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [browser or _browser(), "--headless=new", "--disable-gpu", "--hide-scrollbars",
           f"--window-size={config.CHART_WIDTH},{config.CHART_HEIGHT}",
           "--virtual-time-budget=3000", f"--screenshot={png_path}",
           Path(html_path).resolve().as_uri()]
    run(cmd, check=False, capture_output=True, timeout=120)
    if not png_path.exists():
        raise RuntimeError(f"screenshot: the browser wrote no file at {png_path}")
    return png_path


def save_chart(ticker: str, signal_date, out_dir: Path | None = None, *, reader=None) -> Path:
    """Draws one event's chart, ending CHART_AFTER_BARS bars after its exit, as a PNG."""
    read = reader or get_ohlcv
    today = date.today()
    ohlcv = read(ticker, None, today, today)
    day = pd.Timestamp(signal_date)
    t = simulate_trade(ohlcv, day)
    end = t.exit_date if t.exit_date is not None else ohlcv.index[-1]
    stop = min(ohlcv.index.get_loc(end) + config.CHART_AFTER_BARS, len(ohlcv) - 1)
    payload = chart_payload(ohlcv.iloc[:stop + 1], ticker, signal_date=day)
    out_dir = Path(out_dir if out_dir is not None else config.REPORTS_DIR / "charts")
    out_dir.mkdir(parents=True, exist_ok=True)
    html = out_dir / f"{ticker}_{day:%Y-%m-%d}.html"
    html.write_text(render_html(payload), encoding="utf-8")
    try:
        return screenshot(html, out_dir / f"{ticker}_{day:%Y-%m-%d}.png")
    finally:
        html.unlink()


def card_html(ticker: str, signal_date, *, reader=None) -> str:
    """The candidate card's chart (Task 5.7): the last CHART_BARS bars to today, with the
    signal and the trade rule's levels."""
    read = reader or get_ohlcv
    today = date.today()
    ohlcv = read(ticker, None, today, today)
    return render_html(chart_payload(ohlcv, ticker, signal_date=pd.Timestamp(signal_date)))


def sample_events(events: pd.DataFrame, n: int) -> pd.DataFrame:
    """A seeded sample of n events spread over the outcomes (target, stop, timeout), as
    evenly as each outcome's count allows; rows in event-table order."""
    rng = np.random.default_rng(config.SEED)
    groups = {o: events.index[events["outcome"] == o].to_numpy()
              for o in ("target", "stop", "timeout")}
    want = {o: 0 for o in groups}
    while sum(want.values()) < min(n, sum(len(g) for g in groups.values())):
        for o in groups:
            if want[o] < len(groups[o]) and sum(want.values()) < n:
                want[o] += 1
    picked = np.concatenate([rng.choice(groups[o], want[o], replace=False) for o in groups])
    return events.loc[np.sort(picked)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m charts.component")
    parser.add_argument("events", nargs="*", help="TICKER:YYYY-MM-DD")
    parser.add_argument("--sample", type=int, default=0,
                        help="draw this many events from the saved event table")
    args = parser.parse_args(argv)
    chosen = [tuple(e.rsplit(":", 1)) for e in args.events]
    if args.sample:
        sample = sample_events(load_event_table()[0], args.sample)
        chosen += list(zip(sample["ticker"], sample["signal_date"]))
    for ticker, day in chosen:
        print(save_chart(ticker, day))
    return 0


if __name__ == "__main__":
    sys.exit(main())

