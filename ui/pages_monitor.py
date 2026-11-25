"""Watchlist, Positions, Alerts and Learning pages (Task 5.8, TRD 13, D79)."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from agents import learning, news_agent
from agents.news_agent import WATCHING
from core.calendar import IST

VISIT = "dashboard.watchlist_visit"      # heartbeat row: when the watchlist page was last opened


def _table(rows, columns, empty: str) -> None:
    if rows:
        st.dataframe(pd.DataFrame(rows)[list(columns)], hide_index=True)
    else:
        st.info(empty)


def watchlist_page(store, now: datetime | None = None) -> None:
    st.title("Watchlist")
    if "watchlist_seen" not in st.session_state:             # once per browser session
        beat = store.query("SELECT last_beat FROM heartbeats WHERE thread = ?", (VISIT,))
        st.session_state["watchlist_seen"] = beat[0]["last_beat"] if beat else None
        store.write_heartbeat(VISIT, at=(now or datetime.now(IST)).isoformat())
    seen = st.session_state["watchlist_seen"]
    rows = store.query("SELECT * FROM watchlist ORDER BY ticker")
    changed = [r for r in rows if r["status"] != WATCHING and r["changed_at"]
               and (seen is None or r["changed_at"] > seen)]
    st.subheader("Since your last visit" + (f" ({seen})" if seen else ""))
    _table(changed, ("ticker", "status", "reason", "changed_at"), "Nothing promoted or dropped since then.")
    st.subheader("Waiting on a trigger level")
    _table([r for r in rows if r["status"] == WATCHING], ("ticker", "trigger_level", "stop", "added_at"),
           "No names on the watchlist.")


def positions_page(store) -> None:
    st.title("Positions")
    st.caption("Paper trades only: no order is placed and nothing is sized.")
    open_ = store.query("SELECT * FROM positions WHERE status = 'open' ORDER BY entry_date, ticker")
    closed = store.query("SELECT * FROM positions WHERE status = 'closed' ORDER BY exit_date, ticker")
    st.subheader(f"Open ({len(open_)})")
    _table(open_, ("ticker", "signal_date", "entry_date", "entry", "stop", "target", "checked_at"),
           "No open paper trades.")
    st.subheader(f"Closed ({len(closed)})")
    if closed:
        r = [p["r_multiple"] for p in closed if p["r_multiple"] is not None]
        wins = sum(p["outcome"] == "target" for p in closed)
        st.write(f"Win rate {wins / len(closed):.1%} ({wins} of {len(closed)}); mean R {sum(r) / len(r):+.2f}"
                 if r else f"{len(closed)} closed")
    _table(closed, ("ticker", "entry_date", "exit_date", "outcome", "r_multiple", "return_pct", "days_held"),
           "No closed paper trades yet.")


def alerts_page(store) -> None:
    st.title("Alerts")
    alerts = news_agent.alerts(store, unseen_only=False)
    if not alerts:
        st.info("No alerts.")
    for a in reversed(alerts):                                # newest first
        with st.container(border=True):
            impact = a.impact or {}
            st.subheader(f"{a.ticker}: {a.state} {a.category}")
            st.write(a.summary)
            st.write("Sources: " + ", ".join(f"{s['name']} (tier {s['tier']})" for s in a.sources))
            st.write(f"Impact: {impact.get('direction', 'unknown')}, band {impact.get('band', 'unknown')}, "
                     f"{a.confidence or 'no'} confidence. Suggested action: review.")
            if a.acknowledged:
                st.caption(f"Acknowledged. Sent {a.alerted_at}.")
            elif st.button("Acknowledge", key=f"ack:{a.id}"):
                news_agent.acknowledge(store, a.id)
                st.rerun()


def learning_page(store) -> None:
    st.title("Learning")
    try:
        version, p0 = learning.champion_oos()
        st.write(f"Champion {version}: out-of-sample win rate {p0:.1%} on folds 1-4 (the backtest).")
    except Exception as exc:
        version, p0 = None, None
        st.info(f"Backtest figures unavailable: {exc}")
    rows = store.query("SELECT * FROM learning_log ORDER BY trade_id")
    mine = [r for r in rows if version is None or r["model_version"] == version]
    if mine:
        wins = sum(r["outcome"] == "target" for r in mine)
        mean_r = sum(r["r_multiple"] for r in mine) / len(mine)
        st.write(f"Paper trades closed under it: {len(mine)}; win rate {wins / len(mine):.1%}; mean R {mean_r:+.2f}.")
    else:
        st.write("No paper trade has closed under the champion yet.")
    st.subheader("Drift")
    check = store.query("SELECT * FROM drift_checks ORDER BY checked_at DESC LIMIT 1")
    if check:
        c = check[0]
        verdict = "DRIFT: wins below the expected range" if c["drifted"] else "within the expected range"
        st.write(f"{verdict}. {c['wins']} wins in {c['n']} trades; expected {c['low']} to {c['high']} "
                 f"at {c['expected']:.1%} ({c['checked_at']})."
                 + (" A retrain is queued." if c["retrain_queued"] and not c["retrain_run_id"] else ""))
    else:
        st.write("Not checked yet: the check starts after 30 closed trades under the champion.")
    st.subheader("Retrain history")
    runs = store.query("SELECT * FROM retrain_log ORDER BY timestamp DESC")
    _table([{**r, "promoted": "yes" if r["promoted"] else "no"} for r in runs],
           ("timestamp", "trigger", "champion_version", "champion_metric", "challenger_version",
            "challenger_metric", "promoted"), "No retrain has run yet.")
