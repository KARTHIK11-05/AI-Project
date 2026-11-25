"""The dashboard (TRD 13, Tasks 5.7-5.9): `streamlit run app.py`.

Every page reads `state.sqlite` and the model registry only, so the dashboard holds no
state the rest of the system cannot see. Pages: Status, Scan (with the candidate cards),
Watchlist, Positions, Alerts and Learning; the chat box sits in the sidebar.
"""
from __future__ import annotations

import streamlit as st

import config
from core.state import StateStore
from ui import chat, pages_monitor, pages_scan

PAGES = {
    "Status": pages_scan.status_page,
    "Scan": pages_scan.scan_page,
    "Watchlist": pages_monitor.watchlist_page,
    "Positions": pages_monitor.positions_page,
    "Alerts": pages_monitor.alerts_page,
    "Learning": pages_monitor.learning_page,
}


def main() -> None:
    st.set_page_config(page_title="Trading System v2", layout="wide")
    store = StateStore(config.STATE_DB_PATH)
    page = st.sidebar.radio("Page", list(PAGES), key="page")
    with st.sidebar:
        chat.chat_box(store)
    PAGES[page](store)


main()
