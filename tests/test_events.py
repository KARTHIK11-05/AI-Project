"""Task 1.14: the event table (TRD 7.3, 14; D26).

An event is a ticker-date that passes funnel stages 1-4 and shows the price-action trigger
(`price_action.support_bounce`), at most one per ticker per cool-off period. Each row carries
its features at the signal date and its label from `core.trade_rule.simulate_trade`.
"""
import inspect
from datetime import date

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import config
from conftest import FakeReader, synthetic_ohlcv
from core.trade_rule import simulate_trade
from features import events as ev
from features.funnel import funnel_frame
from features.ml_features import indicator_vector
from features.price_action import support_bounce

pytestmark = pytest.mark.phase1

TICKERS = ["AAA.NS", "BBB.NS", "CCC.NS", "DDD.NS"]
EVENT_SEEDS = [101, 102, 103, 104]   # chosen so the four tickers give 36 events in two regimes
N_BARS = 1200
START = "2014-01-01"                 # 1,200 weekdays reach 2018: two regimes


def _trailing_std(returns, horizon):
    """Stands in for the GARCH fit: cheap, deterministic, uses only the window it is given."""
    return float(returns.std() * np.sqrt(horizon) * 100)


@pytest.fixture(scope="module")
def frames():
    out = {config.BENCHMARK_TICKER: synthetic_ohlcv(n=N_BARS, seed=900, start=START,
                                                    start_price=5000.0, drift=0.0002,
                                                    vol=0.01)}
    for k, ticker in enumerate(TICKERS):
        out[ticker] = synthetic_ohlcv(n=N_BARS, seed=EVENT_SEEDS[k], start=START,
                                      start_price=200.0, drift=0.0012, vol=0.02,
                                      base_volume=2_000_000)
    return out



@pytest.fixture(scope="module")
def all_events(frames):
    """Every event per ticker, resolved or not."""
    bench = frames[config.BENCHMARK_TICKER]
    out = {t: ev.ticker_events(t, frames[t], bench, vol_forecast=_trailing_std)
           for t in TICKERS}
    assert sum(len(e) for e in out.values()) >= 10, "the fixture must produce events"
    return out


@pytest.fixture(scope="module")
def table(frames):
    asof = frames[TICKERS[0]].index[-1]
    return ev.build_event_table(TICKERS, asof=asof, reader=FakeReader(frames),
                                vol_forecast=_trailing_std)


# --- Which dates are events -------------------------------------------------------------

def _flags(index, positions):
    flags = pd.Series(False, index=index)
    flags.iloc[list(positions)] = True
    return flags


def test_event_requires_funnel_pass_and_trigger():
    index = pd.bdate_range("2020-01-01", periods=80, name="date")
    passed = _flags(index, [0, 20, 40, 60, 61])
    trigger = _flags(index, [0, 21, 40, 61, 75])
    assert list(ev.select_events(passed, trigger)) == [index[0], index[40], index[61]]


def test_events_on_prices_pass_funnel_and_trigger(frames, all_events):
    bench = frames[config.BENCHMARK_TICKER]
    for ticker, events in all_events.items():
        df = frames[ticker]
        verdict = funnel_frame(df, bench)
        fired = support_bounce(df)
        for day in events["signal_date"]:
            assert verdict.loc[day, "passed"] and fired.loc[day], (ticker, day)
        both = verdict["passed"] & fired
        assert set(events["signal_date"]) <= set(both.index[both])


def test_cooloff_blocks_events_within_10_trading_days():
    gap = config.EVENT_COOLOFF_DAYS
    index = pd.bdate_range("2020-01-01", periods=60, name="date")
    candidates = [0, 5, gap, gap + 1, 15, 2 * gap + 1, 2 * gap + 2, 2 * gap + 3]
    flags = _flags(index, candidates)
    got = ev.select_events(flags, flags)
    assert list(got) == [index[0], index[gap + 1], index[2 * gap + 2]]


def test_cooloff_on_prices(frames, all_events):
    for ticker, events in all_events.items():
        positions = frames[ticker].index.get_indexer(events["signal_date"])
        assert (positions >= 0).all()
        assert (np.diff(positions) > config.EVENT_COOLOFF_DAYS).all()


def test_select_events_needs_matching_dates():
    a = pd.Series(True, index=pd.bdate_range("2020-01-01", periods=5))
    with pytest.raises(ValueError, match="same dates"):
        ev.select_events(a, a.iloc[1:])


# --- Row contents -----------------------------------------------------------------------

def test_event_table_columns(table):
    assert list(table.columns) == list(ev.EVENT_COLUMNS)
    assert list(ev.EVENT_COLUMNS[:4]) == ["event_id", "ticker", "signal_date", "regime"]
    features = list(ev.EVENT_COLUMNS[4: 4 + len(config.FEATURE_COLUMNS)])
    assert features == list(config.FEATURE_COLUMNS)
    assert {"label", "r_multiple", "days_held"} <= set(ev.EVENT_COLUMNS)
    assert table["event_id"].is_unique
    assert (table["event_id"] == table["ticker"] + ":"
            + table["signal_date"].dt.strftime("%Y-%m-%d")).all()


def test_label_comes_from_simulate_trade(frames, table):
    assert len(table) > 0
    for row in table.itertuples(index=False):
        trade = simulate_trade(frames[row.ticker], row.signal_date)
        assert row.outcome == trade.outcome
        assert row.label == int(trade.outcome == "target")
        assert row.r_multiple == trade.r_multiple
        assert row.days_held == trade.days_held
        assert row.return_pct == trade.return_pct
        assert row.risk_pct == trade.risk_pct
        assert row.entry_date == trade.entry_date and row.exit_date == trade.exit_date
    assert table["label"].dtype == np.int64 and table["days_held"].dtype == np.int64


def test_features_are_the_indicator_vector_at_the_signal_date(frames, table):
    for row in table.head(6).itertuples(index=False):
        upto = frames[row.ticker].loc[:row.signal_date]
        expected = indicator_vector(upto, vol_forecast=_trailing_std,
                                    garch_dates=[row.signal_date]).iloc[-1]
        got = pd.Series({c: getattr(row, c) for c in config.FEATURE_COLUMNS})
        pd.testing.assert_series_equal(got, expected, check_names=False, rtol=1e-9)
    garch = [c for c in config.FEATURE_COLUMNS if c.startswith("garch_vol_")]
    assert garch and table[garch[0]].notna().any()


def test_unresolved_events_excluded_from_labelled_table(frames, all_events):
    ticker = max(all_events, key=lambda t: len(all_events[t]))
    last = all_events[ticker]["signal_date"].iloc[-1]
    cut = {**frames, ticker: frames[ticker].loc[:last]}       # data ends on the signal date
    every = ev.ticker_events(ticker, cut[ticker], frames[config.BENCHMARK_TICKER],
                             vol_forecast=_trailing_std)
    assert every["outcome"].iloc[-1] == "open" and np.isnan(every["label"].iloc[-1])
    labelled = ev.build_event_table([ticker], asof=last, reader=FakeReader(cut),
                                    vol_forecast=_trailing_std)
    resolved = every[every["outcome"].isin(ev.LABELLED_OUTCOMES)]
    assert list(labelled["event_id"]) == list(resolved["event_id"])
    assert last not in set(labelled["signal_date"])
    assert labelled["outcome"].isin(["target", "stop", "timeout"]).all()


def test_regime_assigned_by_signal_date(table):
    days = pd.to_datetime(["2011-01-03", "2016-12-30", "2017-01-02", "2018-12-31",
                           "2019-01-01", "2022-12-30", "2023-01-02", "2024-12-31",
                           "2025-01-01", "2026-10-30"])
    assert list(ev.regime_of(days)) == ["2011-16", "2011-16", "2017-18", "2017-18",
                                        "2019-20", "2021-22", "2023-24", "2023-24",
                                        "holdout", "holdout"]
    with pytest.raises(ValueError, match="before"):
        ev.regime_of(pd.to_datetime(["2010-12-31"]))
    assert list(table["regime"]) == list(ev.regime_of(table["signal_date"]))
    assert table["regime"].nunique() >= 2


def test_regimes_match_the_folds():
    """The first regime starts at DATA_START and the last is the holdout."""
    assert config.REGIMES[0][1] == config.DATA_START
    assert config.REGIMES[-1] == ("holdout", config.HOLDOUT_START)


# --- The whole table --------------------------------------------------------------------

def test_table_sorted_and_built_from_all_tickers(table, all_events):
    assert table.equals(table.sort_values(["signal_date", "ticker"]).reset_index(drop=True))
    for ticker, events in all_events.items():
        resolved = events[events["outcome"].isin(ev.LABELLED_OUTCOMES)]
        assert set(table.loc[table["ticker"] == ticker, "event_id"]) == set(resolved["event_id"])


def test_quarantined_tickers_excluded(frames, table):
    asof = frames[TICKERS[0]].index[-1]
    reader = FakeReader(frames, quarantined={"BBB.NS"})
    out = ev.build_event_table(TICKERS + ["MISSING.NS"], asof=asof, reader=reader,
                               vol_forecast=_trailing_std)
    assert "BBB.NS" not in set(out["ticker"])
    pd.testing.assert_frame_equal(out, table[table["ticker"] != "BBB.NS"].reset_index(drop=True))


def test_build_reads_only_up_to_asof(frames):
    asof = frames[TICKERS[0]].index[-300]
    reader = FakeReader(frames)
    out = ev.build_event_table(TICKERS[:2], asof=asof, reader=reader, vol_forecast=_trailing_std)
    assert {pd.Timestamp(a) for _, _, a in reader.calls} == {asof}
    assert (out["exit_date"] <= asof).all()


def test_content_hash_stable_and_sensitive(table):
    h = ev.event_table_hash(table)
    assert len(h) == 64 and h == ev.event_table_hash(table.copy())
    changed = table.copy()
    changed.loc[0, "r_multiple"] += 1e-9
    assert ev.event_table_hash(changed) != h
    flipped = table.copy()
    flipped.loc[0, "label"] = 1 - flipped.loc[0, "label"]
    assert ev.event_table_hash(flipped) != h
    assert ev.event_table_hash(table.iloc[1:].reset_index(drop=True)) != h
    assert ev.event_table_hash(table.rename(columns={"ret_1": "ret_one"})) != h
    assert ev.event_table_hash(table.iloc[::-1].reset_index(drop=True)) != h


def test_build_twice_gives_the_same_hash(frames, table):
    asof = frames[TICKERS[0]].index[-1]
    again = ev.build_event_table(TICKERS, asof=asof, reader=FakeReader(frames),
                                 vol_forecast=_trailing_std)
    assert ev.event_table_hash(again) == ev.event_table_hash(table)


def test_saved_table_round_trips_with_its_hash(tmp_path, table):
    path = tmp_path / "events.parquet"
    h = ev.save_event_table(table, path)
    assert h == ev.event_table_hash(table)
    meta = pq.read_schema(path).metadata
    assert meta[b"event_table_hash"].decode() == h
    assert meta[b"config_hash"].decode() == config.config_hash()
    loaded, loaded_hash = ev.load_event_table(path)
    pd.testing.assert_frame_equal(loaded, table)
    assert loaded_hash == h


def test_load_refuses_a_table_that_does_not_match_its_hash(tmp_path, table):
    path = tmp_path / "events.parquet"
    ev.save_event_table(table, path)
    stored = pq.read_table(path)
    altered = table.copy()
    altered.loc[0, "label"] = 1 - altered.loc[0, "label"]
    pq.write_table(pa.Table.from_pandas(altered, preserve_index=False)
                   .replace_schema_metadata(stored.schema.metadata), path)
    with pytest.raises(ev.EventTableError, match="hash"):
        ev.load_event_table(path)


def test_default_path_is_config_events_path():
    assert inspect.signature(ev.save_event_table).parameters["path"].default is None
    assert config.EVENTS_PATH.name == "events.parquet"


def test_empty_build_has_the_columns(frames):
    asof = frames[TICKERS[0]].index[-1]
    out = ev.build_event_table([], asof=asof, reader=FakeReader(frames))
    assert list(out.columns) == list(ev.EVENT_COLUMNS) and out.empty
    assert ev.event_table_hash(out) == ev.event_table_hash(out.copy())


def test_default_asof_is_today(monkeypatch, frames):
    calls = []

    def reader(ticker, start, end, asof):
        calls.append(asof)
        return FakeReader(frames)(ticker, start, frames[TICKERS[0]].index[-1],
                                  frames[TICKERS[0]].index[-1])
    ev.build_event_table([TICKERS[0]], reader=reader)
    assert set(calls) == {date.today()}


def test_open_only_ticker_keeps_numeric_dtypes(frames, monkeypatch):
    """Review finding (Task 1.23): a ticker whose only event is still open had R, risk and
    return columns of None (object dtype). The build relied on pandas ignoring those all-NA
    entries when it combined tickers, which pandas has deprecated; a later version would
    make the columns object and change the table's hash. Trade columns are always numeric."""
    import warnings
    ticker = TICKERS[0]
    ohlcv = frames[ticker]
    bench = frames[config.BENCHMARK_TICKER]
    events = ev.ticker_events(ticker, ohlcv, bench, vol_forecast=_trailing_std)
    cut = ohlcv.loc[:events["signal_date"].iloc[0] + pd.Timedelta(days=3)]
    only_open = ev.ticker_events(ticker, cut, bench, vol_forecast=_trailing_std)
    assert set(only_open["outcome"]) == {"open"}
    for column in ("r_multiple", "risk_pct", "return_pct", "days_held", "label"):
        assert only_open[column].dtype == "float64", column
    parts = {ticker: only_open, TICKERS[1]: ev.ticker_events(TICKERS[1], frames[TICKERS[1]], bench,
                                                             vol_forecast=_trailing_std)}
    monkeypatch.setattr(ev, "ticker_events", lambda t, *a, **k: parts.get(t, ev._empty()))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        out = ev.build_event_table(TICKERS, asof=ohlcv.index[-1], reader=FakeReader(frames))
    assert out["r_multiple"].dtype == "float64" and len(out)
