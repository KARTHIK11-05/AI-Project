"""Task 0.7: the universe of NSE and BSE equities, one row per ISIN."""
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from data.build_universe import (UNIVERSE_COLUMNS, build_universe, fetch_bse_bhavcopies,
                                 is_equity_isin, parse_bse_bhavcopy, parse_nse_list,
                                 read_universe, write_universe)

FIXTURES = Path(__file__).parent / "fixtures"
NSE_TEXT = (FIXTURES / "nse_equity_sample.csv").read_text(encoding="utf-8")
BSE_DAY1 = (FIXTURES / "bse_bhavcopy_20261112.csv").read_text(encoding="utf-8")
BSE_DAY2 = (FIXTURES / "bse_bhavcopy_20261111.csv").read_text(encoding="utf-8")
BUILT = date(2026, 11, 13)


@pytest.fixture
def universe():
    return build_universe(NSE_TEXT, [BSE_DAY1, BSE_DAY2], BUILT)


def test_one_row_per_isin(universe):
    assert universe["isin"].is_unique
    assert list(universe.columns) == UNIVERSE_COLUMNS


def test_nse_suffix_preferred_when_dual_listed(universe):
    row = universe.set_index("isin").loc["INE002A01018"]
    assert row["ticker"] == "RELIANCE.NS"
    assert row["exchange"] == "NSE"
    assert row["listed_on"] == "NSE+BSE"
    assert row["bse_symbol"] == "RELIANCE"
    assert universe.set_index("isin").loc["INE101A01026", "ticker"] == "M&M.NS"


def test_bse_only_gets_bo_suffix(universe):
    row = universe.set_index("isin").loc["INE555P01015"]
    assert row["ticker"] == "AERPACE.BO"     # Yahoo uses the BSE symbol, not the scrip code
    assert row["exchange"] == "BSE" and row["listed_on"] == "BSE"
    assert row["bse_code"] == "534733"


def test_non_equity_series_excluded(universe):
    isins = set(universe["isin"])
    for excluded in [
        "IN9623B01058",   # NSE DVR share class
        "INE018420013",   # NSE rights entitlement
        "INE777X01019",   # NSE series GB, not an equity series
        "INF174KA1JD7",   # BSE ETF
        "INE333R01017",   # BSE SME board (group M)
        "INE183W23014",   # BSE InvIT
        "INE637H20024",   # BSE rights entitlement
        "IN0020120062",   # government bond
        "INE666S01013",   # BSE non-stock instrument type
    ]:
        assert excluded not in isins, excluded


def test_trade_for_trade_and_suspended_equities_kept(universe):
    tickers = set(universe["ticker"])
    assert {"SMALLCO.NS", "SUSPCO.NS", "SCAGRO.BO"} <= tickers


def test_bse_days_are_unioned(universe):
    assert "CIANAGRO.BO" in set(universe["ticker"])   # traded on 11 Nov only


def test_expected_universe(universe):
    assert sorted(universe["ticker"]) == sorted([
        "RELIANCE.NS", "M&M.NS", "SMALLCO.NS", "SUSPCO.NS",
        "AERPACE.BO", "SCAGRO.BO", "CIANAGRO.BO"])
    assert (universe["as_of"] == "2026-11-13").all()


@pytest.mark.parametrize("isin,expected", [
    ("INE002A01018", True), ("IN9623B01058", False), ("INE637H20024", False),
    ("INF174KA1JD7", False), ("INE0184", False), (None, False),
])
def test_is_equity_isin(isin, expected):
    assert is_equity_isin(isin) is expected


def test_parse_nse_strips_header_spaces():
    nse = parse_nse_list(NSE_TEXT)
    assert set(nse.columns) >= {"isin", "nse_symbol", "name", "nse_series"}
    assert "RELIANCE" in set(nse["nse_symbol"])


def test_parse_bse_rejects_wrong_file():
    with pytest.raises(ValueError, match="bhavcopy"):
        parse_bse_bhavcopy("a,b\n1,2\n")


def test_fetch_bse_skips_missing_days():
    calls = []
    files = {"20261112": BSE_DAY1, "20261111": BSE_DAY2}

    def fake_get(url):
        calls.append(url)
        key = url.split("_F_")[0][-8:]
        return files.get(key)      # None = no file that day (holiday or weekend)

    texts = fetch_bse_bhavcopies(days=2, today=date(2026, 11, 14), get=fake_get)
    assert texts == [BSE_DAY1, BSE_DAY2]
    assert len(calls) == 4         # 14th, 13th missing; 12th, 11th found


def test_fetch_bse_gives_up_after_lookback():
    with pytest.raises(RuntimeError, match="bhavcopy"):
        fetch_bse_bhavcopies(days=2, today=date(2026, 11, 14), get=lambda url: None)


def test_written_csv_round_trips_and_is_deterministic(tmp_path, universe):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    write_universe(universe, a)
    write_universe(build_universe(NSE_TEXT, [BSE_DAY2, BSE_DAY1], BUILT), b)
    assert a.read_bytes() == b.read_bytes()
    back = read_universe(a)
    assert back["bse_code"].tolist() == universe["bse_code"].tolist()
    pd.testing.assert_frame_equal(back, universe)
