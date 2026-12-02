"""D91: the feature influence study. Synthetic prices and rows with planted relations; the
study must find what is planted, look at nothing after the date or past its end, pick stocks
by what was known in the size year, and stay isolated from the model, registry and state."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import config
from data.db import QuarantinedTickerError
from research import feature_study as fs
from research.harness import make_folds
from test_config import _assert_config_error, _replace_assignment

pytestmark = pytest.mark.phase5

DAYS = pd.bdate_range("2011-01-03", "2025-03-31", name="date")
END = date(2024, 12, 31)


def frame(close, volume, index=DAYS) -> pd.DataFrame:
    c = pd.Series(np.asarray(close, dtype=float), index=index)
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c,
                         "volume": np.asarray(volume, dtype=np.int64) * np.ones(len(index), dtype=np.int64)},
                        index=index).rename_axis("date")


def walk(seed, n=len(DAYS), scale=0.01):
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.normal(0, scale, n)))


def quick_vol(log_returns, horizon):
    return float(log_returns.std() * np.sqrt(horizon) * 100)


# --- the stocks -----------------------------------------------------------------------------

def size_reader():
    in_2011 = DAYS.year == 2011
    big = frame(100.0, np.where(in_2011, 5_000_000, 60_000))     # large in 2011, small later
    small = frame(100.0, np.where(in_2011, 300_000, 9_000_000))  # small in 2011, large later
    late = frame(100.0, 5_000_000, index=DAYS[DAYS >= "2013-01-01"])
    illiquid = frame(100.0, 20_000)
    data = {config.BENCHMARK_TICKER: frame(walk(1), 1), "BIG.NS": big, "SMALL.NS": small,
            "LATE.NS": late, "ILLIQ.NS": illiquid, "BIG.BO": big}

    def reader(ticker, start, end, asof):
        assert pd.Timestamp(end) <= pd.Timestamp(asof)
        if ticker == "QUAR.NS":
            raise QuarantinedTickerError(ticker)
        return data[ticker].loc[:pd.Timestamp(end)]
    return reader


def test_stocks_are_sized_by_the_size_year_only():
    sizes = fs.size_table(["BIG.NS", "SMALL.NS", "LATE.NS", "ILLIQ.NS", "BIG.BO", "QUAR.NS"],
                          reader=size_reader(), year=2011, end=END)
    by = sizes.set_index("ticker")
    assert set(by.index) == {"BIG.NS", "SMALL.NS", "ILLIQ.NS"}      # no late starter, BSE or quarantined
    assert bool(by.at["BIG.NS", "eligible"]) and bool(by.at["SMALL.NS", "eligible"])
    assert not bool(by.at["ILLIQ.NS", "eligible"])                   # failed stage 1 in 2011
    assert by.at["BIG.NS", "traded_value"] > by.at["SMALL.NS", "traded_value"]   # 2011, not today
    drawn = fs.draw_stocks(sizes, per_tier=1, tiers=("large", "small"))
    assert dict(zip(drawn["ticker"], drawn["tier"])) == {"BIG.NS": "large", "SMALL.NS": "small"}


def test_draw_is_seeded_and_even_across_tiers():
    sizes = pd.DataFrame({"ticker": [f"S{i:02d}.NS" for i in range(9)],
                          "traded_value": [float(100 - i) for i in range(9)], "eligible": True})
    one = fs.draw_stocks(sizes, per_tier=2, tiers=("large", "mid", "small"))
    assert one.equals(fs.draw_stocks(sizes, per_tier=2, tiers=("large", "mid", "small")))
    assert one["tier"].value_counts().to_dict() == {"large": 2, "mid": 2, "small": 2}
    thirds = {"large": {"S00.NS", "S01.NS", "S02.NS"}, "mid": {"S03.NS", "S04.NS", "S05.NS"},
              "small": {"S06.NS", "S07.NS", "S08.NS"}}
    assert all(t in thirds[tier] for t, tier in zip(one["ticker"], one["tier"]))
    assert set(one["tier_size"]) == {3}


# --- the rows -------------------------------------------------------------------------------

def test_rows_use_only_the_past_and_stop_at_the_end():
    stock, bench = frame(walk(2), 1_000_000), frame(walk(3), 1)
    rows = fs.study_rows("X.NS", stock, bench, end=END, vol_forecast=quick_vol)
    assert list(rows.columns[:3]) == ["ticker", "date", "close"]
    assert set(fs.study_features()) <= set(rows.columns)
    for h in config.FEATURE_STUDY_HORIZONS:
        ends = rows[f"end_{h}"].dropna()
        assert ends.max() <= pd.Timestamp(END)                        # never into the holdout
        r = rows.dropna(subset=[f"fwd_{h}"]).iloc[10]
        i = DAYS.get_loc(r["date"])
        assert r[f"fwd_{h}"] == pytest.approx(stock["close"].iloc[i + h] / stock["close"].iloc[i] - 1)
        assert r[f"mkt_{h}"] == pytest.approx(bench["close"].iloc[i + h] / bench["close"].iloc[i] - 1)
        assert r[f"xs_{h}"] == pytest.approx(r[f"fwd_{h}"] - r[f"mkt_{h}"])
        assert r[f"end_{h}"] == DAYS[i + h]
    assert rows["fwd_5"].isna().sum() > 0                             # the last dates have no 5-day return
    assert rows["ret_250"].notna().all()
    # changing prices after a date changes no feature on or before it
    cut = pd.Timestamp("2018-06-29")
    later = stock.copy()
    later.loc[later.index > cut, ["open", "high", "low", "close"]] *= 1.7
    again = fs.study_rows("X.NS", later, bench, end=END, vol_forecast=quick_vol)
    before = rows["date"] <= cut
    pd.testing.assert_frame_equal(rows.loc[before, fs.study_features()], again.loc[before, fs.study_features()])


def test_market_features_against_nifty():
    rng = np.random.default_rng(4)
    rb = rng.normal(0, 0.01, len(DAYS))
    bench = frame(100 * np.cumprod(1 + rb), 1)
    stock = frame(100 * np.cumprod(1 + 2 * rb), 1)                     # twice NIFTY's daily move
    m = fs.market_features(stock, bench).iloc[-1]
    b = config.FEATURE_STUDY_BETA_DAYS
    assert m[f"beta_{b}"] == pytest.approx(2.0) and m[f"corr_nifty_{b}"] == pytest.approx(1.0)
    w = config.FEATURE_STUDY_MARKET_WINDOWS[0]
    own = stock["close"].iloc[-1] / stock["close"].iloc[-1 - w] - 1
    mkt = bench["close"].iloc[-1] / bench["close"].iloc[-1 - w] - 1
    assert m[f"rel_ret_{w}"] == pytest.approx(own - mkt) and m[f"nifty_ret_{w}"] == pytest.approx(mkt)
    assert list(fs.market_features(stock, bench).columns) == fs.market_columns()


def _cross_section_ic_reference(rows, features, target):
    """The plain per-date loop the fast version must match."""
    data = rows[rows[target].notna()]
    cols = list(features) + [target]
    out = {}
    for day, g in data.groupby("date"):
        if len(g) >= config.FEATURE_STUDY_MIN_ROWS:
            r = g[cols].rank()
            with np.errstate(all="ignore"):
                out[day] = r[list(features)].corrwith(r[target])
    return pd.DataFrame(out).T.reindex(columns=list(features))


def test_fast_picking_correlation_matches_the_plain_loop():
    rows = planted_rows(n_tickers=12)
    rng = np.random.default_rng(3)
    cols = ["rsi_14", "adx_14", "nifty_ret_20", "ret_5"]
    rows.loc[rng.random(len(rows)) < 0.1, "adx_14"] = np.nan          # some stocks lack it on some dates
    rows.loc[rows["date"] < "2013-01-01", "ret_5"] = np.nan            # every stock lacks it early on
    rows.loc[rng.random(len(rows)) < 0.05, "fwd_20"] = np.nan
    rows = rows[~((rows["date"] == rows["date"].iloc[0]) & (rows["ticker"] != "T0.NS"))]   # a date too thin
    fast = fs.cross_section_ic(rows, cols, "fwd_20")
    slow = _cross_section_ic_reference(rows, cols, "fwd_20")
    pd.testing.assert_frame_equal(fast, slow, check_freq=False, check_names=False, atol=1e-10, rtol=0)
    assert fast["nifty_ret_20"].isna().all()                              # the same for every stock


def test_the_regressor_repeats_itself_on_its_threads():
    from models.feature_importance import fit_regressor
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(3000, 20)))
    y = pd.Series(rng.normal(size=3000))
    a, b = fit_regressor(X, y), fit_regressor(X, y)
    assert a.get_params()["n_jobs"] == config.FEATURE_STUDY_THREADS
    assert np.array_equal(a.predict(X.to_numpy()), b.predict(X.to_numpy()))


def test_every_feature_has_a_family():
    for f in fs.study_features() + list(fs.FUNDAMENTAL_COLUMNS):
        assert fs.family_of(f) in {name for name, _ in fs.FAMILIES}
    assert fs.family_of("rel_ret_20") == "market" and fs.family_of("ret_20") == "past returns"
    with pytest.raises(KeyError):
        fs.family_of("mystery")


# --- the measures ---------------------------------------------------------------------------

def planted_rows(n_tickers=10, every=5, seed=5):
    """Rows with every study feature random, except: the 20-day return is a market move shared
    by every stock on the date plus a part that follows rsi_14; nifty_ret_20 is the same for
    every stock on a date, as a market-wide feature is."""
    rng = np.random.default_rng(seed)
    dates = DAYS[(DAYS <= pd.Timestamp(END) - pd.Timedelta(days=40))][::every]
    market = pd.Series(rng.normal(0, 0.01, len(dates)), index=dates)
    nifty = pd.Series(rng.normal(size=len(dates)), index=dates)
    parts = []
    for k in range(n_tickers):
        df = pd.DataFrame(rng.normal(size=(len(dates), len(fs.study_features()))), columns=fs.study_features())
        df.insert(0, "ticker", f"T{k}.NS")
        df.insert(1, "date", dates)
        df.insert(2, "close", 100.0)
        df["nifty_ret_20"] = nifty.to_numpy()
        df["mkt_20"] = market.to_numpy()
        df["xs_20"] = 0.05 * df["rsi_14"] + rng.normal(0, 0.02, len(df))
        df["fwd_20"] = df["mkt_20"] + df["xs_20"]
        df["end_20"] = df["date"] + pd.Timedelta(days=28)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


@pytest.mark.slow                                                      # baselines: 20 draws
def test_picking_and_timing_find_the_planted_feature():
    rows = planted_rows()
    noise = [c for c in fs.study_features() if c not in ("rsi_14", "nifty_ret_20")][:20]
    cols = ["rsi_14", "nifty_ret_20"] + noise
    picking = fs.ic_summary(fs.by_month(fs.cross_section_ic(rows, cols, "fwd_20"))).set_index("feature")
    assert picking.at["rsi_14", "mean_ic"] > 0.7 and picking.at["rsi_14", "low"] > 0.6
    assert bool(picking.at["rsi_14", "stable"]) and picking.at["rsi_14", "positive_share"] > 0.95
    assert picking.at["nifty_ret_20", "periods"] == 0                          # the same for every stock that day
    checked = fs.against_null(picking["mean_ic"], fs.relabel_null(rows, cols, "fwd_20", draws=20))
    assert bool(checked.at["rsi_14", "beyond_chance"])
    assert checked.loc[noise, "beyond_chance"].mean() <= 0.25                 # about 2 in 21 by chance
    timing = fs.timing_summary(rows, cols, "xs_20").set_index("feature")
    assert timing.at["rsi_14", "mean_ic"] > 0.7 and timing.at["rsi_14", "periods"] == rows["ticker"].nunique()
    assert timing.at["rsi_14", "stock_share"] == 1.0 and bool(timing.at["rsi_14", "stable"])
    checked = fs.against_null(timing["mean_ic"], fs.shift_null(rows, cols, "xs_20", draws=20))
    assert bool(checked.at["rsi_14", "beyond_chance"])
    assert checked.loc[noise, "beyond_chance"].mean() <= 0.25


def test_market_wide_features_with_no_link_are_not_taken_for_findings():
    """Ten market-wide features (the same for every stock on a date) unrelated to returns
    that share a common market move: averaging thirty stocks does not make one market series
    thirty pieces of evidence, so the timing baseline must slide all stocks together."""
    rng = np.random.default_rng(11)
    rows = planted_rows(n_tickers=10)
    dates = sorted(set(rows["date"]))
    market = pd.Series(rng.normal(0, 0.03, len(dates)), index=dates).rolling(4, min_periods=1).mean()
    rows["fwd_20"] = rows["date"].map(market) + rng.normal(0, 0.01, len(rows))
    cols = []
    for k in range(10):
        name = f"nifty_vol_{k}"
        walk = pd.Series(np.cumsum(rng.normal(size=len(dates))), index=dates)   # slow, like a regime
        rows[name] = rows["date"].map(walk)
        cols.append(name)
    timing = fs.timing_summary(rows, cols, "fwd_20").set_index("feature")
    checked = fs.against_null(timing["mean_ic"], fs.shift_null(rows, cols, "fwd_20", draws=40))
    assert checked["beyond_chance"].mean() <= 0.2


@pytest.mark.slow                                                      # baselines: 20 draws
def test_random_walks_give_no_finding():
    """The trap an earlier version fell into: measured within single years, random walks gave
    slow features timing correlations near -0.4 at 60 days. Over each stock's whole period
    they are near zero, and against the chance baselines few features pass, as many as chance
    allows and no more."""
    rng = np.random.default_rng(7)
    bench = frame(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.011, len(DAYS)))), 1)
    rows = pd.concat([fs.study_rows(f"R{k}.NS", frame(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, len(DAYS)))),
                                                      1_000_000), bench, end=END, vol_forecast=quick_vol)
                      for k in range(12)], ignore_index=True)
    cols = list(config.FEATURE_COLUMNS[:-1])                                    # all but GARCH (stand-in here)
    timing = fs.timing_summary(rows, cols, "fwd_60").set_index("feature")
    assert timing.loc[["close_sma_200", "ret_250", "dist_high_250"], "mean_ic"].abs().max() < 0.1
    checked = fs.against_null(timing["mean_ic"], fs.shift_null(rows, cols, "fwd_60", draws=20))
    assert checked["beyond_chance"].mean() <= 0.25
    picking = fs.ic_summary(fs.by_month(fs.cross_section_ic(rows, cols, "fwd_60"))).set_index("feature")
    checked = fs.against_null(picking["mean_ic"], fs.relabel_null(rows, cols, "fwd_60", draws=20))
    assert checked["beyond_chance"].mean() <= 0.25


@pytest.mark.parametrize("target", ["fwd", "xs"])
def test_weightage_ranks_the_planted_feature_first_and_sums_to_100(target):
    rows = planted_rows(n_tickers=4)
    folds = make_folds(trading_days=DAYS[DAYS <= pd.Timestamp(END)])
    per, fam, skill = fs.weightage(rows, fs.study_features(), 20, folds, target=target)
    assert per["weight_pct"].sum() == pytest.approx(100) and fam["weight_pct"].sum() == pytest.approx(100)
    assert (per["drop"] < 0).any()                                     # noise features made it slightly better ...
    assert (per["weight_pct"] >= 0).all() and (fam["weight_pct"] >= 0).all()   # ... and get no negative share
    assert per.sort_values("weight_pct", ascending=False).iloc[0]["feature"] == "rsi_14"
    assert fam.sort_values("weight_pct", ascending=False).iloc[0]["family"] == "oscillators"
    assert len(skill) == 4 and (skill["rank_ic"] > 0.5).all()
    for fold, (_, s) in zip(folds, skill.iterrows()):                # trained only on rows that end before the test
        assert s["fold"] == fold.name and s["n_train"] > 0 and s["n_test"] > 0


def test_no_weightage_without_skill_in_enough_folds(monkeypatch):
    monkeypatch.setattr(config, "FEATURE_STUDY_SIGNAL_FOLDS", 5)               # more folds than there are
    rows = planted_rows(n_tickers=4)
    folds = make_folds(trading_days=DAYS[DAYS <= pd.Timestamp(END)])
    per, fam, skill = fs.weightage(rows, fs.study_features(), 20, folds)
    assert len(skill) == 4 and per["weight_pct"].isna().all() and fam["weight_pct"].isna().all()


# --- fundamentals ---------------------------------------------------------------------------

STATEMENTS = {"2022-03-31": {"revenue": 100.0, "net_income": 10.0, "equity": 50.0, "total_debt": 25.0, "shares": 10.0},
              "2023-03-31": {"revenue": 120.0, "net_income": 15.0, "equity": 60.0, "total_debt": 30.0, "shares": 10.0}}


def test_fundamentals_are_known_only_after_the_lag():
    dates = pd.DatetimeIndex(["2022-05-27", "2022-06-01", "2023-05-29", "2023-06-01"])
    f = fs.fundamental_features(dates, np.array([20.0, 20.0, 20.0, 30.0]), STATEMENTS, lag_days=60)
    assert f.iloc[0].isna().all()                                      # FY2022 results not out yet
    assert f.iloc[1]["f_roe"] == pytest.approx(0.2) and np.isnan(f.iloc[1]["f_revenue_growth"])
    assert f.iloc[2]["f_roe"] == pytest.approx(0.2)                    # FY2023 not known until 30 May
    last = f.iloc[3]
    assert last["f_roe"] == pytest.approx(0.25) and last["f_debt_to_equity"] == pytest.approx(0.5)
    assert last["f_revenue_growth"] == pytest.approx(0.2) and last["f_earnings_growth"] == pytest.approx(0.5)
    assert last["f_earnings_yield"] == pytest.approx(1.5 / 30) and last["f_book_to_price"] == pytest.approx(6 / 30)


def test_fetch_keeps_going_past_a_failure():
    def fetch(t):
        if t == "BAD.NS":
            raise ConnectionError("down")
        return STATEMENTS
    got = fs.fetch_fundamentals(["GOOD.NS", "BAD.NS"], fetch=fetch, today=date(2026, 12, 2))
    assert got["tickers"] == {"GOOD.NS": STATEMENTS} and "BAD.NS" in got["failed"]
    assert got["fetched_on"] == "2026-12-02" and "revised" in got["source"]


# --- the report -----------------------------------------------------------------------------

def small_result():
    rows = planted_rows(n_tickers=16)
    stocks = pd.DataFrame({"ticker": [f"T{k}.NS" for k in range(16)],
                           "name": ["Tee Zero"] + [f"Tee {k}" for k in range(1, 16)],
                           "traded_value": [float(1e9 - k * 1e7) for k in range(16)],
                           "tier": ["large"] * 8 + ["small"] * 8, "tier_size": [8] * 16})
    folds = make_folds(trading_days=DAYS[DAYS <= pd.Timestamp(END)])[-1:]     # one fold: the text, not the numbers
    statements = {"fetched_on": "2026-12-02", "failed": {"T9.NS": "x"},
                  "tickers": {f"T{k}.NS": STATEMENTS for k in range(16)}}
    return fs.run_study(rows, stocks, folds, statements=statements, horizons=(20,), n_eligible=16,
                        snapshot={"asof": "2026-11-25", "digest": "abc"})


@pytest.mark.slow                                                      # ~40 s: 6 model fits
def test_report_is_deterministic_and_says_what_it_is(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FEATURE_STUDY_PERMUTATION_REPEATS", 1)     # speed: the text, not the numbers
    monkeypatch.setattr(config, "FEATURE_STUDY_NULL_DRAWS", 2)
    result = small_result()
    text = fs.render_feature_study(result)
    assert text == fs.render_feature_study(small_result())
    for phrase in ("not proof that a feature causes", "not a live track record", "Survivorship",
                   "revised figures", config.config_hash(), "holdout", "Tee Zero", "**picking**",
                   "**timing**", "return over NIFTY", "Read with care", "Chance range", "Beyond chance"):
        assert phrase in text, phrase
    assert "`rsi_14`" in text and "oscillators" in text
    assert set(result.ic["group"]) == {"all", "large", "small"}
    assert set(result.ic["lens"]) == {"picking", "timing"} and set(result.weights["target"]) == {"return", "excess"}
    path = fs.write_feature_study(result, tmp_path / "feature_study.md")
    png = tmp_path / "feature_study.png"
    first = png.read_bytes()
    fs.write_feature_study(result, path)
    assert png.read_bytes() == first                                   # same inputs, same bytes
    pdf = tmp_path / "feature_study.pdf"
    first_pdf = pdf.read_bytes()
    assert first_pdf.startswith(b"%PDF")
    assert first_pdf.count(b"/Type /Page\n") + first_pdf.count(b"/Type /Page ") == 2
    fs.write_feature_study(result, path)
    assert pdf.read_bytes() == first_pdf                               # no creation date: same bytes
    words = "\n".join([fs.pdf_headline(result)] + fs.pdf_findings(result) + fs.pdf_implications(result)
                      + fs.pdf_trust(result) + fs.pdf_method(result))
    for phrase in ("D50", "Association, not cause", config.config_hash()[:16], "Chance-tested", "survivorship"):
        assert phrase in words, phrase
    assert " - " not in words and "carry -" not in words and "nan" not in words
    assert (tmp_path / "feature_study_ic.parquet").exists() and (tmp_path / "feature_study_weights.parquet").exists()


def test_study_is_isolated():
    """It trains nothing the registry or the live system uses and writes no state."""
    for module in ("research/feature_study.py", "models/feature_importance.py"):
        source = (config.ROOT / module).read_text(encoding="utf-8")
        for word in ("StateStore", "write_champion", "save_model", "champion.json", "set_system_status",
                     "write_news_event", "EVENTS_PATH", "config.LAKE_DIR"):
            assert word not in source, (module, word)
    assert "xgboost" not in (config.ROOT / "research/feature_study.py").read_text(encoding="utf-8")   # rule 4


def test_study_settings_validated_and_outside_the_research_hash(tmp_path):
    names = {n for n in config.RUNTIME_SPEC if n.startswith("FEATURE_STUDY_")}
    assert len(names) == 17 and not names & set(config.parameters())
    _assert_config_error(tmp_path, _replace_assignment("FEATURE_STUDY_END", "date(2025, 6, 30)"), "HOLDOUT_START")
    _assert_config_error(tmp_path, _replace_assignment("FEATURE_STUDY_HORIZONS", "(5, 5)"), "FEATURE_STUDY_HORIZONS")
