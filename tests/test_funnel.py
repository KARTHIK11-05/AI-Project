"""Tasks 1.12-1.13: funnel stages 1-4 (TRD 7.2, D26).

`funnel_measures` computes the raw numbers each stage looks at, per date; `funnel_stages`
applies the thresholds from config and gives each stage a pass or fail plus a reason.
Boundary tests feed hand-made measures to `funnel_stages`, so each threshold is hit exactly.
"""
import numpy as np
import pandas as pd
import pytest

import config
from conftest import assert_frame_invariant, bars_from_closes, sample_dates, synthetic_ohlcv
from data.db import QuarantinedTickerError, UnknownTickerError
from features import funnel
from features.ml_features import indicator_vector
from features.price_action import trend_state

pytestmark = pytest.mark.phase1


def _good_measures(n: int = 1, **changes) -> pd.DataFrame:
    """Measures that pass every stage, with `changes` applied to every row."""
    row = {
        "close": 100.0,
        "traded_value": config.MIN_TRADED_VALUE * 2.0,
        "avg_volume": config.MIN_VOLUME * 2.0,
        "sma_short": 95.0,
        "sma_long": 90.0,
        "trend": "up",
        "ret_6m": 20.0,
        "bench_ret_6m": 10.0,
        "volume_recent": 120_000.0,
        "volume_base": 100_000.0,
        "prior_high": 101.0,
        "volume_ratio": 1.0,
        "heavy_selling_days": 0.0,
        "rsi": 55.0,
    }
    row.update(changes)
    index = pd.bdate_range("2024-01-01", periods=n, name="date")
    return pd.DataFrame([row] * n, index=index)


def _rows(column: str, values) -> pd.DataFrame:
    df = _good_measures(len(values))
    df[column] = values
    return df


def _flat_benchmark(index, level: float = 1000.0) -> pd.DataFrame:
    return pd.DataFrame({"open": level, "high": level, "low": level, "close": level,
                         "volume": 1}, index=index)


# --- Stage 1: liquidity -----------------------------------------------------------------

def _check_stage1(column, values, expected, reason):
    out = funnel.funnel_stages(_rows(column, values))
    assert out["stage1"].tolist() == expected
    assert out["stage1_reason"].tolist() == ["" if ok else reason for ok in expected]


def test_stage1_traded_value_boundary():
    t = config.MIN_TRADED_VALUE
    _check_stage1("traded_value", [t - 1, t, t + 1], [False, True, True], "low_traded_value")


def test_stage1_volume_boundary():
    t = config.MIN_VOLUME
    _check_stage1("avg_volume", [t - 1, t, t + 1], [False, True, True], "low_volume")


def test_stage1_price_boundary():
    t = config.MIN_PRICE
    df = _rows("close", [t - 0.01, t, t + 0.01])
    df[["sma_short", "sma_long"]] = [t * 0.5, t * 0.4]        # keep stage 2 out of the way
    out = funnel.funnel_stages(df)
    assert out["stage1"].tolist() == [False, True, True]
    assert out["stage1_reason"].tolist() == ["low_price", "", ""]


def test_stage1_lists_every_failed_check():
    df = _good_measures(traded_value=1.0, avg_volume=1.0, close=1.0, sma_short=0.9,
                        sma_long=0.8)
    assert funnel.funnel_stages(df)["stage1_reason"].iloc[0] == \
        "low_traded_value,low_volume,low_price"


def test_stage1_missing_history_fails():
    out = funnel.funnel_stages(_rows("traded_value", [np.nan]))
    assert not out["stage1"].iloc[0]
    assert out["stage1_reason"].iloc[0] == "no_history"


# --- Stage 2: trend ---------------------------------------------------------------------

def test_stage2_requires_close_above_sma200():
    out = funnel.funnel_stages(_rows("close", [89.99, 90.0, 90.01]))
    assert out["stage2"].tolist() == [False, False, True]
    assert out["stage2_reason"].tolist() == ["below_sma_long", "below_sma_long", ""]


def test_stage2_requires_sma50_above_sma200():
    out = funnel.funnel_stages(_rows("sma_short", [89.99, 90.0, 90.01]))
    assert out["stage2"].tolist() == [False, False, True]
    assert out["stage2_reason"].tolist() == ["sma_short_not_above_long"] * 2 + [""]


def test_stage2_requires_hh_hl():
    out = funnel.funnel_stages(_rows("trend", ["up", "sideways", "down"]))
    assert out["stage2"].tolist() == [True, False, False]
    assert out["stage2_reason"].tolist() == ["", "no_hh_hl", "no_hh_hl"]


def test_stage2_missing_history_fails():
    out = funnel.funnel_stages(_rows("sma_long", [np.nan]))
    assert not out["stage2"].iloc[0]
    assert out["stage2_reason"].iloc[0] == "no_history"


# --- Stage 3: relative strength ---------------------------------------------------------

def test_stage3_six_month_return_vs_nifty_boundary():
    out = funnel.funnel_stages(_rows("ret_6m", [9.99, 10.0, 10.01]))
    assert out["stage3"].tolist() == [False, False, True]
    assert out["stage3_reason"].tolist() == ["weak_relative_strength"] * 2 + [""]
    missing = funnel.funnel_stages(_rows("bench_ret_6m", [np.nan]))
    assert missing["stage3_reason"].iloc[0] == "no_history"


def test_stage3_measures_align_benchmark_by_date():
    """Both returns span the same two dates; a benchmark holiday takes the last close
    before it, never a later one."""
    df = synthetic_ohlcv(n=400, seed=21)
    bench = synthetic_ohlcv(n=400, seed=22, start_price=1000.0)
    holiday = df.index[300 - config.RS_LOOKBACK_BARS]
    bench = bench.drop(holiday)
    m = funnel.funnel_measures(df, bench)
    i, k = 300, config.RS_LOOKBACK_BARS
    assert m["ret_6m"].iloc[i] == pytest.approx(
        (df["close"].iloc[i] / df["close"].iloc[i - k] - 1) * 100)
    before = bench["close"].loc[:holiday].iloc[-1]
    assert m["bench_ret_6m"].iloc[i] == pytest.approx(
        (bench["close"].loc[df.index[i]] / before - 1) * 100)
    assert np.isnan(m["ret_6m"].iloc[k - 1]) and not np.isnan(m["ret_6m"].iloc[k])


def test_stage3_no_benchmark_before_its_history_starts():
    """A stock listed before the benchmark's first date gets no benchmark return until the
    benchmark has RS_LOOKBACK_BARS of its own history; nothing is filled backwards."""
    df = synthetic_ohlcv(n=500, seed=23)
    start = 100
    bench = synthetic_ohlcv(n=500, seed=24, start_price=1000.0).iloc[start:]
    bench_ret = funnel.funnel_measures(df, bench)["bench_ret_6m"]
    first = start + config.RS_LOOKBACK_BARS
    assert bench_ret.iloc[:first].isna().all()
    assert bench_ret.iloc[first:].notna().all()


# --- Stage 4: volume and RSI ------------------------------------------------------------

def _quiet_bars(n: int = 60, volume: int = 100_000) -> pd.DataFrame:
    """A gentle sawtooth around 100 (RSI near 50) on constant volume: no volume signal."""
    closes = 100 + np.tile([0.0, 0.5, 1.0, 0.5], n // 4 + 1)[:n]
    return bars_from_closes(closes, spread=0.3, volume=volume)


def _stage4(df: pd.DataFrame) -> pd.Series:
    out = funnel.funnel_frame(df, _flat_benchmark(df.index))
    return out.iloc[-1]


def test_stage4_quiet_volume_fails():
    last = _stage4(_quiet_bars())
    assert not last["stage4"]
    assert last["stage4_reason"] == "no_volume_signal"


def test_stage4_rising_volume_passes():
    df = _quiet_bars()
    df.iloc[-config.VOLUME_RISING_BARS:, df.columns.get_loc("volume")] = 130_000
    last = _stage4(df)
    assert last["volume_recent"] > last["volume_base"]
    assert last["stage4"], last["stage4_reason"]


def test_stage4_breakout_on_high_volume_passes():
    """Low volume before the breakout keeps the 5-day average below the base, so only the
    breakout path can pass."""
    df = _quiet_bars()
    vol = df.columns.get_loc("volume")
    df.iloc[-config.VOLUME_RISING_BARS:-1, vol] = 60_000
    df.iloc[-1, df.columns.get_loc("close")] = 103.0
    df.iloc[-1, df.columns.get_loc("high")] = 103.3

    df.iloc[-1, vol] = 180_000
    last = _stage4(df)
    assert last["volume_recent"] <= last["volume_base"]
    assert last["close"] > last["prior_high"]
    assert last["volume_ratio"] >= config.VOLUME_SURGE_RATIO
    assert last["stage4"], last["stage4_reason"]

    df.iloc[-1, vol] = 120_000                                # breakout on ordinary volume
    assert _stage4(df)["stage4_reason"] == "no_volume_signal"


def test_stage4_volume_surge_boundary():
    surge = config.VOLUME_SURGE_RATIO
    df = _good_measures(3, volume_recent=90_000.0, close=105.0)
    df["volume_ratio"] = [surge - 0.01, surge, surge + 0.01]
    assert funnel.funnel_stages(df)["stage4"].tolist() == [False, True, True]
    at_high = _good_measures(volume_recent=90_000.0, volume_ratio=surge * 2, close=101.0)
    assert funnel.funnel_stages(at_high)["stage4_reason"].iloc[0] == "no_volume_signal"


def test_stage4_heavy_selling_fails():
    out = funnel.funnel_stages(_rows("heavy_selling_days", [0.0, 1.0, 2.0]))
    assert out["stage4"].tolist() == [True, False, False]
    assert out["stage4_reason"].tolist() == ["", "heavy_selling", "heavy_selling"]


def test_heavy_selling_days_counted_from_prices():
    """A drop of HEAVY_SELL_DROP_PCT on a volume surge counts for HEAVY_SELL_BARS bars;
    the same drop on ordinary volume, or a smaller drop on a surge, does not count."""
    df = _quiet_bars(80)
    close, vol = df.columns.get_loc("close"), df.columns.get_loc("volume")
    drop = 1 - config.HEAVY_SELL_DROP_PCT / 100
    surge = int(100_000 * config.VOLUME_SURGE_RATIO)
    day = 60
    df.iloc[day, close] = df["close"].iloc[day - 1] * drop
    df.iloc[day, vol] = surge
    counts = funnel.funnel_measures(df, _flat_benchmark(df.index))["heavy_selling_days"]
    window = range(day, day + config.HEAVY_SELL_BARS)
    assert counts.iloc[list(window)].tolist() == [1.0] * config.HEAVY_SELL_BARS
    assert counts.iloc[day - 1] == 0 and counts.iloc[day + config.HEAVY_SELL_BARS] == 0

    for close_mult, volume in [(drop, surge - 1000), (drop + 0.001, surge)]:
        other = _quiet_bars(80)
        other.iloc[day, close] = other["close"].iloc[day - 1] * close_mult
        other.iloc[day, vol] = volume
        counts = funnel.funnel_measures(other, _flat_benchmark(other.index))
        assert counts["heavy_selling_days"].iloc[day] == 0


def test_stage4_rsi_band_boundaries():
    out = funnel.funnel_stages(_rows("rsi", [19.9, 20.0, 80.0, 80.1]))
    assert out["stage4"].tolist() == [False, True, True, False]
    assert out["stage4_reason"].tolist() == ["rsi_out_of_band", "", "", "rsi_out_of_band"]


# --- The whole frame --------------------------------------------------------------------

def test_stages_are_judged_independently():
    """A stage-1 failure does not hide the stage-2 verdict; `failed_stage` is the first."""
    out = funnel.funnel_stages(_good_measures(traded_value=1.0))
    assert out[["stage1", "stage2", "passed"]].iloc[0].tolist() == [False, True, False]
    assert out["failed_stage"].iloc[0] == 1
    assert out["reason"].iloc[0] == "stage1: low_traded_value"
    only_two = funnel.funnel_stages(_good_measures(trend="down")).iloc[0]
    assert not only_two["passed"] and only_two["failed_stage"] == 2
    assert only_two["reason"] == "stage2: no_hh_hl"
    only_four = funnel.funnel_stages(_good_measures(rsi=90.0)).iloc[0]
    assert only_four["failed_stage"] == 4 and only_four["reason"] == "stage4: rsi_out_of_band"
    both = funnel.funnel_stages(_good_measures(traded_value=1.0, trend="down")).iloc[0]
    assert both["failed_stage"] == 1 and both["reason"] == "stage1: low_traded_value"
    passing = funnel.funnel_stages(_good_measures())
    assert passing["passed"].iloc[0] and passing["failed_stage"].iloc[0] == 0
    assert passing["reason"].iloc[0] == ""


def test_measures_match_hand_computation():
    df = synthetic_ohlcv(n=400, seed=3)
    m = funnel.funnel_measures(df, _flat_benchmark(df.index))
    n = config.LIQUIDITY_BARS
    i = 300
    window = df.iloc[i - n + 1: i + 1]
    assert m["traded_value"].iloc[i] == pytest.approx((window["close"] * window["volume"]).mean())
    assert m["avg_volume"].iloc[i] == pytest.approx(window["volume"].mean())
    assert m["close"].iloc[i] == df["close"].iloc[i]
    assert m["sma_short"].iloc[i] == pytest.approx(
        df["close"].iloc[i - config.TREND_SMA_SHORT + 1: i + 1].mean())
    assert m["sma_long"].iloc[i] == pytest.approx(
        df["close"].iloc[i - config.TREND_SMA_LONG + 1: i + 1].mean())
    assert m["trend"].equals(trend_state(df).rename("trend"))
    assert np.isnan(m["sma_long"].iloc[config.TREND_SMA_LONG - 2])
    assert not np.isnan(m["sma_long"].iloc[config.TREND_SMA_LONG - 1])

    r, b = config.VOLUME_RISING_BARS, config.VOLUME_AVG_BARS
    v = df["volume"].astype(float)
    assert m["volume_recent"].iloc[i] == pytest.approx(v.iloc[i - r + 1: i + 1].mean())
    assert m["volume_base"].iloc[i] == pytest.approx(v.iloc[i - r - b + 1: i - r + 1].mean())
    assert m["prior_high"].iloc[i] == df["high"].iloc[i - config.BREAKOUT_BARS: i].max()
    assert m["volume_ratio"].iloc[i] == pytest.approx(v.iloc[i] / v.iloc[i - b: i].mean())
    rsi = indicator_vector(df)[f"rsi_{config.FUNNEL_RSI_PERIOD}"]
    pd.testing.assert_series_equal(m["rsi"], rsi, check_names=False)


def _zigzag_trend(start: float, step: int, legs: int = 60, leg: int = 5) -> np.ndarray:
    """Closes that zigzag up (step +1) or down (step -1): each leg moves 3 points with the
    trend and 2 against, so swing highs and lows both advance."""
    out = [float(start)]
    for k in range(legs):
        target = out[-1] + step * (3 if k % 2 == 0 else -2)
        out.extend(np.linspace(out[-1], target, leg + 1)[1:])
    return np.array(out)


def test_uptrend_passes_and_downtrend_fails_stages_2_and_3():
    up_df = bars_from_closes(_zigzag_trend(50, +1), volume=500_000)
    down_df = bars_from_closes(_zigzag_trend(200, -1), volume=500_000)
    up = funnel.funnel_frame(up_df, _flat_benchmark(up_df.index)).iloc[-1]
    down = funnel.funnel_frame(down_df, _flat_benchmark(down_df.index)).iloc[-1]
    assert up["stage1"] and up["stage2"] and up["stage3"]
    assert down["stage1"] and not down["stage2"] and not down["stage3"]
    assert down["stage2_reason"] == "below_sma_long,sma_short_not_above_long,no_hh_hl"


def test_funnel_frame_joins_measures_and_stages():
    df = synthetic_ohlcv(n=300, seed=5)
    bench = _flat_benchmark(df.index)
    frame = funnel.funnel_frame(df, bench)
    m = funnel.funnel_measures(df, bench)
    pd.testing.assert_frame_equal(frame[list(m.columns)], m)
    pd.testing.assert_frame_equal(frame.drop(columns=list(m.columns)), funnel.funnel_stages(m))


@pytest.mark.phase1
@pytest.mark.gate
def test_funnel_point_in_time():
    """The verdict on a date is the same whether or not later data exists, for the stock
    and for the benchmark. Their trading days differ, so the date alignment is tested."""
    df = synthetic_ohlcv(n=600, seed=11, drift=0.001).iloc[lambda d: np.arange(len(d)) % 11 != 5]
    bench = synthetic_ohlcv(n=600, seed=12, start_price=1000.0)
    bench = bench.iloc[lambda d: np.arange(len(d)) % 7 != 3]

    def frame(ohlcv):
        return funnel.funnel_frame(ohlcv, bench.loc[:ohlcv.index[-1]])
    frame.__name__ = "funnel_frame"
    assert_frame_invariant(frame, df, sample_dates(df, n=8, skip=210))


# --- run_funnel -------------------------------------------------------------------------

class FakeReader:
    """Stands in for `data.db.get_ohlcv`: serves frames by ticker and refuses reads past
    asof, like the real reader."""

    def __init__(self, frames: dict, quarantined=()):
        self.frames, self.quarantined = frames, set(quarantined)
        self.calls = []

    def __call__(self, ticker, start, end, asof):
        self.calls.append((ticker, end, asof))
        assert pd.Timestamp(end) <= pd.Timestamp(asof)
        if ticker in self.quarantined:
            raise QuarantinedTickerError(ticker)
        if ticker not in self.frames:
            raise UnknownTickerError(ticker)
        return self.frames[ticker].loc[:pd.Timestamp(end)].copy()


def _universe():
    up = bars_from_closes(_zigzag_trend(50, +1), volume=500_000)
    index = up.index
    up.iloc[-config.VOLUME_RISING_BARS:, up.columns.get_loc("volume")] = 700_000
    frames = {
        config.BENCHMARK_TICKER: _flat_benchmark(index),
        "UP.NS": up,
        "THIN.NS": up.assign(volume=1_000),
        "DOWN.NS": bars_from_closes(_zigzag_trend(200, -1), volume=500_000),
        "LAGGARD.NS": up.copy(),
        "QUIET.NS": bars_from_closes(_zigzag_trend(50, +1), volume=500_000),
        "STALE.NS": up.iloc[:-3],
    }
    frames["DOWN.NS"].index = index
    frames["QUIET.NS"].index = index
    return frames, index[-1]


def test_stage_counts_reported():
    frames, asof = _universe()
    result = funnel.run_funnel(asof, ["UP.NS", "THIN.NS", "DOWN.NS", "QUIET.NS", "STALE.NS",
                                      "GONE.NS", "BAD.NS"],
                               reader=FakeReader(frames, quarantined={"BAD.NS"}))
    assert result.survivors == ["UP.NS"]
    assert result.stage_counts == {"input": 7, "excluded": 2, "stage1": 2, "stage2": 1,
                                   "stage3": 0, "stage4": 1, "passed": 1}
    assert sum(v for k, v in result.stage_counts.items() if k != "input") == 7
    assert result.excluded == {"BAD.NS": "quarantined", "GONE.NS": "not in lake"}
    v = result.verdicts
    assert v.loc["THIN.NS", "reason"] == "stage1: low_traded_value,low_volume"
    assert v.loc["STALE.NS", "reason"] == "stage1: no_bar_on_asof"
    assert v.loc["DOWN.NS", "failed_stage"] == 2
    assert v.loc["QUIET.NS", "reason"] == "stage4: no_volume_signal"
    assert v.loc["UP.NS", "passed"]

    strong_nifty = frames[config.BENCHMARK_TICKER].copy()
    strong_nifty["close"] = np.linspace(500, 2000, len(strong_nifty))   # beats LAGGARD
    lag = funnel.run_funnel(asof, ["LAGGARD.NS"],
                            reader=FakeReader({**frames, config.BENCHMARK_TICKER: strong_nifty}))
    assert lag.stage_counts["stage3"] == 1
    assert lag.verdicts.loc["LAGGARD.NS", "reason"] == "stage3: weak_relative_strength"


def test_run_funnel_reads_only_up_to_asof():
    frames, last = _universe()
    asof = frames["UP.NS"].index[-40]
    reader = FakeReader(frames)
    result = funnel.run_funnel(asof, ["UP.NS", "DOWN.NS"], reader=reader)
    assert {pd.Timestamp(end) for _, end, _ in reader.calls} == {asof}
    assert {pd.Timestamp(a) for _, _, a in reader.calls} == {asof}
    expected = funnel.funnel_frame(frames["UP.NS"].loc[:asof],
                                   frames[config.BENCHMARK_TICKER].loc[:asof]).iloc[-1]
    got = result.verdicts.loc["UP.NS"]
    assert got["failed_stage"] == expected["failed_stage"]
    assert got["reason"] == expected["reason"]
    assert result.asof == pd.Timestamp(asof)


def test_run_funnel_default_universe_skips_the_benchmark(monkeypatch):
    frames, asof = _universe()
    monkeypatch.setattr(funnel, "lake_tickers", lambda: sorted(frames))
    result = funnel.run_funnel(asof, reader=FakeReader(frames))
    assert config.BENCHMARK_TICKER not in result.verdicts.index
    assert result.stage_counts["input"] == len(frames) - 1
    assert result.survivors == ["LAGGARD.NS", "UP.NS"]           # sorted
