"""Task 1.10: the indicator vector (TRD 7.1). Hand-coded formulas (D21), checked against
hand-worked numbers; the GARCH fit is passed in from models/volatility.py."""
import re

import numpy as np
import pandas as pd
import pytest

import config
from conftest import ROOT, assert_frame_invariant, sample_dates, synthetic_ohlcv
from features import ml_features as mf


def _closes(values) -> pd.DataFrame:
    c = np.asarray(values, dtype=float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1000},
                        index=pd.bdate_range("2024-01-01", periods=len(c), name="date"))


def _fake_vol(returns: pd.Series, horizon: int) -> float:
    return float(returns.std() * np.sqrt(horizon) * 100)


def test_rsi_matches_reference_values():
    # Changes +1, -1, +2, +1 with period 2. Seed: gain (1+0)/2 = 0.5, loss (0+1)/2 = 0.5,
    # RSI 50. Then gain (0.5+2)/2 = 1.25, loss 0.25: RS 5, RSI 83.33. Then gain 1.125,
    # loss 0.125: RS 9, RSI 90.
    rsi = mf._column(_closes([10, 11, 10, 12, 13]), "rsi_2")
    assert rsi.iloc[:2].isna().all()
    assert rsi.iloc[2:].tolist() == pytest.approx([50.0, 100 - 100 / 6, 90.0])


def test_rsi_bounds_on_one_way_series():
    assert mf._column(_closes(np.arange(1, 30)), "rsi_14").dropna().eq(100).all()
    assert mf._column(_closes(np.arange(30, 1, -1)), "rsi_14").dropna().eq(0).all()


def test_atr_matches_reference_values():
    # True ranges 2, 2, 2, 3, 4 with period 3: seed 2, then (2x2+3)/3 = 7/3, then
    # (7/3x2+4)/3 = 26/9. atr_pct divides by the close (11, 9, 12).
    df = pd.DataFrame({"open": [9, 10, 11, 9, 12], "high": [10, 11, 12, 11, 13],
                       "low": [8, 9, 10, 8, 10], "close": [9, 10, 11, 9, 12], "volume": 1},
                      index=pd.bdate_range("2024-01-01", periods=5, name="date"))
    atr = mf._column(df, "atr_pct_3")
    assert atr.iloc[:2].isna().all()
    assert atr.iloc[2:].tolist() == pytest.approx([2 / 11 * 100, 7 / 3 / 9 * 100,
                                                   26 / 9 / 12 * 100])


def test_macd_matches_reference_values():
    # Closes 1, 2, 3, 4; fast 2 (alpha 2/3), slow 3 (alpha 1/2), signal 2.
    # Fast EMA 1, 5/3, 23/9, 95/27; slow EMA 1, 3/2, 9/4, 25/8.
    # Line 11/36 and 85/216; signal 11/36 + 2/3 x (85/216 - 11/36) = 236/648; hist 19/648.
    df = _closes([1, 2, 3, 4])
    line = mf._column(df, "macd_line_2_3") * df["close"] / 100
    signal = mf._column(df, "macd_signal_2_3_2") * df["close"] / 100
    hist = mf._column(df, "macd_hist_2_3_2") * df["close"] / 100
    assert line.iloc[:2].isna().all()
    assert line.iloc[2:].tolist() == pytest.approx([11 / 36, 85 / 216])
    assert signal.iloc[:3].isna().all() and signal.iloc[3] == pytest.approx(236 / 648)
    assert hist.iloc[3] == pytest.approx(19 / 648)


def test_simple_columns_on_known_values():
    df = _closes([100, 102, 101, 104, 103, 105])
    assert mf._column(df, "ret_1").iloc[1] == pytest.approx(2.0)
    assert mf._column(df, "close_sma_2").iloc[1] == pytest.approx((102 / 101 - 1) * 100)
    assert mf._column(df, "range_pos_3").iloc[3] == pytest.approx(1.0)
    assert mf._column(df, "up_days_3").iloc[3] == pytest.approx(2 / 3)
    breakout = mf._column(df, "breakout_2")
    assert breakout.iloc[3] == 1.0 and breakout.iloc[4] == 0.0
    assert mf._column(df, "er_2").iloc[2] == pytest.approx(1 / 3)      # |101-100| / (2 + 1)


def test_bounded_columns_stay_in_range():
    feats = mf.indicator_vector(synthetic_ohlcv(n=400, seed=2))
    for col in ("rsi_14", "stoch_k_14", "mfi_14", "adx_14", "plus_di_14", "aroon_up_25"):
        assert feats[col].dropna().between(0, 100).all(), col
    assert feats["willr_14"].dropna().between(-100, 0).all()
    assert feats["range_pos_20"].dropna().between(0, 1).all()
    assert feats["obv_ratio_20"].dropna().between(-1, 1).all()


def test_feature_columns_fixed_and_ordered():
    df = synthetic_ohlcv(n=300)
    feats = mf.indicator_vector(df)
    assert tuple(feats.columns) == config.FEATURE_COLUMNS
    assert 55 <= len(config.FEATURE_COLUMNS) <= 65
    assert feats.index.equals(df.index)
    assert feats["garch_vol_20"].isna().all()            # no forecaster passed in


def test_unknown_column_name_raises():
    with pytest.raises(ValueError, match="no builder"):
        mf._column(synthetic_ohlcv(n=50), "magic_7")


def test_warmup_rows_are_nan_not_filled():
    df = synthetic_ohlcv(n=300)
    feats = mf.indicator_vector(df)
    assert feats["close_sma_200"].first_valid_index() == df.index[199]
    assert feats["ret_250"].first_valid_index() == df.index[250]
    assert feats["rsi_14"].first_valid_index() == df.index[14]
    warm = feats.iloc[260:].drop(columns="garch_vol_20")
    assert not warm.isna().any().any()


def test_garch_feature_uses_trailing_window_only():
    df = synthetic_ohlcv(n=config.GARCH_WINDOW + 40, seed=4)
    seen = []

    def recording(returns, horizon):
        seen.append(returns)
        return _fake_vol(returns, horizon)

    dates = [df.index[config.GARCH_WINDOW - 1], df.index[config.GARCH_WINDOW], df.index[-1]]
    col = mf.indicator_vector(df, vol_forecast=recording, garch_dates=dates)["garch_vol_20"]
    assert np.isnan(col.loc[dates[0]])                   # not enough history yet
    assert len(seen) == 2
    log_returns = np.log(df["close"]).diff()
    for returns, day in zip(seen, dates[1:]):
        assert returns.index[-1] == day
        assert len(returns) == config.GARCH_WINDOW
        pd.testing.assert_series_equal(returns, log_returns.loc[:day].iloc[-config.GARCH_WINDOW:],
                                       check_names=False)
    assert col.drop(dates).isna().all()                  # only the requested dates are fitted


def test_features_package_does_not_import_arch():
    banned = re.compile(r"^\s*(import|from)\s+(arch|xgboost|torch|statsforecast)\b",
                        re.MULTILINE)
    offenders = [p.name for p in (ROOT / "features").glob("*.py")
                 if banned.search(p.read_text(encoding="utf-8"))]
    assert offenders == []


def test_indicator_truncation_invariance():
    df = synthetic_ohlcv(n=config.GARCH_WINDOW + 60, seed=6)

    def vector(ohlcv):
        return mf.indicator_vector(ohlcv, vol_forecast=_fake_vol)

    assert vector(df)["garch_vol_20"].notna().sum() > 50
    assert_frame_invariant(vector, df, sample_dates(df, n=6, skip=250))
