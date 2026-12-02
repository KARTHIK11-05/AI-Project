"""Feature influence study (D91): which features go with later price moves.

Isolated research, the first step of the owner's final-training design (D50). It reads the
frozen research lake only (D81), up to FEATURE_STUDY_END (before HOLDOUT_START), and writes
`reports/feature_study.md`, `reports/feature_study.png` and two tables beside them. It
trains nothing the registry, the champion or the live system uses, and writes no state.

1. Stocks: NSE stocks with clean prices from the first trading day of FEATURE_STUDY_SIZE_YEAR
   to FEATURE_STUDY_END that passed funnel stage 1 (MIN_TRADED_VALUE, MIN_VOLUME, MIN_PRICE,
   medians over that year) are split into thirds by that year's median daily traded value
   (large, mid, small) and FEATURE_STUDY_STOCKS_PER_TIER are drawn from each with SEED. Only
   what was known in that year decides, so later winners are not favoured.
2. Rows: one per stock every FEATURE_STUDY_SAMPLE_EVERY trading days: the 60 model features
   (`indicator_vector`, GARCH as in the event table) and the market family (returns relative
   to NIFTY, NIFTY's own trend and volatility, beta and correlation), all known at the date,
   and over each of FEATURE_STUDY_HORIZONS the forward return, NIFTY's return over the same
   days and the excess return (the first less the second), kept only when it ends by
   FEATURE_STUDY_END.
3. Rank correlation, two questions kept apart, because every stock shares the market's move:
   picking (on each date, across the group's stocks: which stock does better than the
   others; averaged per month) and timing (each stock against its own later return over the
   whole period, averaged over stocks). Market-wide features are the same for every stock on
   a date, so they have no picking value by construction and are measured for timing only.
   Each figure is set against a chance baseline from the same data, FEATURE_STUDY_NULL_DRAWS
   times: for picking, each stock's returns paired with another stock's features; for timing,
   all stocks' returns slid together by at least a year against their features, which keeps
   their autocorrelation and common market moves (measured within single years instead, random walks gave the price
   against its 200-day average about -0.4 at 60 days). A figure counts only beyond every
   baseline draw; a feature with no real link still does so about 2 times in draws + 1.
4. Weightage: on the harness folds 1-4 (rule 7), a regressor (models.feature_importance) is
   fitted on each fold's training rows (target: the percentile rank of the return, or of the
   excess return over NIFTY) and on its test rows each feature, and each family, is
   shuffled; the mean drop in rank correlation, floored at zero and scaled to 100%, is its
   weightage. The excess target takes out the common market move. A weightage is reported
   only where the model's rank correlation was positive in FEATURE_STUDY_SIGNAL_FOLDS folds.
5. Fundamentals, a side study: Yahoo's annual statements, revised figures, each taken as
   known FEATURE_STUDY_FUNDAMENTAL_LAG_DAYS after the year end; rank correlation only, over
   the few years they cover. Fundamentals stay out of training, labels and backtests (D9).

Association, not cause: the report says so. `python -m research.feature_study
[--fetch-fundamentals] [--out PATH]`.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

import config
from data.build_universe import read_universe
from data.db import (QuarantinedTickerError, UnknownTickerError, get_ohlcv, lake_tickers,
                     use_research_lake)
from features.ml_features import indicator_vector
from models.feature_importance import fit_regressor, permutation_drops
from models.volatility import garch_vol_forecast
from research.harness import Fold, make_folds, split_fold

REPORT_PATH = config.REPORTS_DIR / "feature_study.md"
PLOT_PATH = config.REPORTS_DIR / "feature_study.png"
IC_PATH = config.REPORTS_DIR / "feature_study_ic.parquet"
WEIGHTS_PATH = config.REPORTS_DIR / "feature_study_weights.parquet"
ALL = "all"
Reader = Callable[..., pd.DataFrame]

# family -> name prefixes; the first family whose prefix matches a feature holds it
FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("past returns", ("ret_",)),
    ("trend", ("close_sma_", "close_ema_", "sma_ratio_", "sma_slope_", "macd_", "adx_",
               "plus_di_", "minus_di_", "aroon_", "er_")),
    ("oscillators", ("rsi_", "stoch_", "willr_", "zscore_", "bb_pctb_")),
    ("volume", ("mfi_", "cmf_", "obv_", "volume_", "log_traded_value_")),
    ("volatility", ("atr_pct_", "realized_vol_", "bb_width_", "garch_vol_")),
    ("price position", ("range_pos_", "dist_high_", "dist_low_", "breakout_", "up_days_")),
    ("candle shape", ("body_pct", "upper_wick_", "lower_wick_", "gap_pct")),
    ("market", ("rel_ret_", "nifty_", "beta_", "corr_nifty_")),
    ("fundamentals", ("f_",)),
)
FUNDAMENTAL_COLUMNS = ("f_roe", "f_debt_to_equity", "f_net_margin", "f_revenue_growth",
                       "f_earnings_growth", "f_earnings_yield", "f_book_to_price")
# Yahoo statement rows -> our names
_INCOME_ROWS = {"revenue": "Total Revenue", "net_income": "Net Income"}
_BALANCE_ROWS = {"equity": "Stockholders Equity", "total_debt": "Total Debt",
                 "shares": "Ordinary Shares Number"}


def family_of(feature: str) -> str:
    for family, prefixes in FAMILIES:
        if feature.startswith(prefixes):
            return family
    raise KeyError(f"{feature} belongs to no family")


def market_columns() -> list[str]:
    cols = []
    for w in config.FEATURE_STUDY_MARKET_WINDOWS:
        cols += [f"rel_ret_{w}", f"nifty_ret_{w}", f"nifty_vol_{w}"]
    b = config.FEATURE_STUDY_BETA_DAYS
    return cols + [f"beta_{b}", f"corr_nifty_{b}", f"nifty_above_sma_{config.TREND_SMA_LONG}"]


def study_features() -> list[str]:
    """The features of the main study, in report order: the model's, then the market family."""
    return list(config.FEATURE_COLUMNS) + market_columns()


# --- 1. Stocks ------------------------------------------------------------------------------

def _read(reader: Reader | None, ticker: str, end: date) -> pd.DataFrame:
    return (reader or get_ohlcv)(ticker, None, end, end)


def size_table(tickers: Sequence[str], *, reader: Reader | None = None, year: int | None = None,
               end: date | None = None) -> pd.DataFrame:
    """Per NSE ticker with clean prices across the study: the size year's median daily traded
    value (close x volume) and whether it passed funnel stage 1 that year (medians of the
    LIQUIDITY_BARS-day averages against MIN_TRADED_VALUE and MIN_VOLUME, median close against
    MIN_PRICE). Quarantined tickers, those starting after the size year's first trading day
    and those ending before the study's last are left out."""
    year = year or config.FEATURE_STUDY_SIZE_YEAR
    end = end or config.FEATURE_STUDY_END
    bench = _read(reader, config.BENCHMARK_TICKER, end)
    days = bench.loc[str(year)].index
    first, last = days[0], bench.index[-1]
    rows = []
    for ticker in tickers:
        if not ticker.endswith(".NS") or ticker == config.BENCHMARK_TICKER:
            continue
        try:
            df = _read(reader, ticker, end)
        except (QuarantinedTickerError, UnknownTickerError):
            continue
        if df.empty or df.index[0] > first or df.index[-1] < last:
            continue
        yr = df.loc[str(year)]
        traded = yr["close"] * yr["volume"]
        n = config.LIQUIDITY_BARS
        passed = bool(traded.rolling(n).mean().median() >= config.MIN_TRADED_VALUE
                      and yr["volume"].rolling(n).mean().median() >= config.MIN_VOLUME
                      and yr["close"].median() >= config.MIN_PRICE)
        rows.append({"ticker": ticker, "traded_value": float(traded.median()), "eligible": passed})
    return pd.DataFrame(rows, columns=["ticker", "traded_value", "eligible"])


def draw_stocks(sizes: pd.DataFrame, *, per_tier: int | None = None,
                tiers: Sequence[str] | None = None, seed: int | None = None) -> pd.DataFrame:
    """Eligible stocks ranked by traded value, split into equal thirds (largest first), and
    `per_tier` drawn at random from each (SEED): ticker, traded_value, tier, tier_size."""
    per_tier = per_tier or config.FEATURE_STUDY_STOCKS_PER_TIER
    tiers = tuple(tiers or config.FEATURE_STUDY_TIERS)
    rng = np.random.default_rng(config.SEED if seed is None else seed)
    ranked = (sizes[sizes["eligible"]].sort_values(["traded_value", "ticker"], ascending=[False, True])
              .reset_index(drop=True))
    out = []
    for tier, idx in zip(tiers, np.array_split(np.arange(len(ranked)), len(tiers))):
        part = ranked.iloc[idx].sort_values("ticker").reset_index(drop=True)
        pick = np.sort(rng.choice(len(part), size=min(per_tier, len(part)), replace=False))
        out.append(part.iloc[pick].assign(tier=tier, tier_size=len(part)))
    cols = ["ticker", "traded_value", "tier", "tier_size"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


# --- 2. Rows --------------------------------------------------------------------------------

def market_features(ohlcv: pd.DataFrame, benchmark: pd.DataFrame) -> pd.DataFrame:
    """Per date, from closes up to that date: the stock's return less NIFTY's and NIFTY's
    return and volatility over each FEATURE_STUDY_MARKET_WINDOWS, beta and correlation with
    NIFTY over FEATURE_STUDY_BETA_DAYS, and whether NIFTY is above its TREND_SMA_LONG average."""
    close = ohlcv["close"]
    bench = benchmark["close"].reindex(close.index).ffill()
    r, rb = close.pct_change(), bench.pct_change()
    out = {}
    for w in config.FEATURE_STUDY_MARKET_WINDOWS:
        own, market = close / close.shift(w) - 1, bench / bench.shift(w) - 1
        out[f"rel_ret_{w}"] = own - market
        out[f"nifty_ret_{w}"] = market
        out[f"nifty_vol_{w}"] = rb.rolling(w).std() * np.sqrt(w)
    b = config.FEATURE_STUDY_BETA_DAYS
    out[f"beta_{b}"] = r.rolling(b).cov(rb) / rb.rolling(b).var()
    out[f"corr_nifty_{b}"] = r.rolling(b).corr(rb)
    sma = bench.rolling(config.TREND_SMA_LONG).mean()
    out[f"nifty_above_sma_{config.TREND_SMA_LONG}"] = (bench > sma).astype(float).where(sma.notna())
    return pd.DataFrame(out, index=close.index)[market_columns()]


def study_rows(ticker: str, ohlcv: pd.DataFrame, benchmark: pd.DataFrame, *, end: date | None = None,
               horizons: Sequence[int] | None = None, every: int | None = None,
               vol_forecast=garch_vol_forecast) -> pd.DataFrame:
    """One row per sample date (every `every`-th trading day with a full year of returns
    behind it): ticker, date, close, the study features, and per horizon h `fwd_h` (the
    return from the date's close to the close h trading days later), `mkt_h` (NIFTY's over
    the same days), `xs_h` (the difference) and `end_h` (that day), all missing when it
    would fall after `end`."""
    end = pd.Timestamp(end or config.FEATURE_STUDY_END)
    horizons = tuple(horizons or config.FEATURE_STUDY_HORIZONS)
    every = every or config.FEATURE_STUDY_SAMPLE_EVERY
    ohlcv = ohlcv.loc[:end]
    idx = ohlcv.index
    dates = idx[np.arange(0, len(idx), every)]
    features = pd.concat([indicator_vector(ohlcv, vol_forecast=vol_forecast, garch_dates=dates),
                          market_features(ohlcv, benchmark.loc[:end])], axis=1).loc[dates]
    features = features[features["ret_250"].notna()][study_features()]
    pos = idx.get_indexer(features.index)
    close = ohlcv["close"].to_numpy(dtype=float)
    market = benchmark["close"].reindex(idx).ffill().to_numpy(dtype=float)
    rows = features.reset_index().rename(columns={features.index.name or "index": "date"})
    rows.insert(0, "ticker", ticker)
    rows.insert(2, "close", close[pos])
    for h in horizons:
        ahead = pos + h
        ok = ahead < len(idx)
        fwd, mkt = np.full(len(pos), np.nan), np.full(len(pos), np.nan)
        fwd[ok] = close[ahead[ok]] / close[pos[ok]] - 1
        mkt[ok] = market[ahead[ok]] / market[pos[ok]] - 1
        ends = pd.Series(pd.NaT, index=rows.index, dtype="datetime64[ns]")
        ends[ok] = idx[ahead[ok]]
        rows[f"fwd_{h}"], rows[f"mkt_{h}"], rows[f"xs_{h}"], rows[f"end_{h}"] = fwd, mkt, fwd - mkt, ends
    return rows


# --- 3. Rank correlation --------------------------------------------------------------------

def cross_section_ic(rows: pd.DataFrame, features: Sequence[str], target: str) -> pd.DataFrame:
    """Picking: per sample date with at least FEATURE_STUDY_MIN_ROWS stocks, each feature's rank
    correlation with `target` across those stocks (dates x features). A feature the same for
    every stock that day (the market-wide ones) gives none."""
    data = rows[rows[target].notna()]
    features = list(features)
    codes, days = pd.factorize(data["date"], sort=True)
    if len(days) == 0:
        return pd.DataFrame(columns=features)
    # ranks within each date: a feature among its stocks that have it, the target among all
    x = data[features].groupby(codes).rank().to_numpy(dtype=float)
    y = data[target].groupby(codes).rank().to_numpy(dtype=float)[:, None]
    valid = ~np.isnan(x)
    xz, yz = np.where(valid, x, 0.0), np.where(valid, y, 0.0)

    def per_date(values: np.ndarray) -> np.ndarray:
        out = np.zeros((len(days), values.shape[1]))
        np.add.at(out, codes, values)
        return out

    n = per_date(valid.astype(float))
    sx, sy = per_date(xz), per_date(yz)
    with np.errstate(all="ignore"):
        sxy = per_date(xz * yz) - sx * sy / n
        sxx = per_date(xz * xz) - sx * sx / n
        syy = per_date(yz * yz) - sy * sy / n
        corr = sxy / np.sqrt(sxx * syy)
    corr[(sxx <= 1e-12) | (syy <= 1e-12) | (n < 2)] = np.nan    # no spread: no correlation
    enough = np.bincount(codes, minlength=len(days)) >= config.FEATURE_STUDY_MIN_ROWS
    return pd.DataFrame(corr[enough], index=pd.DatetimeIndex(days[enough]), columns=features)


def by_month(per_date: pd.DataFrame) -> pd.DataFrame:
    """The mean of each calendar month's dates (months x features), months as periods."""
    if per_date.empty:
        return per_date
    return per_date.groupby(pd.DatetimeIndex(per_date.index).to_period("M")).mean()


def stock_ic(rows: pd.DataFrame, features: Sequence[str], target: str) -> pd.DataFrame:
    """Timing: per stock with at least FEATURE_STUDY_MIN_ROWS dates, each feature's rank
    correlation with the stock's own `target` over the whole period (stocks x features)."""
    data = rows[rows[target].notna()]
    cols = list(features) + [target]
    out = {}
    for ticker, g in data.groupby("ticker"):
        if len(g) >= config.FEATURE_STUDY_MIN_ROWS:
            r = g[cols].rank()
            with np.errstate(all="ignore"):
                out[ticker] = r[list(features)].corrwith(r[target])
    return pd.DataFrame(out).T.reindex(columns=list(features))


def relabel_null(rows: pd.DataFrame, features: Sequence[str], target: str, *,
                 draws: int | None = None, seed: int | None = None) -> pd.DataFrame:
    """Picking's chance baseline: each draw pairs every stock's features with another stock's
    `target` on the same dates (a random relabelling of stocks), then takes the mean monthly
    picking rank correlation (draws x features)."""
    draws = draws or config.FEATURE_STUDY_NULL_DRAWS
    rng = np.random.default_rng(config.SEED if seed is None else seed)
    wide = rows.pivot(index="date", columns="ticker", values=target)
    tickers = list(wide.columns)
    key = pd.MultiIndex.from_frame(rows[["date", "ticker"]])
    out = []
    for _ in range(draws):
        moved = wide[list(rng.permutation(tickers))]
        moved.columns = tickers
        shuffled = rows[["ticker", "date"] + list(features)].copy()
        shuffled["null"] = moved.stack(future_stack=True).reindex(key).to_numpy()
        out.append(by_month(cross_section_ic(shuffled, features, "null")).mean())
    return pd.DataFrame(out).reset_index(drop=True)


def shift_null(rows: pd.DataFrame, features: Sequence[str], target: str, *,
               draws: int | None = None, seed: int | None = None) -> pd.DataFrame:
    """Timing's chance baseline: each draw slides every stock's `target` against its own
    features by the same share of its dates (circularly, at least a year's worth from no
    slide at all), so the stocks' common market moves stay together; then the mean of the
    stocks' whole-period rank correlations (draws x features). Sliding each stock by its own
    amount would average the market's swings away and make the baseline too narrow."""
    draws = draws or config.FEATURE_STUDY_NULL_DRAWS
    rng = np.random.default_rng(config.SEED if seed is None else seed)
    ordered = rows.sort_values(["ticker", "date"]).reset_index(drop=True)
    groups = [g.index.to_numpy() for _, g in ordered.groupby("ticker")]
    n_years = max(int(ordered["date"].dt.year.nunique()), 3)
    values = ordered[target].to_numpy()
    out = []
    for _ in range(draws):
        share = rng.uniform(1 / n_years, 1 - 1 / n_years)
        moved = np.empty_like(values)
        for i in groups:
            moved[i] = np.roll(values[i], int(round(share * len(i))))
        shuffled = ordered[["ticker", "date"] + list(features)].assign(null=moved)
        out.append(stock_ic(shuffled, features, "null").mean())
    return pd.DataFrame(out).reset_index(drop=True)


def timing_summary(rows: pd.DataFrame, features: Sequence[str], target: str) -> pd.DataFrame:
    """Per feature: the mean over stocks of their whole-period rank correlation, the stocks
    used, the share positive, the share keeping the overall sign, and `stable` (that share
    at least FEATURE_STUDY_STABLE_SHARE). No bootstrap interval: the chance baseline is the test."""
    table = stock_ic(rows, features, target)
    mean = table.mean()
    shares = stock_share(rows, features, target, mean.to_dict())
    out = pd.DataFrame({"feature": list(features), "mean_ic": mean.reindex(features).to_numpy(),
                        "low": np.nan, "high": np.nan,
                        "periods": table.notna().sum().reindex(features).to_numpy(),
                        "positive_share": (table > 0).sum().reindex(features).to_numpy()
                        / table.notna().sum().reindex(features).replace(0, np.nan).to_numpy(),
                        "year_share": np.nan, "stock_share": shares.reindex(features).to_numpy()})
    out["stable"] = out["stock_share"] >= config.FEATURE_STUDY_STABLE_SHARE
    return out


def against_null(observed: pd.Series, null: pd.DataFrame) -> pd.DataFrame:
    """Per feature: the baseline's lowest and highest draw, and whether the observed figure
    lies beyond all of them (`beyond_chance`)."""
    low, high = null.min(), null.max()
    beyond = (observed > high) | (observed < low)
    return pd.DataFrame({"null_low": low, "null_high": high, "beyond_chance": beyond.fillna(False)})


def ic_summary(table: pd.DataFrame, *, seed: int | None = None) -> pd.DataFrame:
    """Per feature, from a periods x features table (months for picking, years for timing):
    the mean, a bootstrap interval over whole periods (BOOTSTRAP_DRAWS, BOOTSTRAP_LEVEL), the
    periods used, the share positive, the share of years whose mean keeps the overall sign,
    and `stable` (that share at least FEATURE_STUDY_STABLE_SHARE)."""
    rng = np.random.default_rng(config.SEED if seed is None else seed)
    tail = (1 - config.BOOTSTRAP_LEVEL) / 2
    years = table.index.year if len(table) else pd.Index([])
    out = []
    for feature in table.columns:
        v = table[feature].to_numpy(dtype=float)
        vals = v[np.isfinite(v)]
        if len(vals) == 0:
            out.append({"feature": feature, "mean_ic": np.nan, "low": np.nan, "high": np.nan,
                        "periods": 0, "positive_share": np.nan, "year_share": np.nan, "stable": False})
            continue
        draws = vals[rng.integers(0, len(vals), size=(config.BOOTSTRAP_DRAWS, len(vals)))].mean(axis=1)
        mean = float(vals.mean())
        yearly = pd.Series(v, index=years).dropna().groupby(level=0).mean()
        year_share = float((np.sign(yearly) == np.sign(mean)).mean()) if len(yearly) else np.nan
        out.append({"feature": feature, "mean_ic": mean,
                    "low": float(np.quantile(draws, tail)), "high": float(np.quantile(draws, 1 - tail)),
                    "periods": int(len(vals)), "positive_share": float((vals > 0).mean()),
                    "year_share": year_share,
                    "stable": bool(year_share >= config.FEATURE_STUDY_STABLE_SHARE)})
    return pd.DataFrame(out)


def stock_share(rows: pd.DataFrame, features: Sequence[str], target: str,
                signs: Mapping[str, float]) -> pd.Series:
    """Per feature: the share of stocks whose own rank correlation over time has `signs`' sign."""
    data = rows[rows[target].notna()]
    per = {}
    for ticker, g in data.groupby("ticker"):
        with np.errstate(all="ignore"):
            per[ticker] = g[list(features)].rank().corrwith(g[target].rank())
    table = pd.DataFrame(per).T
    return pd.Series({f: float((np.sign(table[f].dropna()) == np.sign(signs[f])).mean())
                      if table[f].notna().any() else np.nan for f in features})


# --- 4. Weightage ---------------------------------------------------------------------------

def rank_ic(pred: np.ndarray, actual: np.ndarray) -> float:
    """Rank correlation of two arrays over the pairs where both are finite."""
    ok = np.isfinite(pred) & np.isfinite(actual)
    if ok.sum() < 3:
        return float("nan")
    a = pd.Series(pred[ok]).rank().to_numpy()
    b = pd.Series(actual[ok]).rank().to_numpy()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


TARGETS = (("return", "fwd"), ("excess", "xs"))   # weightage targets: the return, and the return over NIFTY


def weightage(rows: pd.DataFrame, features: Sequence[str], horizon: int, folds: Sequence[Fold],
              *, target: str = "fwd", seed: int | None = None
              ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per fold: fit on its training rows, shuffle on its test rows, the target column
    `<target>_<horizon>` ("fwd": the return; "xs": the return over NIFTY). Returns (per
    feature: drop, weight_pct), (per family: drop, weight_pct) and (per fold: n_train,
    n_test, rank_ic). Drops are averaged over the folds that ran; weight_pct is the drop
    floored at zero as a share of the total (missing if no feature lowered the score, or if
    the model's rank correlation was positive in fewer than FEATURE_STUDY_SIGNAL_FOLDS folds)."""
    target, ends = f"{target}_{horizon}", f"end_{horizon}"
    data = rows[rows[target].notna()].reset_index(drop=True)
    events = pd.DataFrame({"signal_date": data["date"], "exit_date": data[ends]})
    singles = {f: (f,) for f in features}
    families: dict[str, tuple[str, ...]] = {}
    for f in features:
        families.setdefault(family_of(f), ())
        families[family_of(f)] += (f,)
    drops, fam_drops, skill = [], [], []
    for fold in folds:
        split = split_fold(events, fold)
        train, test = data.loc[split.train.index], data.loc[split.test.index]
        if len(train) < config.FEATURE_STUDY_MIN_ROWS or len(test) < config.FEATURE_STUDY_MIN_ROWS:
            continue
        y = train[target].rank(pct=True)
        model = fit_regressor(train[list(features)], y, seed=seed)
        base, d = permutation_drops(model, test[list(features)], test[target], singles,
                                    score=rank_ic, seed=seed)
        _, fd = permutation_drops(model, test[list(features)], test[target], families,
                                  score=rank_ic, seed=seed)
        drops.append(d), fam_drops.append(fd)
        skill.append({"fold": fold.name, "n_train": len(train), "n_test": len(test), "rank_ic": base})

    def table(parts: list[pd.Series], names: Sequence[str], label: str) -> pd.DataFrame:
        mean = (pd.concat(parts, axis=1).mean(axis=1) if parts
                else pd.Series(np.nan, index=list(names))).reindex(list(names))
        pos = mean.clip(lower=0)
        pct = pos / pos.sum() * 100 if pos.sum() > 0 else pos * np.nan
        return pd.DataFrame({label: list(names), "drop": mean.to_numpy(), "weight_pct": pct.to_numpy()})

    if skill and sum(s["rank_ic"] > 0 for s in skill) < config.FEATURE_STUDY_SIGNAL_FOLDS:
        drops, fam_drops = [], []                    # no reliable skill: no weightage to report
    per_feature = table(drops, features, "feature")
    per_feature.insert(1, "family", [family_of(f) for f in features])
    return (per_feature, table(fam_drops, list(families), "family"),
            pd.DataFrame(skill, columns=["fold", "n_train", "n_test", "rank_ic"]))


# --- 5. Fundamentals, a side study ----------------------------------------------------------

def yahoo_statements(ticker: str) -> dict:
    """Yahoo's annual income statement and balance sheet (network): {year end: {revenue,
    net_income, equity, total_debt, shares}}; missing items are left out."""
    import yfinance as yf

    tk = yf.Ticker(ticker)
    out: dict[str, dict] = {}
    for frame, names in ((tk.income_stmt, _INCOME_ROWS), (tk.balance_sheet, _BALANCE_ROWS)):
        if frame is None or frame.empty:
            continue
        for col in frame.columns:
            day = pd.Timestamp(col).date().isoformat()
            for ours, theirs in names.items():
                if theirs in frame.index and pd.notna(frame.at[theirs, col]):
                    out.setdefault(day, {})[ours] = float(frame.at[theirs, col])
    return dict(sorted(out.items()))


def fetch_fundamentals(tickers: Sequence[str], *, fetch: Callable[[str], dict] = yahoo_statements,
                       today: date | None = None) -> dict:
    """Statements for every ticker, with the fetch date and failures, ready to save."""
    out = {"fetched_on": (today or date.today()).isoformat(),
           "source": "Yahoo Finance annual statements (yfinance); revised figures, not as first published",
           "tickers": {}, "failed": {}}
    for t in sorted(tickers):
        try:
            out["tickers"][t] = fetch(t)
        except Exception as exc:                         # one failure must not stop the fetch
            out["failed"][t] = f"{type(exc).__name__}: {exc}"
    return out


def fundamental_features(dates: pd.DatetimeIndex, close: np.ndarray, statements: Mapping[str, Mapping],
                         *, lag_days: int | None = None) -> pd.DataFrame:
    """Per date, from the latest annual statement known by then (year end plus `lag_days`)
    and the one before it: return on equity, debt to equity, net margin, revenue and
    earnings growth, and with the date's close, earnings yield and book to price."""
    lag = timedelta(days=config.FEATURE_STUDY_FUNDAMENTAL_LAG_DAYS if lag_days is None else lag_days)
    years = sorted((date.fromisoformat(k), v) for k, v in statements.items())
    known = np.array([np.datetime64(y + lag) for y, _ in years], dtype="datetime64[D]")
    out = pd.DataFrame(np.nan, index=dates, columns=list(FUNDAMENTAL_COLUMNS))

    def ratio(a, b):
        return a / b if a is not None and b not in (None, 0) else np.nan

    for i, (when, price) in enumerate(zip(dates, close)):
        k = int(np.searchsorted(known, np.datetime64(when.date()), side="right")) - 1
        if k < 0:
            continue
        cur = years[k][1]
        prev = years[k - 1][1] if k > 0 else {}
        eq, ni, rev, sh = cur.get("equity"), cur.get("net_income"), cur.get("revenue"), cur.get("shares")
        out.iloc[i] = [
            ratio(ni, eq) if eq and eq > 0 else np.nan,
            ratio(cur.get("total_debt"), eq) if eq and eq > 0 else np.nan,
            ratio(ni, rev),
            ratio(rev, prev.get("revenue")) - 1 if prev.get("revenue") else np.nan,
            ratio(ni, prev.get("net_income")) - 1 if prev.get("net_income") and prev["net_income"] > 0 else np.nan,
            ratio(ratio(ni, sh), price),
            ratio(ratio(eq, sh), price),
        ]
    return out


def fundamental_rows(rows: pd.DataFrame, statements: Mapping[str, Mapping[str, Mapping]]) -> pd.DataFrame:
    """The main rows of the stocks with statements, joined with their fundamental features,
    from the first date any statement is known."""
    parts = []
    for ticker, g in rows.groupby("ticker"):
        st = statements.get(ticker)
        if not st:
            continue
        f = fundamental_features(pd.DatetimeIndex(g["date"]), g["close"].to_numpy(dtype=float), st)
        parts.append(pd.concat([g.reset_index(drop=True), f.reset_index(drop=True)], axis=1))
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    return out[out[list(FUNDAMENTAL_COLUMNS)].notna().any(axis=1)].reset_index(drop=True)


# --- The run --------------------------------------------------------------------------------

@dataclass
class StudyResult:
    stocks: pd.DataFrame                  # ticker, name, traded_value, tier, tier_size
    first_date: date
    last_date: date
    n_rows: int
    n_eligible: int
    ic: pd.DataFrame                      # lens, group, horizon, feature, family, mean_ic, low, high, ...
    weights: pd.DataFrame                 # target, group, horizon, feature, family, drop, weight_pct
    family_weights: pd.DataFrame          # target, group, horizon, family, drop, weight_pct
    skill: pd.DataFrame                   # target, group, horizon, fold, n_train, n_test, rank_ic
    fundamentals: dict | None = None      # first, last, rows, stocks, ic (picking), fetched_on, failed
    snapshot: dict = field(default_factory=dict)   # research lake asof and digest


LENSES = ("picking", "timing")


def run_study(rows: pd.DataFrame, stocks: pd.DataFrame, folds: Sequence[Fold], *,
              statements: Mapping | None = None, horizons: Sequence[int] | None = None,
              n_eligible: int | None = None, snapshot: Mapping | None = None) -> StudyResult:
    """Every measure for every group (all stocks, then each tier) and horizon: picking and
    timing rank correlations, and weightage for the return and the excess return."""
    horizons = tuple(horizons or config.FEATURE_STUDY_HORIZONS)
    features = study_features()
    tiers = [t for t in config.FEATURE_STUDY_TIERS if t in set(stocks["tier"])]
    tier_of = dict(zip(stocks["ticker"], stocks["tier"]))
    groups = {ALL: rows}
    groups.update({t: rows[rows["ticker"].map(tier_of) == t] for t in tiers})
    ic, weights, fam, skill = [], [], [], []
    for group, data in groups.items():
        for h in horizons:
            target = f"fwd_{h}"
            picking = ic_summary(by_month(cross_section_ic(data, features, target)))
            picking["stock_share"] = np.nan
            timing = timing_summary(data, features, target)
            for s, null in ((picking, relabel_null(data, features, target)),
                            (timing, shift_null(data, features, target))):
                checked = against_null(s.set_index("feature")["mean_ic"], null)
                for col in checked.columns:
                    s[col] = s["feature"].map(checked[col])
            for lens, s in (("picking", picking), ("timing", timing)):
                s.insert(0, "family", s["feature"].map(family_of))
                ic.append(s.assign(lens=lens, group=group, horizon=h))
            for label, column in TARGETS:
                w, fw, sk = weightage(data, features, h, folds, target=column)
                weights.append(w.assign(target=label, group=group, horizon=h))
                fam.append(fw.assign(target=label, group=group, horizon=h))
                skill.append(sk.assign(target=label, group=group, horizon=h))
    fundamentals = None
    if statements and statements.get("tickers"):
        frows = fundamental_rows(rows, statements["tickers"])
        if len(frows):
            cols = list(FUNDAMENTAL_COLUMNS) + features
            parts = []
            for h in horizons:
                s = ic_summary(by_month(cross_section_ic(frows, cols, f"fwd_{h}"))).assign(horizon=h)
                checked = against_null(s.set_index("feature")["mean_ic"], relabel_null(frows, cols, f"fwd_{h}"))
                for col in checked.columns:
                    s[col] = s["feature"].map(checked[col])
                s.insert(0, "family", s["feature"].map(family_of))
                parts.append(s)
            fundamentals = {"first": frows["date"].min().date(), "last": frows["date"].max().date(),
                            "rows": len(frows), "stocks": int(frows["ticker"].nunique()),
                            "ic": pd.concat(parts, ignore_index=True),
                            "fetched_on": statements.get("fetched_on"),
                            "failed": sorted(statements.get("failed", {}))}
    lead = ["lens", "group", "horizon"]
    ic_table = pd.concat(ic, ignore_index=True)
    order = ["target", "group", "horizon"]
    return StudyResult(
        stocks=stocks, first_date=rows["date"].min().date(), last_date=rows["date"].max().date(),
        n_rows=len(rows), n_eligible=n_eligible if n_eligible is not None else len(stocks),
        ic=ic_table[lead + [c for c in ic_table.columns if c not in lead]],
        weights=pd.concat(weights, ignore_index=True)[order + ["feature", "family", "drop", "weight_pct"]],
        family_weights=pd.concat(fam, ignore_index=True)[order + ["family", "drop", "weight_pct"]],
        skill=pd.concat(skill, ignore_index=True)[order + ["fold", "n_train", "n_test", "rank_ic"]],
        fundamentals=fundamentals, snapshot=dict(snapshot or {}))


# --- Report ---------------------------------------------------------------------------------

def _pct(x) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:.1f}%"


def _num(x, places: int = 3) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:+.{places}f}"


def _crore(x) -> str:
    return f"{x / 1e7:,.2f}"


def _groups(result: StudyResult) -> list[str]:
    return [g for g in [ALL] + list(config.FEATURE_STUDY_TIERS) if g in set(result.weights["group"])]


def _sel(frame: pd.DataFrame, **where) -> pd.DataFrame:
    mask = np.ones(len(frame), dtype=bool)
    for k, v in where.items():
        mask &= (frame[k] == v).to_numpy()
    return frame[mask]


def _top_families(result: StudyResult, target: str, group: str, horizon: int, n: int = 3):
    sub = _sel(result.family_weights, target=target, group=group, horizon=horizon).dropna(subset=["weight_pct"])
    sub = sub.sort_values(["weight_pct", "family"], ascending=[False, True]).head(n)
    return list(zip(sub["family"], sub["weight_pct"]))


def _top_features(result: StudyResult, target: str, group: str, horizon: int, n: int) -> pd.DataFrame:
    sub = _sel(result.weights, target=target, group=group, horizon=horizon).dropna(subset=["weight_pct"])
    sub = sub[sub["weight_pct"] > 0]
    return sub.sort_values(["weight_pct", "feature"], ascending=[False, True]).head(n)


def _skill(result: StudyResult, target: str, group: str, horizon: int) -> pd.Series:
    return _sel(result.skill, target=target, group=group, horizon=horizon)["rank_ic"]


def _steady(result: StudyResult, lens: str, horizon: int, n: int) -> pd.DataFrame:
    """Rank correlations beyond every chance-baseline draw whose sign held in most years
    (picking) or most stocks (timing)."""
    s = _sel(result.ic, lens=lens, group=ALL, horizon=horizon)
    s = s[s["stable"] & s["beyond_chance"].astype(bool)].assign(a=lambda d: d["mean_ic"].abs())
    return s.sort_values(["a", "feature"], ascending=[False, True]).head(n)


def why_summary(result: StudyResult) -> list[str]:
    """The report's "why these features" lines, from the numbers alone."""
    lines = []
    horizons = sorted(set(result.weights["horizon"]))
    tiers = [g for g in _groups(result) if g != ALL]
    for h in horizons:
        lines.append(f"- **{h} trading days ahead.**")
        for target, meaning in (("excess", "picking stocks (return over NIFTY)"),
                                ("return", "the return itself (picking and market timing together)")):
            skill = _skill(result, target, ALL, h)
            fams = _top_families(result, target, ALL, h)
            if not fams:
                lines.append(f"  - Weightage for {meaning}: no reliable signal (the model's rank correlation on "
                             f"unseen years was positive in fewer than {config.FEATURE_STUDY_SIGNAL_FOLDS} of "
                             f"{len(skill)} folds, mean {_num(skill.mean())}), so no weightage is given.")
                continue
            lines.append(f"  - Weightage for {meaning}: " + ", ".join(f"{f} {_pct(p)}" for f, p in fams)
                         + f". The model's skill on unseen years: rank correlation {_num(skill.mean())} "
                         f"(folds from {_num(skill.min())} to {_num(skill.max())}).")
        tops = [set(_top_features(result, "excess", g, h, 10)["feature"]) for g in tiers]
        common = sorted(set.intersection(*tops)) if tops and all(tops) else []
        lines.append("  - In the top 10 for picking in every size tier: "
                     + (", ".join(f"`{c}`" for c in common) or "none") + ".")
        for lens, meaning in (("picking", "Picking"), ("timing", "Timing")):
            s = _steady(result, lens, h, 5)
            lines.append(f"  - {meaning}, rank correlations beyond chance and steady: "
                         + (", ".join(f"`{f}` {_num(m)}" for f, m in zip(s["feature"], s["mean_ic"])) or "none") + ".")
    best = result.skill.groupby("target")["rank_ic"].mean()
    lines += ["", "Read with care: the models' rank correlations with later returns are small (averaging "
              + ", ".join(f"{_num(best.get(t, np.nan))} for {t}" for t, _ in TARGETS)
              + "), so the weightages show which features carried the little signal there is, not that any "
              "feature predicts price moves well. Rank correlations of a few hundredths are usual for daily "
              "stock data. A rank correlation counts here only when it lies beyond every one of "
              f"{config.FEATURE_STUDY_NULL_DRAWS} chance baselines built from the same data; even so, a feature "
              f"with no real link passes about {200 / (config.FEATURE_STUDY_NULL_DRAWS + 1):.0f}% of the time, so "
              f"among {len(study_features())} features a few pass by chance in each list. A steady sign across "
              "years or stocks is asked as well. An earlier version measured timing within single years: on "
              "random walks, which no feature can predict, that gave slow features such as the price against "
              "its 200-day average correlations near -0.4, so it was replaced."]
    return lines


def _family_table(result: StudyResult, target: str, horizons, groups) -> list[str]:
    head = [f"{h}d {g}" for h in horizons for g in groups]
    lines = ["| Family | " + " | ".join(head) + " |", "| --- |" + " ---: |" * len(head)]
    fw = _sel(result.family_weights, target=target).set_index(["family", "horizon", "group"])["weight_pct"]
    for f in [f for f, _ in FAMILIES if f in set(result.family_weights["family"])]:
        lines.append(f"| {f} | " + " | ".join(_pct(fw.get((f, h, g), np.nan)) for h in horizons for g in groups) + " |")
    return lines


def _ic_table(rows: pd.DataFrame, period: str, timing: bool) -> list[str]:
    steady = "Stocks same sign" if timing else "Years same sign"
    lines = [f"| Feature | Family | Mean | Chance range | Beyond chance | {period} | {steady} |",
             "| --- | --- | ---: | --- | --- | ---: | ---: |"]
    for _, r in rows.iterrows():
        share = r["stock_share"] if timing else r["year_share"]
        lines.append(f"| `{r['feature']}` | {r['family']} | {_num(r['mean_ic'])} | "
                     f"{_num(r['null_low'])} to {_num(r['null_high'])} | {'yes' if r['beyond_chance'] else 'no'} | "
                     f"{int(r['periods'])} | {_pct(100 * share)} |")
    return lines


def render_feature_study(result: StudyResult) -> str:
    """`reports/feature_study.md`. No run timestamps; same inputs, same text."""
    r = result
    horizons = sorted(set(r.weights["horizon"]))
    groups = _groups(r)
    tiers = [g for g in groups if g != ALL]
    snap = r.snapshot
    n = config.FEATURE_STUDY_TOP
    lines = [
        "# Feature influence study (D91)", "",
        "Which features go with later price moves, and by how much. Isolated research for the owner's "
        "final-training design (D50): it trains nothing the live system or the model registry uses. "
        "Every figure below is an association measured on past data, not proof that a feature causes a "
        "move, and not a live track record (D80).", "",
        f"- Prices: the frozen research lake (D81), as of {snap.get('asof', '-')}, digest `{snap.get('digest', '-')}`.",
        f"- Period: {r.first_date} to {r.last_date} (sample dates); no feature or forward return uses a day after "
        f"{config.FEATURE_STUDY_END}, so the holdout from {config.HOLDOUT_START} stays untouched (rule 8).",
        f"- Rows: {r.n_rows:,} (one per stock every {config.FEATURE_STUDY_SAMPLE_EVERY} trading days, after a year of history).",
        f"- Config hash: `{config.config_hash()}`. No event table is used.",
        "- Survivorship: the universe holds only companies listed today; companies delisted since "
        f"{config.FEATURE_STUDY_SIZE_YEAR} are missing, so results are optimistic, most of all for small caps.", "",
        "Two questions are kept apart, because every stock shares the market's move: **picking** (on a given "
        "date, which stocks do better than the others) and **timing** (when a given stock does better than "
        "usual). Features that are the same for every stock on a date (NIFTY's own return, volatility and "
        "trend) cannot help picking by construction; they are measured for timing only.", "",
        "## Stocks", "",
        f"{r.n_eligible} NSE stocks had clean prices from the first trading day of {config.FEATURE_STUDY_SIZE_YEAR} "
        f"to {config.FEATURE_STUDY_END} and passed funnel stage 1 in {config.FEATURE_STUDY_SIZE_YEAR} (median "
        f"{config.LIQUIDITY_BARS}-day traded value at least Rs {config.MIN_TRADED_VALUE / 1e7:g} crore, volume at "
        f"least {config.MIN_VOLUME:,}, price at least Rs {config.MIN_PRICE:g}). They were split into thirds by "
        f"{config.FEATURE_STUDY_SIZE_YEAR} median daily traded value, and {config.FEATURE_STUDY_STOCKS_PER_TIER} "
        f"drawn from each at random (seed {config.SEED}). Only what was known in {config.FEATURE_STUDY_SIZE_YEAR} "
        "decided, so later winners are not favoured.", "",
        f"| Tier | Ticker | Name | {config.FEATURE_STUDY_SIZE_YEAR} median traded value (Rs crore) |",
        "| --- | --- | --- | ---: |"]
    for _, s in r.stocks.iterrows():
        lines.append(f"| {s['tier']} | {s['ticker']} | {s.get('name', '') or '-'} | {_crore(s['traded_value'])} |")
    lines += ["", "## Why these features", ""] + why_summary(r) + [""]
    lines += ["## Weightage by family", "",
              "Permutation importance on unseen years (harness folds 1-4, rule 7): shuffling a whole family and "
              "measuring how much the model's ranking of forward returns gets worse, floored at zero and scaled to "
              "100% per column. Family figures are more reliable than single features, because related features "
              "(a 20-day return and price against the 20-day average) share credit. A column of dashes: the "
              f"model's rank correlation was positive in fewer than {config.FEATURE_STUDY_SIGNAL_FOLDS} of the 4 "
              "folds, so it found no reliable signal to share out.", "",
              "**Picking: return over NIFTY.** The common market move is taken out.", ""]
    lines += _family_table(r, "excess", horizons, groups)
    lines += ["", "**The return itself.** Picking and market timing together.", ""]
    lines += _family_table(r, "return", horizons, groups)
    folds = sorted(set(r.skill["fold"]))
    lines += ["", "Model skill: rank correlation between the model's prediction and the actual forward return on "
              "each fold's unseen years. Near zero means little signal; weightage then rests on small differences.", "",
              "| Target | Horizon | Group | " + " | ".join(folds) + " | Mean |",
              "| --- | ---: | --- |" + " ---: |" * (len(folds) + 1)]
    for target, _ in TARGETS:
        for h in horizons:
            for g in groups:
                sk = _sel(r.skill, target=target, horizon=h, group=g).set_index("fold")["rank_ic"]
                lines.append(f"| {target} | {h}d | {g} | " + " | ".join(_num(sk.get(f, np.nan)) for f in folds)
                             + f" | {_num(sk.mean())} |")
    for h in horizons:
        lines += ["", f"## {h} trading days ahead", ""]
        for target, title in (("excess", "picking (return over NIFTY)"), ("return", "the return itself")):
            ranks = {g: {f: i + 1 for i, f in enumerate(_top_features(r, target, g, h, len(study_features()))["feature"])}
                     for g in tiers}
            top = _top_features(r, target, ALL, h, n)
            lines += [f"Top features by weightage for {title}, all stocks, with each one's place in each tier "
                      "(only features that improved the model).", "",
                      "| Feature | Family | Weightage | " + " | ".join(f"{t} rank" for t in tiers) + " |",
                      "| --- | --- | ---: |" + " ---: |" * len(tiers)]
            for _, row in top.iterrows():
                lines.append(f"| `{row['feature']}` | {row['family']} | {_pct(row['weight_pct'])} | "
                             + " | ".join(str(ranks[g].get(row["feature"], "-")) for g in tiers) + " |")
            if top.empty:
                lines.append("| no reliable signal | | | " + " | ".join("" for _ in tiers) + " |")
            lines.append("")
        for lens, title, period, timing in (
                ("picking", "Picking: rank correlation across stocks on each date, averaged per month. Chance "
                 "range: the lowest and highest of the baselines with stocks' returns re-paired.", "Months", False),
                ("timing", "Timing: each stock against its own later return over the whole period, averaged over "
                 "stocks. Chance range: the lowest and highest of the baselines with all stocks' returns slid "
                 "together by at least a year.", "Stocks", True)):
            ic = _sel(r.ic, lens=lens, group=ALL, horizon=h).dropna(subset=["mean_ic"]).assign(a=lambda d: d["mean_ic"].abs())
            ic = ic.sort_values(["beyond_chance", "a", "feature"], ascending=[False, False, True]).head(n)
            lines += [f"{title} Top {n}, those beyond chance first, all stocks.", ""] + _ic_table(ic, period, timing) + [""]
    lines += ["## Fundamentals (side study)", ""]
    f = r.fundamentals
    if f is None:
        lines += [f"Not run: no statements file at `{config.FEATURE_STUDY_FUNDAMENTALS_PATH.relative_to(config.ROOT).as_posix()}` "
                  "(`python -m research.feature_study --fetch-fundamentals`). Free sources hold no fundamentals "
                  f"history back to {config.FEATURE_STUDY_SIZE_YEAR}, which is why fundamentals stay live-only (D9).", ""]
    else:
        lines += [
            f"Free sources give no fundamentals history back to {config.FEATURE_STUDY_SIZE_YEAR}, so fundamentals "
            "cannot enter the main study (D9). This side study uses Yahoo's annual statements "
            f"(fetched {f['fetched_on']}): revised figures, not as first published, each taken as known "
            f"{config.FEATURE_STUDY_FUNDAMENTAL_LAG_DAYS} days after the year end (SEBI's deadline for annual "
            f"results). They cover {f['first']} to {f['last']} only: {f['rows']:,} rows on {f['stocks']} stocks"
            + (f" (no statements for {', '.join(f['failed'])})" if f["failed"] else "")
            + ". Picking rank correlation only (across the stocks on each date), all stocks together; no model and "
            "no weightage. Weak evidence: few years, revised data. The strongest technical features over the same "
            "rows are shown for comparison.", ""]
        for h in horizons:
            t = f["ic"][f["ic"]["horizon"] == h].dropna(subset=["mean_ic"]).assign(a=lambda d: d["mean_ic"].abs())
            fund = t[t["family"] == "fundamentals"].sort_values(["a", "feature"], ascending=[False, True])
            tech = t[t["family"] != "fundamentals"].sort_values(["a", "feature"], ascending=[False, True]).head(5)
            lines += [f"{h} days ahead:", "", "| Feature | Family | Mean | Chance range | Beyond chance | Months |",
                      "| --- | --- | ---: | --- | --- | ---: |"]
            for _, row in pd.concat([fund, tech]).iterrows():
                lines.append(f"| `{row['feature']}` | {row['family']} | {_num(row['mean_ic'])} | "
                             f"{_num(row['null_low'])} to {_num(row['null_high'])} | "
                             f"{'yes' if row['beyond_chance'] else 'no'} | {row['periods']} |")
            lines.append("")
    lines += ["## Method", "",
              f"- Forward return over h trading days: close h days after the sample date over the close on it; "
              f"h in {', '.join(map(str, horizons))}. The excess return subtracts NIFTY's return over the same days. "
              "Features use prices up to the sample date only (rule 5).",
              f"- Picking: on each sample date with at least {config.FEATURE_STUDY_MIN_ROWS} stocks, the rank "
              "correlation of the feature with the forward return across them; dates averaged per calendar month. "
              f"Chance baseline: {config.FEATURE_STUDY_NULL_DRAWS} draws in which each stock's returns are paired "
              "with another stock's features on the same dates. Steady: the yearly mean kept the overall sign in "
              f"at least {config.FEATURE_STUDY_STABLE_SHARE:.0%} of years.",
              "- Timing: for each stock, the rank correlation of the feature with its own forward return over the "
              f"whole period; averaged over stocks. Chance baseline: {config.FEATURE_STUDY_NULL_DRAWS} draws in "
              "which all stocks' returns are slid together by the same share of their dates, at least a year's "
              "worth, against their features, keeping the series' autocorrelation and the market moves stocks "
              "share. Steady: at least "
              f"{config.FEATURE_STUDY_STABLE_SHARE:.0%} of stocks keep the overall sign.",
              "- Beyond chance: the figure lies outside the lowest and highest baseline draws.",
              "- Weightage: an XGBoost regressor (the bake-off's default shape) fitted per fold on the percentile "
              "rank of the return, or of the excess return; on the fold's test years each feature, and each family, "
              f"shuffled {config.FEATURE_STUDY_PERMUTATION_REPEATS} times; the mean drop in rank correlation, "
              "averaged over folds, floored at zero and scaled to 100%; shown only where the model's rank "
              f"correlation was positive in at least {config.FEATURE_STUDY_SIGNAL_FOLDS} folds.",
              "- Market family (added for this study): the stock's return less NIFTY's, NIFTY's own return and "
              f"volatility over {', '.join(map(str, config.FEATURE_STUDY_MARKET_WINDOWS))} days, beta and "
              f"correlation with NIFTY over {config.FEATURE_STUDY_BETA_DAYS} days, NIFTY above its "
              f"{config.TREND_SMA_LONG}-day average.", ""]
    return "\n".join(lines)


def _family_chart(result: StudyResult):
    """The weightage-by-family figure: a row per target, a panel per horizon, a bar per group."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    horizons = sorted(set(result.family_weights["horizon"]))
    groups = _groups(result)
    fams = [f for f, _ in FAMILIES if f in set(result.family_weights["family"])]
    colors = ("#2a5b8c", "#c46a2b", "#3f8f5a", "#8a5aa6")
    targets = [("excess", "picking (return over NIFTY)"), ("return", "the return itself")]
    fig = Figure(figsize=(5 * len(horizons), 4.2 * len(targets)), dpi=100)
    FigureCanvasAgg(fig)
    axes = np.array(fig.subplots(len(targets), len(horizons), sharey=True, squeeze=False))
    height = 0.8 / max(len(groups), 1)
    for row, (target, title) in enumerate(targets):
        fw = _sel(result.family_weights, target=target).set_index(["family", "horizon", "group"])["weight_pct"]
        for ax, h in zip(axes[row], horizons):
            for j, g in enumerate(groups):
                vals = [np.nan_to_num(fw.get((f, h, g), np.nan)) for f in fams]
                ax.barh(np.arange(len(fams)) + j * height, vals, height=height,
                        color=colors[j % len(colors)], label=g)
            ax.set_title(f"{title}, {h} days ahead", fontsize=10)
            ax.set_xlabel("weightage %")
            ax.grid(axis="x", alpha=0.3)
        axes[row][0].set_yticks(np.arange(len(fams)) + height * (len(groups) - 1) / 2)
        axes[row][0].set_yticklabels(fams)
    axes[0][0].invert_yaxis()
    axes[0][-1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Weightage by feature family (permutation importance on unseen years; association, not cause)")
    fig.tight_layout()
    return fig


def plot_feature_study(result: StudyResult, path: Path) -> Path:
    """`reports/feature_study.png`: weightage by family, a row per target and a panel per
    horizon, one bar per group. Same inputs, same bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _family_chart(result).savefig(path, format="png", metadata={"Software": None})
    return path


# --- PDF summary (D91): four pages, every sentence from the numbers ----------------------------

def _families_text(pairs) -> str:
    return ", ".join(f"{f} {_pct(p)}" for f, p in pairs)


def _skill_text(result: StudyResult, target: str, group: str, horizon: int) -> str:
    return _num(_skill(result, target, group, horizon).mean())


def _signal_horizons(result: StudyResult, target: str = "excess", group: str = ALL) -> list[int]:
    return [h for h in sorted(set(result.weights["horizon"])) if _top_families(result, target, group, h)]


def _tier_horizon(result: StudyResult) -> int | None:
    """The horizon at which the most size tiers have a reliable picking signal (earliest on a tie)."""
    tiers = [g for g in _groups(result) if g != ALL]
    counts = {h: sum(bool(_top_families(result, "excess", g, h, 1)) for g in tiers)
              for h in sorted(set(result.weights["horizon"]))}
    best = max(counts.values(), default=0)
    return min(h for h, n in counts.items() if n == best) if best else None


def pdf_summary(result: StudyResult) -> list[str]:
    """The PDF's summary points."""
    r = result
    horizons = sorted(set(r.weights["horizon"]))
    lines = [
        "Question: which price-based features go with later price moves of NSE stocks, and by how much. "
        "This is the first step of the final training the owner is designing with federated learning (D50).",
        f"Data: {len(r.stocks)} stocks ("
        + ", ".join(f"{n} {tier}" for tier, n in r.stocks["tier"].value_counts().reindex(
            [x for x in config.FEATURE_STUDY_TIERS if x in set(r.stocks["tier"])]).items())
        + f" caps by {config.FEATURE_STUDY_SIZE_YEAR} traded value), drawn at random from {r.n_eligible} eligible; "
        f"{r.first_date} to {r.last_date}; {r.n_rows:,} rows; forward returns over "
        f"{', '.join(map(str, horizons))} trading days. The holdout from {config.HOLDOUT_START} was not touched."]
    for h in horizons:
        fams = _top_families(r, "excess", ALL, h)
        if fams:
            total = sum(p for _, p in fams)
            lines.append(f"Picking stocks, {h} days ahead: {_families_text(fams)} of the weightage (together "
                         f"{_pct(total)}); model skill on unseen years {_skill_text(r, 'excess', ALL, h)}.")
        else:
            lines.append(f"Picking stocks, {h} days ahead: no reliable signal (the model beat chance in fewer "
                         f"than {config.FEATURE_STUDY_SIGNAL_FOLDS} of 4 folds).")
    first = horizons[0]
    steady = _steady(r, "picking", first, 5)
    if len(steady):
        lines.append(f"Steadiest picking link, {first} days: " + ", ".join(
            f"{f} {_num(m)}" for f, m in zip(steady["feature"], steady["mean_ic"]))
            + " (beyond chance, sign held in most years); negative means recent winners did worse next.")
    market = [(h, _sel(r.family_weights, target="return", group=ALL, horizon=h, family="market")["weight_pct"].dropna())
              for h in horizons]
    shown = [(h, float(v.iloc[0])) for h, v in market if len(v)]
    if shown:
        lines.append("Timing (the return itself, market move included): the market family took "
                     + ", ".join(f"{_pct(v)} at {h} days" for h, v in shown) + " of the weightage.")
    else:
        lines.append("Timing (the return itself, market move included): no reliable signal.")
    tiers = [g for g in _groups(r) if g != ALL]
    for h in [x for x in [_tier_horizon(r)] if x is not None]:
        parts = []
        for g in tiers:
            top = _top_families(r, "excess", g, h, 1)
            parts.append(f"{g} caps {top[0][0]} {_pct(top[0][1])}" if top else f"{g} caps no reliable signal")
        lines.append(f"Size tiers differ ({h} days, picking): " + "; ".join(parts) + ".")
    f = r.fundamentals
    if f is not None:
        t = f["ic"]
        hits = t[(t["family"] == "fundamentals") & t["beyond_chance"].astype(bool)]
        found = ", ".join(sorted({f"{x} ({h}d {_num(m)})" for x, h, m in
                                  zip(hits["feature"], hits["horizon"], hits["mean_ic"])})) or "none"
        lines.append(f"Fundamentals (side study, {f['first']} to {f['last']}, revised annual data): beyond chance: "
                     f"{found}. Too little history to train on.")
    skill = r.skill.groupby("target")["rank_ic"].mean()
    lines.append(f"The signal is weak: the models' rank correlation with later returns averaged "
                 f"{_num(skill.get('excess', np.nan))} for picking and {_num(skill.get('return', np.nan))} for the "
                 "return itself. The weightages show where the little signal is, not that a feature predicts well.")
    return lines


def pdf_implications(result: StudyResult) -> list[str]:
    """Suggestions for the final-training design, from the numbers; the owner decides (D50)."""
    r = result
    lines = []
    shares: dict[str, list[float]] = {}
    for h in _signal_horizons(r):
        for fam, pct in _top_families(r, "excess", ALL, h, len(FAMILIES)):
            shares.setdefault(fam, []).append(pct)
    core = sorted(shares, key=lambda k: (-np.mean(shares[k]), k))[:3]
    if core:
        hs = _signal_horizons(r)
        lines.append(f"Core inputs: {', '.join(core)}. Where picking had a reliable signal "
                     f"({', '.join(f'{h} days' for h in hs)}), these families carried on average "
                     + ", ".join(f"{c} {_pct(np.mean(shares[c]))}" for c in core) + " of the weightage.")
    model_market = [c for c in config.FEATURE_COLUMNS if family_of(c) == "market"]
    m = _sel(r.family_weights, target="return", group=ALL, family="market")["weight_pct"].dropna()
    if not model_market and len(m):
        lines.append(f"Market regime: the current model's {len(config.FEATURE_COLUMNS)} features hold no market input, "
                     f"yet the market family carried {_pct(m.min())} to {_pct(m.max())} of the weightage for the return "
                     "itself. Trades are judged on the absolute move (target before stop), so NIFTY's trend and "
                     "volatility are candidates to add.")
    steady = _steady(r, "picking", sorted(set(r.weights["horizon"]))[0], 5)
    neg = steady[(steady["mean_ic"] < 0) & steady["family"].isin(["past returns", "trend", "oscillators"])]
    if len(neg):
        lines.append("Short-term reversal: " + ", ".join(neg["feature"]) + " were steady and negative for picking: "
                     "recent winners tended to lag. Keeping short returns and short averages among the inputs keeps this.")
    tiers = [g for g in _groups(r) if g != ALL]
    tops = {g: _top_families(r, "excess", g, h, 1) for g in tiers for h in [_tier_horizon(r)] if h is not None}
    leaders = {g: t[0][0] for g, t in tops.items() if t}
    if len(set(leaders.values())) > 1:
        lines.append(f"Size tiers: at {_tier_horizon(r)} days the leading picking family differs by tier ("
                     + ", ".join(f"{g} caps {f}" for g, f in leaders.items())
                     + "), so the training could treat the tiers as separate groups, for example as separate "
                     "federated clients that share what they learn.")
    if r.fundamentals is not None:
        lines.append("Fundamentals: free data gives only a few revised years, so they cannot enter training (D9); "
                     "logging them from now on would build the history.")
    lines.append(f"These are suggestions from one study of {len(r.stocks)} stocks; the final-training design is "
                 "the owner's (D50).")
    return lines


def pdf_limitations(result: StudyResult) -> list[str]:
    r = result
    return [
        "Association, not cause: every figure is a link measured on past prices.",
        f"Survivorship: companies delisted since {config.FEATURE_STUDY_SIZE_YEAR} are missing, which flatters "
        "results, most of all for small caps.",
        f"Chance passes: a feature with no real link lies beyond all {config.FEATURE_STUDY_NULL_DRAWS} baselines "
        f"about {200 / (config.FEATURE_STUDY_NULL_DRAWS + 1):.0f}% of the time, so among {len(study_features())} "
        "features a few pass by luck; a steady sign is asked as well.",
        f"Sample: {len(r.stocks)} stocks; per-tier weightages rest on about "
        f"{int(r.stocks['tier'].value_counts().median())} stocks each and move between runs more than the "
        "all-stock figures.",
        "Fundamentals: revised figures, not as first published, over a few years only.",
    ]


def pdf_method(result: StudyResult) -> list[str]:
    r = result
    return [
        "Picking: on each date, the rank correlation of a feature with the forward return across the stocks, "
        "averaged per month. Timing: each stock's feature against its own later return over the whole period, "
        "averaged over stocks. Kept apart because every stock shares the market's move.",
        f"Chance baselines ({config.FEATURE_STUDY_NULL_DRAWS} each): picking re-pairs stocks' returns with other "
        "stocks' features; timing slides all stocks' returns together by at least a year. A figure counts only "
        "beyond every baseline and with a steady sign.",
        "Weightage: an XGBoost regressor trained on past years and tested on later ones (harness folds 1-4, no "
        "random split); shuffling a feature family and measuring how much worse the model ranks returns gives "
        f"its share, scaled to 100%, shown only where the model beat chance in {config.FEATURE_STUDY_SIGNAL_FOLDS} "
        "of 4 folds. Targets: the return, and the return over NIFTY (picking).",
        "Two errors were found and fixed before results were used, each now guarded by a test: pooling all "
        "stocks within a month let the common market move inflate market and trend features; measuring timing "
        "within single years gave even random-walk prices correlations near -0.4.",
        f"Reproduce: python -m research.feature_study. Research prices as of {r.snapshot.get('asof', '-')} "
        f"(digest {r.snapshot.get('digest', '-')}); config hash {config.config_hash()[:16]}; decision D91.",
    ]


def _text_block(fig, y: float, title: str | None, items: Sequence[str], *, size: float = 9.5,
                width: int = 100, bullet: str = "-") -> float:
    """Writes a heading and wrapped items from `y` (figure fraction) down; returns the next y."""
    import textwrap

    line_h = size * 1.45 / 72 / fig.get_figheight()
    if title:
        fig.text(0.08, y, title, fontsize=size + 3, fontweight="bold", va="top")
        y -= line_h * 1.9
    for item in items:
        wrapped = textwrap.wrap(item, width=width) or [""]
        for i, line in enumerate(wrapped):
            fig.text(0.08, y, (f"{bullet} " if i == 0 and bullet else "  ") + line, fontsize=size, va="top")
            y -= line_h
        y -= line_h * 0.45
    return y - line_h * 0.6


def _table(ax, header: Sequence[str], body: Sequence[Sequence[str]], *, size: float = 7.5, widths=None) -> None:
    ax.axis("off")
    table = ax.table(cellText=[list(r) for r in body], colLabels=list(header), loc="upper center",
                     cellLoc="center", colWidths=widths)
    table.auto_set_font_size(False)
    table.set_fontsize(size)
    table.scale(1, 1.25)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        if row == 0:
            cell.set_facecolor("#e8eef5")
            cell.set_text_props(fontweight="bold")


def pdf_pages(result: StudyResult) -> list:
    """The PDF summary's four pages as figures: cover and summary, the weightage chart, key
    tables, then implications, limitations and method."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    r = result
    a4 = (8.27, 11.69)
    horizons = sorted(set(r.weights["horizon"]))
    groups = _groups(r)
    pages = []
    # 1. cover and summary
    fig = Figure(figsize=a4)
    FigureCanvasAgg(fig)
    fig.text(0.08, 0.95, "Which features move NSE stock prices?", fontsize=19, fontweight="bold", va="top")
    fig.text(0.08, 0.915, "Feature influence study: the first step towards federated final training",
             fontsize=11.5, va="top", color="#333333")
    by = f"Prepared by {config.FEATURE_STUDY_AUTHOR}  |  " if config.FEATURE_STUDY_AUTHOR else ""
    fig.text(0.08, 0.89, f"{by}Multi-Agent AI Trading System v2  |  decision D91  |  research prices as of "
             f"{r.snapshot.get('asof', '-')}", fontsize=8.5, va="top", color="#555555")
    fig.add_artist(Line2D([0.08, 0.92], [0.875, 0.875], color="#2a5b8c", linewidth=1.2))
    y = _text_block(fig, 0.86, "Summary", pdf_summary(r))
    listing = [f"{tier} ({config.FEATURE_STUDY_SIZE_YEAR} median traded value "
               f"Rs {_crore(g['traded_value'].min())}-{_crore(g['traded_value'].max())} crore): "
               + ", ".join(x.removesuffix(".NS") for x in g["ticker"])
               for tier in config.FEATURE_STUDY_TIERS
               for g in [r.stocks[r.stocks["tier"] == tier]] if len(g)]
    _text_block(fig, y, "Stocks studied", listing, size=8.5, width=110)
    fig.text(0.08, 0.03, "Association measured on past data, not proof of cause and not a live track record.",
             fontsize=7.5, color="#666666")
    pages.append(fig)
    # 2. the chart
    pages.append(_family_chart(r))
    # 3. key tables
    fig = Figure(figsize=a4)
    FigureCanvasAgg(fig)
    fig.text(0.08, 0.95, "Picking weightage by family (return over NIFTY)", fontsize=12.5, fontweight="bold", va="top")
    fig.text(0.08, 0.925, "Share of the model's skill on unseen years lost when a family is shuffled.\n"
             f"A dash: the model beat chance in fewer than {config.FEATURE_STUDY_SIGNAL_FOLDS} of 4 folds, so "
             "there is no reliable signal to share out.", fontsize=8, va="top", color="#444444", linespacing=1.5)
    fw = _sel(r.family_weights, target="excess").set_index(["family", "horizon", "group"])["weight_pct"]
    fams = [f for f, _ in FAMILIES if f in set(r.family_weights["family"])]
    header = ["Family"] + [f"{h}d {g}" for h in horizons for g in groups]
    body = [[f] + [_pct(fw.get((f, h, g), np.nan)) for h in horizons for g in groups] for f in fams]
    skill_row = ["model skill"] + [_skill_text(r, "excess", g, h) for h in horizons for g in groups]
    _table(fig.add_axes((0.04, 0.62, 0.92, 0.27)), header, body + [skill_row], size=6.6,
           widths=[0.13] + [0.072] * (len(header) - 1))
    fig.text(0.08, 0.68, "Steady links beyond chance (all stocks)", fontsize=12.5, fontweight="bold", va="top")
    fig.text(0.08, 0.655, "Rank correlation with the later return; a negative value means higher feature, lower "
             "later return.", fontsize=8, va="top", color="#444444")
    rows = []
    for h in horizons:
        for lens in LENSES:
            for _, s in _steady(r, lens, h, 4).iterrows():
                rows.append([f"{h}d", lens, s["feature"], s["family"], _num(s["mean_ic"]),
                             f"{_num(s['null_low'])} to {_num(s['null_high'])}"])
    if not rows:
        rows = [["-", "-", "none", "-", "-", "-"]]
    _table(fig.add_axes((0.06, 0.15, 0.88, 0.47)), ["Horizon", "Lens", "Feature", "Family", "Rank corr.",
                                                   "Chance range"], rows, size=7.2,
           widths=[0.09, 0.1, 0.25, 0.17, 0.12, 0.2])
    pages.append(fig)
    # 4. implications, limitations, method
    fig = Figure(figsize=a4)
    FigureCanvasAgg(fig)
    y = _text_block(fig, 0.95, "Implications for the federated final training", pdf_implications(r))
    y = _text_block(fig, y, "Limitations", pdf_limitations(r), size=9)
    _text_block(fig, y, "Method in brief", pdf_method(r), size=8.5, width=108)
    pages.append(fig)
    return pages


def write_feature_study_pdf(result: StudyResult, path: Path) -> Path:
    """`reports/feature_study.pdf`: the four pages for readers outside the project, written from
    the numbers like the Markdown report; same inputs, same bytes."""
    from matplotlib.backends.backend_pdf import PdfPages

    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"Title": "Feature influence study (D91)", "Author": config.FEATURE_STUDY_AUTHOR or "",
            "Subject": "First step of the federated final training", "Creator": "research.feature_study",
            "Producer": "matplotlib", "CreationDate": None, "ModDate": None}
    with PdfPages(path, metadata=meta) as pdf:
        for fig in pdf_pages(result):
            pdf.savefig(fig)
    return path


def write_feature_study(result: StudyResult, path: Path | None = None) -> Path:
    path = Path(path or REPORT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_feature_study(result), encoding="utf-8")
    base = path.with_suffix("")
    plot_feature_study(result, base.with_suffix(".png"))
    write_feature_study_pdf(result, base.with_suffix(".pdf"))
    result.ic.to_parquet(Path(f"{base}_ic.parquet"), index=False)
    weights = pd.concat([result.weights.assign(level="feature"),
                         result.family_weights.assign(level="family", feature=None)], ignore_index=True)
    weights.to_parquet(Path(f"{base}_weights.parquet"), index=False)
    return path


# --- Command line ---------------------------------------------------------------------------

def _snapshot() -> dict:
    """The research lake's as-of date and digest, from its manifest (data.snapshot, D81)."""
    from data.snapshot import SnapshotError, read_manifest

    try:
        m = read_manifest()
    except (SnapshotError, OSError, ValueError):
        return {}
    return {"asof": m.get("asof"), "digest": (m.get("lake_digest") or "")[:16]}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m research.feature_study",
                                     description="The feature influence study (D91): reports/feature_study.md.")
    parser.add_argument("--fetch-fundamentals", action="store_true",
                        help="fetch Yahoo annual statements for the drawn stocks first (network)")
    parser.add_argument("--out", type=Path, help="report path (default reports/feature_study.md)")
    args = parser.parse_args(argv)
    use_research_lake()
    end = config.FEATURE_STUDY_END
    sizes = size_table(lake_tickers())
    stocks = draw_stocks(sizes)
    names = dict(zip(*read_universe()[["ticker", "name"]].to_numpy().T))
    stocks["name"] = stocks["ticker"].map(names)
    print(f"{int(sizes['eligible'].sum())} eligible; drew {len(stocks)}", flush=True)
    bench = get_ohlcv(config.BENCHMARK_TICKER, None, end, end)
    rows = pd.concat([study_rows(t, get_ohlcv(t, None, end, end), bench) for t in stocks["ticker"]],
                     ignore_index=True)
    print(f"{len(rows):,} rows", flush=True)
    path = config.FEATURE_STUDY_FUNDAMENTALS_PATH
    if args.fetch_fundamentals:
        fetched = fetch_fundamentals(list(stocks["ticker"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(fetched, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"fundamentals: {len(fetched['tickers'])} fetched, {len(fetched['failed'])} failed", flush=True)
    statements = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    folds = [f for f in make_folds() if f.test_end is not None and f.test_end <= pd.Timestamp(end) + timedelta(days=1)]
    result = run_study(rows, stocks, folds, statements=statements,
                       n_eligible=int(sizes["eligible"].sum()), snapshot=_snapshot())
    out = write_feature_study(result, args.out)
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
