"""Builds `data/universe.csv`: every NSE and BSE equity, one row per ISIN.

Sources:
- NSE: the equity list `EQUITY_L.csv` (main board only; NSE's SME board is a separate list).
- BSE: the scrip-list API blocks scripted access, so BSE names come from the union of the
  last `config.BSE_BHAVCOPY_DAYS` daily bhavcopy files. A BSE company that has not traded
  in that window is missing; it would fail the liquidity filter anyway.

Rules:
- Equity shares only: ISIN starts with "INE" and its security-type digits (characters 8-9)
  are "01". This drops ETFs and funds (INF...), DVR classes (IN9...), rights entitlements,
  InvITs and bonds, whatever series or group the exchange files them under.
- NSE rows must be in `config.NSE_EQUITY_SERIES`; BSE rows must be stock instruments outside
  `config.BSE_EXCLUDED_GROUPS` (the SME board).
- A company on both exchanges gets its NSE ticker (`SYMBOL.NS`); a BSE-only company gets
  `SYMBOL.BO`, the form Yahoo uses (the numeric scrip code does not resolve on Yahoo).

Run `python -m data.build_universe` to fetch both lists and write the file.
"""
from __future__ import annotations

import io
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

import config

NSE_LIST_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
BSE_BHAVCOPY_URL = ("https://www.bseindia.com/download/BhavCopy/Equity/"
                    "BhavCopy_BSE_CM_0_0_0_{yyyymmdd}_F_0000.CSV")
BSE_LOOKBACK_DAYS = 15          # calendar days searched for BSE_BHAVCOPY_DAYS files
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                "Referer": "https://www.bseindia.com/"}

UNIVERSE_COLUMNS = ["isin", "ticker", "exchange", "listed_on", "nse_symbol", "bse_symbol",
                    "bse_code", "name", "as_of"]

Getter = Callable[[str], "str | None"]   # returns the body, or None when there is no file


def is_equity_isin(isin: object) -> bool:
    return (isinstance(isin, str) and len(isin) == 12 and isin.startswith("INE")
            and isin[7:9] == "01")


# -- parsing ------------------------------------------------------------------------------
def parse_nse_list(text: str) -> pd.DataFrame:
    """NSE EQUITY_L.csv -> isin, nse_symbol, name, nse_series (equity rows only)."""
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    needed = {"SYMBOL", "NAME OF COMPANY", "SERIES", "ISIN NUMBER"}
    if not needed <= set(df.columns):
        raise ValueError(f"not an NSE equity list; columns are {list(df.columns)}")
    df = df.apply(lambda col: col.str.strip())
    out = pd.DataFrame({"isin": df["ISIN NUMBER"], "nse_symbol": df["SYMBOL"],
                        "name": df["NAME OF COMPANY"], "nse_series": df["SERIES"]})
    keep = out["isin"].map(is_equity_isin) & out["nse_series"].isin(config.NSE_EQUITY_SERIES)
    return out[keep].drop_duplicates("isin").reset_index(drop=True)


def parse_bse_bhavcopy(text: str) -> pd.DataFrame:
    """One BSE bhavcopy -> isin, bse_code, bse_symbol, name, bse_group, trade_date."""
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    needed = {"TradDt", "FinInstrmTp", "FinInstrmId", "ISIN", "TckrSymb", "SctySrs",
              "FinInstrmNm"}
    if not needed <= set(df.columns):
        raise ValueError(f"not a BSE bhavcopy; columns are {list(df.columns)}")
    df = df.apply(lambda col: col.str.strip())
    out = pd.DataFrame({"isin": df["ISIN"], "bse_code": df["FinInstrmId"],
                        "bse_symbol": df["TckrSymb"], "name": df["FinInstrmNm"],
                        "bse_group": df["SctySrs"], "trade_date": df["TradDt"]})
    keep = (df["FinInstrmTp"].eq("STK") & out["isin"].map(is_equity_isin)
            & ~out["bse_group"].isin(config.BSE_EXCLUDED_GROUPS))
    return out[keep].reset_index(drop=True)


# -- merging ------------------------------------------------------------------------------
def build_universe(nse_text: str, bse_texts: Iterable[str], as_of: date) -> pd.DataFrame:
    """Merges the NSE list with the BSE bhavcopies into one row per ISIN."""
    nse = parse_nse_list(nse_text)
    frames = [parse_bse_bhavcopy(t) for t in bse_texts]
    if not frames:
        raise ValueError("at least one BSE bhavcopy is needed")
    # Latest appearance wins, so the result does not depend on the order of the files.
    bse = (pd.concat(frames, ignore_index=True)
           .sort_values(["isin", "trade_date"], ascending=[True, False])
           .drop_duplicates("isin"))

    merged = nse.merge(bse, on="isin", how="outer", suffixes=("_nse", "_bse"))
    on_nse = merged["nse_symbol"].notna()
    on_bse = merged["bse_symbol"].notna()
    merged["ticker"] = merged["nse_symbol"].where(on_nse).add(".NS").where(
        on_nse, merged["bse_symbol"].add(".BO"))
    merged["exchange"] = on_nse.map({True: "NSE", False: "BSE"})
    merged["listed_on"] = [("NSE+BSE" if a and b else "NSE" if a else "BSE")
                           for a, b in zip(on_nse, on_bse)]
    merged["name"] = merged["name_nse"].where(on_nse, merged["name_bse"])
    merged["as_of"] = as_of.isoformat()
    out = merged[UNIVERSE_COLUMNS].fillna("")
    if not out["ticker"].is_unique:
        dupes = out.loc[out["ticker"].duplicated(keep=False), ["isin", "ticker"]]
        raise ValueError(f"two ISINs map to one ticker:\n{dupes.to_string(index=False)}")
    return out.sort_values("ticker").reset_index(drop=True)


def write_universe(universe: pd.DataFrame, path: Path | None = None) -> Path:
    path = Path(path) if path is not None else config.UNIVERSE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    universe.to_csv(path, index=False, lineterminator="\n")
    return path


def read_universe(path: Path | None = None) -> pd.DataFrame:
    path = Path(path) if path is not None else config.UNIVERSE_PATH
    return pd.read_csv(path, dtype=str, keep_default_na=False)[UNIVERSE_COLUMNS]


# -- fetching -----------------------------------------------------------------------------
def http_get(url: str) -> str | None:
    """GET with a generic browser header; None on 404 (no file for that day)."""
    import requests

    resp = requests.get(url, headers=HTTP_HEADERS, timeout=60)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.text


def fetch_nse_list(get: Getter = http_get) -> str:
    text = get(NSE_LIST_URL)
    if not text:
        raise RuntimeError(f"NSE equity list not available at {NSE_LIST_URL}")
    return text


def fetch_bse_bhavcopies(days: int | None = None, today: date | None = None,
                         get: Getter = http_get) -> list[str]:
    """The newest `days` BSE bhavcopies dated on or before `today`, newest first."""
    days = config.BSE_BHAVCOPY_DAYS if days is None else days
    today = today or date.today()
    texts: list[str] = []
    for back in range(BSE_LOOKBACK_DAYS):
        day = today - timedelta(days=back)
        text = get(BSE_BHAVCOPY_URL.format(yyyymmdd=day.strftime("%Y%m%d")))
        if text and "TckrSymb" in text[:2000]:
            texts.append(text)
            if len(texts) == days:
                return texts
    raise RuntimeError(f"found {len(texts)} of {days} BSE bhavcopy files in the last "
                       f"{BSE_LOOKBACK_DAYS} days")


def main(argv: list[str] | None = None) -> int:
    today = date.today()
    universe = build_universe(fetch_nse_list(), fetch_bse_bhavcopies(today=today), today)
    path = write_universe(universe)
    counts = universe["listed_on"].value_counts().to_dict()
    print(f"wrote {path} as of {today}: {len(universe)} companies {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
