"""
breadth_analyzer.py
===================
Pure calculation module for S&P 500 market-breadth indicators.

Data sources:
  - Wikipedia: S&P 500 component list (no auth required).
  - yfinance: bulk OHLCV download for all components + SPY index proxy.

No tkinter/customtkinter imports. No side effects on import.
All functions are stateless; callers own their DataFrames.

Note on universe: indicators are calculated from S&P 500 components
(~503 stocks) rather than all NYSE-listed issues. The mathematics and
interpretation are identical; only the universe size differs.
"""

from __future__ import annotations

import logging
from io import StringIO

import pandas as pd
import requests
import yfinance as yf

logger = logging.getLogger("QuantBot.BreadthAnalyzer")

# Wikipedia table URL for S&P 500 components
_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# SPY is used as the broad-market price index on the chart
_INDEX_TICKER = "SPY"

# Selectable index universes for the Strategy-Breadth scanner.
# Each entry: Wikipedia URL, candidate ticker column names, and the expected
# component-count range used to pick the right table (Wikipedia layouts shift).
_INDEX_UNIVERSES: dict[str, dict] = {
    "S&P 500": {
        "url":      _SP500_URL,
        "cols":     ("Symbol", "Ticker"),
        "min_rows": 480,
        "max_rows": 520,
    },
    "Nasdaq-100": {
        "url":      "https://en.wikipedia.org/wiki/Nasdaq-100",
        "cols":     ("Ticker", "Symbol"),
        "min_rows": 90,
        "max_rows": 110,
    },
    "Dow 30": {
        "url":      "https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average",
        "cols":     ("Symbol", "Ticker"),
        "min_rows": 25,
        "max_rows": 35,
    },
}

# Names exposed to the UI dropdown, in display order.
INDEX_NAMES: list[str] = list(_INDEX_UNIVERSES.keys())


# ── Internal helpers ──────────────────────────────────────────────────────────

def get_index_universe(index_name: str) -> list[str]:
    """
    Fetch the component ticker list for a named stock index from Wikipedia.

    Robust to Wikipedia layout drift: every table on the page is scanned and
    the first one carrying a recognised ticker column AND a row count inside
    the index's expected range is used.

    Parameters
    ----------
    index_name : str
        One of the keys in ``INDEX_NAMES`` (e.g. "S&P 500", "Nasdaq-100",
        "Dow 30").

    Returns
    -------
    list[str]
        Ticker symbols with Yahoo Finance-compatible formatting
        (dots replaced by dashes, e.g. BRK.B → BRK-B).

    Raises
    ------
    ValueError
        If *index_name* is unknown or the component table cannot be located.
    """
    spec = _INDEX_UNIVERSES.get(index_name)
    if spec is None:
        raise ValueError(
            f"Unknown index '{index_name}'. "
            f"Valid options: {', '.join(INDEX_NAMES)}."
        )

    try:
        resp = requests.get(
            spec["url"],
            timeout=20,
            headers={"User-Agent": "Mozilla/5.0 (compatible; QuantBot/1.0)"},
        )
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text), header=0)
    except Exception as exc:
        raise ValueError(
            f"Could not fetch '{index_name}' component list from Wikipedia: {exc}"
        ) from exc

    for tbl in tables:
        for col in spec["cols"]:
            if col in tbl.columns and spec["min_rows"] <= len(tbl) <= spec["max_rows"]:
                tickers = (
                    tbl[col]
                    .astype(str)
                    .str.replace(".", "-", regex=False)
                    .str.strip()
                    .tolist()
                )
                # Drop obvious junk (NaN rows render as "nan", footnote markers)
                return [t for t in tickers if t and t.lower() != "nan"]

    raise ValueError(
        f"Could not locate the component table for '{index_name}' on Wikipedia "
        f"(looked for columns {spec['cols']} with "
        f"{spec['min_rows']}–{spec['max_rows']} rows)."
    )


def _get_sp500_tickers() -> list[str]:
    """
    Fetch the current S&P 500 component list from Wikipedia.

    Thin wrapper over :func:`get_index_universe` kept for the breadth pipeline.

    Returns
    -------
    list[str]
        Ticker symbols with Yahoo Finance-compatible formatting.

    Raises
    ------
    ValueError
        If the Wikipedia page cannot be parsed.
    """
    return get_index_universe("S&P 500")


def _bulk_download(tickers: list[str], start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download Close and Volume for a list of tickers in one yfinance call.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (close_df, volume_df) — date × ticker matrices.

    Raises
    ------
    ValueError
        If the download returns no usable data.
    """
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        progress=False,
        auto_adjust=True,
        group_by="ticker",
        threads=True,
    )

    if raw.empty:
        raise ValueError(
            f"yfinance returned no data for the ticker list "
            f"in the range {start} → {end}."
        )

    if isinstance(raw.columns, pd.MultiIndex):
        close_df  = raw.xs("Close",  level=1, axis=1)
        volume_df = raw.xs("Volume", level=1, axis=1)
    else:
        close_df  = raw[["Close"]].rename(columns={"Close": tickers[0]})
        volume_df = raw[["Volume"]].rename(columns={"Volume": tickers[0]})

    return close_df, volume_df


# ── Public functions ──────────────────────────────────────────────────────────

def fetch_nyse_breadth(start: str, end: str) -> pd.DataFrame:
    """
    Calculate daily breadth statistics from S&P 500 components.

    Downloads all S&P 500 component prices via yfinance, then computes
    per-day advancing/declining counts, new-high/low counts, and
    upside/downside volume. SPY is used as the broad-market price proxy.

    One year of extra history is fetched before *start* so that 252-day
    rolling high/low windows are fully seeded from the first returned row.

    Parameters
    ----------
    start : str
        Start date string, e.g. "2015-01-01".
    end : str
        End date string, e.g. "2024-12-31".

    Returns
    -------
    pd.DataFrame
        Columns: ADVANYN, DECLNYN, HIGHNYN, LOWNYN, UVOL, DVOL, NYA_Close.
        Index is a DatetimeIndex of trading days ending at *end*. A short
        seeding buffer of rows BEFORE *start* is retained so the caller's
        EMA-based calc_* functions are warmed up; the caller should trim to
        the display *start* after enrichment.

    Raises
    ------
    ValueError
        If the component list or any download step fails.
    """
    tickers = _get_sp500_tickers()

    # Extend start by 1 year to seed 252-day rolling windows
    ext_start = (pd.Timestamp(start) - pd.DateOffset(years=1)).strftime("%Y-%m-%d")

    close_df, volume_df = _bulk_download(tickers, ext_start, end)

    # Drop tickers that are entirely NaN (delistings, late additions)
    close_df  = close_df.dropna(axis=1, how="all")
    volume_df = volume_df.reindex(columns=close_df.columns).fillna(0)

    # Daily returns: needed for advance/decline and volume split
    daily_ret = close_df.pct_change()

    # Advancing / declining issue counts
    advanyn = (daily_ret > 0).sum(axis=1).rename("ADVANYN")
    declnyn = (daily_ret < 0).sum(axis=1).rename("DECLNYN")

    # New 52-week highs / lows (rolling 252 trading days, ±1% tolerance)
    roll_high = close_df.rolling(252, min_periods=200).max()
    roll_low  = close_df.rolling(252, min_periods=200).min()
    highnyn   = (close_df >= roll_high * 0.99).sum(axis=1).rename("HIGHNYN")
    lownyn    = (close_df <= roll_low  * 1.01).sum(axis=1).rename("LOWNYN")

    # Upside / downside volume
    is_up  = daily_ret > 0
    is_dn  = daily_ret < 0
    uvol   = (volume_df * is_up).sum(axis=1).rename("UVOL")
    dvol   = (volume_df * is_dn).sum(axis=1).rename("DVOL")

    # Broad-market index proxy — fetch from the extended start so the seeding
    # buffer (rows before *start*) survives the inner-join below.
    spy_raw = yf.download(
        _INDEX_TICKER, start=ext_start, end=end,
        progress=False, auto_adjust=True,
    )
    if spy_raw.empty:
        raise ValueError(
            f"yfinance returned no data for {_INDEX_TICKER} "
            f"in the range {ext_start} → {end}."
        )
    nya_close = spy_raw["Close"].squeeze().rename("NYA_Close")

    # Assemble and inner-join with the index. Pre-*start* rows are intentionally
    # retained: dropna() trims away the rolling-window warm-up (NaN) prehistory,
    # leaving a short seeded buffer so the caller's EMA-based calc_* functions
    # (McClellan 19/39, NH/NL 10) are warmed before *start*. The caller is
    # responsible for trimming to the display start AFTER enrichment.
    breadth = pd.concat([advanyn, declnyn, highnyn, lownyn, uvol, dvol], axis=1)
    df = pd.concat([breadth, nya_close], axis=1, join="inner")
    df.dropna(inplace=True)

    if df.empty:
        raise ValueError(
            "After aligning all series the resulting DataFrame is empty. "
            "Try widening the date range."
        )

    return df


def calc_mcclellan(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add McClellan Oscillator and Summation Index columns to *df*.

    New columns added:
        net_advances      = ADVANYN - DECLNYN
        ad_line           = cumulative sum of net_advances
        ema19             = 19-period EWM of net_advances
        ema39             = 39-period EWM of net_advances
        mcclellan_osc     = ema19 - ema39
        summation_index   = cumulative sum of mcclellan_osc

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns ADVANYN and DECLNYN.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with new columns appended.
    """
    df = df.copy()
    df["net_advances"]    = df["ADVANYN"] - df["DECLNYN"]
    df["ad_line"]         = df["net_advances"].cumsum()
    df["ema19"]           = df["net_advances"].ewm(span=19, adjust=False).mean()
    df["ema39"]           = df["net_advances"].ewm(span=39, adjust=False).mean()
    df["mcclellan_osc"]   = df["ema19"] - df["ema39"]
    df["summation_index"] = df["mcclellan_osc"].cumsum()
    return df


def calc_nhnl(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add New-Highs / New-Lows indicator columns to *df*.

    New columns added:
        nhnl_raw    = HIGHNYN - LOWNYN
        nhnl_index  = 10-period EWM of nhnl_raw
        nhnl_pct    = (HIGHNYN - LOWNYN) / (HIGHNYN + LOWNYN) * 100

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns HIGHNYN and LOWNYN.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with new columns appended.
    """
    df = df.copy()
    df["nhnl_raw"]   = df["HIGHNYN"] - df["LOWNYN"]
    df["nhnl_index"] = df["nhnl_raw"].ewm(span=10, adjust=False).mean()
    total            = df["HIGHNYN"] + df["LOWNYN"]
    df["nhnl_pct"]   = (df["nhnl_raw"] / total.replace(0, float("nan"))) * 100
    return df


def calc_volume_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add upside-volume percentage column to *df*.

    New column added:
        upvol_pct = UVOL / (UVOL + DVOL) * 100

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns UVOL and DVOL.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with new column appended.
    """
    df = df.copy()
    total           = df["UVOL"] + df["DVOL"]
    df["upvol_pct"] = (df["UVOL"] / total.replace(0, float("nan"))) * 100
    return df


def calc_relative_strength(
    symbol_a: str,
    symbol_b: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    """
    Download two symbols via yfinance and compute their price ratio.

    Parameters
    ----------
    symbol_a : str
        Ticker for the numerator, e.g. "SPY".
    symbol_b : str
        Ticker for the denominator, e.g. "QQQ".
    start : str
        Start date string, e.g. "2015-01-01".
    end : str
        End date string, e.g. "2024-12-31".

    Returns
    -------
    pd.DataFrame
        Columns: Close_A, Close_B, RS_Ratio (= Close_A / Close_B).

    Raises
    ------
    ValueError
        If either symbol returns empty data.
    """
    try:
        raw_a = yf.download(symbol_a, start=start, end=end,
                            progress=False, auto_adjust=True)
    except Exception as exc:
        raise ValueError(
            f"Failed to download '{symbol_a}' from yfinance: {exc}"
        ) from exc

    try:
        raw_b = yf.download(symbol_b, start=start, end=end,
                            progress=False, auto_adjust=True)
    except Exception as exc:
        raise ValueError(
            f"Failed to download '{symbol_b}' from yfinance: {exc}"
        ) from exc

    if raw_a.empty:
        raise ValueError(
            f"yfinance returned no data for '{symbol_a}' "
            f"in the range {start} → {end}."
        )
    if raw_b.empty:
        raise ValueError(
            f"yfinance returned no data for '{symbol_b}' "
            f"in the range {start} → {end}."
        )

    close_a = raw_a["Close"].squeeze().rename("Close_A")
    close_b = raw_b["Close"].squeeze().rename("Close_B")

    df = pd.concat([close_a, close_b], axis=1, join="inner").dropna()
    df["RS_Ratio"] = df["Close_A"] / df["Close_B"]
    return df


def get_latest_snapshot(df: pd.DataFrame) -> dict:
    """
    Return a summary dict from the last row of *df*.

    Parameters
    ----------
    df : pd.DataFrame
        A fully-enriched DataFrame (all calc_* functions applied).

    Returns
    -------
    dict
        Keys: mcclellan_osc, summation_index, ad_line,
              nh_count, nl_count, nhnl_index, upvol_pct.
        All values rounded to 2 decimal places.
        Missing columns return 0.0.
    """
    if df.empty:
        return {
            "mcclellan_osc":   0.0,
            "summation_index": 0.0,
            "ad_line":         0.0,
            "nh_count":        0.0,
            "nl_count":        0.0,
            "nhnl_index":      0.0,
            "upvol_pct":       0.0,
        }

    last = df.iloc[-1]

    def _get(col: str) -> float:
        val = last.get(col, 0.0)
        try:
            return round(float(val), 2)
        except (TypeError, ValueError):
            return 0.0

    return {
        "mcclellan_osc":   _get("mcclellan_osc"),
        "summation_index": _get("summation_index"),
        "ad_line":         _get("ad_line"),
        "nh_count":        _get("HIGHNYN"),
        "nl_count":        _get("LOWNYN"),
        "nhnl_index":      _get("nhnl_index"),
        "upvol_pct":       _get("upvol_pct"),
    }
