"""
breadth_analyzer.py
===================
Pure calculation module for market-breadth indicators over a selectable
index universe.

Data sources:
  - Wikipedia: component lists for S&P 500 / Nasdaq-100 / Dow 30.
  - NASDAQ Trader symbol files: full NYSE / NASDAQ universes (~thousands).
  - yfinance: bulk OHLCV download for all components + a broad-market proxy.

No tkinter/customtkinter imports. No side effects on import.
All functions are stateless; callers own their DataFrames.

Note on universe: breadth is computed from whatever index is requested
(see INDEX_NAMES). The mathematics and interpretation are identical across
universes; only the component count — and therefore download time — differs.
Full-exchange universes are slow and tolerate partial download failures.
"""

from __future__ import annotations

import logging
from io import StringIO
from typing import Optional

import pandas as pd
import requests
import yfinance as yf

logger = logging.getLogger("QuantBot.BreadthAnalyzer")

# Wikipedia table URL for S&P 500 components
_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# Default broad-market price proxy when an index has no explicit one.
_INDEX_TICKER = "SPY"

# NASDAQ Trader symbol-directory files — the canonical, no-auth source for the
# FULL list of US-exchange-listed issues (refreshed nightly).
#   nasdaqlisted.txt → every NASDAQ-listed security
#   otherlisted.txt  → every non-NASDAQ issue, with an Exchange code column
#                      (A=NYSE American, N=NYSE, P=NYSE Arca, Z=Cboe BZX, V=IEX)
_TRADER_NASDAQ_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
_TRADER_OTHER_URL  = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"

# Selectable index universes. Two source kinds:
#   "wikipedia" — scrape a component table (url/cols/row-range).
#   "trader"    — pull a full exchange universe from the NASDAQ Trader files.
#                 exchange="NASDAQ" → nasdaqlisted.txt; otherwise an otherlisted
#                 Exchange code (e.g. "N" for NYSE).
# "proxy" is the broad-market ticker drawn on the breadth chart's price panel.
_INDEX_UNIVERSES: dict[str, dict] = {
    "S&P 500": {
        "source":   "wikipedia",
        "url":      _SP500_URL,
        "cols":     ("Symbol", "Ticker"),
        "min_rows": 480,
        "max_rows": 520,
        "proxy":    "SPY",
    },
    "Nasdaq-100": {
        "source":   "wikipedia",
        "url":      "https://en.wikipedia.org/wiki/Nasdaq-100",
        "cols":     ("Ticker", "Symbol"),
        "min_rows": 90,
        "max_rows": 110,
        "proxy":    "QQQ",
    },
    "Dow 30": {
        "source":   "wikipedia",
        "url":      "https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average",
        "cols":     ("Symbol", "Ticker"),
        "min_rows": 25,
        "max_rows": 35,
        "proxy":    "DIA",
    },
    "NYSE (full)": {
        "source":   "trader",
        "exchange": "N",
        "proxy":    "^NYA",     # NYSE Composite Index
    },
    "NASDAQ (full)": {
        "source":   "trader",
        "exchange": "NASDAQ",
        "proxy":    "^IXIC",    # NASDAQ Composite Index
    },
}

# Names exposed to the UI dropdown, in display order.
INDEX_NAMES: list[str] = list(_INDEX_UNIVERSES.keys())


def get_index_proxy(index_name: str) -> str:
    """Return the broad-market price-proxy ticker for *index_name* (SPY fallback)."""
    return _INDEX_UNIVERSES.get(index_name, {}).get("proxy", _INDEX_TICKER)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _fetch_trader_symbols(exchange: str) -> list[str]:
    """
    Fetch a full exchange universe from the NASDAQ Trader symbol-directory files.

    Parameters
    ----------
    exchange : str
        ``"NASDAQ"`` to read nasdaqlisted.txt (all NASDAQ issues), or an
        ``otherlisted.txt`` Exchange code such as ``"N"`` (NYSE) to filter that
        file.

    Filtering: common stocks only — test issues and ETFs are dropped, as are
    symbols carrying special characters (warrants/units/preferreds) that yfinance
    cannot resolve. Dots are converted to dashes (BRK.B → BRK-B).

    Raises
    ------
    ValueError
        If the file cannot be fetched or parsed.
    """
    if exchange == "NASDAQ":
        url, sym_col, exch_filter = _TRADER_NASDAQ_URL, "Symbol", None
    else:
        url, sym_col, exch_filter = _TRADER_OTHER_URL, "ACT Symbol", exchange

    try:
        resp = requests.get(
            url, timeout=30,
            headers={"User-Agent": "Mozilla/5.0 (compatible; QuantBot/1.0)"},
        )
        resp.raise_for_status()
        tbl = pd.read_csv(StringIO(resp.text), sep="|", dtype=str)
    except Exception as exc:
        raise ValueError(
            f"Could not fetch the NASDAQ Trader symbol file ({url}): {exc}"
        ) from exc

    if sym_col not in tbl.columns:
        raise ValueError(
            f"NASDAQ Trader file layout changed: column '{sym_col}' not found "
            f"(have {list(tbl.columns)})."
        )

    # Drop the trailing "File Creation Time:..." footer row.
    tbl = tbl[~tbl[sym_col].astype(str).str.contains("File Creation Time", na=False)]

    # Common-stock filters (columns are shared by both files).
    if "Test Issue" in tbl.columns:
        tbl = tbl[tbl["Test Issue"] == "N"]
    if "ETF" in tbl.columns:
        tbl = tbl[tbl["ETF"] != "Y"]
    if exch_filter is not None and "Exchange" in tbl.columns:
        tbl = tbl[tbl["Exchange"] == exch_filter]

    # Drop non-common-stock issues (warrants/units/rights/preferreds/notes) that
    # barely trade and would distort breadth — identified via the security name.
    if "Security Name" in tbl.columns:
        _junk = (r"\b(?:warrants?|units?|rights?|preferred|depositary|debenture|"
                 r"notes?|when[- ]issued|subordinated)\b")
        tbl = tbl[~tbl["Security Name"].astype(str).str.contains(
            _junk, case=False, regex=True, na=False)]

    syms = tbl[sym_col].dropna().astype(str).str.strip()
    # Drop warrants/units/preferreds and other non-resolvable tickers.
    syms = syms[~syms.str.contains(r"[$^]", na=False, regex=True)]
    out = syms.str.replace(".", "-", regex=False).tolist()
    # The nullable-string dtype can yield a float NaN in tolist(); guard for it.
    out = [s for s in out if isinstance(s, str) and s and s.lower() != "nan"]

    if not out:
        raise ValueError(
            f"No tickers parsed from the NASDAQ Trader file for exchange "
            f"'{exchange}'."
        )
    return out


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

    # Full-exchange universes come from the NASDAQ Trader symbol files.
    if spec.get("source") == "trader":
        return _fetch_trader_symbols(spec["exchange"])

    # Otherwise scrape a Wikipedia component table.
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

def fetch_nyse_breadth(start: str, end: str, index_name: str = "S&P 500") -> pd.DataFrame:
    """
    Calculate daily breadth statistics from a chosen index's components.

    Downloads every component price for *index_name* via yfinance, then computes
    per-day advancing/declining counts, new-high/low counts, and
    upside/downside volume. The index's broad-market proxy (see
    :func:`get_index_proxy`) is used as the price series.

    One year of extra history is fetched before *start* so that 252-day
    rolling high/low windows are fully seeded from the first returned row.

    Parameters
    ----------
    start : str
        Start date string, e.g. "2015-01-01".
    end : str
        End date string, e.g. "2024-12-31".
    index_name : str
        One of :data:`INDEX_NAMES` (default "S&P 500"). Full-exchange universes
        ("NYSE (full)", "NASDAQ (full)") download thousands of tickers and are
        correspondingly slow, with partial failures expected and tolerated.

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
    tickers = get_index_universe(index_name)
    proxy   = get_index_proxy(index_name)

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
    proxy_raw = yf.download(
        proxy, start=ext_start, end=end,
        progress=False, auto_adjust=True,
    )
    if proxy_raw.empty:
        raise ValueError(
            f"yfinance returned no data for proxy '{proxy}' "
            f"in the range {ext_start} → {end}."
        )
    nya_close = proxy_raw["Close"].squeeze().rename("NYA_Close")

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
    ma_period: int = 42,
    interval: str = "1d",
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
    ma_period : int, optional
        Period for the SMA applied to RS_Ratio (default 42).
    interval : str, optional
        yfinance interval string: "1d", "1wk", or "1mo" (default "1d").

    Returns
    -------
    pd.DataFrame
        Columns: Close_A, Close_B, RS_Ratio, RS_MA.

    Raises
    ------
    ValueError
        If either symbol returns empty data.
    """
    try:
        raw_a = yf.download(symbol_a, start=start, end=end,
                            interval=interval, progress=False, auto_adjust=True)
    except Exception as exc:
        raise ValueError(
            f"Failed to download '{symbol_a}' from yfinance: {exc}"
        ) from exc

    try:
        raw_b = yf.download(symbol_b, start=start, end=end,
                            interval=interval, progress=False, auto_adjust=True)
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
    df["RS_MA"]    = df["RS_Ratio"].rolling(window=max(1, ma_period)).mean()
    return df


def calc_sector_rs_scan(
    etfs: list,
    benchmark: str,
    start: str,
    end: str,
    ma_period: int = 42,
    interval: str = "1d",
    sector_labels: Optional[dict] = None,
) -> list:
    """
    For each ETF in *etfs*, compute RS_Ratio = ETF/Benchmark and its
    SMA(*ma_period*). Returns how many consecutive bars each ETF has been
    above (bullish) or below (bearish) that MA, sorted bullish-first.

    Parameters
    ----------
    etfs : list[str]
        Tickers to scan, e.g. ["XLK", "XLF", "XLE"].
    benchmark : str
        Denominator ticker, e.g. "SPY".
    start, end : str
        ISO date strings for the download range.
    ma_period : int
        SMA window applied to the ratio (default 42).
    interval : str
        yfinance interval: "1d", "1wk", or "1mo" (default "1d").
    sector_labels : dict[str, str], optional
        Mapping of ETF ticker → sector name for display purposes.

    Returns
    -------
    list[dict]
        Each dict: ticker, sector, above (bool), streak (int),
        rs_ratio (float), rs_ma (float).
        Ordered: bullish (above, streak desc) then bearish (streak desc).
    """
    if sector_labels is None:
        sector_labels = {}

    try:
        raw_bench = yf.download(benchmark, start=start, end=end,
                                interval=interval, progress=False,
                                auto_adjust=True)
        if raw_bench.empty:
            return []
        bench_close = raw_bench["Close"].squeeze()
    except Exception:
        return []

    results: list = []
    for ticker in etfs:
        try:
            raw = yf.download(ticker, start=start, end=end,
                              interval=interval, progress=False,
                              auto_adjust=True)
            if raw.empty:
                continue
            etf_close = raw["Close"].squeeze()
            combined  = pd.concat(
                [etf_close.rename("ETF"), bench_close.rename("Bench")],
                axis=1, join="inner",
            ).dropna()
            if len(combined) < 2:
                continue
            ratio      = combined["ETF"] / combined["Bench"]
            # min_periods: use all available bars if fewer than ma_period exist
            _min_p = min(ma_period, len(combined))
            ma     = ratio.rolling(window=ma_period, min_periods=_min_p).mean()
            last_ratio = float(ratio.iloc[-1])
            last_ma    = float(ma.iloc[-1])
            if pd.isna(last_ratio) or pd.isna(last_ma):
                continue
            above  = last_ratio > last_ma
            streak = 0
            for i in range(len(ratio) - 1, -1, -1):
                r = ratio.iloc[i]
                m = ma.iloc[i]
                if pd.isna(r) or pd.isna(m):
                    break
                if (r > m) == above:
                    streak += 1
                else:
                    break
            results.append({
                "ticker":   ticker,
                "sector":   sector_labels.get(ticker.upper(), ""),
                "above":    above,
                "streak":   streak,
                "rs_ratio": last_ratio,
                "rs_ma":    last_ma,
            })
        except Exception:
            continue

    bullish = sorted([r for r in results if r["above"]],
                     key=lambda x: x["streak"], reverse=True)
    bearish = sorted([r for r in results if not r["above"]],
                     key=lambda x: x["streak"], reverse=True)
    return bullish + bearish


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
