"""relative_strength.py — benchmark resolution + alignment for RSR_Rolling.

Resolution order for a given symbol:
  1. symbol_etf_overrides.json  (permanent per-stock manual overrides)
  2. yfinance sector lookup     → sector_etf_map.json
  3. _fallback key in sector_etf_map.json (default: SPY)

Both JSON files hot-reload on mtime change so edits take effect without restart.
Sector lookups are cached to symbol_sector_cache.json to avoid re-fetching on
every restart (the cache is maintained automatically, never needs manual editing).
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Callable, NamedTuple, Optional

import pandas as pd

logger = logging.getLogger("QuantBot.RelativeStrength")

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SECTOR_ETF_MAP_PATH   = _PROJECT_ROOT / "sector_etf_map.json"
_OVERRIDES_PATH        = _PROJECT_ROOT / "symbol_etf_overrides.json"
_SECTOR_CACHE_PATH     = _PROJECT_ROOT / "symbol_sector_cache.json"

BENCH_COL = "Bench_Close"

# ── thread-safe state ────────────────────────────────────────────────────────
_lock = threading.Lock()

_sector_map:       dict[str, str] = {}
_sector_map_mtime: float = -1.0

_overrides:        dict[str, str] = {}
_overrides_mtime:  float = -1.0

# in-memory resolved cache  {symbol_upper: BenchmarkInfo}
_resolved: dict[str, "BenchmarkInfo"] = {}

# persistent sector cache loaded once at import time
_sector_cache: dict[str, str] = {}  # symbol_upper → sector string


# ── public result type ───────────────────────────────────────────────────────

class BenchmarkInfo(NamedTuple):
    etf:    str   # e.g. "VGT"
    source: str   # "override" | "sector" | "fallback"
    detail: str   # sector name for "sector", "" otherwise


# ── JSON helpers ─────────────────────────────────────────────────────────────

def _load_sector_map() -> dict[str, str]:
    global _sector_map, _sector_map_mtime
    try:
        mtime = _SECTOR_ETF_MAP_PATH.stat().st_mtime
    except OSError:
        return _sector_map
    if mtime != _sector_map_mtime:
        try:
            raw = json.loads(_SECTOR_ETF_MAP_PATH.read_text(encoding="utf-8"))
            _sector_map = {str(k): str(v).upper() for k, v in raw.items() if isinstance(v, str)}
            _sector_map_mtime = mtime
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("RSR: could not read sector_etf_map.json: %s", exc)
    return _sector_map


def _load_overrides() -> dict[str, str]:
    global _overrides, _overrides_mtime
    try:
        mtime = _OVERRIDES_PATH.stat().st_mtime
    except OSError:
        return _overrides
    if mtime != _overrides_mtime:
        try:
            raw = json.loads(_OVERRIDES_PATH.read_text(encoding="utf-8"))
            _overrides = {str(k).upper(): str(v).upper() for k, v in raw.items() if isinstance(v, str)}
            _overrides_mtime = mtime
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("RSR: could not read symbol_etf_overrides.json: %s", exc)
    return _overrides


def _load_sector_cache() -> dict[str, str]:
    global _sector_cache
    if _sector_cache:
        return _sector_cache
    try:
        raw = json.loads(_SECTOR_CACHE_PATH.read_text(encoding="utf-8"))
        _sector_cache = {str(k).upper(): str(v) for k, v in raw.items()}
    except (OSError, json.JSONDecodeError):
        _sector_cache = {}
    return _sector_cache


def _save_sector_cache() -> None:
    try:
        _SECTOR_CACHE_PATH.write_text(
            json.dumps(_sector_cache, indent=2), encoding="utf-8")
    except OSError as exc:
        logger.warning("RSR: could not save symbol_sector_cache.json: %s", exc)


def _fetch_sector(symbol: str) -> Optional[str]:
    """Return the yfinance sector string for symbol, or None on failure."""
    cache = _load_sector_cache()
    sym_up = symbol.upper()
    if sym_up in cache:
        return cache[sym_up]
    try:
        import yfinance as yf
        info = yf.Ticker(symbol).info
        sector = info.get("sector") or ""
        if sector:
            cache[sym_up] = sector
            _save_sector_cache()
            return sector
    except Exception as exc:
        logger.debug("RSR: yfinance sector lookup failed for %s: %s", symbol, exc)
    return None


# ── public API ───────────────────────────────────────────────────────────────

def resolve_benchmark(symbol: str) -> BenchmarkInfo:
    """Resolve the benchmark ETF for *symbol* and return a BenchmarkInfo."""
    sym_up = symbol.upper()

    with _lock:
        if sym_up in _resolved:
            return _resolved[sym_up]

        overrides  = _load_overrides()
        sector_map = _load_sector_map()
        fallback   = sector_map.get("_fallback", "SPY")

        # 1. manual override
        if sym_up in overrides:
            info = BenchmarkInfo(etf=overrides[sym_up], source="override", detail="")
            _resolved[sym_up] = info
            return info

        # 2. sector lookup
        sector = _fetch_sector(symbol)
        if sector and sector in sector_map:
            info = BenchmarkInfo(etf=sector_map[sector], source="sector", detail=sector)
            _resolved[sym_up] = info
            return info

        # 3. fallback
        info = BenchmarkInfo(etf=fallback, source="fallback", detail="")
        _resolved[sym_up] = info
        return info


def set_override(symbol: str, etf: str) -> None:
    """Persist a manual ETF override for *symbol* and flush the in-memory cache."""
    sym_up  = symbol.upper()
    etf_up  = etf.upper().strip()

    with _lock:
        overrides = _load_overrides()
        overrides[sym_up] = etf_up
        try:
            _OVERRIDES_PATH.write_text(
                json.dumps(overrides, indent=2), encoding="utf-8")
            # force mtime reload on next call
            global _overrides_mtime
            _overrides_mtime = -1.0
        except OSError as exc:
            logger.warning("RSR: could not save symbol_etf_overrides.json: %s", exc)
            return
        # evict from resolved cache so next call re-resolves with the override
        _resolved.pop(sym_up, None)
    logger.info("RSR: override saved — %s → %s", sym_up, etf_up)


def attach_benchmark(
    df: pd.DataFrame,
    symbol: str,
    interval: str,
    fetch_fn: Callable[..., pd.DataFrame],
    cache: Optional[dict] = None,
) -> pd.DataFrame:
    """Inject a Bench_Close column into *df* aligned on the Time axis.

    Returns df unchanged (no Bench_Close) when the benchmark fetch fails —
    the indicator then degrades to NaN for the affected bars.
    """
    if BENCH_COL in df.columns or df.empty or "Time" not in df.columns:
        return df

    info  = resolve_benchmark(symbol)
    bench = info.etf

    key = ("__bench__", bench, interval)
    bench_df: Optional[pd.DataFrame] = None

    if cache is not None and key in cache:
        bench_df = cache[key]
    else:
        # Derive start_date from the stock df so the benchmark fetch covers the
        # same history — without this the bridge caps at 5 years back from today
        # and any backtest starting earlier gets NaN Bench_Close (empty spaces).
        earliest = df["Time"].min()
        start_str = pd.Timestamp(earliest).strftime("%Y-%m-%d")
        try:
            bench_df = fetch_fn(symbol=bench, interval=interval,
                                limit=len(df) + 250, start_date=start_str)
        except Exception as exc:
            logger.warning("RSR: benchmark %s fetch failed: %s", bench, exc)
            bench_df = None
        if cache is not None:
            cache[key] = bench_df

    if bench_df is None or bench_df.empty or "Time" not in bench_df.columns:
        logger.warning("RSR: benchmark %s returned no usable data for %s", bench, symbol)
        return df

    b = (bench_df[["Time", "Close"]]
         .rename(columns={"Close": BENCH_COL})
         .sort_values("Time"))

    merged = pd.merge_asof(
        df.sort_values("Time"),
        b,
        on="Time",
        direction="backward",
    )
    return merged
