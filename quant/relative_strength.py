"""relative_strength.py — benchmark resolution + alignment for RSR_Direction.

The ``RSR_Direction`` indicator compares a stock against a benchmark ETF
(Relative Strength = Close_stock / Close_benchmark). Because the IndicatorFactory
is pure (it only sees one OHLCV DataFrame and never the symbol or a data feed),
the benchmark's Close must be *injected* into the DataFrame as a ``Bench_Close``
column **before** the indicator runs. This module does that injection.

Mapping is purely manual: ``benchmark_map.json`` (repo root) holds
``{"AAPL": "XLK", ...}``. If a symbol is absent the indicator yields neutral 0
and a warning is logged so the user knows to fill the mapping in.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

logger = logging.getLogger("QuantBot.RelativeStrength")

# benchmark_map.json lives at the repo root next to the other config/state JSON.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MAP_PATH = _PROJECT_ROOT / "benchmark_map.json"

# Column the indicator reads. Also used as an "already attached" sentinel.
BENCH_COL = "Bench_Close"

_map_lock = threading.Lock()
_map_cache: dict[str, str] = {}
_map_mtime: float = -1.0


def _load_map() -> dict[str, str]:
    """Return the symbol→benchmark dict, reloading only when the file changes.

    A cheap ``stat`` guards the read so live edits to benchmark_map.json are
    picked up without a restart, while per-bar calls stay essentially free.
    """
    global _map_cache, _map_mtime
    with _map_lock:
        try:
            mtime = _MAP_PATH.stat().st_mtime
        except OSError:
            return {}
        if mtime != _map_mtime:
            try:
                raw = json.loads(_MAP_PATH.read_text(encoding="utf-8"))
                # Normalise keys to upper-case; ignore non-str values.
                _map_cache = {
                    str(k).upper(): str(v).upper()
                    for k, v in raw.items()
                    if isinstance(v, str) and v.strip()
                }
                _map_mtime = mtime
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("RSR: could not read benchmark_map.json: %s", exc)
                return _map_cache
        return _map_cache


def resolve_benchmark(symbol: str) -> Optional[str]:
    """Return the benchmark ticker for ``symbol``, or None if unmapped."""
    if not symbol:
        return None
    return _load_map().get(symbol.upper())


def attach_benchmark(
    df: pd.DataFrame,
    symbol: str,
    interval: str,
    fetch_fn: Callable[..., pd.DataFrame],
    cache: Optional[dict] = None,
) -> pd.DataFrame:
    """Inject a ``Bench_Close`` column aligned to ``df`` on the ``Time`` axis.

    Returns ``df`` unchanged (no ``Bench_Close``) when the symbol is unmapped or
    the benchmark fetch yields nothing — the indicator then degrades to neutral 0.

    Parameters
    ----------
    df       : asset OHLCV with a ``Time`` column (ascending).
    symbol   : the asset ticker (used to look up the benchmark).
    interval : Bybit-style interval, passed through to ``fetch_fn``.
    fetch_fn : data feed, called ``fetch_fn(symbol=<bench>, interval=, limit=)``.
    cache    : optional dict reused across rules/assets to avoid refetching the
               same benchmark series within one run.
    """
    if BENCH_COL in df.columns or df.empty or "Time" not in df.columns:
        return df

    bench = resolve_benchmark(symbol)
    if not bench:
        logger.warning(
            "RSR: no benchmark for %s — add it to benchmark_map.json", symbol)
        return df

    key = ("__bench__", bench, interval)
    bench_df: Optional[pd.DataFrame] = None
    if cache is not None and key in cache:
        bench_df = cache[key]
    else:
        try:
            # Fetch enough history to cover the asset's full range.
            bench_df = fetch_fn(symbol=bench, interval=interval, limit=len(df) + 250)
        except Exception as exc:  # data-feed errors must not break scoring
            logger.warning("RSR: benchmark %s fetch failed: %s", bench, exc)
            bench_df = None
        if cache is not None:
            cache[key] = bench_df

    if bench_df is None or bench_df.empty or "Time" not in bench_df.columns:
        logger.warning("RSR: benchmark %s returned no usable data", bench)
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
