"""
candle_cache.py
===============
Persistent, incremental OHLCV candle cache backed by SQLite.

Purpose
-------
The index-wide "last entry" search (engine.find_last_entry) needs a deep
history per symbol (hundreds of bars). Re-downloading that for every symbol on
every scan is expensive. This module caches candles on disk so the deep history
is fetched once; subsequent scans only top up the *new* candles since the last
stored bar (plus a small re-fetch overlap so a previously-forming candle is
corrected once it closes).

Design notes
------------
- One SQLite file (candle_cache.db) next to this module. Brand-new file; it
  never touches the protected signals.db / trading_state.db schemas.
- A single connection (check_same_thread=False) is shared across the breadth
  scan's worker threads, guarded by a lock. The lock wraps only the DB
  read/write — the network fetch happens OUTSIDE the lock so symbols still
  download in parallel.
- Timestamps are stored as int64 nanoseconds (pd.Timestamp.value). The 'Time'
  column produced by data_bridge is tz-naive Athens wall time; storing and
  reading it the same way round-trips it exactly.

No tkinter/customtkinter imports. No business logic — pure cache + fetch glue.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from pathlib import Path
from typing import Optional

import pandas as pd

from constants import WARMUP_CANDLES

logger = logging.getLogger("QuantBot.CandleCache")

from app_paths import PROJECT_ROOT
_DB_PATH = PROJECT_ROOT / "candle_cache.db"
_OHLCV = ["Open", "High", "Low", "Close", "Volume"]
_COLS = ["Time", *_OHLCV]

# Re-fetch this many extra bars before the last stored bar on every top-up.
# Covers (a) a previously-forming last candle that has since closed and
# (b) any timezone/boundary off-by-one in the start_date round-trip.
_OVERLAP_BARS = 3


def interval_to_timedelta(interval: str) -> pd.Timedelta:
    """Convert a Bybit-style interval string to a pandas Timedelta.

    Numeric strings are minutes ("15", "60", "240"). "D"/"W"/"M" map to day /
    week / 30-day. Unknown values fall back to one day.
    """
    s = str(interval).upper().strip()
    if s in ("D", "1D"):
        return pd.Timedelta(days=1)
    if s in ("W", "1W"):
        return pd.Timedelta(weeks=1)
    if s in ("M", "1M"):
        return pd.Timedelta(days=30)
    try:
        return pd.Timedelta(minutes=int(s))
    except ValueError:
        return pd.Timedelta(days=1)


class CandleCache:
    """Disk-backed incremental OHLCV cache over a data bridge.

    Parameters
    ----------
    bridge : object
        Anything exposing ``get_prices(symbol, interval, limit, start_date=...)``
        returning a DataFrame with a 'Time' column plus OHLCV (the
        data_bridge.MarketDataBridge contract).
    db_path : Path | str, optional
        Override the SQLite file location (mainly for tests).
    """

    def __init__(self, bridge, db_path: "Path | str" = _DB_PATH) -> None:
        self.bridge = bridge
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, timeout=30.0
        )
        self._init_db()

    # ── Schema ──────────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS candles (
                    symbol   TEXT    NOT NULL,
                    interval TEXT    NOT NULL,
                    ts       INTEGER NOT NULL,
                    open     REAL,
                    high     REAL,
                    low      REAL,
                    close    REAL,
                    volume   REAL,
                    PRIMARY KEY (symbol, interval, ts)
                )
                """
            )
            self._conn.commit()

    # ── Internal DB helpers (caller must NOT hold the lock) ──────────────────

    def _read(self, symbol: str, interval: str) -> pd.DataFrame:
        """Return all cached rows for (symbol, interval), ascending by Time."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT ts, open, high, low, close, volume "
                "FROM candles WHERE symbol=? AND interval=? ORDER BY ts ASC",
                (symbol, interval),
            )
            rows = cur.fetchall()
        if not rows:
            return pd.DataFrame(columns=_COLS)
        df = pd.DataFrame(rows, columns=["ts", "Open", "High", "Low", "Close", "Volume"])
        df["Time"] = pd.to_datetime(df["ts"].astype("int64"), unit="ns")
        return df[_COLS]

    def _write(self, symbol: str, interval: str, df: pd.DataFrame) -> None:
        """Upsert OHLCV rows from *df* (must contain 'Time' + OHLCV columns)."""
        if df is None or df.empty:
            return
        records = []
        for row in df.itertuples(index=False):
            t = getattr(row, "Time")
            try:
                ts = int(pd.Timestamp(t).value)
            except (ValueError, TypeError):
                continue
            records.append((
                symbol, interval, ts,
                float(getattr(row, "Open")),
                float(getattr(row, "High")),
                float(getattr(row, "Low")),
                float(getattr(row, "Close")),
                float(getattr(row, "Volume", 0.0) or 0.0),
            ))
        if not records:
            return
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO candles "
                "(symbol, interval, ts, open, high, low, close, volume) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                records,
            )
            self._conn.commit()

    # ── Public API ───────────────────────────────────────────────────────────

    def get_candles(
        self,
        symbol: str,
        interval: str,
        lookback_bars: int,
        warmup: int = WARMUP_CANDLES,
    ) -> pd.DataFrame:
        """Return >= ``lookback_bars + warmup`` recent candles for the pair.

        On the first call the full window is downloaded and stored. On later
        calls only the candles since the last stored bar (minus a small overlap)
        are fetched and upserted. If the network fetch fails, whatever is
        already cached is returned.

        Returns a DataFrame with columns ``[Time, Open, High, Low, Close,
        Volume]`` sorted ascending by Time, or an empty DataFrame if no data is
        available at all.
        """
        needed = int(lookback_bars) + int(warmup)
        existing = self._read(symbol, interval)

        try:
            if existing.empty or len(existing) < needed:
                # Cold cache or not deep enough — fetch the whole window.
                fetched = self.bridge.get_prices(
                    symbol=symbol, interval=interval, limit=needed
                )
                self._write(symbol, interval, fetched)
            else:
                # Warm cache — fetch only new bars since the last stored one,
                # re-fetching a small overlap so a once-forming bar is fixed.
                last_dt = pd.Timestamp(existing["Time"].iloc[-1])
                start_dt = last_dt - _OVERLAP_BARS * interval_to_timedelta(interval)
                new = self.bridge.get_prices(
                    symbol=symbol, interval=interval, limit=needed,
                    start_date=start_dt.strftime("%Y-%m-%d %H:%M"),
                )
                self._write(symbol, interval, new)
        except Exception as exc:
            logger.warning(
                "CandleCache top-up failed for %s [%s]: %s — using cached data.",
                symbol, interval, exc,
            )

        df = self._read(symbol, interval)
        if df.empty:
            return df
        return df.tail(needed).reset_index(drop=True)

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        try:
            with self._lock:
                self._conn.close()
        except sqlite3.Error:
            pass
