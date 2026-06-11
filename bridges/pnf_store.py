"""
pnf_store.py
============
Persistent store for P&F chart analyses, keyed by Asset → Timeframe.

Each saved analysis captures the full chart configuration (box method/value,
reversal, source, indicator, candles, viewport, log, split, pattern toggles)
plus the user's drawings (trendlines + horizontal counts) and view position.
Drawing/view X-coordinates are anchored to TIMESTAMPS (not column indices) by
the caller so they survive later data shifts; this module is pure JSON I/O and
does not interpret the payload.

Storage: a single ``pnf_analyses.json`` next to this module. Brand-new file;
it never touches the protected signals.db / trading_state.db schemas. Writes are
atomic (temp file + os.replace) so a half-written file is never read back.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger("QuantBot.PnFStore")

from app_paths import PROJECT_ROOT
_PATH = PROJECT_ROOT / "pnf_analyses.json"


def _load_all() -> dict:
    """Return the whole store as a dict, or {} if missing / unreadable."""
    try:
        with open(_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    except OSError as exc:
        logger.warning("PnFStore read error: %s", exc)
        return {}


def _write_all(data: dict) -> None:
    """Atomically persist the whole store."""
    tmp = str(_PATH) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, str(_PATH))


def list_timeframes(symbol: str) -> list[tuple[str, str]]:
    """Return ``[(timeframe, saved_at)]`` for *symbol*, sorted by timeframe.

    Empty list when the symbol has no saved analyses.
    """
    sym = (symbol or "").strip().upper()
    entries = _load_all().get(sym, {})
    out = [(tf, val.get("saved_at", "")) for tf, val in entries.items()]
    return sorted(out, key=lambda t: t[0])


def get_analysis(symbol: str, timeframe: str) -> "dict | None":
    """Return the saved payload for ``(symbol, timeframe)`` or None."""
    sym = (symbol or "").strip().upper()
    return _load_all().get(sym, {}).get(str(timeframe))


def save_analysis(symbol: str, timeframe: str, payload: dict) -> None:
    """Insert or overwrite the analysis for ``(symbol, timeframe)``."""
    sym = (symbol or "").strip().upper()
    data = _load_all()
    data.setdefault(sym, {})[str(timeframe)] = payload
    _write_all(data)


def delete_analysis(symbol: str, timeframe: str) -> None:
    """Remove the analysis for ``(symbol, timeframe)`` (no-op if absent)."""
    sym = (symbol or "").strip().upper()
    data = _load_all()
    bucket = data.get(sym)
    if bucket and str(timeframe) in bucket:
        del bucket[str(timeframe)]
        if not bucket:
            del data[sym]
        _write_all(data)
