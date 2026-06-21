"""volatility_engine.py — HV cone + IV Rank/Percentile producer (plan §3.10).

Re-wires the previously-orphaned Volatility tab. Builds, per option underlying,
the historical-volatility cone (rolling realized vol over several windows) and an
IV Rank / IV Percentile reading of the held option's IV against its 1-year HV
range. The HV series come from the **unified history cache** (RiskEngine.fetch),
so this adds **no** network download.

The module also owns the display constants the UI references
(``HV_WINDOWS``, ``HV_COLORS``, ``IV_RANK_LOW``, ``IV_RANK_HIGH``).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from analytics.iv_engine import load_iv_snapshots, save_iv_snapshot
from analytics.risk_engine import MarketHistoryCache

logger = logging.getLogger("QuantBot.VolatilityEngine")

# HV cone windows (trading days) — recovered from commits 92e7e80 / 16b3d73.
HV_WINDOWS: List[int] = [9, 21, 42, 55, 89, 200]
HV_COLORS: Dict[int, str] = {
    9:   "#1565c0",
    21:  "#28a745",
    42:  "#e67e22",
    55:  "#7b1fa2",
    89:  "#0097a7",
    200: "#c2185b",
}
# IV/HV-rank gauge zone thresholds (percent).
IV_RANK_LOW = 30.0
IV_RANK_HIGH = 70.0

_ANNUALISE = 252
_RANK_WINDOW = 21   # HV window the rank/percentile gauge is based on


@dataclass
class VolMetrics:
    ticker: str
    price: pd.Series
    hv_series: Dict[int, pd.Series]
    current_hv: Dict[int, Optional[float]]
    current_iv: Optional[float]
    hv_rank: Optional[float]
    hv_percentile: Optional[float]
    snapshots: pd.DataFrame


@dataclass
class IVReport:
    tickers: List[str] = field(default_factory=list)
    metrics: List[VolMetrics] = field(default_factory=list)


def _underlying_price(market_data: dict[str, Any], ticker: str) -> Optional[float]:
    for suffix in ("stock", "etf"):
        v = market_data.get(f"{ticker}::{suffix}", {}).get("current_price")
        if v is not None:
            return float(v)
    return None


class VolatilityEngine:

    def compute(
        self,
        underlyings: list[str],
        market_data: dict[str, Any],
        cache: MarketHistoryCache,
    ) -> IVReport:
        """Build the per-underlying HV/IV metrics from cached returns. Pure."""
        metrics: list[VolMetrics] = []
        for ticker in dict.fromkeys(underlyings):
            returns = cache.returns.get(ticker)
            if returns is None or returns.empty:
                logger.warning("VolatilityEngine: no returns for %s — skipped.", ticker)
                continue
            metrics.append(self._build(ticker, returns.dropna(), market_data))
        return IVReport(tickers=[m.ticker for m in metrics], metrics=metrics)

    def _build(
        self, ticker: str, returns: pd.Series, market_data: dict[str, Any]
    ) -> VolMetrics:
        # Rolling annualised realized vol (%) per window → the HV cone.
        hv_series: Dict[int, pd.Series] = {}
        current_hv: Dict[int, Optional[float]] = {}
        for w in HV_WINDOWS:
            s = returns.rolling(w).std() * np.sqrt(_ANNUALISE) * 100.0
            hv_series[w] = s
            valid = s.dropna()
            current_hv[w] = float(valid.iloc[-1]) if not valid.empty else None

        # Reconstruct a price path ending at the live price (cones are visual).
        cum = (1.0 + returns).cumprod()
        spot = _underlying_price(market_data, ticker)
        if spot is not None and not cum.empty and cum.iloc[-1] != 0:
            price = spot * cum / cum.iloc[-1]
        else:
            price = cum

        # Current IV from the held option (decimal → %).
        iv_raw = market_data.get(f"{ticker}::option", {}).get("implied_volatility")
        current_iv = float(iv_raw) * 100.0 if iv_raw is not None else None

        hv_rank, hv_percentile = self._rank_percentile(hv_series[_RANK_WINDOW])

        # Persist today's IV/HV reading and pull the accumulated daily history so
        # Panel 3 (IV Snapshots) can plot the time series. Side-effecting local
        # SQLite I/O via iv_engine — runs on the Refresh worker thread, once per
        # Refresh (compute() is not called on position toggles).
        save_iv_snapshot(ticker, current_iv, current_hv)
        snapshots = load_iv_snapshots(ticker)

        return VolMetrics(
            ticker=ticker,
            price=price,
            hv_series=hv_series,
            current_hv=current_hv,
            current_iv=current_iv,
            hv_rank=hv_rank,
            hv_percentile=hv_percentile,
            snapshots=snapshots,
        )

    def _rank_percentile(
        self, hv: pd.Series
    ) -> tuple[Optional[float], Optional[float]]:
        """IV-rank-style readings of the latest HV against its own 1Y range."""
        s = hv.dropna()
        if len(s) < 2:
            return None, None
        cur = float(s.iloc[-1])
        lo, hi = float(s.min()), float(s.max())
        rank = (cur - lo) / (hi - lo) * 100.0 if hi > lo else None
        percentile = float((s < cur).mean() * 100.0)
        return rank, percentile
