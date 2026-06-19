from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from analytics.portfolio_schema import Portfolio, StockPosition

logger = logging.getLogger("QuantBot.RiskHistory")

_SPY      = "SPY"
_ANNUALISE = 252
_PERIOD_DAYS = {"1M": 30, "3M": 90, "6M": 180, "1Y": 365}


@dataclass
class RiskHistoryReport:
    """Holds raw 1-year returns for the portfolio and SPY.

    slice_and_compute() is cheap (pure pandas) — no I/O. Call it whenever
    the user changes the period or rolling-window selector.
    """
    port_returns: pd.Series       # daily weighted returns, full ~1Y
    spy_returns:  pd.Series       # daily SPY returns, aligned
    total_market_value: float

    def slice_and_compute(self, period: str, window: int) -> Optional[dict]:
        """Return a dict of named pd.Series for the requested period/window.

        Returns None when there is not enough data (period too short vs window).
        """
        lookback = _PERIOD_DAYS.get(period, 365)
        cutoff   = pd.Timestamp.today(tz=None) - pd.Timedelta(days=lookback)

        p = self.port_returns[self.port_returns.index >= cutoff].dropna()
        s = self.spy_returns [self.spy_returns.index  >= cutoff].dropna()

        idx = p.index.intersection(s.index)
        p, s = p.loc[idx], s.loc[idx]

        min_points = max(window + 5, 10)
        if len(p) < min_points:
            return None

        # ── Equity curves ──────────────────────────────────────────────────────
        equity = (1 + p).cumprod() - 1
        bench  = (1 + s).cumprod() - 1

        # ── Drawdown ───────────────────────────────────────────────────────────
        level = (1 + p).cumprod()
        peak  = level.cummax()
        dd    = (level - peak) / peak

        # ── Rolling metrics ────────────────────────────────────────────────────
        roll_mean   = p.rolling(window).mean()
        roll_std    = p.rolling(window).std()
        ann_mean    = roll_mean * _ANNUALISE
        ann_std     = roll_std  * np.sqrt(_ANNUALISE)

        sharpe  = (ann_mean / ann_std).replace([np.inf, -np.inf], np.nan)

        downside = p.where(p < 0).rolling(window).std() * np.sqrt(_ANNUALISE)
        sortino  = (ann_mean / downside).replace([np.inf, -np.inf], np.nan)

        var_pct = roll_std * 1.645 * 100   # daily VaR as % of portfolio

        beta = (
            p.rolling(window).cov(s) / s.rolling(window).var()
        ).replace([np.inf, -np.inf], np.nan)

        return {
            "equity":    equity,
            "benchmark": bench,
            "drawdown":  dd,
            "sharpe":    sharpe,
            "sortino":   sortino,
            "var_pct":   var_pct,
            "beta":      beta,
        }


class RiskHistoryEngine:

    def compute(
        self,
        portfolio: Portfolio,
        total_market_value: float,
    ) -> Optional[RiskHistoryReport]:
        """Download ~1Y of price history and build the RiskHistoryReport.

        Always fetches 1Y so the cached report can satisfy any period selector
        (1M / 3M / 6M / 1Y) without another network call.
        """
        stock_positions = [p for p in portfolio.positions if isinstance(p, StockPosition)]
        if not stock_positions:
            return None

        today = date.today()
        start = (today - timedelta(days=380)).strftime("%Y-%m-%d")   # 1Y + small buffer

        tickers = list({p.ticker for p in stock_positions}) + [_SPY]

        try:
            raw = yf.download(
                tickers,
                start=start,
                auto_adjust=True,
                progress=False,
                show_errors=False,
            )
        except Exception as exc:
            logger.warning("RiskHistoryEngine: download failed: %s", exc)
            return None

        if raw is None or raw.empty:
            return None

        # yfinance returns MultiIndex columns when multiple tickers are requested.
        try:
            close = raw["Close"]
        except KeyError:
            close = raw

        if isinstance(close, pd.Series):
            close = close.to_frame(name=tickers[0])

        close = close.dropna(how="all")
        returns = close.pct_change().dropna(how="all")

        spy_col = _SPY if _SPY in returns.columns else None
        if spy_col is None:
            logger.warning("RiskHistoryEngine: SPY data missing.")
            return None

        spy_returns  = returns[spy_col].dropna()
        total_cost   = sum(p.shares * p.avg_cost for p in stock_positions) or 1.0

        port_returns = pd.Series(0.0, index=returns.index)
        for pos in stock_positions:
            if pos.ticker not in returns.columns:
                logger.warning("RiskHistoryEngine: no history for %s — skipped.", pos.ticker)
                continue
            weight = (pos.shares * pos.avg_cost) / total_cost
            port_returns += returns[pos.ticker].fillna(0.0) * weight

        port_returns = port_returns.dropna()

        # Align to common trading days
        idx = port_returns.index.intersection(spy_returns.index)
        if len(idx) < 15:
            logger.warning("RiskHistoryEngine: fewer than 15 aligned days — aborting.")
            return None

        return RiskHistoryReport(
            port_returns=port_returns.loc[idx],
            spy_returns =spy_returns .loc[idx],
            total_market_value=total_market_value,
        )
