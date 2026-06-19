from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from analytics.portfolio_schema import OptionPosition, Portfolio, StockPosition

logger = logging.getLogger("QuantBot.IVEngine")

HV_WINDOWS   = [9, 21, 42, 55, 89, 200]
IV_RANK_LOW  = 30
IV_RANK_HIGH = 70
_ANNUALISE   = 252

# HV cone colors — gradient from light to dark blue
HV_COLORS = {
    9:   "#90caf9",   # lightest
    21:  "#64b5f6",
    42:  "#1e88e5",
    55:  "#1976d2",
    89:  "#1565c0",
    200: "#0d47a1",   # darkest
}

_DB_PATH = Path(__file__).parent.parent / "portfolios" / "iv_history.db"


# ── SQLite helpers ─────────────────────────────────────────────────────────────

def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS iv_snapshots (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker        TEXT    NOT NULL,
            snapshot_date TEXT    NOT NULL,
            current_iv    REAL,
            hv9           REAL,
            hv21          REAL,
            hv42          REAL,
            hv55          REAL,
            hv89          REAL,
            hv200         REAL,
            UNIQUE(ticker, snapshot_date)
        )
    """)
    # Migrate existing DBs that predate hv55
    try:
        conn.execute("ALTER TABLE iv_snapshots ADD COLUMN hv55 REAL")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    return conn


def save_iv_snapshot(
    ticker: str,
    current_iv: Optional[float],
    hv_values: dict[int, Optional[float]],
) -> None:
    try:
        with _get_conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO iv_snapshots
                    (ticker, snapshot_date, current_iv, hv9, hv21, hv42, hv55, hv89, hv200)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticker,
                    date.today().isoformat(),
                    current_iv,
                    hv_values.get(9),
                    hv_values.get(21),
                    hv_values.get(42),
                    hv_values.get(55),
                    hv_values.get(89),
                    hv_values.get(200),
                ),
            )
    except Exception as exc:
        logger.warning("IV snapshot save failed for %s: %s", ticker, exc)


def load_iv_snapshots(ticker: str) -> pd.DataFrame:
    try:
        with _get_conn() as conn:
            df = pd.read_sql_query(
                "SELECT * FROM iv_snapshots WHERE ticker = ? ORDER BY snapshot_date",
                conn,
                params=(ticker,),
            )
        if df.empty:
            return df
        df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
        return df.set_index("snapshot_date")
    except Exception as exc:
        logger.warning("IV snapshot load failed for %s: %s", ticker, exc)
        return pd.DataFrame()


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class HVMetrics:
    """Per-ticker HV computation results."""
    ticker:        str
    price:         pd.Series               # close prices, trimmed to period
    hv_series:     dict[int, pd.Series]    # rolling annualised HV per window
    current_hv:    dict[int, Optional[float]]
    hv_rank:       Optional[float]         # 0-100 based on HV21
    hv_percentile: Optional[float]         # 0-100 based on HV21
    current_iv:    Optional[float]         # from options chain (None if no option)
    snapshots:     pd.DataFrame            # historical snapshots from DB


@dataclass
class IVReport:
    """One IVReport per stock ticker in the portfolio."""
    metrics:   list[HVMetrics] = field(default_factory=list)
    tickers:   list[str]       = field(default_factory=list)


# ── Engine ─────────────────────────────────────────────────────────────────────

class IVEngine:

    def compute(
        self,
        portfolio: Portfolio,
        market_data: dict,
        period: str = "1Y",
    ) -> IVReport:
        period_days = {"1M": 30, "3M": 90, "6M": 180, "1Y": 365}.get(period, 365)
        start = (date.today() - timedelta(days=period_days + max(HV_WINDOWS) + 10)).strftime("%Y-%m-%d")

        stock_tickers = list({
            p.ticker for p in portfolio.positions
            if isinstance(p, StockPosition)
        })
        if not stock_tickers:
            return IVReport()

        # Download price history for all stock tickers at once
        try:
            raw = yf.download(
                stock_tickers,
                start=start,
                auto_adjust=True,
                progress=False,
                show_errors=False,
            )
            if raw is None or raw.empty:
                return IVReport()
            close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
            if isinstance(close, pd.Series):
                close = close.to_frame(name=stock_tickers[0])
            close = close.dropna(how="all")
        except Exception as exc:
            logger.warning("IVEngine: download failed: %s", exc)
            return IVReport()

        # Trim to requested period
        cutoff = pd.Timestamp.today(tz=None) - pd.Timedelta(days=period_days)
        price_trimmed = close[close.index >= cutoff]

        metrics_list: list[HVMetrics] = []

        for ticker in stock_tickers:
            if ticker not in close.columns:
                continue

            price_full    = close[ticker].dropna()
            price_period  = price_trimmed[ticker].dropna() if ticker in price_trimmed.columns else price_full

            daily_returns = price_full.pct_change().dropna()

            # Rolling HV (annualised %)
            hv_series: dict[int, pd.Series] = {}
            current_hv: dict[int, Optional[float]] = {}
            for w in HV_WINDOWS:
                if len(daily_returns) >= w:
                    series = daily_returns.rolling(w).std() * np.sqrt(_ANNUALISE) * 100
                    # Trim to period for display
                    hv_series[w] = series[series.index >= cutoff].dropna()
                    current_hv[w] = float(series.dropna().iloc[-1]) if not series.dropna().empty else None
                else:
                    hv_series[w]  = pd.Series(dtype=float)
                    current_hv[w] = None

            # HV Rank and Percentile — use HV21 as the reference
            hv_rank: Optional[float] = None
            hv_percentile: Optional[float] = None
            ref_window = 21
            if len(daily_returns) >= ref_window:
                hv21_full = daily_returns.rolling(ref_window).std() * np.sqrt(_ANNUALISE) * 100
                hv21_full = hv21_full.dropna()
                cur = current_hv.get(ref_window)
                if cur is not None and len(hv21_full) >= 2:
                    mn, mx = float(hv21_full.min()), float(hv21_full.max())
                    if mx > mn:
                        hv_rank = (cur - mn) / (mx - mn) * 100
                    hv_percentile = float((hv21_full < cur).mean() * 100)

            # Current IV from market_data (options on this ticker)
            current_iv: Optional[float] = None
            opt_key = f"{ticker}::option"
            if opt_key in market_data:
                current_iv = market_data[opt_key].get("implied_volatility")
                if current_iv is not None:
                    current_iv = float(current_iv) * 100  # convert to %

            # Save today's snapshot
            save_iv_snapshot(ticker, current_iv, current_hv)

            # Load historical snapshots
            snapshots = load_iv_snapshots(ticker)

            metrics_list.append(HVMetrics(
                ticker=ticker,
                price=price_period,
                hv_series=hv_series,
                current_hv=current_hv,
                hv_rank=hv_rank,
                hv_percentile=hv_percentile,
                current_iv=current_iv,
                snapshots=snapshots,
            ))

        return IVReport(
            metrics=metrics_list,
            tickers=[m.ticker for m in metrics_list],
        )
