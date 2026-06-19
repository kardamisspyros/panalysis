from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

from analytics.greeks_engine import GreeksEngine, PortfolioGreeks
from analytics.portfolio_schema import OptionPosition, Portfolio, StockPosition

logger = logging.getLogger("QuantBot.RiskEngine")

_SPY_TICKER = "SPY"
_HISTORY_PERIOD = "1y"
_CORR_PERIOD = "30d"
_ANNUALISE = 252


@dataclass
class StockRiskRow:
    ticker: str
    position_type: str
    shares: float
    avg_cost: float
    current_price: Optional[float]
    market_value: Optional[float]
    weight_pct: float
    unrealized_pnl: Optional[float]
    unrealized_pnl_pct: Optional[float]
    beta: Optional[float]


@dataclass
class OptionRiskRow:
    ticker: str
    option_type: str
    strike: float
    expiry: object
    contracts: int
    avg_cost: float
    current_premium: Optional[float]
    market_value: Optional[float]
    unrealized_pnl: Optional[float]
    unrealized_pnl_pct: Optional[float]
    delta: Optional[float]
    gamma: Optional[float]
    theta: Optional[float]
    vega: Optional[float]
    iv: Optional[float]


@dataclass
class RiskReport:
    total_market_value: float
    total_unrealized_pnl: float
    total_unrealized_pnl_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    var_95_1day: float
    beta_weighted_delta: float
    sector_weights: Dict[str, float]
    correlation_matrix: pd.DataFrame
    stock_rows: List[StockRiskRow] = field(default_factory=list)
    option_rows: List[OptionRiskRow] = field(default_factory=list)
    portfolio_greeks: Optional[PortfolioGreeks] = None


def _safe_price(mdata: dict, key: str, fallback_keys: list[str]) -> Optional[float]:
    for k in [key] + fallback_keys:
        v = mdata.get(k, {}).get("current_price")
        if v is not None:
            return float(v)
    return None


class RiskEngine:

    def __init__(self) -> None:
        self._sector_cache: dict[str, Optional[str]] = {}
        self._greeks_engine = GreeksEngine()

    def calculate(self, portfolio: Portfolio, market_data: dict) -> RiskReport:
        stock_positions = [p for p in portfolio.positions if isinstance(p, StockPosition)]
        option_positions = [p for p in portfolio.positions if isinstance(p, OptionPosition)]

        stock_tickers = [p.ticker for p in stock_positions]
        returns_1y = self._fetch_returns(stock_tickers + [_SPY_TICKER], _HISTORY_PERIOD)
        spy_returns = returns_1y.get(_SPY_TICKER, pd.Series(dtype=float))

        stock_rows = self._build_stock_rows(stock_positions, market_data, spy_returns, returns_1y)
        option_rows = self._build_option_rows(option_positions, market_data)

        total_mv = (
            sum(r.market_value for r in stock_rows if r.market_value is not None)
            + sum(r.market_value for r in option_rows if r.market_value is not None)
        )

        for row in stock_rows:
            row.weight_pct = (row.market_value / total_mv * 100) if (total_mv and row.market_value) else 0.0

        total_pnl = sum(
            (r.unrealized_pnl or 0) for r in stock_rows
        ) + sum(
            (r.unrealized_pnl or 0) for r in option_rows
        )
        total_cost = sum(p.shares * p.avg_cost for p in stock_positions) + sum(
            p.contracts * 100 * p.avg_cost for p in option_positions
        )
        total_pnl_pct = (total_pnl / total_cost * 100) if total_cost else 0.0

        port_returns = self._portfolio_returns(stock_positions, returns_1y, total_mv)
        sharpe = self._sharpe(port_returns)
        sortino = self._sortino(port_returns)
        max_dd = self._max_drawdown(port_returns)
        port_std = float(port_returns.std()) if len(port_returns) > 1 else 0.0
        var_95 = port_std * 1.645 * total_mv

        beta_delta = sum(
            (r.beta or 0.0) * (r.market_value or 0.0) for r in stock_rows
        ) / total_mv if total_mv else 0.0

        sectors = self._sector_weights(stock_positions, stock_rows)
        corr = self._correlation(stock_tickers, returns_1y)

        port_greeks = self._greeks_engine.calculate(option_positions, market_data)

        return RiskReport(
            total_market_value=total_mv,
            total_unrealized_pnl=total_pnl,
            total_unrealized_pnl_pct=total_pnl_pct,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=max_dd,
            var_95_1day=var_95,
            beta_weighted_delta=beta_delta,
            sector_weights=sectors,
            correlation_matrix=corr,
            stock_rows=stock_rows,
            option_rows=option_rows,
            portfolio_greeks=port_greeks,
        )

    def _fetch_returns(self, tickers: list[str], period: str) -> dict[str, pd.Series]:
        unique = list(set(tickers))
        if not unique:
            return {}
        try:
            raw = yf.download(unique, period=period, auto_adjust=True, progress=False)
            if raw.empty:
                return {}
            close = raw["Close"] if "Close" in raw.columns else raw
            if isinstance(close, pd.Series):
                close = close.to_frame(name=unique[0])
            returns = close.pct_change().dropna()
            return {t: returns[t].dropna() for t in unique if t in returns.columns}
        except Exception as exc:
            logger.warning("Return fetch failed: %s", exc)
            return {}

    def _beta(self, ticker_returns: pd.Series, spy_returns: pd.Series) -> Optional[float]:
        if len(ticker_returns) < 10 or len(spy_returns) < 10:
            return None
        common = ticker_returns.align(spy_returns, join="inner")
        t_r, s_r = common
        if len(t_r) < 2:
            return None
        cov = np.cov(t_r, s_r)
        spy_var = cov[1, 1]
        return float(cov[0, 1] / spy_var) if spy_var else None

    def _build_stock_rows(
        self,
        positions: list[StockPosition],
        market_data: dict,
        spy_returns: pd.Series,
        returns_1y: dict[str, pd.Series],
    ) -> list[StockRiskRow]:
        rows = []
        for pos in positions:
            key = f"{pos.ticker}::{pos.position_type}"
            mdata = market_data.get(key, {})
            price = mdata.get("current_price")
            mv = mdata.get("market_value")
            pnl = (float(price) - pos.avg_cost) * pos.shares if price is not None else None
            cost = pos.avg_cost * pos.shares
            pnl_pct = (pnl / cost * 100) if (pnl is not None and cost) else None
            beta = self._beta(returns_1y.get(pos.ticker, pd.Series(dtype=float)), spy_returns)
            rows.append(StockRiskRow(
                ticker=pos.ticker,
                position_type=pos.position_type,
                shares=pos.shares,
                avg_cost=pos.avg_cost,
                current_price=float(price) if price is not None else None,
                market_value=float(mv) if mv is not None else None,
                weight_pct=0.0,
                unrealized_pnl=pnl,
                unrealized_pnl_pct=pnl_pct,
                beta=beta,
            ))
        return rows

    def _build_option_rows(
        self,
        positions: list[OptionPosition],
        market_data: dict,
    ) -> list[OptionRiskRow]:
        rows = []
        for pos in positions:
            key = f"{pos.ticker}::option"
            mdata = market_data.get(key, {})
            curr_prem = mdata.get("last_price")
            mv = float(curr_prem) * pos.contracts * 100 if curr_prem is not None else None
            cost = pos.avg_cost * pos.contracts * 100
            pnl = (float(curr_prem) - pos.avg_cost) * pos.contracts * 100 if curr_prem is not None else None
            pnl_pct = (pnl / cost * 100) if (pnl is not None and cost) else None
            rows.append(OptionRiskRow(
                ticker=pos.ticker,
                option_type=pos.option_type,
                strike=pos.strike,
                expiry=pos.expiry,
                contracts=pos.contracts,
                avg_cost=pos.avg_cost,
                current_premium=float(curr_prem) if curr_prem is not None else None,
                market_value=mv,
                unrealized_pnl=pnl,
                unrealized_pnl_pct=pnl_pct,
                delta=None,
                gamma=None,
                theta=None,
                vega=None,
                iv=mdata.get("implied_volatility"),
            ))
        return rows

    def _portfolio_returns(
        self,
        positions: list[StockPosition],
        returns_1y: dict[str, pd.Series],
        total_mv: float,
    ) -> pd.Series:
        if not positions or not total_mv:
            return pd.Series(dtype=float)
        weighted: list[pd.Series] = []
        for pos in positions:
            r = returns_1y.get(pos.ticker)
            if r is not None and not r.empty:
                weight = (pos.shares * pos.avg_cost) / total_mv
                weighted.append(r * weight)
        if not weighted:
            return pd.Series(dtype=float)
        df = pd.concat(weighted, axis=1).dropna()
        return df.sum(axis=1)

    def _sharpe(self, returns: pd.Series) -> float:
        if len(returns) < 2:
            return 0.0
        mean = returns.mean() * _ANNUALISE
        std = returns.std() * np.sqrt(_ANNUALISE)
        return float(mean / std) if std else 0.0

    def _sortino(self, returns: pd.Series) -> float:
        if len(returns) < 2:
            return 0.0
        mean = returns.mean() * _ANNUALISE
        downside = returns[returns < 0].std() * np.sqrt(_ANNUALISE)
        return float(mean / downside) if downside else 0.0

    def _max_drawdown(self, returns: pd.Series) -> float:
        if returns.empty:
            return 0.0
        equity = (1 + returns).cumprod()
        peak = equity.cummax()
        dd = (equity - peak) / peak
        return float(dd.min())

    def _fetch_sector(self, ticker: str) -> Optional[str]:
        if ticker in self._sector_cache:
            return self._sector_cache[ticker]
        try:
            info = yf.Ticker(ticker).info
            sector = info.get("sector")
        except Exception:
            sector = None
        self._sector_cache[ticker] = sector
        return sector

    def _sector_weights(
        self,
        positions: list[StockPosition],
        rows: list[StockRiskRow],
    ) -> dict[str, float]:
        total_mv = sum(r.market_value or 0 for r in rows)
        sector_mv: dict[str, float] = {}
        for pos, row in zip(positions, rows):
            sector = self._fetch_sector(pos.ticker) or "Unknown"
            mv = row.market_value or 0.0
            sector_mv[sector] = sector_mv.get(sector, 0.0) + mv
        return {s: (mv / total_mv * 100) for s, mv in sector_mv.items()} if total_mv else {}

    def _correlation(
        self,
        tickers: list[str],
        returns_1y: dict[str, pd.Series],
    ) -> pd.DataFrame:
        if len(tickers) < 2:
            if tickers:
                return pd.DataFrame([[1.0]], index=tickers, columns=tickers)
            return pd.DataFrame()
        frames = {t: returns_1y[t] for t in tickers if t in returns_1y}
        if len(frames) < 2:
            return pd.DataFrame()
        df = pd.DataFrame(frames).dropna()
        return df.corr()
