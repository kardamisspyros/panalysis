from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, cast

import numpy as np
import pandas as pd
import yfinance as yf

from analytics.greeks_engine import GreeksEngine, PortfolioGreeks, _fetch_risk_free_rate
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
    # Per-ticker % contribution to portfolio volatility (MCTR); sums to ~100%.
    risk_contributions: Dict[str, float] = field(default_factory=dict)


@dataclass
class MarketHistoryCache:
    """One-shot snapshot of the network-sourced inputs a Refresh needs.

    Fetched once per Refresh (``RiskEngine.fetch``) and then passed into the
    pure ``RiskEngine.compute`` / ``RiskHistoryEngine.compute`` paths, so a
    position-filter toggle never re-hits the network. ``returns`` covers all
    stock tickers plus SPY; ``sectors`` maps each stock ticker to its sector.
    """
    returns: dict[str, pd.Series]
    sectors: dict[str, Optional[str]]
    risk_free_rate: float


def market_value_weights(
    positions: list[StockPosition],
    market_data: dict[str, Any],
) -> dict[str, float]:
    """Market-value weights over stock positions, normalised to sum to 1.0.

    ``weight_i = (shares_i · current_price_i) / Σ(shares · current_price)``.
    Falls back to a position's cost basis when its live price is missing so the
    position is not silently dropped. Shared by ``RiskEngine`` and
    ``RiskHistoryEngine`` so both build the *same* weighted return series
    (see improvement plan §3.7).
    """
    mv: dict[str, float] = {}
    for pos in positions:
        key = f"{pos.ticker}::{pos.position_type}"
        price = market_data.get(key, {}).get("current_price")
        if price is None:
            price = pos.avg_cost
        mv[pos.ticker] = pos.shares * float(price)
    total = sum(mv.values())
    if not total:
        return {}
    return {t: v / total for t, v in mv.items()}


def weighted_portfolio_returns(
    returns: dict[str, pd.Series],
    weights: dict[str, float],
) -> pd.Series:
    """Daily portfolio return series from per-ticker returns × weights.

    Identical construction in both engines guarantees the Metrics-tab Sharpe
    and the History-tab series agree (plan §3.7 acceptance).
    """
    weighted = [
        returns[t] * w
        for t, w in weights.items()
        if t in returns and not returns[t].empty and w
    ]
    if not weighted:
        return pd.Series(dtype=float)
    return pd.concat(weighted, axis=1).dropna().sum(axis=1)


def _safe_price(mdata: dict[str, Any], key: str, fallback_keys: list[str]) -> Optional[float]:
    for k in [key] + fallback_keys:
        v = mdata.get(k, {}).get("current_price")
        if v is not None:
            return float(v)
    return None


class RiskEngine:

    def __init__(self) -> None:
        self._sector_cache: dict[str, Optional[str]] = {}
        self._greeks_engine = GreeksEngine()

    def fetch(self, portfolio: Portfolio) -> MarketHistoryCache:
        """Network step: download everything the compute step needs, once.

        Returns a :class:`MarketHistoryCache` (1Y returns for all stock tickers
        + SPY, plus per-ticker sectors). Call this on the Refresh worker thread;
        then drive every (re)render through the pure ``compute`` below so that
        position toggles never touch the network (plan §1.3 / §6.2).
        """
        stock_positions = [p for p in portfolio.positions if isinstance(p, StockPosition)]
        stock_tickers = [p.ticker for p in stock_positions]
        # Include option underlyings so their betas (§3.8) and HV cones (§3.10)
        # are available even when the underlying isn't also held as stock.
        option_underlyings = [
            p.ticker for p in portfolio.positions if isinstance(p, OptionPosition)
        ]
        returns_1y = self._fetch_returns(
            stock_tickers + option_underlyings + [_SPY_TICKER], _HISTORY_PERIOD
        )
        sectors = {t: self._fetch_sector(t) for t in dict.fromkeys(stock_tickers)}
        risk_free_rate = _fetch_risk_free_rate()
        return MarketHistoryCache(
            returns=returns_1y, sectors=sectors, risk_free_rate=risk_free_rate
        )

    def calculate(self, portfolio: Portfolio, market_data: dict[str, Any]) -> RiskReport:
        """Backward-compatible one-shot: fetch (network) then compute (pure)."""
        return self.compute(portfolio, market_data, self.fetch(portfolio))

    def compute(
        self,
        portfolio: Portfolio,
        market_data: dict[str, Any],
        cache: MarketHistoryCache,
    ) -> RiskReport:
        """Pure recompute against a pre-fetched cache — no network I/O.

        Safe to call inline on the UI thread for position-filter toggles.
        """
        stock_positions = [p for p in portfolio.positions if isinstance(p, StockPosition)]
        option_positions = [p for p in portfolio.positions if isinstance(p, OptionPosition)]

        stock_tickers = [p.ticker for p in stock_positions]
        returns_1y = cache.returns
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

        weights = market_value_weights(stock_positions, market_data)
        port_returns = weighted_portfolio_returns(returns_1y, weights)
        sharpe = self._sharpe(port_returns)
        sortino = self._sortino(port_returns)
        max_dd = self._max_drawdown(port_returns)
        # Equity VaR (delta-normal, 95% 1-day) on the *stock* notional only. The
        # option book is added separately as delta-adjusted VaR below (after the
        # per-option Greeks are backfilled) so option premium is never scaled by
        # equity volatility. NOTE: this changes the base from total_mv → stock_mv,
        # which also fixes an options-only portfolio reading 0 VaR.
        stock_mv = sum(r.market_value or 0.0 for r in stock_rows)
        port_std = float(port_returns.std()) if len(port_returns) > 1 else 0.0
        var_95_equity = port_std * 1.645 * stock_mv

        sectors = self._sector_weights(stock_positions, stock_rows, cache.sectors)
        corr = self._correlation(stock_tickers, returns_1y)
        contributions = self._risk_contributions(stock_tickers, returns_1y, weights)

        port_greeks = self._greeks_engine.calculate(
            option_positions, market_data, risk_free_rate=cache.risk_free_rate
        )

        # Backfill real per-option Greeks onto the option rows so the positions
        # table can show them instead of "—" (plan §2.5). Join on the full option
        # identity. delta/gamma stay per-share; theta/vega are position-$ scaled.
        greek_by_key = {
            (g.ticker, g.strike, g.expiry, g.option_type): g
            for g in port_greeks.positions
        }
        for orow in option_rows:
            g = greek_by_key.get(
                (orow.ticker, orow.strike, cast(date, orow.expiry), orow.option_type)
            )
            if g is not None:
                orow.delta = g.delta
                orow.gamma = g.gamma
                orow.theta = g.theta
                orow.vega = g.vega

        # Delta-adjusted option VaR, combined by **simple addition** (not RSS):
        # the options sit on the same underlyings that drive the equity book, so
        # their risk is ~perfectly correlated with it. RSS assumes independence
        # and would understate tail risk — the dangerous direction for a risk
        # tool — so we add linearly (conservative, internally consistent with the
        # linear sum already used inside _options_var).
        var_95_options = self._options_var(option_rows, market_data, returns_1y)
        var_95 = var_95_equity + var_95_options

        beta_delta = self._beta_weighted_delta(
            stock_rows, option_rows, market_data, returns_1y, spy_returns
        )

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
            risk_contributions=contributions,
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
        market_data: dict[str, Any],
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
        market_data: dict[str, Any],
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
        sector: Optional[str]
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
        sectors: dict[str, Optional[str]],
    ) -> dict[str, float]:
        total_mv = sum(r.market_value or 0 for r in rows)
        sector_mv: dict[str, float] = {}
        for pos, row in zip(positions, rows):
            sector = sectors.get(pos.ticker) or "Unknown"
            mv = row.market_value or 0.0
            sector_mv[sector] = sector_mv.get(sector, 0.0) + mv
        return {s: (mv / total_mv * 100) for s, mv in sector_mv.items()} if total_mv else {}

    def _beta_weighted_delta(
        self,
        stock_rows: list[StockRiskRow],
        option_rows: list[OptionRiskRow],
        market_data: dict[str, Any],
        returns: dict[str, pd.Series],
        spy_returns: pd.Series,
    ) -> float:
        """Beta-weighted dollar delta vs SPY — stocks **and** options (§3.8).

        ``Σ_stocks β·MV + Σ_options δ·contracts·100·β·S``. A deep-ITM call
        (δ≈1) contributes like holding the equivalent shares of the underlying.
        Units: beta-weighted dollar notional.
        """
        bwd = sum((r.beta or 0.0) * (r.market_value or 0.0) for r in stock_rows)
        for orow in option_rows:
            if orow.delta is None:
                continue
            spot = _safe_price(market_data, f"{orow.ticker}::stock", [f"{orow.ticker}::etf"])
            if spot is None:
                continue
            beta = self._beta(returns.get(orow.ticker, pd.Series(dtype=float)), spy_returns)
            if beta is None:
                continue
            bwd += orow.delta * orow.contracts * 100 * beta * spot
        return float(bwd)

    def _options_var(
        self,
        option_rows: list[OptionRiskRow],
        market_data: dict[str, Any],
        returns: dict[str, pd.Series],
    ) -> float:
        """Delta-normal 95% 1-day VaR contribution of the option book.

        Per option: ``|δ · contracts · 100 · S| · σ_underlying · 1.645`` — the
        dollar delta exposure × the underlying's daily return σ at the 95%
        z-score. Summed (absolute) across options. Reads the already-backfilled
        ``orow.delta`` (no Greeks recompute); rows without a delta, an underlying
        spot, or return history are skipped — the same coverage as the
        beta-weighted-delta path.
        """
        total = 0.0
        for orow in option_rows:
            if orow.delta is None:
                continue
            spot = _safe_price(market_data, f"{orow.ticker}::stock", [f"{orow.ticker}::etf"])
            if spot is None:
                continue
            series = returns.get(orow.ticker, pd.Series(dtype=float))
            if len(series) < 2:
                continue
            sigma = float(series.std())
            dollar_delta = orow.delta * orow.contracts * 100 * spot
            total += abs(dollar_delta) * sigma * 1.645
        return total

    def _risk_contributions(
        self,
        tickers: list[str],
        returns: dict[str, pd.Series],
        weights: dict[str, float],
    ) -> dict[str, float]:
        """Per-ticker % contribution to portfolio volatility (plan §1.2).

        ``MCTR_i = w_i · (Σw)_i / σ_p`` and percent ``= w_i·(Σw)_i / σ_p²``, which
        sums to 100%. ``w`` are the market-value weights (renormalised over the
        tickers that actually have return history). One stock → 100%.
        """
        present = [t for t in tickers if t in returns and not returns[t].empty]
        if not present:
            return {}
        if len(present) == 1:
            return {present[0]: 100.0}

        df = pd.DataFrame({t: returns[t] for t in present}).dropna()
        if df.shape[0] < 2:
            return {present[0]: 100.0}

        cov = df.cov().values
        w = np.array([weights.get(t, 0.0) for t in present], dtype=float)
        w_sum = w.sum()
        if w_sum <= 0:
            return {}
        w = w / w_sum

        sigma_p2 = float(w @ cov @ w)
        if sigma_p2 <= 0:
            return {}

        contrib = (w * (cov @ w)) / sigma_p2 * 100.0
        return {t: float(contrib[i]) for i, t in enumerate(present)}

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


_EXPORT_DIR = Path(__file__).resolve().parents[1] / "exports"

_EXPORT_FIELDS = [
    "timestamp", "VaR_95", "Sharpe", "Sortino", "MaxDrawdown",
    "BetaWtdDelta", "NetDelta", "TotalTheta", "NetVega", "top_risk_contributor",
]


def export_risk_report(report: RiskReport, directory: Optional[Path] = None) -> Path:
    """Write a one-row CSV snapshot of the headline risk metrics; return its path.

    Pure local I/O (no network) — safe to call inline from the UI. The directory
    is created on demand and the filename is timestamped to the second, so
    repeated exports never clobber each other. Greek fields are blank when the
    portfolio holds no options.
    """
    out_dir = directory or _EXPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now()
    path = out_dir / f"risk_report_{ts:%Y%m%d_%H%M%S}.csv"

    pg = report.portfolio_greeks
    top_contributor = ""
    if report.risk_contributions:
        tkr, pct = max(report.risk_contributions.items(), key=lambda kv: kv[1])
        top_contributor = f"{tkr} ({pct:.1f}%)"

    row = {
        "timestamp": ts.isoformat(timespec="seconds"),
        "VaR_95": f"{report.var_95_1day:.2f}",
        "Sharpe": f"{report.sharpe_ratio:.4f}",
        "Sortino": f"{report.sortino_ratio:.4f}",
        "MaxDrawdown": f"{report.max_drawdown:.4f}",
        "BetaWtdDelta": f"{report.beta_weighted_delta:.2f}",
        "NetDelta": f"{pg.net_delta:.4f}" if pg else "",
        "TotalTheta": f"{pg.total_theta:.2f}" if pg else "",
        "NetVega": f"{pg.net_vega:.2f}" if pg else "",
        "top_risk_contributor": top_contributor,
    }
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_EXPORT_FIELDS)
        writer.writeheader()
        writer.writerow(row)
    return path
