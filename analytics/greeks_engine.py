from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any, List, Optional

import yfinance as yf
from vollib.black_scholes import black_scholes
from vollib.black_scholes.greeks import analytical

from analytics.portfolio_schema import OptionPosition

logger = logging.getLogger("QuantBot.GreeksEngine")

_RISK_FREE_TICKER = "^IRX"


def black_scholes_price(flag: str, S: float, K: float, t: float, r: float, sigma: float) -> float:
    """Theoretical Black-Scholes option price (per share). Shared by the Greeks
    path and the scenario repricer so both speak the same BS dialect."""
    return float(black_scholes(flag, S, K, t, r, sigma))


def position_greeks(
    flag: str, S: float, K: float, t: float, r: float, sigma: float, contracts: int
) -> tuple[float, float, float, float]:
    """Per-position Greeks following the project's scaling convention:
    delta/gamma are per-share (unscaled); theta/vega are position-dollar scaled
    (× contracts·100, vega further ×0.01 for a 1-pt IV move). Returned tuple maps
    directly onto ``OptionGreeks(delta, gamma, theta, vega)``.
    """
    d = float(analytical.delta(flag, S, K, t, r, sigma))
    g = float(analytical.gamma(flag, S, K, t, r, sigma))
    th = float(analytical.theta(flag, S, K, t, r, sigma))
    ve = float(analytical.vega(flag, S, K, t, r, sigma))
    mult = contracts * 100
    return d, g, th * mult, ve * mult * 0.01


def _fetch_risk_free_rate() -> float:
    try:
        info = yf.Ticker(_RISK_FREE_TICKER).fast_info
        price = getattr(info, "last_price", None)
        if price is not None:
            return float(price) / 100.0
    except Exception as exc:
        logger.warning("Could not fetch risk-free rate: %s — using 5%%", exc)
    return 0.05


@dataclass
class OptionGreeks:
    ticker: str
    strike: float
    expiry: date
    option_type: str
    delta: float
    gamma: float
    theta: float
    vega: float
    iv: float
    contracts: int


@dataclass
class PortfolioGreeks:
    net_delta: float
    net_gamma: float
    total_theta: float
    net_vega: float
    positions: List[OptionGreeks] = field(default_factory=list)


class GreeksEngine:

    def calculate(
        self,
        options: List[OptionPosition],
        market_data: dict[str, Any],
        risk_free_rate: Optional[float] = None,
    ) -> PortfolioGreeks:
        r = risk_free_rate if risk_free_rate is not None else _fetch_risk_free_rate()
        today = date.today()
        results: List[OptionGreeks] = []

        for pos in options:
            key = f"{pos.ticker}::option"
            mdata = market_data.get(key, {})
            iv = mdata.get("implied_volatility")
            underlying_price = market_data.get(f"{pos.ticker}::stock", {}).get(
                "current_price"
            ) or market_data.get(f"{pos.ticker}::etf", {}).get("current_price")

            if iv is None:
                logger.warning(
                    "IV is None for %s %s strike %.2f — skipping Greeks.",
                    pos.ticker, pos.option_type, pos.strike,
                )
                continue

            if underlying_price is None:
                logger.warning(
                    "No underlying price for %s — skipping Greeks.", pos.ticker
                )
                continue

            t = (pos.expiry - today).days / 365.0
            if t <= 0:
                logger.warning(
                    "Option %s %s expired — skipping.", pos.ticker, pos.expiry
                )
                continue

            flag = "c" if pos.option_type == "call" else "p"

            try:
                d, g, th, ve = position_greeks(
                    flag, underlying_price, pos.strike, t, r, iv, pos.contracts
                )
            except Exception as exc:
                logger.warning("Greeks calculation error for %s: %s", pos.ticker, exc)
                continue

            results.append(
                OptionGreeks(
                    ticker=pos.ticker,
                    strike=pos.strike,
                    expiry=pos.expiry,
                    option_type=pos.option_type,
                    delta=d,
                    gamma=g,
                    theta=th,
                    vega=ve,
                    iv=iv,
                    contracts=pos.contracts,
                )
            )

        # Aggregation convention: delta/gamma are stored per-share on each
        # OptionGreeks, so they are scaled here by contracts·100 to become
        # position-share-equivalent. theta/vega are already position-dollar
        # scaled at construction (× contracts·100), so they sum directly.
        # All four aggregates iterate `results` (the filtered list) so a skipped
        # option can never desync a contract count against another position.
        net_delta = sum(og.delta * og.contracts * 100 for og in results)
        net_gamma = sum(og.gamma * og.contracts * 100 for og in results)
        total_theta = sum(og.theta for og in results)
        net_vega = sum(og.vega for og in results)

        return PortfolioGreeks(
            net_delta=net_delta,
            net_gamma=net_gamma,
            total_theta=total_theta,
            net_vega=net_vega,
            positions=results,
        )
