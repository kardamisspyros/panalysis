from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import List, Optional

import yfinance as yf
from vollib.black_scholes.greeks import analytical

from analytics.portfolio_schema import OptionPosition

logger = logging.getLogger("QuantBot.GreeksEngine")

_RISK_FREE_TICKER = "^IRX"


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
        market_data: dict,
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
            multiplier = pos.contracts * 100

            try:
                d = analytical.delta(flag, underlying_price, pos.strike, t, r, iv)
                g = analytical.gamma(flag, underlying_price, pos.strike, t, r, iv)
                th = analytical.theta(flag, underlying_price, pos.strike, t, r, iv)
                ve = analytical.vega(flag, underlying_price, pos.strike, t, r, iv)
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
                    theta=th * multiplier,
                    vega=ve * multiplier * 0.01,
                    iv=iv,
                )
            )

        net_delta = sum(
            og.delta * options[i].contracts * 100
            for i, og in enumerate(results)
        )
        net_gamma = sum(og.gamma for og in results)
        total_theta = sum(og.theta for og in results)
        net_vega = sum(og.vega for og in results)

        return PortfolioGreeks(
            net_delta=net_delta,
            net_gamma=net_gamma,
            total_theta=total_theta,
            net_vega=net_vega,
            positions=results,
        )
