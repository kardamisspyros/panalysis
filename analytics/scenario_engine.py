"""scenario_engine.py — what-if / stress shock repricer (plan §1.1).

Pure compute, **zero network I/O**: operates on an already-computed
``RiskReport`` + the cached ``market_data`` snapshot, so it is safe to run inline
on the UI thread. Stocks move linearly with the underlying shock; options are
repriced through the same Black-Scholes path the Greeks engine uses
(``greeks_engine.black_scholes_price`` / ``position_greeks``) under shocked spot,
IV, rate, and reduced time-to-expiry.

A zero shock (0% / 0pts / 0bps / 0d) reproduces the current P&L and Greeks
exactly — the identity check that guarantees the repricer is wired correctly.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any, List, Optional, cast

from analytics.greeks_engine import black_scholes_price, position_greeks
from analytics.risk_engine import RiskReport

logger = logging.getLogger("QuantBot.ScenarioEngine")


@dataclass
class ScenarioPositionRow:
    label: str
    kind: str            # "stock" | "option"
    current_pnl: float
    shocked_pnl: float
    pnl_change: float


@dataclass
class ScenarioResult:
    # Echo of the applied shock
    underlying_pct: float
    iv_pts: float
    rate_bps: float
    days_forward: int
    # Aggregate P&L
    current_total_pnl: float
    shocked_total_pnl: float
    pnl_change: float
    shocked_pnl_pct: float          # shocked P&L as % of current market value
    # Shocked portfolio Greeks (options-only, matching PortfolioGreeks convention)
    net_delta: float
    net_gamma: float
    total_theta: float
    net_vega: float
    rows: List[ScenarioPositionRow] = field(default_factory=list)


def _underlying_price(market_data: dict[str, Any], ticker: str) -> Optional[float]:
    for suffix in ("stock", "etf"):
        v = market_data.get(f"{ticker}::{suffix}", {}).get("current_price")
        if v is not None:
            return float(v)
    return None


class ScenarioEngine:

    def shock(
        self,
        report: RiskReport,
        market_data: dict[str, Any],
        risk_free_rate: float,
        *,
        underlying_pct: float = 0.0,
        iv_pts: float = 0.0,
        rate_bps: float = 0.0,
        days_forward: int = 0,
    ) -> ScenarioResult:
        """Reprice the portfolio under the given shock.

        Args:
          underlying_pct: fractional move in every underlying (e.g. -0.05 = −5%).
          iv_pts: additive IV shift in **volatility points** (e.g. +10 → +0.10).
          rate_bps: additive risk-free shift in **basis points** (e.g. +25 → +0.0025).
          days_forward: time decay, in calendar days, applied to every option.
        """
        today = date.today()
        rows: list[ScenarioPositionRow] = []

        # ── Stocks: P&L is linear in the underlying move ───────────────────────
        for srow in report.stock_rows:
            current_pnl = srow.unrealized_pnl or 0.0
            price = srow.current_price
            shocked_pnl = (
                current_pnl + srow.shares * price * underlying_pct
                if price is not None
                else current_pnl
            )
            rows.append(ScenarioPositionRow(
                label=f"{srow.ticker} {srow.position_type}",
                kind="stock",
                current_pnl=current_pnl,
                shocked_pnl=shocked_pnl,
                pnl_change=shocked_pnl - current_pnl,
            ))

        # ── Options: BS reprice + shocked Greeks ───────────────────────────────
        net_delta = net_gamma = total_theta = net_vega = 0.0
        r_shocked = risk_free_rate + rate_bps / 10_000.0

        for orow in report.option_rows:
            current_pnl = orow.unrealized_pnl or 0.0
            label = f"{orow.ticker} {orow.option_type} {orow.strike:g}"
            spot = _underlying_price(market_data, orow.ticker)
            iv = orow.iv
            expiry = cast(date, orow.expiry)
            t = (expiry - today).days / 365.0
            flag = "c" if orow.option_type == "call" else "p"

            if spot is None or iv is None or t <= 0:
                # Cannot reprice (missing IV/underlying or expired) → value held flat.
                rows.append(ScenarioPositionRow(
                    label=label, kind="option",
                    current_pnl=current_pnl, shocked_pnl=current_pnl, pnl_change=0.0,
                ))
                continue

            spot_shk = spot * (1.0 + underlying_pct)
            iv_shk = max(iv + iv_pts / 100.0, 1e-6)
            t_shk = max(t - days_forward / 365.0, 1e-6)

            try:
                bs_now = black_scholes_price(flag, spot, orow.strike, t, risk_free_rate, iv)
                bs_shk = black_scholes_price(flag, spot_shk, orow.strike, t_shk, r_shocked, iv_shk)
                d, g, th, ve = position_greeks(
                    flag, spot_shk, orow.strike, t_shk, r_shocked, iv_shk, orow.contracts
                )
            except Exception as exc:
                logger.warning("Scenario reprice failed for %s: %s", orow.ticker, exc)
                rows.append(ScenarioPositionRow(
                    label=label, kind="option",
                    current_pnl=current_pnl, shocked_pnl=current_pnl, pnl_change=0.0,
                ))
                continue

            value_change = (bs_shk - bs_now) * orow.contracts * 100
            shocked_pnl = current_pnl + value_change
            net_delta += d * orow.contracts * 100
            net_gamma += g * orow.contracts * 100
            total_theta += th
            net_vega += ve
            rows.append(ScenarioPositionRow(
                label=label, kind="option",
                current_pnl=current_pnl, shocked_pnl=shocked_pnl, pnl_change=value_change,
            ))

        current_total = report.total_unrealized_pnl
        shocked_total = sum(r.shocked_pnl for r in rows)
        mv = report.total_market_value
        shocked_pct = (shocked_total / mv * 100.0) if mv else 0.0

        return ScenarioResult(
            underlying_pct=underlying_pct,
            iv_pts=iv_pts,
            rate_bps=rate_bps,
            days_forward=days_forward,
            current_total_pnl=current_total,
            shocked_total_pnl=shocked_total,
            pnl_change=shocked_total - current_total,
            shocked_pnl_pct=shocked_pct,
            net_delta=net_delta,
            net_gamma=net_gamma,
            total_theta=total_theta,
            net_vega=net_vega,
            rows=rows,
        )
