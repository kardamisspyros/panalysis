"""
test_greeks_aggregation.py
==========================
PR-A / Gate 0 — Unit tests for GreeksEngine portfolio aggregation.

Covers:
  0.1  net_delta must aggregate over the *surviving* (filtered) options using
       each option's own contract count. A skipped option (IV None) in the
       middle must not shift contract counts onto the wrong position.
  0.2  net_gamma must be scaled by contracts·100 on the same basis as net_delta.

These run with no network I/O — a risk-free rate is passed explicitly so
GreeksEngine never calls yfinance.

Run with:
    pytest tests/test_greeks_aggregation.py -v
"""
from __future__ import annotations

from datetime import date, timedelta

from analytics.greeks_engine import GreeksEngine
from analytics.portfolio_schema import OptionPosition


_R = 0.05  # explicit risk-free rate → no yfinance call
_EXPIRY = date.today() + timedelta(days=90)


def _opt(ticker: str, contracts: int, strike: float = 100.0) -> OptionPosition:
    return OptionPosition(
        ticker=ticker,
        position_type="option",
        option_type="call",
        strike=strike,
        expiry=_EXPIRY,
        contracts=contracts,
        avg_cost=1.0,
        entry_date=date.today(),
    )


def _market(iv_map: dict[str, float | None]) -> dict:
    """Build market_data for the given {ticker: iv} map; each ticker also gets
    an underlying stock price so only IV None drives the skip."""
    md: dict = {}
    for ticker, iv in iv_map.items():
        md[f"{ticker}::option"] = {"implied_volatility": iv, "last_price": 1.0}
        md[f"{ticker}::stock"] = {"current_price": 100.0}
    return md


def test_net_delta_aggregates_over_surviving_contracts() -> None:
    """0.1 — middle option (BBB) is skipped via IV None. net_delta must use the
    contract counts of the two SURVIVING options (AAA=1, CCC=3), never a shifted
    pairing (the old enumerate(results)+options[i] bug paired CCC with 5)."""
    options = [_opt("AAA", contracts=1), _opt("BBB", contracts=5), _opt("CCC", contracts=3)]
    market_data = _market({"AAA": 0.30, "BBB": None, "CCC": 0.30})

    report = GreeksEngine().calculate(options, market_data, risk_free_rate=_R)

    # BBB dropped → exactly two survivors, carrying their own contract counts.
    assert len(report.positions) == 2
    assert {og.ticker for og in report.positions} == {"AAA", "CCC"}
    assert {og.ticker: og.contracts for og in report.positions} == {"AAA": 1, "CCC": 3}

    expected = sum(og.delta * og.contracts * 100 for og in report.positions)
    assert report.net_delta == expected

    # The bug would have paired the second survivor (CCC) with options[1]=BBB's
    # 5 contracts. Confirm 3 is used, not 5.
    aaa = next(og for og in report.positions if og.ticker == "AAA")
    ccc = next(og for og in report.positions if og.ticker == "CCC")
    assert report.net_delta == aaa.delta * 1 * 100 + ccc.delta * 3 * 100


def test_net_gamma_scaled_like_delta() -> None:
    """0.2 — net_gamma is scaled by contracts·100, same basis as net_delta."""
    options = [_opt("AAA", contracts=1), _opt("BBB", contracts=5), _opt("CCC", contracts=3)]
    market_data = _market({"AAA": 0.30, "BBB": None, "CCC": 0.30})

    report = GreeksEngine().calculate(options, market_data, risk_free_rate=_R)

    expected_gamma = sum(og.gamma * og.contracts * 100 for og in report.positions)
    assert report.net_gamma == expected_gamma


def test_single_option_unaffected() -> None:
    """Sanity: a single surviving option aggregates against its own contracts."""
    options = [_opt("AAA", contracts=4)]
    market_data = _market({"AAA": 0.30})

    report = GreeksEngine().calculate(options, market_data, risk_free_rate=_R)

    assert len(report.positions) == 1
    og = report.positions[0]
    assert report.net_delta == og.delta * 4 * 100
    assert report.net_gamma == og.gamma * 4 * 100
