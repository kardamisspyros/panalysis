"""
test_beta_weighted_delta.py
==========================
PR-E / Tier 3.8 — beta-weighted delta now includes options.

Acceptance: a portfolio of one deep-ITM call (delta ≈ 1.0, 1 contract ⇒ ~100
share-equivalents) reports a beta-weighted delta close to holding the equivalent
100 shares of the same underlying.

Run with:
    pytest tests/test_beta_weighted_delta.py -v
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

import analytics.risk_engine as risk_engine
from analytics.risk_engine import RiskEngine
from analytics.portfolio_schema import OptionPosition, Portfolio, StockPosition


_SPOT = 150.0
_EXPIRY = date.today() + timedelta(days=90)


def _close_frame(tickers: list[str], n: int = 300) -> pd.DataFrame:
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    rng = np.random.default_rng(5)
    data = {("Close", t): 100.0 + np.cumsum(rng.normal(0.0, 1.0, n)) for t in tickers}
    return pd.DataFrame(data, index=idx, columns=pd.MultiIndex.from_tuples(data.keys()))


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(risk_engine.yf, "download", lambda tk, **kw: _close_frame(list(tk)))
    monkeypatch.setattr(RiskEngine, "_fetch_sector", lambda self, t: "Technology")
    monkeypatch.setattr(risk_engine, "_fetch_risk_free_rate", lambda: 0.05)
    return RiskEngine()


def _md(stock: bool = True, option: bool = True) -> dict:
    md: dict = {"AAA::stock": {"current_price": _SPOT, "market_value": _SPOT * 100}}
    if option:
        md["AAA::option"] = {"last_price": 100.0, "implied_volatility": 0.30}
    return md


def test_deep_itm_call_matches_equivalent_shares(patched):
    eng = patched

    call_pf = Portfolio(
        portfolio_id="c", capital=10_000.0, currency="USD", created_at=date(2025, 1, 1),
        positions=[OptionPosition(
            ticker="AAA", position_type="option", option_type="call",
            strike=50.0, expiry=_EXPIRY, contracts=1, avg_cost=90.0,
            entry_date=date(2025, 1, 2))],
    )
    shares_pf = Portfolio(
        portfolio_id="s", capital=10_000.0, currency="USD", created_at=date(2025, 1, 1),
        positions=[StockPosition(
            ticker="AAA", position_type="stock", shares=100.0,
            avg_cost=100.0, entry_date=date(2025, 1, 2))],
    )

    cache = eng.fetch(call_pf)
    call_bwd = eng.compute(call_pf, _md(), cache).beta_weighted_delta
    shares_bwd = eng.compute(shares_pf, _md(), cache).beta_weighted_delta

    # Deep-ITM call delta ≈ 1, so the two exposures should be within a few %.
    assert call_bwd == pytest.approx(shares_bwd, rel=0.05)
    assert call_bwd != 0.0


def test_options_contribute_to_beta_weighted_delta(patched):
    """Sanity: removing the option zeroes the (option-only portfolio's) BWD path
    is non-trivial — a lone call yields a non-zero beta-weighted delta."""
    eng = patched
    call_pf = Portfolio(
        portfolio_id="c", capital=10_000.0, currency="USD", created_at=date(2025, 1, 1),
        positions=[OptionPosition(
            ticker="AAA", position_type="option", option_type="call",
            strike=50.0, expiry=_EXPIRY, contracts=1, avg_cost=90.0,
            entry_date=date(2025, 1, 2))],
    )
    report = eng.compute(call_pf, _md(), eng.fetch(call_pf))
    assert report.beta_weighted_delta != 0.0
