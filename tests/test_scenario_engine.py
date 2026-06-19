"""
test_scenario_engine.py
=======================
PR-C / Tier 1.1 — ScenarioEngine what-if repricer.

Covers:
  * Identity: a 0% / 0pts / 0bps / 0d shock reproduces the current total P&L and
    the current portfolio Greeks exactly.
  * Directional: a −5% underlying shock moves a long call's P&L down, with a
    magnitude consistent with (and bounded by) its delta-implied estimate.

Network access (download / sector / risk-free) is monkeypatched.

Run with:
    pytest tests/test_scenario_engine.py -v
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

import analytics.risk_engine as risk_engine
from analytics.risk_engine import RiskEngine
from analytics.scenario_engine import ScenarioEngine
from analytics.portfolio_schema import OptionPosition, Portfolio, StockPosition


_EXPIRY = date.today() + timedelta(days=90)
_SPOT = 150.0
_RFR = 0.05


def _portfolio() -> Portfolio:
    return Portfolio(
        portfolio_id="t", capital=10_000.0, currency="USD", created_at=date(2025, 1, 1),
        positions=[
            StockPosition(ticker="AAA", position_type="stock", shares=10.0,
                          avg_cost=100.0, entry_date=date(2025, 1, 2)),
            OptionPosition(ticker="AAA", position_type="option", option_type="call",
                           strike=150.0, expiry=_EXPIRY, contracts=1, avg_cost=10.0,
                           entry_date=date(2025, 1, 2)),
        ],
    )


def _market_data() -> dict:
    return {
        "AAA::stock": {"current_price": _SPOT, "market_value": _SPOT * 10.0},
        "AAA::option": {"last_price": 12.0, "implied_volatility": 0.30},
    }


def _close_frame(tickers: list[str], n: int = 300) -> pd.DataFrame:
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    rng = np.random.default_rng(7)
    data = {("Close", t): 100.0 + np.cumsum(rng.normal(0.0, 1.0, n)) for t in tickers}
    return pd.DataFrame(data, index=idx, columns=pd.MultiIndex.from_tuples(data.keys()))


@pytest.fixture
def report_and_md(monkeypatch):
    monkeypatch.setattr(risk_engine.yf, "download", lambda tk, **kw: _close_frame(list(tk)))
    monkeypatch.setattr(RiskEngine, "_fetch_sector", lambda self, t: "Technology")
    monkeypatch.setattr(risk_engine, "_fetch_risk_free_rate", lambda: _RFR)
    eng = RiskEngine()
    pf = _portfolio()
    md = _market_data()
    cache = eng.fetch(pf)
    report = eng.compute(pf, md, cache)
    return report, md


def test_zero_shock_is_identity(report_and_md):
    report, md = report_and_md
    res = ScenarioEngine().shock(report, md, _RFR,
                                 underlying_pct=0.0, iv_pts=0.0, rate_bps=0.0, days_forward=0)

    assert res.shocked_total_pnl == pytest.approx(report.total_unrealized_pnl, abs=1e-6)
    assert res.pnl_change == pytest.approx(0.0, abs=1e-6)

    pg = report.portfolio_greeks
    assert pg is not None
    assert res.net_delta == pytest.approx(pg.net_delta, rel=1e-9)
    assert res.net_gamma == pytest.approx(pg.net_gamma, rel=1e-9)
    assert res.total_theta == pytest.approx(pg.total_theta, rel=1e-9)
    assert res.net_vega == pytest.approx(pg.net_vega, rel=1e-9)


def test_negative_underlying_shock_moves_call_pnl_down(report_and_md):
    report, md = report_and_md
    pg = report.portfolio_greeks
    assert pg is not None

    res = ScenarioEngine().shock(report, md, _RFR, underlying_pct=-0.05)

    opt = next(r for r in res.rows if r.kind == "option")
    # Long call + underlying down ⇒ option loses value.
    assert opt.pnl_change < 0

    # Delta-implied linear estimate: net_delta ($ per $1 underlying) × ΔS.
    delta_est = pg.net_delta * (_SPOT * -0.05)
    assert delta_est < 0
    # Positive gamma ⇒ actual loss is smaller than the linear estimate, but the
    # same order of magnitude.
    assert abs(opt.pnl_change) <= abs(delta_est) + 1e-6
    assert abs(opt.pnl_change) >= 0.5 * abs(delta_est)


def test_stock_pnl_scales_linearly(report_and_md):
    report, md = report_and_md
    res = ScenarioEngine().shock(report, md, _RFR, underlying_pct=0.10)
    stock = next(r for r in res.rows if r.kind == "stock")
    # 10 shares × $150 × +10% = +$150 over the current P&L.
    assert stock.pnl_change == pytest.approx(10.0 * _SPOT * 0.10, rel=1e-9)
