"""
test_positions_view.py
=====================
PR-D / Tier 2 — positions-table data + UI helper logic.

Covers:
  2.5  RiskEngine backfills real per-option Greeks onto option_rows, matching the
       PortfolioGreeks aggregate positions (so the table shows them, not "—").
  2.5  _dte_tint(): red ≤ 7 DTE, amber ≤ 14 DTE, none beyond.
  2.6  _greek_limit_breaches(): Δ absolute cap and Θ floor flag correctly.

The UI helpers are pure module functions, importable headless (no Tk window).

Run with:
    pytest tests/test_positions_view.py -v
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

import app_paths  # noqa: F401  (path bootstrap for the flat import style)
import analytics.risk_engine as risk_engine
from analytics.risk_engine import RiskEngine
from analytics.portfolio_schema import OptionPosition, Portfolio, StockPosition
from ui.tabs.portfolio_risk_tab import (
    _AMBER_BG,
    _RED_BG,
    _dte_tint,
    _greek_limit_breaches,
)


# ── 2.5 — Greeks backfill onto option rows ──────────────────────────────────────

_EXPIRY = date.today() + timedelta(days=90)


def _close_frame(tickers: list[str], n: int = 300) -> pd.DataFrame:
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    rng = np.random.default_rng(11)
    data = {("Close", t): 100.0 + np.cumsum(rng.normal(0.0, 1.0, n)) for t in tickers}
    return pd.DataFrame(data, index=idx, columns=pd.MultiIndex.from_tuples(data.keys()))


def test_option_rows_carry_real_greeks(monkeypatch):
    monkeypatch.setattr(risk_engine.yf, "download", lambda tk, **kw: _close_frame(list(tk)))
    monkeypatch.setattr(RiskEngine, "_fetch_sector", lambda self, t: "Technology")
    monkeypatch.setattr(risk_engine, "_fetch_risk_free_rate", lambda: 0.05)

    pf = Portfolio(
        portfolio_id="t", capital=10_000.0, currency="USD", created_at=date(2025, 1, 1),
        positions=[
            StockPosition(ticker="AAA", position_type="stock", shares=10.0,
                          avg_cost=100.0, entry_date=date(2025, 1, 2)),
            OptionPosition(ticker="AAA", position_type="option", option_type="call",
                           strike=150.0, expiry=_EXPIRY, contracts=2, avg_cost=10.0,
                           entry_date=date(2025, 1, 2)),
        ],
    )
    md = {
        "AAA::stock": {"current_price": 150.0, "market_value": 1500.0},
        "AAA::option": {"last_price": 12.0, "implied_volatility": 0.30},
    }

    eng = RiskEngine()
    report = eng.compute(pf, md, eng.fetch(pf))

    orow = report.option_rows[0]
    assert orow.delta is not None and orow.theta is not None and orow.vega is not None

    pg = report.portfolio_greeks
    assert pg is not None
    g = pg.positions[0]
    assert orow.delta == pytest.approx(g.delta)
    assert orow.gamma == pytest.approx(g.gamma)
    assert orow.theta == pytest.approx(g.theta)
    assert orow.vega == pytest.approx(g.vega)


# ── 2.5 — DTE urgency tint ──────────────────────────────────────────────────────

@pytest.mark.parametrize("dte,expected", [
    (5, _RED_BG),
    (7, _RED_BG),
    (8, _AMBER_BG),
    (14, _AMBER_BG),
    (15, None),
    (200, None),
])
def test_dte_tint(dte, expected):
    assert _dte_tint(dte) == expected


# ── 2.6 — Greek limit breaches ──────────────────────────────────────────────────

def test_no_limits_means_no_breach():
    assert _greek_limit_breaches({}, net_delta=999.0, total_theta=-999.0) == (False, False)


def test_delta_cap_breaches_when_exceeded():
    limits = {"max_abs_net_delta": 50.0}
    assert _greek_limit_breaches(limits, net_delta=80.0, total_theta=0.0)[0] is True
    assert _greek_limit_breaches(limits, net_delta=-80.0, total_theta=0.0)[0] is True
    # Raising the cap above the value clears it.
    assert _greek_limit_breaches({"max_abs_net_delta": 100.0}, 80.0, 0.0)[0] is False


def test_theta_floor_breaches_when_below():
    limits = {"min_total_theta": -100.0}
    # More negative than the floor → breach.
    assert _greek_limit_breaches(limits, net_delta=0.0, total_theta=-150.0)[1] is True
    # Above the floor → ok.
    assert _greek_limit_breaches(limits, net_delta=0.0, total_theta=-50.0)[1] is False
