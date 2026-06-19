"""
test_risk_engine_cache.py
=========================
PR-B / Tier 1.3 + 3.7 — unified fetch + pure off-thread recompute, and
market-value weighting shared by RiskEngine and RiskHistoryEngine.

Covers:
  1.3  RiskEngine.fetch() performs exactly ONE yf.download; RiskEngine.compute()
       and RiskHistoryEngine.compute(history=cache) perform ZERO further
       downloads (so a position-filter toggle never hits the network).
  3.7  market_value_weights() sums to 1.0; a single stock reports weight 1.0;
       both engines build the same weighted return series from a shared cache.

All network access is monkeypatched — no live yfinance calls.

Run with:
    pytest tests/test_risk_engine_cache.py -v
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

import analytics.risk_engine as risk_engine
from analytics.risk_engine import RiskEngine, market_value_weights, weighted_portfolio_returns
from analytics.risk_history import RiskHistoryEngine
from analytics.portfolio_schema import Portfolio, StockPosition


_TICKERS = ["AAA", "BBB"]


def _portfolio(tickers: list[str] = _TICKERS) -> Portfolio:
    positions = [
        StockPosition(
            ticker=t,
            position_type="stock",
            shares=10.0,
            avg_cost=100.0,
            entry_date=date(2025, 1, 2),
        )
        for t in tickers
    ]
    return Portfolio(
        portfolio_id="test",
        capital=10_000.0,
        currency="USD",
        created_at=date(2025, 1, 1),
        positions=positions,
    )


def _market_data(tickers: list[str] = _TICKERS) -> dict:
    # Distinct prices so weights are non-trivial.
    prices = {"AAA": 150.0, "BBB": 50.0, "CCC": 200.0}
    md: dict = {}
    for t in tickers:
        px = prices.get(t, 100.0)
        md[f"{t}::stock"] = {"current_price": px, "market_value": px * 10.0}
    return md


def _close_frame(tickers: list[str], n: int = 300) -> pd.DataFrame:
    """A yfinance-style MultiIndex (field, ticker) close frame."""
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    rng = np.random.default_rng(42)
    data = {}
    for t in tickers:
        data[("Close", t)] = 100.0 + np.cumsum(rng.normal(0.0, 1.0, n))
    return pd.DataFrame(data, index=idx, columns=pd.MultiIndex.from_tuples(data.keys()))


@pytest.fixture
def patched_engine(monkeypatch):
    """RiskEngine with all network (download / sector / risk-free) stubbed and
    a yf.download call counter."""
    calls = {"download": 0}

    def fake_download(tickers, **_kw):
        calls["download"] += 1
        return _close_frame(list(tickers))

    monkeypatch.setattr(risk_engine.yf, "download", fake_download)
    monkeypatch.setattr(RiskEngine, "_fetch_sector", lambda self, t: "Technology")
    monkeypatch.setattr(risk_engine, "_fetch_risk_free_rate", lambda: 0.05)
    return RiskEngine(), calls


def test_fetch_downloads_once_compute_is_network_free(patched_engine):
    """1.3 — one download on fetch; zero on subsequent computes (toggles)."""
    eng, calls = patched_engine
    pf = _portfolio()
    md = _market_data()

    cache = eng.fetch(pf)
    assert calls["download"] == 1

    # First render + two simulated position-filter toggles → all pure.
    eng.compute(pf, md, cache)
    eng.compute(pf.model_copy(update={"positions": pf.positions[:1]}), md, cache)
    eng.compute(pf, md, cache)
    assert calls["download"] == 1


def test_history_reuses_cache_without_download(patched_engine):
    """1.3 — RiskHistoryEngine.compute(history=cache) adds no network calls."""
    eng, calls = patched_engine
    pf = _portfolio()
    md = _market_data()

    cache = eng.fetch(pf)
    report = eng.compute(pf, md, cache)
    assert calls["download"] == 1

    hist = RiskHistoryEngine().compute(
        pf, report.total_market_value, md, history=cache
    )
    assert calls["download"] == 1
    assert hist is not None
    assert not hist.port_returns.empty


def test_market_value_weights_sum_to_one():
    """3.7 — weights normalise to 1.0 over stock positions."""
    pf = _portfolio()
    md = _market_data()
    stocks = [p for p in pf.positions if isinstance(p, StockPosition)]

    weights = market_value_weights(stocks, md)
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    # AAA (px 150) should outweigh BBB (px 50): 150/(150+50)=0.75.
    assert weights["AAA"] == pytest.approx(0.75)
    assert weights["BBB"] == pytest.approx(0.25)


def test_single_stock_weight_is_one():
    """3.7 — a one-stock portfolio reports 100% weight for that stock."""
    pf = _portfolio(["AAA"])
    md = _market_data(["AAA"])
    stocks = [p for p in pf.positions if isinstance(p, StockPosition)]

    weights = market_value_weights(stocks, md)
    assert weights == pytest.approx({"AAA": 1.0})


def test_both_engines_build_identical_return_series(patched_engine):
    """3.7 — Metrics and History tabs use the same weighted return series, so
    any metric over the same window agrees. Assert the underlying series match."""
    eng, _calls = patched_engine
    pf = _portfolio()
    md = _market_data()
    stocks = [p for p in pf.positions if isinstance(p, StockPosition)]

    cache = eng.fetch(pf)
    weights = market_value_weights(stocks, md)
    expected = weighted_portfolio_returns(cache.returns, weights)

    report = eng.compute(pf, md, cache)
    hist = RiskHistoryEngine().compute(pf, report.total_market_value, md, history=cache)

    # History aligns to common SPY dates; compare on that intersection.
    assert hist is not None
    aligned = expected.loc[expected.index.intersection(hist.port_returns.index)]
    pd.testing.assert_series_equal(
        hist.port_returns.sort_index(), aligned.sort_index(), check_names=False
    )
