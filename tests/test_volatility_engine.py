"""
test_volatility_engine.py
========================
PR-E / Tier 3.10 — VolatilityEngine feeding the re-wired Volatility tab.

Covers:
  * compute() builds one VolMetrics per option underlying with returns.
  * HV cone series + current HV per window; current IV from the held option.
  * HV rank / percentile within [0, 100]; reconstructed price ends at the live
    price. Tickers without cached returns are skipped (no exception).

Run with:
    pytest tests/test_volatility_engine.py -v
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analytics.risk_engine import MarketHistoryCache
from analytics.volatility_engine import HV_WINDOWS, VolatilityEngine


_SPOT = 150.0


def _returns(n: int = 300, seed: int = 9) -> pd.Series:
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.0, 0.02, n), index=idx)


def _cache(returns_map: dict) -> MarketHistoryCache:
    return MarketHistoryCache(returns=returns_map, sectors={}, risk_free_rate=0.05)


def _md() -> dict:
    return {
        "AAA::stock": {"current_price": _SPOT, "market_value": _SPOT * 100},
        "AAA::option": {"last_price": 12.0, "implied_volatility": 0.35},
    }


def test_compute_builds_metrics_per_underlying():
    cache = _cache({"AAA": _returns(), "SPY": _returns(seed=2)})
    report = VolatilityEngine().compute(["AAA"], _md(), cache)

    assert report.tickers == ["AAA"]
    assert len(report.metrics) == 1
    m = report.metrics[0]

    # HV cone: every window present; the 21d current HV is a positive %.
    assert set(m.hv_series.keys()) == set(HV_WINDOWS)
    assert m.current_hv[21] is not None and m.current_hv[21] > 0

    # Current IV from the held option (0.35 → 35%).
    assert m.current_iv == 35.0

    # Rank / percentile within range.
    assert m.hv_percentile is not None and 0.0 <= m.hv_percentile <= 100.0
    if m.hv_rank is not None:
        assert 0.0 <= m.hv_rank <= 100.0

    # Reconstructed price ends at the live spot.
    assert not m.price.empty
    assert m.price.iloc[-1] == pytest.approx(_SPOT)


def test_ticker_without_returns_is_skipped():
    cache = _cache({"SPY": _returns()})   # no AAA returns
    report = VolatilityEngine().compute(["AAA"], _md(), cache)
    assert report.tickers == []
    assert report.metrics == []
