"""
test_risk_contributions.py
=========================
PR-C / Tier 1.2 — per-position contribution to portfolio volatility (MCTR).

Covers:
  * Contributions sum to ~100%.
  * A single-stock portfolio reports 100% for that stock.
  * Adding a negatively-correlated position lowers the dominant name's
    contribution relative to a positively-correlated one (diversification).

Run with:
    pytest tests/test_risk_contributions.py -v
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analytics.risk_engine import RiskEngine


def _series(values: np.ndarray) -> pd.Series:
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=len(values))
    return pd.Series(values, index=idx)


def test_contributions_sum_to_100():
    eng = RiskEngine()
    rng = np.random.default_rng(1)
    returns = {
        "A": _series(rng.normal(0, 0.02, 250)),
        "B": _series(rng.normal(0, 0.01, 250)),
    }
    weights = {"A": 0.6, "B": 0.4}
    contrib = eng._risk_contributions(["A", "B"], returns, weights)
    assert abs(sum(contrib.values()) - 100.0) < 0.5


def test_single_stock_is_100():
    eng = RiskEngine()
    rng = np.random.default_rng(2)
    returns = {"A": _series(rng.normal(0, 0.02, 250))}
    contrib = eng._risk_contributions(["A"], returns, {"A": 1.0})
    assert contrib == {"A": 100.0}


def test_diversifier_has_lower_contribution_than_amplifier():
    """A negatively-correlated position *diversifies*: its risk contribution is
    negative (it removes risk), versus a positive contribution when it amplifies.
    This is the "concentrate vs diversify" signal the metric exists to surface."""
    eng = RiskEngine()
    rng = np.random.default_rng(3)
    base = rng.normal(0, 0.02, 250)          # dominant driver
    noise = rng.normal(0, 0.005, 250)

    returns_pos = {"A": _series(base), "B": _series(0.5 * base + noise)}
    returns_neg = {"A": _series(base), "B": _series(-0.5 * base + noise)}
    weights = {"A": 0.6, "B": 0.4}

    b_pos = eng._risk_contributions(["A", "B"], returns_pos, weights)["B"]
    b_neg = eng._risk_contributions(["A", "B"], returns_neg, weights)["B"]

    assert b_pos > 0          # an amplifier adds risk
    assert b_neg < 0          # a hedge removes risk
    assert b_neg < b_pos
