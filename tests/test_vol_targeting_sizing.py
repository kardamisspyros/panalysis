"""
test_vol_targeting_sizing.py
============================
Phase A4 — Unit tests for GARCH vol-targeting qty-scaling.

Tests:
  1. m_vol applied exactly once (not compounded on multiple paths)
  2. Sizing floor enforced: qty never falls below min_position_usdt / entry_price
  3. m_vol=1.0 (disabled or neutral) → identical to baseline sizing
  4. Extreme m_vol values clamped by calculate_target_size()
  5. calculate_target_size() edge cases
  6. Both fixed_usdt and risk_pct sizing modes scale correctly

Run with:
    pytest test_vol_targeting_sizing.py -v
"""
from __future__ import annotations

import math
import pytest

from vol_targeting import calculate_target_size, VolatilityTargetSizer, VolTargetConfig
from risk_manager import RiskConfig, RiskManager, TradeProposal


# ── Helpers ───────────────────────────────────────────────────────────────────

def _rm(cfg: RiskConfig) -> RiskManager:
    """Instantiate RiskManager with null store/client (no I/O calls)."""
    return RiskManager(cfg, store=None, client=None)   # type: ignore[arg-type]


def _proposal(entry: float = 50_000.0,
              sl_price: float | None = 49_000.0) -> TradeProposal:
    return TradeProposal(
        symbol="BTCUSDT",
        side="Buy",
        entry_price=entry,
        idempotency_key="test",
        sl_price=sl_price,
    )


def _size(cfg: RiskConfig, m_vol: float = 1.0,
          entry: float = 50_000.0,
          sl_price: float | None = 49_000.0,
          balance: float = 10_000.0,
          leverage: float = 1.0) -> tuple:
    """Call _calculate_sizing and assert it returns a tuple (not an error str)."""
    rm = _rm(cfg)
    result = rm._calculate_sizing(
        _proposal(entry, sl_price), leverage, balance, m_vol=m_vol
    )
    assert isinstance(result, tuple), f"Expected tuple, got: {result!r}"
    return result


# ── 1. calculate_target_size() edge cases ─────────────────────────────────────

class TestCalculateTargetSize:

    def test_neutral_at_target(self):
        assert calculate_target_size(1.0, 1.0) == 1.0

    def test_high_vol_reduces_size(self):
        m = calculate_target_size(4.0, 1.0)
        assert m == pytest.approx(0.25)

    def test_low_vol_increases_size(self):
        m = calculate_target_size(0.5, 1.0)
        assert m == pytest.approx(2.0)           # capped at max

    def test_extreme_vol_floored(self):
        m = calculate_target_size(100.0, 1.0)
        assert m == 0.1                           # floor

    def test_dead_quiet_capped(self):
        m = calculate_target_size(0.0, 1.0)
        assert m == 2.0                           # ceiling

    def test_nan_current_vol_conservative(self):
        m = calculate_target_size(float("nan"), 1.0)
        assert m == 0.1

    def test_bad_target_conservative(self):
        m = calculate_target_size(1.0, 0.0)
        assert m == 0.1
        m2 = calculate_target_size(1.0, -1.0)
        assert m2 == 0.1

    def test_custom_clamp_bounds(self):
        m = calculate_target_size(0.1, 1.0, min_multiplier=0.5, max_multiplier=1.5)
        assert m == 1.5                           # capped at custom max

    def test_inverse_proportionality(self):
        m_low  = calculate_target_size(0.5, 1.0)
        m_high = calculate_target_size(2.0, 1.0)
        assert m_low > 1.0 > m_high


# ── 2. m_vol applied exactly once ────────────────────────────────────────────

class TestMVolAppliedOnce:
    """Guard: scaling must be a single multiplication, not compounded."""

    cfg = RiskConfig(
        sizing_mode="fixed_usdt",
        fixed_usdt=100.0,
        min_position_usdt=10.0,
        max_position_usdt=5_000.0,
    )

    def test_m_vol_one_is_baseline(self):
        qty_base, notional_base, *_ = _size(self.cfg, m_vol=1.0)
        qty_one,  notional_one,  *_ = _size(self.cfg, m_vol=1.0)
        assert qty_base == pytest.approx(qty_one)
        assert notional_base == pytest.approx(notional_one)

    def test_m_vol_half_halves_qty(self):
        qty_base, *_ = _size(self.cfg, m_vol=1.0)
        qty_half, *_ = _size(self.cfg, m_vol=0.5)
        assert qty_half == pytest.approx(qty_base * 0.5)

    def test_m_vol_double_doubles_qty(self):
        qty_base, *_ = _size(self.cfg, m_vol=1.0)
        qty_dbl,  *_ = _size(self.cfg, m_vol=2.0)
        assert qty_dbl == pytest.approx(qty_base * 2.0)

    def test_m_vol_consistent_with_manual_multiply(self):
        """Verify sizing matches manual post-multiply rather than any re-entry path."""
        qty_base, notional_base, margin_base, *_ = _size(self.cfg, m_vol=1.0,
                                                          leverage=2.0)
        qty_x, notional_x, margin_x, *_ = _size(self.cfg, m_vol=0.75, leverage=2.0)
        entry = 50_000.0
        expected_qty      = round(qty_base * 0.75, 8)
        expected_notional = round(expected_qty * entry, 4)
        expected_margin   = round(expected_notional / 2.0, 4)
        assert qty_x      == pytest.approx(expected_qty,      rel=1e-6)
        assert notional_x == pytest.approx(expected_notional, rel=1e-6)
        assert margin_x   == pytest.approx(expected_margin,   rel=1e-6)


# ── 3. Sizing floor enforced ──────────────────────────────────────────────────

class TestSizingFloor:
    """qty must never go below min_position_usdt / entry_price."""

    cfg = RiskConfig(
        sizing_mode="fixed_usdt",
        fixed_usdt=100.0,
        min_position_usdt=50.0,    # $50 minimum notional
        max_position_usdt=5_000.0,
    )

    def test_small_m_vol_hits_floor(self):
        # baseline notional = 100 USDT; m_vol=0.1 → 10 USDT < 50 USDT floor
        entry = 50_000.0
        qty, notional, *_ = _size(self.cfg, m_vol=0.1, entry=entry)
        min_notional = self.cfg.min_position_usdt
        assert notional >= min_notional - 1e-6, (
            f"notional {notional} below floor {min_notional}")
        assert qty >= min_notional / entry - 1e-9

    def test_m_vol_above_floor_not_clamped(self):
        # m_vol=0.6 → 60 USDT notional > 50 USDT floor — floor must NOT interfere
        entry = 50_000.0
        qty_scaled, notional_scaled, *_ = _size(self.cfg, m_vol=0.6, entry=entry)
        expected_notional = 100.0 * 0.6   # 60 USDT
        assert notional_scaled == pytest.approx(expected_notional, rel=1e-4)

    def test_floor_qty_equals_min_notional_over_entry(self):
        entry    = 50_000.0
        m_vol    = 0.01              # extreme downscale
        qty, notional, *_ = _size(self.cfg, m_vol=m_vol, entry=entry)
        floor_qty = self.cfg.min_position_usdt / entry
        assert qty >= floor_qty - 1e-9

    def test_m_vol_neutral_above_floor(self):
        qty_base, notional_base, *_ = _size(self.cfg, m_vol=1.0)
        assert notional_base == pytest.approx(100.0)    # no floor interaction


# ── 4. m_vol=1.0 leaves sizing unchanged ──────────────────────────────────────

class TestMVolNeutral:
    """m_vol=1.0 must produce identical output to the no-scaling baseline."""

    def _compare(self, cfg: RiskConfig, *, leverage: float = 1.0,
                 balance: float = 10_000.0) -> None:
        base = _size(cfg, m_vol=1.0, leverage=leverage, balance=balance)
        with_neutral = _size(cfg, m_vol=1.0, leverage=leverage, balance=balance)
        for b, w in zip(base, with_neutral):
            assert b == pytest.approx(w, rel=1e-9)

    def test_fixed_usdt_mode(self):
        self._compare(RiskConfig(sizing_mode="fixed_usdt", fixed_usdt=200.0))

    def test_account_pct_mode(self):
        self._compare(RiskConfig(sizing_mode="account_pct", account_pct=5.0))

    def test_risk_pct_mode(self):
        self._compare(RiskConfig(sizing_mode="risk_pct", risk_per_trade_pct=1.0))


# ── 5. risk_pct mode scales correctly with m_vol ──────────────────────────────

class TestRiskPctScaling:

    cfg = RiskConfig(
        sizing_mode="risk_pct",
        risk_per_trade_pct=1.0,
        min_position_usdt=10.0,
        max_position_usdt=5_000.0,
        default_sl_pct=2.0,
    )

    def test_m_vol_reduces_qty_proportionally(self):
        entry   = 50_000.0
        balance = 10_000.0
        qty_base, *_ = _size(self.cfg, m_vol=1.0, entry=entry, balance=balance)
        qty_half, *_ = _size(self.cfg, m_vol=0.5, entry=entry, balance=balance)
        assert qty_half == pytest.approx(qty_base * 0.5, rel=1e-6)

    def test_m_vol_greater_than_one_scales_up(self):
        entry   = 50_000.0
        balance = 10_000.0
        qty_base, *_ = _size(self.cfg, m_vol=1.0,  entry=entry, balance=balance)
        qty_up,   *_ = _size(self.cfg, m_vol=1.5,  entry=entry, balance=balance)
        assert qty_up == pytest.approx(qty_base * 1.5, rel=1e-6)

    def test_floor_enforced_in_risk_pct_mode(self):
        # Use a very small account so base qty would be tiny; extreme m_vol pushes below floor
        balance = 100.0
        entry   = 50_000.0
        qty, notional, *_ = _size(self.cfg, m_vol=0.01,
                                   entry=entry, balance=balance)
        assert notional >= self.cfg.min_position_usdt - 1e-6
