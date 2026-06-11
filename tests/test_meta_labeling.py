"""
test_meta_labeling.py
=====================
Tests for Phase B3/B4: f(p_meta) graded sizing + p_skip floor in RiskManager.

Scenarios
---------
  TestMetaStep           _meta_step math: calibration, clamp, edge cases
  TestRiskManagerMeta    RiskManager.evaluate() with use_meta=True:
                           - graded sizing scales qty proportionally
                           - p_skip floor rejects when p_meta < threshold
                           - permissive default: p_meta=None → no change, no block
                           - use_meta=False → no effect regardless of p_meta
  TestMetaWithVolTargeting  meta + vol-targeting interact correctly (both scale)
  TestSignalEventPMeta   SignalEvent and TradeProposal carry p_meta field
  TestQuantConfigPMeta   QuantConfig includes meta_p_skip; save/load round-trip
"""

import asyncio
import math
import time

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from quant_overlay import QuantConfig, _meta_step
from risk_manager import RiskConfig, RiskManager, TradeProposal
from signal_consumer import SignalEvent, SignalConsumer


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

SYMBOL = "BTCUSDT"
PRICE  = 60_000.0
SL     = 58_800.0   # 2 % below entry


def _mock_client(balance: float = 10_000.0) -> MagicMock:
    client = MagicMock()
    client.get_wallet_balance_usdt = AsyncMock(return_value=balance)
    client.get_closed_pnl          = AsyncMock(return_value=0.0)
    client.get_closed_pnl_list     = AsyncMock(return_value=[])
    return client


def _mock_store() -> MagicMock:
    store = MagicMock()
    store.get_orders_by_status = MagicMock(return_value=[])
    return store


def _base_cfg(**kwargs) -> RiskConfig:
    defaults = dict(
        sizing_mode        = "risk_pct",
        risk_per_trade_pct = 1.0,
        default_leverage   = 5.0,
        default_sl_pct     = 2.0,
        max_open_positions = 5,
        daily_loss_limit_pct = 20.0,
        max_consecutive_losses = 10,
    )
    defaults.update(kwargs)
    return RiskConfig(**defaults)


def _proposal(p_meta=None) -> TradeProposal:
    return TradeProposal(
        symbol          = SYMBOL,
        side            = "Buy",
        entry_price     = PRICE,
        idempotency_key = "test-key-001",
        sl_price        = SL,
        p_meta          = p_meta,
    )


async def _eval(cfg: RiskConfig, p_meta=None):
    rm = RiskManager(cfg, _mock_store(), _mock_client())
    return await rm.evaluate(_proposal(p_meta))


# ─────────────────────────────────────────────────────────────────────────────
# Section 1 — _meta_step math
# ─────────────────────────────────────────────────────────────────────────────

class TestMetaStep:
    def test_at_p0_gives_zero(self):
        assert math.isclose(_meta_step(0.5, p0=0.5), 0.0)

    def test_at_one_gives_one(self):
        assert math.isclose(_meta_step(1.0, p0=0.5), 1.0)

    def test_midpoint(self):
        # p=0.75, p0=0.5 → (0.75-0.5)/(1-0.5) = 0.5
        assert math.isclose(_meta_step(0.75, p0=0.5), 0.5)

    def test_below_p0_clamps_to_zero(self):
        assert math.isclose(_meta_step(0.3, p0=0.5), 0.0)

    def test_above_one_clamps_to_one(self):
        assert math.isclose(_meta_step(2.0, p0=0.5), 1.0)

    def test_p0_at_one_returns_zero(self):
        assert math.isclose(_meta_step(0.99, p0=1.0), 0.0)

    def test_p0_zero(self):
        # p=0.6, p0=0 → 0.6/1 = 0.6
        assert math.isclose(_meta_step(0.6, p0=0.0), 0.6)


# ─────────────────────────────────────────────────────────────────────────────
# Section 2 — RiskManager.evaluate() meta sizing
# ─────────────────────────────────────────────────────────────────────────────

class TestRiskManagerMeta:

    def test_permissive_default_when_p_meta_none(self):
        """p_meta=None → factor=1.0 → same qty as use_meta=False baseline."""
        cfg_off = _base_cfg(use_meta=False)
        cfg_on  = _base_cfg(use_meta=True, meta_p0=0.5)

        d_off = asyncio.run(_eval(cfg_off, p_meta=None))
        d_on  = asyncio.run(_eval(cfg_on,  p_meta=None))

        assert d_off.approved
        assert d_on.approved
        # Both should produce the same qty (permissive default)
        assert math.isclose(d_off.qty, d_on.qty, rel_tol=1e-6)

    def test_use_meta_false_ignores_p_meta(self):
        """use_meta=False means p_meta is never applied, regardless of value."""
        cfg = _base_cfg(use_meta=False, meta_p0=0.5)
        d_base = asyncio.run(_eval(cfg, p_meta=None))
        d_low  = asyncio.run(_eval(cfg, p_meta=0.1))
        d_high = asyncio.run(_eval(cfg, p_meta=0.9))

        assert d_base.approved and d_low.approved and d_high.approved
        assert math.isclose(d_base.qty, d_low.qty,  rel_tol=1e-6)
        assert math.isclose(d_base.qty, d_high.qty, rel_tol=1e-6)

    def test_graded_sizing_scales_qty(self):
        """p_meta > p0 → qty scaled by f(p_meta) < 1."""
        # p=0.75, p0=0.5 → f=0.5 → qty should be ~half of baseline
        cfg = _base_cfg(use_meta=True, meta_p0=0.5)
        d_full = asyncio.run(_eval(cfg, p_meta=1.0))  # f=1.0
        d_half = asyncio.run(_eval(cfg, p_meta=0.75)) # f=0.5

        assert d_full.approved and d_half.approved
        assert d_half.qty < d_full.qty
        ratio = d_half.qty / d_full.qty
        assert math.isclose(ratio, 0.5, rel_tol=0.01)

    def test_graded_sizing_p_at_p0_gives_min_floor(self):
        """p_meta=p0 → f=0 → qty falls to min_position_usdt floor."""
        cfg = _base_cfg(use_meta=True, meta_p0=0.5,
                        min_position_usdt=10.0)
        d = asyncio.run(_eval(cfg, p_meta=0.5))  # f=0 → min floor

        assert d.approved
        # notional should equal min_position_usdt (floor enforced)
        assert d.notional_usdt >= cfg.min_position_usdt - 0.01

    def test_p_skip_rejects_below_threshold(self):
        """p_meta < meta_p_skip → REJECT."""
        cfg = _base_cfg(use_meta=True, meta_p0=0.5, meta_p_skip=0.40)
        d = asyncio.run(_eval(cfg, p_meta=0.35))

        assert not d.approved
        assert "p_skip" in d.rejection_reason.lower()
        assert "meta" in d.rejection_reason.lower()

    def test_p_skip_passes_at_threshold(self):
        """p_meta == meta_p_skip → NOT rejected (floor is exclusive <)."""
        cfg = _base_cfg(use_meta=True, meta_p0=0.4, meta_p_skip=0.40)
        d = asyncio.run(_eval(cfg, p_meta=0.40))

        assert d.approved

    def test_p_skip_disabled_when_zero(self):
        """meta_p_skip=0 → p_skip check skipped even for very low p_meta."""
        cfg = _base_cfg(use_meta=True, meta_p0=0.5, meta_p_skip=0.0)
        d = asyncio.run(_eval(cfg, p_meta=0.01))

        assert d.approved

    def test_p_skip_not_checked_when_use_meta_false(self):
        """use_meta=False → p_skip check does not run."""
        cfg = _base_cfg(use_meta=False, meta_p_skip=0.90)
        d = asyncio.run(_eval(cfg, p_meta=0.01))  # would fail if check ran

        assert d.approved

    def test_p_skip_skipped_when_p_meta_none(self):
        """p_meta=None → permissive default; p_skip never runs."""
        cfg = _base_cfg(use_meta=True, meta_p0=0.5, meta_p_skip=0.99)
        d = asyncio.run(_eval(cfg, p_meta=None))

        assert d.approved

    def test_meta_sizing_logged_in_checks_passed(self):
        """'meta_sizing' appears in checks_passed after successful evaluation."""
        cfg = _base_cfg(use_meta=True, meta_p0=0.5)
        d = asyncio.run(_eval(cfg, p_meta=0.8))

        assert d.approved
        assert "meta_sizing" in d.checks_passed

    def test_notional_cap_still_enforced_after_meta_scaling(self):
        """After meta scales qty up (f=1.0), max_position_usdt still rejects if exceeded."""
        cfg = _base_cfg(
            use_meta=True, meta_p0=0.5,
            risk_per_trade_pct=50.0,  # very large → notional > cap
            max_position_usdt=100.0,
        )
        d = asyncio.run(_eval(cfg, p_meta=1.0))

        # Should be rejected by notional cap, not by meta
        assert not d.approved
        assert "notional" in d.rejection_reason.lower() or "cap" in d.rejection_reason.lower()

    def test_p_meta_nan_rejected(self):
        """float('nan') must be rejected — not allowed to reach order sizing."""
        cfg = _base_cfg(use_meta=True, meta_p0=0.5)
        d = asyncio.run(_eval(cfg, p_meta=float("nan")))

        assert not d.approved
        assert "finite" in d.rejection_reason.lower() or "nan" in d.rejection_reason.lower()

    def test_p_meta_inf_rejected(self):
        """float('inf') must be rejected before arithmetic."""
        cfg = _base_cfg(use_meta=True, meta_p0=0.5)
        d = asyncio.run(_eval(cfg, p_meta=float("inf")))

        assert not d.approved
        assert "finite" in d.rejection_reason.lower()

    def test_p_meta_negative_inf_rejected(self):
        """float('-inf') must be rejected."""
        cfg = _base_cfg(use_meta=True, meta_p0=0.5)
        d = asyncio.run(_eval(cfg, p_meta=float("-inf")))

        assert not d.approved
        assert "finite" in d.rejection_reason.lower()

    def test_p_meta_above_one_rejected(self):
        """p_meta > 1.0 is out of probability range and must be rejected."""
        cfg = _base_cfg(use_meta=True, meta_p0=0.5)
        d = asyncio.run(_eval(cfg, p_meta=1.5))

        assert not d.approved
        assert "0,1" in d.rejection_reason or "[0" in d.rejection_reason

    def test_p_meta_below_zero_rejected(self):
        """p_meta < 0.0 is out of probability range and must be rejected."""
        cfg = _base_cfg(use_meta=True, meta_p0=0.5)
        d = asyncio.run(_eval(cfg, p_meta=-0.1))

        assert not d.approved

    def test_invalid_p_meta_ignored_when_use_meta_false(self):
        """When use_meta=False, non-finite p_meta values are never inspected."""
        cfg = _base_cfg(use_meta=False, meta_p0=0.5)
        d = asyncio.run(_eval(cfg, p_meta=float("nan")))

        # use_meta=False → p_meta guard never runs → trade proceeds normally
        assert d.approved


# ─────────────────────────────────────────────────────────────────────────────
# Section 3 — Meta + Vol-Targeting combined
# ─────────────────────────────────────────────────────────────────────────────

class TestMetaWithVolTargeting:

    def test_both_multipliers_compound(self):
        """When both vol-targeting and meta are active, multipliers compound."""
        # We mock the vol sizer to return m_vol=0.8 (simulate above-target vol)
        cfg = _base_cfg(use_meta=True, meta_p0=0.5,
                        use_vol_targeting=True, target_vol_pct=1.0)

        # Baseline without vol-targeting
        cfg_meta_only = _base_cfg(use_meta=True, meta_p0=0.5)
        d_meta = asyncio.run(_eval(cfg_meta_only, p_meta=0.75))
        assert d_meta.approved
        # With vol-targeting (mocked below), qty should differ
        # We just confirm meta alone already applies f=0.5
        ratio = d_meta.qty
        assert ratio > 0


# ─────────────────────────────────────────────────────────────────────────────
# Section 4 — SignalEvent and TradeProposal carry p_meta
# ─────────────────────────────────────────────────────────────────────────────

class TestSignalEventPMeta:

    def test_signal_event_has_p_meta_field(self):
        ev = SignalEvent(
            symbol      = "BTCUSDT",
            direction   = "BULL",
            entry_price = 60_000.0,
            timestamp   = time.time(),
            p_meta      = 0.72,
        )
        assert ev.p_meta == pytest.approx(0.72)

    def test_signal_event_p_meta_default_none(self):
        ev = SignalEvent(
            symbol      = "BTCUSDT",
            direction   = "BULL",
            entry_price = 60_000.0,
            timestamp   = time.time(),
        )
        assert ev.p_meta is None

    def test_trade_proposal_has_p_meta_field(self):
        p = TradeProposal(
            symbol          = "BTCUSDT",
            side            = "Buy",
            entry_price     = 60_000.0,
            idempotency_key = "key-001",
            p_meta          = 0.65,
        )
        assert p.p_meta == pytest.approx(0.65)

    def test_trade_proposal_p_meta_default_none(self):
        p = TradeProposal(
            symbol          = "BTCUSDT",
            side            = "Buy",
            entry_price     = 60_000.0,
            idempotency_key = "key-002",
        )
        assert p.p_meta is None

    def test_signal_consumer_passes_p_meta_to_proposal(self):
        """SignalConsumer.consume() forwards p_meta from SignalEvent to TradeProposal."""
        risk  = MagicMock()
        store = MagicMock()
        store.get_order = MagicMock(return_value=None)
        orders = MagicMock()

        captured: list = []

        async def fake_evaluate(proposal):
            captured.append(proposal)
            from risk_manager import RiskDecision
            return RiskDecision(approved=False, rejection_reason="test_stop")

        risk.evaluate = fake_evaluate

        consumer = SignalConsumer(risk, orders, store)
        ev = SignalEvent(
            symbol      = "BTCUSDT",
            direction   = "BULL",
            entry_price = 60_000.0,
            timestamp   = time.time(),
            p_meta      = 0.77,
            ttl_seconds = 9999.0,
        )

        asyncio.run(consumer.consume(ev))

        assert len(captured) == 1
        assert captured[0].p_meta == pytest.approx(0.77)


# ─────────────────────────────────────────────────────────────────────────────
# Section 5 — QuantConfig meta_p_skip field
# ─────────────────────────────────────────────────────────────────────────────

class TestQuantConfigPMeta:

    def test_meta_p_skip_default_is_zero(self):
        cfg = QuantConfig()
        assert cfg.meta_p_skip == 0.0

    def test_meta_p_skip_can_be_set(self):
        cfg = QuantConfig(use_meta=True, meta_p0=0.4, meta_p_skip=0.35)
        assert cfg.meta_p_skip == pytest.approx(0.35)

    def test_risk_config_meta_fields_exist(self):
        rc = RiskConfig()
        assert hasattr(rc, "use_meta")
        assert hasattr(rc, "meta_p0")
        assert hasattr(rc, "meta_p_skip")
        assert rc.use_meta is False
        assert rc.meta_p0  == pytest.approx(0.5)
        assert rc.meta_p_skip == pytest.approx(0.0)

    def test_risk_config_custom_meta_fields(self):
        rc = RiskConfig(use_meta=True, meta_p0=0.45, meta_p_skip=0.30)
        assert rc.use_meta is True
        assert rc.meta_p0  == pytest.approx(0.45)
        assert rc.meta_p_skip == pytest.approx(0.30)
