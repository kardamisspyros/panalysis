"""
Phase B — Closed-Loop TDD: Event Bus + Engine Events
Write first, run to confirm RED (ImportError), then implement.
"""
from __future__ import annotations

import threading
import pytest

# These imports will fail (RED) until engine_events.py and event_bus.py exist.
from event_bus import EventBus
from engine_events import (
    RuleSnapshot,
    GateRuleSnapshot,
    MtfBehaviorRuleSnapshot,
    EngineState,
    WaterfallProgressEvent,
    WaterfallErrorEvent,
    WaterfallResultEvent,
)


# ─── EventBus: drain_once ────────────────────────────────────────────────────

class TestEventBusDrain:
    def test_subscribe_and_drain_once_calls_handler(self):
        bus = EventBus()
        received = []
        bus.subscribe(WaterfallProgressEvent, lambda e: received.append(e.message))
        bus.publish(WaterfallProgressEvent(message="hello"))
        bus._drain_once()
        assert received == ["hello"]

    def test_handler_receives_correct_event_object(self):
        bus = EventBus()
        captured = []
        bus.subscribe(WaterfallProgressEvent, lambda e: captured.append(e))
        ev = WaterfallProgressEvent(message="x")
        bus.publish(ev)
        bus._drain_once()
        assert captured[0] is ev

    def test_drain_once_processes_entire_queue(self):
        bus = EventBus()
        received = []
        bus.subscribe(WaterfallProgressEvent, lambda e: received.append(e.message))
        bus.publish(WaterfallProgressEvent(message="a"))
        bus.publish(WaterfallProgressEvent(message="b"))
        bus.publish(WaterfallProgressEvent(message="c"))
        bus._drain_once()
        assert received == ["a", "b", "c"]

    def test_drain_once_without_root_does_not_raise(self):
        bus = EventBus()
        bus.publish(WaterfallProgressEvent(message="x"))
        bus._drain_once()  # no root; must not raise

    def test_empty_queue_drain_is_a_no_op(self):
        bus = EventBus()
        bus._drain_once()  # must not raise


# ─── EventBus: adaptive poll ─────────────────────────────────────────────────

class _FakeRoot:
    """Records root.after() intervals without actually rescheduling."""

    def __init__(self):
        self.intervals = []

    def after(self, ms, _cb):
        self.intervals.append(ms)
        return len(self.intervals)

    def after_cancel(self, _id):
        pass


class TestEventBusAdaptivePoll:
    def test_drain_once_returns_processed_count(self):
        bus = EventBus()
        bus.subscribe(WaterfallProgressEvent, lambda e: None)
        bus.publish(WaterfallProgressEvent(message="a"))
        bus.publish(WaterfallProgressEvent(message="b"))
        assert bus._drain_once() == 2
        assert bus._drain_once() == 0   # queue now empty

    def test_idle_backs_off_toward_ceiling(self):
        bus = EventBus(poll_interval_ms=50, max_poll_interval_ms=250, idle_backoff=2.0)
        bus._root = _FakeRoot()
        bus._drain()   # idle → 50*2 = 100
        assert bus._poll_interval_ms == 100
        bus._drain()   # idle → 200
        assert bus._poll_interval_ms == 200
        bus._drain()   # idle → min(400, 250) = 250 ceiling
        assert bus._poll_interval_ms == 250
        bus._drain()   # stays at ceiling
        assert bus._poll_interval_ms == 250

    def test_activity_snaps_interval_back_to_floor(self):
        bus = EventBus(poll_interval_ms=50, max_poll_interval_ms=250, idle_backoff=2.0)
        bus._root = _FakeRoot()
        bus._drain(); bus._drain()          # back off to 200
        assert bus._poll_interval_ms == 200
        bus.subscribe(WaterfallProgressEvent, lambda e: None)
        bus.publish(WaterfallProgressEvent(message="x"))
        bus._drain()                         # work done → reset to floor
        assert bus._poll_interval_ms == 50


# ─── EventBus: pub/sub ───────────────────────────────────────────────────────

class TestEventBusPubSub:
    def test_multiple_subscribers_all_called_in_order(self):
        bus = EventBus()
        results = []
        bus.subscribe(WaterfallProgressEvent, lambda e: results.append(1))
        bus.subscribe(WaterfallProgressEvent, lambda e: results.append(2))
        bus.subscribe(WaterfallProgressEvent, lambda e: results.append(3))
        bus.publish(WaterfallProgressEvent(message="x"))
        bus._drain_once()
        assert results == [1, 2, 3]

    def test_handler_for_wrong_event_type_not_called(self):
        bus = EventBus()
        received = []
        bus.subscribe(WaterfallErrorEvent, lambda e: received.append(e))
        bus.publish(WaterfallProgressEvent(message="wrong type"))
        bus._drain_once()
        assert received == []

    def test_unsubscribe_prevents_handler_call(self):
        bus = EventBus()
        received = []
        handler = lambda e: received.append(e.message)
        bus.subscribe(WaterfallProgressEvent, handler)
        bus.unsubscribe(WaterfallProgressEvent, handler)
        bus.publish(WaterfallProgressEvent(message="x"))
        bus._drain_once()
        assert received == []

    def test_subscribe_same_handler_twice_calls_twice(self):
        bus = EventBus()
        count = []
        handler = lambda e: count.append(1)
        bus.subscribe(WaterfallProgressEvent, handler)
        bus.subscribe(WaterfallProgressEvent, handler)
        bus.publish(WaterfallProgressEvent(message="x"))
        bus._drain_once()
        assert len(count) == 2

    def test_two_different_event_types_dispatched_independently(self):
        bus = EventBus()
        progress_received = []
        error_received = []
        bus.subscribe(WaterfallProgressEvent, lambda e: progress_received.append(e))
        bus.subscribe(WaterfallErrorEvent, lambda e: error_received.append(e))
        bus.publish(WaterfallProgressEvent(message="progress"))
        bus.publish(WaterfallErrorEvent(message="error"))
        bus._drain_once()
        assert len(progress_received) == 1
        assert len(error_received) == 1

    def test_no_subscribers_publish_and_drain_does_not_raise(self):
        bus = EventBus()
        bus.publish(WaterfallProgressEvent(message="nobody listening"))
        bus._drain_once()  # must not raise


# ─── EventBus: error isolation ───────────────────────────────────────────────

class TestEventBusErrorIsolation:
    def test_crashing_handler_does_not_stop_subsequent_handlers(self):
        bus = EventBus()
        results = []

        def _bad(e):
            raise ValueError("intentional crash")

        bus.subscribe(WaterfallProgressEvent, _bad)
        bus.subscribe(WaterfallProgressEvent, lambda e: results.append("ok"))
        bus.publish(WaterfallProgressEvent(message="x"))
        bus._drain_once()
        assert "ok" in results

    def test_crashing_handler_does_not_propagate_exception(self):
        bus = EventBus()

        def _bad(e):
            raise RuntimeError("boom")

        bus.subscribe(WaterfallProgressEvent, _bad)
        bus.publish(WaterfallProgressEvent(message="x"))
        bus._drain_once()  # must not raise


# ─── EventBus: thread safety ─────────────────────────────────────────────────

class TestEventBusThreadSafety:
    def test_publish_from_concurrent_threads_all_delivered(self):
        bus = EventBus()
        received = []
        bus.subscribe(WaterfallProgressEvent, lambda e: received.append(1))

        def publish_batch():
            for _ in range(100):
                bus.publish(WaterfallProgressEvent(message="t"))

        threads = [threading.Thread(target=publish_batch) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        bus._drain_once()  # drains all 500 in one call
        assert len(received) == 500

    def test_unsubscribe_nonexistent_handler_does_not_raise(self):
        bus = EventBus()
        handler = lambda e: None
        bus.unsubscribe(WaterfallProgressEvent, handler)  # never subscribed


# ─── RuleSnapshot ────────────────────────────────────────────────────────────

class TestRuleSnapshot:
    def test_frozen_prevents_mutation(self):
        r = RuleSnapshot(
            active=1, tf="15", ind="RSI", params="14",
            op=">", val="50", logic="AND",
        )
        with pytest.raises(Exception):
            r.active = 0  # type: ignore[misc]

    def test_required_fields_accessible(self):
        r = RuleSnapshot(
            active=1, tf="15", ind="RSI", params="14",
            op=">", val="50", logic="AND",
        )
        assert r.active == 1
        assert r.tf == "15"
        assert r.ind == "RSI"
        assert r.params == "14"
        assert r.op == ">"
        assert r.val == "50"
        assert r.logic == "AND"

    def test_defaults_applied_correctly(self):
        r = RuleSnapshot(
            active=1, tf="15", ind="RSI", params="14",
            op=">", val="50", logic="AND",
        )
        assert r.locked == 0
        assert r.sync == 0
        assert r.live == 0
        assert r.scope == "BOTH"

    def test_rule_tf_defaults_to_tf(self):
        r = RuleSnapshot(
            active=1, tf="60", ind="SMA_Direction", params="20",
            op=">", val="0", logic="AND",
        )
        assert r.rule_tf == "60"

    def test_rule_tf_explicit_override(self):
        r = RuleSnapshot(
            active=1, tf="15", rule_tf="60", ind="RSI", params="14",
            op=">", val="50", logic="AND",
        )
        assert r.rule_tf == "60"
        assert r.tf == "15"


# ─── GateRuleSnapshot ────────────────────────────────────────────────────────

class TestGateRuleSnapshot:
    def test_frozen_prevents_mutation(self):
        r = GateRuleSnapshot(
            active=1, tf="15", ind="RSI", params="14",
            op=">", val="50", logic="AND",
        )
        with pytest.raises(Exception):
            r.active = 0  # type: ignore[misc]

    def test_defaults_applied_correctly(self):
        r = GateRuleSnapshot(
            active=1, tf="15", ind="RSI", params="14",
            op=">", val="50", logic="AND",
        )
        assert r.gate_tf == "5"
        assert r.direction == "BOTH"


# ─── MtfBehaviorRuleSnapshot ─────────────────────────────────────────────────

class TestMtfBehaviorRuleSnapshot:
    def test_frozen_prevents_mutation(self):
        r = MtfBehaviorRuleSnapshot(
            active=1, tf="15", direction="BULL",
            logic="AND", threshold="40", min_crosses="2", lookback="50",
        )
        with pytest.raises(Exception):
            r.active = 0  # type: ignore[misc]

    def test_fields_accessible(self):
        r = MtfBehaviorRuleSnapshot(
            active=1, tf="15", direction="BEAR",
            logic="OR", threshold="30.0", min_crosses="3", lookback="100",
        )
        assert r.direction == "BEAR"
        assert float(r.threshold) == 30.0
        assert int(r.min_crosses) == 3


# ─── EngineState ─────────────────────────────────────────────────────────────

class TestEngineState:
    def test_empty_factory_method(self):
        s = EngineState.empty()
        assert len(s.asset_states) == 0
        assert len(s.bull_can_fire) == 0
        assert len(s.bear_can_fire) == 0
        assert len(s.prev_mtf_sentiment) == 0

    def test_evolve_returns_new_instance(self):
        s1 = EngineState.empty()
        s2 = s1.evolve(asset_states={("BTC", "15"): "IN_BULL"})
        assert s1 is not s2

    def test_evolve_does_not_mutate_original(self):
        s1 = EngineState.empty()
        s2 = s1.evolve(asset_states={("BTC", "15"): "IN_BULL"})
        assert len(s1.asset_states) == 0
        assert len(s2.asset_states) == 1

    def test_internal_dicts_are_immutable_proxy(self):
        from types import MappingProxyType
        s = EngineState.empty()
        assert isinstance(s.asset_states, MappingProxyType)
        assert isinstance(s.bull_can_fire, MappingProxyType)
        assert isinstance(s.bear_can_fire, MappingProxyType)
        assert isinstance(s.prev_mtf_sentiment, MappingProxyType)

    def test_internal_proxy_raises_on_mutation(self):
        s = EngineState.empty()
        with pytest.raises(TypeError):
            s.asset_states[("BTC", "15")] = "X"  # type: ignore[index]

    def test_evolve_wraps_plain_dicts_in_proxy(self):
        from types import MappingProxyType
        s = EngineState.empty()
        s2 = s.evolve(bull_can_fire={("SOL", "60"): True})
        assert isinstance(s2.bull_can_fire, MappingProxyType)
        assert s2.bull_can_fire[("SOL", "60")] is True


# ─── Event dataclasses ───────────────────────────────────────────────────────

class TestWaterfallProgressEvent:
    def test_frozen_prevents_mutation(self):
        e = WaterfallProgressEvent(message="fetching")
        with pytest.raises(Exception):
            e.message = "changed"  # type: ignore[misc]

    def test_message_accessible(self):
        e = WaterfallProgressEvent(message="⏳ Calculating...")
        assert e.message == "⏳ Calculating..."


class TestWaterfallErrorEvent:
    def test_frozen_prevents_mutation(self):
        e = WaterfallErrorEvent(message="crash")
        with pytest.raises(Exception):
            e.message = "changed"  # type: ignore[misc]

    def test_message_accessible(self):
        e = WaterfallErrorEvent(message="❌ Error: timeout")
        assert e.message == "❌ Error: timeout"


class TestWaterfallResultEvent:
    def _make(self, **overrides):
        defaults = dict(
            engine_state=EngineState.empty(),
            status_text="BTCUSDT [15]: HOLDING BULL",
            label_updates=[],
            gate_label_updates=[],
            primary_data={},
            all_signals={},
            chart_df1=None,
            chart_df2=None,
            chart_asset="BTCUSDT",
            limit=200,
            threshold_tf1=50,
            trigger_tf1=20.0,
            threshold_tf2=50,
            trigger_tf2=20.0,
            filter_tf1_op="None",
            filter_tf1_val=0.0,
            filter_tf2_op="None",
            filter_tf2_val=0.0,
            atr_val=None,
            atr_tf="15",
        )
        defaults.update(overrides)
        return WaterfallResultEvent(**defaults)

    def test_construction_with_all_fields(self):
        ev = self._make()
        assert ev.chart_asset == "BTCUSDT"
        assert ev.limit == 200

    def test_engine_state_field_is_engine_state_instance(self):
        ev = self._make()
        assert isinstance(ev.engine_state, EngineState)

    def test_label_updates_stored(self):
        updates = [(0, "BULL 🟢", "#26a69a"), (1, "BEAR 🔴", "#ef5350")]
        ev = self._make(label_updates=updates)
        assert ev.label_updates == updates

    def test_atr_val_none_by_default(self):
        ev = self._make()
        assert ev.atr_val is None

    def test_atr_val_float_stored(self):
        ev = self._make(atr_val=1234.56)
        assert abs(ev.atr_val - 1234.56) < 1e-9
