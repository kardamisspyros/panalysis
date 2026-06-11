"""
engine_events.py — Immutable dataclasses for the Phase-B Event Bus.

Replaces _FakeVar in all paths:
  - RuleSnapshot / GateRuleSnapshot / MtfBehaviorRuleSnapshot replace dict[str, _FakeVar]
  - EngineState replaces the four mutable dicts on QuantBotApp
  - WaterfallProgressEvent, WaterfallErrorEvent, WaterfallResultEvent replace
    the 19-positional-arg _waterfall_done callback
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any


# ── Rule snapshots (replace dict[str, _FakeVar]) ──────────────────────────────

@dataclass(frozen=True)
class RuleSnapshot:
    """Immutable snapshot of one waterfall rule.

    Created on the main thread by _snapshot_rules() or _parse_strategy_config()
    from either live Tkinter vars or static JSON values respectively.
    Safe to read from any thread; never mutated after construction.
    """
    active:  int
    tf:      str
    ind:     str
    params:  str
    op:      str
    val:     str
    logic:   str
    locked:  int = 0
    sync:    int = 0
    live:    int = 0
    scope:   str = "BOTH"
    rule_tf: str = ""
    source:  str = "Close"

    def __post_init__(self) -> None:
        if not self.rule_tf:
            object.__setattr__(self, "rule_tf", self.tf)


@dataclass(frozen=True)
class GateRuleSnapshot:
    """Immutable snapshot of one gate rule."""
    active:    int
    tf:        str
    ind:       str
    params:    str
    op:        str
    val:       str
    logic:     str
    gate_tf:   str = "5"
    direction: str = "BOTH"
    source:    str = "Close"


@dataclass(frozen=True)
class MtfBehaviorRuleSnapshot:
    """Immutable snapshot of one MTF behavior rule.

    threshold / min_crosses / lookback stored as str; callers cast at use time
    (float(r.threshold), int(r.min_crosses), int(r.lookback)) to preserve the
    same graceful-exception fallback pattern as the original code.
    """
    active:      int
    tf:          str
    direction:   str
    logic:       str
    threshold:   str
    min_crosses: str
    lookback:    str


# ── Engine state ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EngineState:
    """Immutable per-(asset, tf) trade tracking state.

    All four dicts are wrapped in MappingProxyType so interior mutation is
    impossible even though the dataclass field itself is frozen.

    Keys: (asset: str, tf: str) tuples.
    """
    asset_states:       MappingProxyType   # -> TradeState.value str
    bull_can_fire:      MappingProxyType   # -> bool
    bear_can_fire:      MappingProxyType   # -> bool
    prev_mtf_sentiment: MappingProxyType   # -> float

    @classmethod
    def empty(cls) -> "EngineState":
        """Return a fresh, empty EngineState."""
        return cls(
            asset_states       = MappingProxyType({}),
            bull_can_fire      = MappingProxyType({}),
            bear_can_fire      = MappingProxyType({}),
            prev_mtf_sentiment = MappingProxyType({}),
        )

    def evolve(self, **kwargs: Any) -> "EngineState":
        """Return a new EngineState with the specified fields replaced.

        Plain dicts are accepted and automatically wrapped in MappingProxyType.
        """
        current = {
            "asset_states":       dict(self.asset_states),
            "bull_can_fire":      dict(self.bull_can_fire),
            "bear_can_fire":      dict(self.bear_can_fire),
            "prev_mtf_sentiment": dict(self.prev_mtf_sentiment),
        }
        current.update(kwargs)
        return EngineState(
            asset_states       = MappingProxyType(current["asset_states"]),
            bull_can_fire      = MappingProxyType(current["bull_can_fire"]),
            bear_can_fire      = MappingProxyType(current["bear_can_fire"]),
            prev_mtf_sentiment = MappingProxyType(current["prev_mtf_sentiment"]),
        )


# ── Event types ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class WaterfallProgressEvent:
    """Fired mid-worker for status bar updates."""
    message: str


@dataclass(frozen=True)
class WaterfallErrorEvent:
    """Fired when the waterfall worker crashes; UI resets the run button."""
    message: str


@dataclass
class WaterfallResultEvent:
    """Complete computed result from one waterfall run.

    NOT frozen — contains pd.DataFrame fields which are not hashable.
    Treat as logically immutable after bus.publish() is called; never mutate
    fields after construction.
    """
    engine_state:       EngineState
    status_text:        str
    label_updates:      list        # [(idx, text, color), ...]
    gate_label_updates: list        # [(idx, text, color), ...]
    primary_data:       dict        # {slot: {asset, mtf, stf, display}}
    all_signals:        dict        # {asset: {tf: {display, mtf, stf, adx, ...}}}
    chart_df1:          Any         # pd.DataFrame | None
    chart_df2:          Any         # pd.DataFrame | None
    chart_asset:        str
    limit:              int
    threshold_tf1:      int
    trigger_tf1:        float
    threshold_tf2:      int
    trigger_tf2:        float
    filter_tf1_op:      str
    filter_tf1_val:     float
    filter_tf2_op:      str
    filter_tf2_val:     float
    atr_val:            Any         # float | None
    atr_tf:             str


__all__ = [
    "RuleSnapshot",
    "GateRuleSnapshot",
    "MtfBehaviorRuleSnapshot",
    "EngineState",
    "WaterfallProgressEvent",
    "WaterfallErrorEvent",
    "WaterfallResultEvent",
]
