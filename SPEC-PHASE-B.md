# SPEC-PHASE-B — UI/Engine Decoupling via Event Bus
## No-Code Quant Bot v3.6 — Senior Refactoring Engineer Specification

---

## Executive Summary

`BotEngineMixin` runs a waterfall worker on a daemon thread that communicates back
to the UI via `self.after(0, self._waterfall_done, *19_args)`. The worker freely
calls `self.after(0, self.update_status, ...)` mid-flight. `_waterfall_done` directly
`.configure()`s dozens of CTk widgets. Rules are passed around as `dict[str, _FakeVar]`
— a custom duck-type wrapper invented to mimic Tkinter's `.get()` interface on a
background thread. All of this is tight coupling that makes the engine untestable in
isolation.

Phase B replaces this with:
1. A typed **Event Bus** (`event_bus.py`) — thread-safe `queue.Queue` + `root.after()` drain.
2. Immutable **dataclasses** (`engine_events.py`) — `RuleSnapshot`, `GateRuleSnapshot`,
   `MtfBehaviorRuleSnapshot`, `EngineState`, `WaterfallResultEvent`, `WaterfallProgressEvent`,
   `WaterfallErrorEvent`.
3. Deletion of `_FakeVar` — replaced by `RuleSnapshot` in ALL paths (live Tkinter AND static JSON).
4. Deletion of `_waterfall_done` — replaced by `_on_waterfall_result()` which dispatches to
   five focused UI handler methods.

**Scope:** Waterfall pipeline only. All other workers (scanner, strategy BT, etc.) are
unchanged in this phase.

---

## Design Decisions (Confirmed)

| Decision | Choice |
|----------|--------|
| Scope | Waterfall only |
| `_FakeVar` elimination | Both paths (live Tkinter + static JSON) |
| Concurrency model | `queue.Queue` + `root.after(50)` drain |
| `_waterfall_done` fate | Eliminated; replaced with typed handlers |
| State ownership | Dedicated `EngineState` frozen dataclass |

---

## Deliverables

| # | File | Action |
|---|------|--------|
| 1 | `test_event_bus.py` | NEW — TDD tests (written first, confirmed RED) |
| 2 | `engine_events.py` | NEW — all dataclasses |
| 3 | `event_bus.py` | NEW — EventBus class |
| 4 | `engine.py` | MODIFY — remove `_FakeVar`, snapshot methods, worker events |
| 5 | `main.py` | MODIFY — bus init, subscribe handlers, remove `_waterfall_done` |

---

## Module 1: `engine_events.py`

### 1.1 `RuleSnapshot` — replaces `dict[str, _FakeVar]` for waterfall rules

```python
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class RuleSnapshot:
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
    rule_tf: str = ""   # populated by _snapshot_rules; equals tf

    def __post_init__(self) -> None:
        # rule_tf defaults to tf if not explicitly set
        if not self.rule_tf:
            object.__setattr__(self, "rule_tf", self.tf)
```

### 1.2 `GateRuleSnapshot` — replaces gate rule dicts

```python
@dataclass(frozen=True)
class GateRuleSnapshot:
    active:    int
    tf:        str
    ind:       str
    params:    str
    op:        str
    val:       str
    logic:     str
    gate_tf:   str = "5"
    direction: str = "BOTH"
```

### 1.3 `MtfBehaviorRuleSnapshot`

```python
@dataclass(frozen=True)
class MtfBehaviorRuleSnapshot:
    active:      int
    tf:          str
    direction:   str
    logic:       str
    threshold:   str   # stored as str; callers do float(r.threshold)
    min_crosses: str   # stored as str; callers do int(r.min_crosses)
    lookback:    str   # stored as str; callers do int(r.lookback)
```

### 1.4 `EngineState` — replaces scattered dicts on `self`

```python
from types import MappingProxyType

@dataclass(frozen=True)
class EngineState:
    """Immutable snapshot of per-(asset, tf) trade tracking state.

    Keys are (asset: str, tf: str) tuples.
    Stored as MappingProxyType so internal mutation is impossible.
    """
    asset_states:       MappingProxyType   # (asset, tf) -> TradeState.value str
    bull_can_fire:      MappingProxyType   # (asset, tf) -> bool
    bear_can_fire:      MappingProxyType   # (asset, tf) -> bool
    prev_mtf_sentiment: MappingProxyType   # (asset, tf) -> float

    @classmethod
    def empty(cls) -> "EngineState":
        return cls(
            asset_states=MappingProxyType({}),
            bull_can_fire=MappingProxyType({}),
            bear_can_fire=MappingProxyType({}),
            prev_mtf_sentiment=MappingProxyType({}),
        )

    def evolve(self, **kwargs) -> "EngineState":
        """Return a new EngineState with updated fields (dicts accepted; auto-wrapped)."""
        fields = {
            "asset_states":       dict(self.asset_states),
            "bull_can_fire":      dict(self.bull_can_fire),
            "bear_can_fire":      dict(self.bear_can_fire),
            "prev_mtf_sentiment": dict(self.prev_mtf_sentiment),
        }
        fields.update(kwargs)
        return EngineState(
            asset_states=MappingProxyType(fields["asset_states"]),
            bull_can_fire=MappingProxyType(fields["bull_can_fire"]),
            bear_can_fire=MappingProxyType(fields["bear_can_fire"]),
            prev_mtf_sentiment=MappingProxyType(fields["prev_mtf_sentiment"]),
        )
```

### 1.5 Event types

```python
from dataclasses import dataclass, field
from typing import Any
import pandas as pd

@dataclass(frozen=True)
class WaterfallProgressEvent:
    """Fired mid-worker for status bar updates."""
    message: str

@dataclass(frozen=True)
class WaterfallErrorEvent:
    """Fired when the worker crashes; UI resets run button."""
    message: str

@dataclass
class WaterfallResultEvent:
    """Complete computed result. NOT frozen — contains pd.DataFrame fields.
    Treat as logically immutable after publication. Never mutate after publish().
    """
    engine_state:       EngineState
    status_text:        str
    label_updates:      list       # [(idx, text, color), ...]
    gate_label_updates: list       # [(idx, text, color), ...]
    primary_data:       dict       # {slot: {asset, mtf, stf, display}}
    all_signals:        dict       # {asset: {tf: {display, mtf, stf, adx, gate_bull, gate_bear}}}
    chart_df1:          Any        # pd.DataFrame | None
    chart_df2:          Any        # pd.DataFrame | None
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
    atr_val:            float | None
    atr_tf:             str
```

---

## Module 2: `event_bus.py`

```python
from __future__ import annotations
import queue
import logging
from typing import Callable

logger = logging.getLogger("QuantBot.EventBus")


class EventBus:
    """Thread-safe pub/sub bus with Tkinter main-thread drain.

    Workers publish events from any thread via publish().
    Handlers are always called on the main (Tkinter) thread via the drain loop.
    """

    def __init__(self, poll_interval_ms: int = 50) -> None:
        self._queue: queue.Queue = queue.Queue()
        self._handlers: dict[type, list[Callable]] = {}
        self._poll_interval_ms = poll_interval_ms
        self._root = None
        self._after_id = None

    def subscribe(self, event_type: type, handler: Callable) -> None:
        self._handlers.setdefault(event_type, []).append(handler)

    def unsubscribe(self, event_type: type, handler: Callable) -> None:
        lst = self._handlers.get(event_type, [])
        if handler in lst:
            lst.remove(handler)

    def publish(self, event: object) -> None:
        """Thread-safe. Callable from any thread."""
        self._queue.put_nowait(event)

    def _drain_once(self) -> None:
        """Drain the queue and dispatch events. No Tkinter calls. Testable in isolation."""
        try:
            while True:
                event = self._queue.get_nowait()
                for handler in self._handlers.get(type(event), []):
                    try:
                        handler(event)
                    except Exception as exc:
                        logger.error(
                            "EventBus handler %s for %s raised: %s",
                            getattr(handler, "__name__", repr(handler)),
                            type(event).__name__,
                            exc,
                        )
        except queue.Empty:
            pass

    def _drain(self) -> None:
        """Called by Tkinter. Drains then reschedules itself."""
        self._drain_once()
        if self._root is not None:
            self._after_id = self._root.after(self._poll_interval_ms, self._drain)

    def start(self, root) -> None:
        """Begin the drain loop. Call from the main thread after CTk root is created."""
        self._root = root
        self._drain()

    def stop(self) -> None:
        """Cancel the drain loop. Call on app close."""
        if self._root is not None and self._after_id is not None:
            try:
                self._root.after_cancel(self._after_id)
            except Exception:
                pass
        self._root = None
```

---

## TDD Plan — `test_event_bus.py`

**Write these tests first. Run. Confirm all RED. Then write the implementation.**

### Tests to write

```
class TestEventBusDrain:
    test_subscribe_and_drain_once_calls_handler
    test_handler_receives_correct_event_object
    test_drain_once_without_root_does_not_raise
    test_empty_queue_drain_is_a_no_op

class TestEventBusPubSub:
    test_multiple_subscribers_all_called_in_order
    test_handler_for_wrong_event_type_not_called
    test_unsubscribe_prevents_handler_call
    test_subscribe_same_handler_twice_calls_twice

class TestEventBusErrorIsolation:
    test_crashing_handler_does_not_stop_subsequent_handlers
    test_crashing_handler_logs_error_not_raises

class TestEventBusThreadSafety:
    test_publish_from_500_concurrent_threads_all_delivered
    test_drain_once_after_concurrent_publishes_processes_all

class TestRuleSnapshot:
    test_frozen_prevents_mutation
    test_defaults_applied_correctly
    test_rule_tf_defaults_to_tf
    test_rule_tf_explicit_override

class TestGateRuleSnapshot:
    test_frozen_prevents_mutation
    test_defaults_applied_correctly

class TestEngineState:
    test_empty_factory_method
    test_evolve_returns_new_instance
    test_evolve_does_not_mutate_original
    test_internal_dicts_are_immutable_proxy

class TestWaterfallProgressEvent:
    test_frozen_prevents_mutation
    test_message_field_accessible

class TestWaterfallResultEvent:
    test_construction_with_all_fields
    test_engine_state_field_is_engine_state_instance
```

### Execution sequence

```
1. Write test_event_bus.py (all tests above)
2. Run: python -m pytest test_event_bus.py -v
3. Confirm: ALL tests fail (ImportError or AttributeError — modules not yet written)
4. Write engine_events.py (dataclasses only)
5. Write event_bus.py (EventBus class)
6. Run: python -m pytest test_event_bus.py -v
7. Confirm: ALL tests pass (GREEN)
8. Refactor pass: type hints, docstrings, __all__, clean imports
9. Re-run tests: still GREEN
10. Proceed to engine.py migration
```

---

## `engine.py` Changes

### 4.1 Delete `_FakeVar` (lines 21-32)
Remove the class entirely. Any remaining reference is a migration error.

### 4.2 Update `_scope_filter`

**Before:**
```python
def _scope_filter(rules_snap: list, tf_tag: str) -> tuple[list, list]:
    rules_mtf = [r for r in rules_snap
                 if r.get("scope", _FakeVar("BOTH")).get() in ("BOTH", tf_tag, "MTF")]
    rules_stf = [r for r in rules_snap
                 if r.get("scope", _FakeVar("BOTH")).get() in ("BOTH", tf_tag)]
    return rules_mtf, rules_stf
```

**After:**
```python
def _scope_filter(
    rules_snap: list[RuleSnapshot], tf_tag: str
) -> tuple[list[RuleSnapshot], list[RuleSnapshot]]:
    rules_mtf = [r for r in rules_snap if r.scope in ("BOTH", tf_tag, "MTF")]
    rules_stf = [r for r in rules_snap if r.scope in ("BOTH", tf_tag)]
    return rules_mtf, rules_stf
```

### 4.3 Update `_snapshot_rules` → returns `list[RuleSnapshot]`

**Before:** builds `{"active": _FakeVar(r["active"].get()), ...}` dicts.

**After:**
```python
def _snapshot_rules(self) -> list[RuleSnapshot]:
    snap: list[RuleSnapshot] = []
    for r in self.rules_list:
        try:
            _tf = r["tf"].get()
            snap.append(RuleSnapshot(
                active  = r["active"].get(),
                tf      = _tf,
                rule_tf = _tf,
                ind     = r["ind"].get(),
                params  = r["params"].get(),
                op      = r["op"].get(),
                val     = r["val"].get(),
                logic   = r["logic"].get() if "logic" in r else "AND",
                locked  = r["locked"].get() if "locked" in r else 0,
                sync    = r["sync"].get() if "sync" in r else 0,
                live    = (r["live"].get()
                           if "live" in r and r["live"] is not None
                           and hasattr(r["live"], "get") else 0),
                scope   = r["scope"].get() if "scope" in r else "BOTH",
            ))
        except Exception as e:
            logger.debug("_snapshot_rules: skipped rule — %s", e)
    return snap
```

### 4.4 Update `_snapshot_gate_rules` → returns `list[GateRuleSnapshot]`

Analogous. Builds `GateRuleSnapshot` objects from `self.gate_rules_list`.

### 4.5 Update `_snapshot_mtf_behavior_rules` → returns `list[MtfBehaviorRuleSnapshot]`

Analogous. Stores threshold/min_crosses/lookback as `str` (callers convert at use time).

### 4.6 Update `_parse_strategy_config` (Path B — static JSON)

Replace every `_FakeVar(...)` wrapper with direct attribute values in `RuleSnapshot` /
`GateRuleSnapshot` construction. The function's return type changes:
- `rules_snap` field: `list[RuleSnapshot]` (was `list[dict]`)
- `gate_rules_snap` field: `list[GateRuleSnapshot]` (was `list[dict]`)

The `fetch_requests` building loop updates from `_r["active"].get()` to `_r.active`.

### 4.7 Global caller migration — rule dict `→` dataclass attribute

Every `rule["key"].get()` call throughout `engine.py` becomes `rule.key`:

| Before | After |
|--------|-------|
| `rule["active"].get()` | `rule.active` |
| `rule["tf"].get()` | `rule.tf` |
| `rule["ind"].get()` | `rule.ind` |
| `rule["params"].get()` | `rule.params` |
| `rule["op"].get()` | `rule.op` |
| `rule["val"].get()` | `rule.val` |
| `rule["logic"].get()` | `rule.logic` |
| `rule["locked"].get()` | `rule.locked` |
| `rule["sync"].get()` | `rule.sync` |
| `rule["live"].get()` | `rule.live` |
| `rule.get("scope", _FakeVar("BOTH")).get()` | `rule.scope` |
| `rule.get("gate_tf")` (then `.get()`) | `rule.gate_tf` |
| `rule.get("direction")` (then `.get()`) | `rule.direction` |

Affected functions: `get_sentiment_score`, `_check_gate_rules`,
`_check_mtf_behavior_rules`, `_collect_rule_labels`, `_build_mtf_sentiment_df`,
`_waterfall_worker`, `restore_paper_from_waterfall`.

### 4.8 `run_waterfall_threaded` — snapshot EngineState, pass bus

Add to main-thread snapshot section:
```python
# Snapshot current engine state before spawning worker (main thread)
initial_state = self._engine_state   # see §5.1
snap["_initial_state"] = initial_state
snap["_bus"] = self.bus
```

Remove direct `self.bull_can_fire`, `self.bear_can_fire`, `self.asset_states`,
`self.prev_mtf_sentiment` reads — these now come from `snap["_initial_state"]`.

### 4.9 `_waterfall_worker` — publish events instead of `self.after()`

**Replace all `self.after(0, self.update_status, ...)` with:**
```python
bus = snap["_bus"]
bus.publish(WaterfallProgressEvent(message="⏳ Fetching..."))
```

**Replace the `self.after(0, self._waterfall_done, *args)` call at the end with:**
```python
bus.publish(WaterfallResultEvent(
    engine_state       = new_engine_state,   # EngineState built from mutable dicts
    status_text        = "\n".join(final_status_parts),
    label_updates      = label_updates,
    gate_label_updates = gate_label_updates,
    primary_data       = primary_data,
    all_signals        = all_signals,
    chart_df1          = chart_df1,
    chart_df2          = chart_df2,
    ...
))
```

**State mutation pattern inside worker** — replace mutable dict manipulation:
```python
# OLD:
new_bull_can_fire = dict(self.bull_can_fire)
...
new_bull_can_fire[state_key] = bull_can_fire

# NEW:
_s       = snap["_initial_state"]
a_states = dict(_s.asset_states)
b_fire   = dict(_s.bull_can_fire)
r_fire   = dict(_s.bear_can_fire)
p_mtf    = dict(_s.prev_mtf_sentiment)
# ... mutate the plain dicts during calculation ...
# At the END, wrap in EngineState:
new_engine_state = EngineState(
    asset_states       = MappingProxyType(a_states),
    bull_can_fire      = MappingProxyType(b_fire),
    bear_can_fire      = MappingProxyType(r_fire),
    prev_mtf_sentiment = MappingProxyType(p_mtf),
)
```

**Worker error path** — replace `self.after(0, ...)` in `_worker_with_cleanup`:
```python
except Exception as _exc:
    logger.exception("Waterfall worker crashed")
    snap["_bus"].publish(WaterfallErrorEvent(message=f"❌ Error: {_exc}"))
```

### 4.10 Delete `_waterfall_done`

Remove entirely (≈185 lines). All UI logic moves to §5.3 handler methods.

---

## `main.py` Changes

### 5.1 `QuantBotApp.__init__` — add bus and engine state

```python
from event_bus import EventBus
from engine_events import EngineState

# ...existing init...
self._engine_state: EngineState = EngineState.empty()
self.bus = EventBus(poll_interval_ms=50)
```

**Remove** these four lines (now owned by `_engine_state`):
```python
self.asset_states       = {}   # REMOVED
self.prev_mtf_sentiment = {}   # REMOVED
self.bull_can_fire      = {}   # REMOVED
self.bear_can_fire      = {}   # REMOVED
```

Add bus start and subscriptions after `self.build_ui()`:
```python
self._subscribe_bus_handlers()
self.bus.start(self)
```

### 5.2 `_on_closing` — stop bus

```python
def _on_closing(self) -> None:
    self.is_live = False
    self.bus.stop()
    # ... existing cleanup ...
```

### 5.3 New UI handler methods (replace `_waterfall_done`)

**Subscription wiring:**
```python
def _subscribe_bus_handlers(self) -> None:
    self.bus.subscribe(WaterfallProgressEvent, self._on_waterfall_progress)
    self.bus.subscribe(WaterfallResultEvent,   self._on_waterfall_result)
    self.bus.subscribe(WaterfallErrorEvent,    self._on_waterfall_error)
```

**Progress handler:**
```python
def _on_waterfall_progress(self, event: WaterfallProgressEvent) -> None:
    self.update_status(event.message)
```

**Error handler:**
```python
def _on_waterfall_error(self, event: WaterfallErrorEvent) -> None:
    self.update_status(event.message)
    self.run_btn.configure(state="normal", text="CHECK LIVE SENTIMENT")
    self._waterfall_running = False
```

**Result handler (dispatcher):**
```python
def _on_waterfall_result(self, event: WaterfallResultEvent) -> None:
    self._apply_engine_state(event.engine_state)
    self._update_rule_labels(event.label_updates, event.gate_label_updates)
    self._update_primary_scores(event.primary_data)
    self._update_signal_rows(event.all_signals)
    self._update_charts(event)
    self._update_atr(event.atr_val, event.atr_tf)
    self._update_status_done(event.status_text)
    self._waterfall_running = False
```

**Five focused handlers (carved from old `_waterfall_done`):**

```python
def _apply_engine_state(self, state: EngineState) -> None:
    """Atomically replace the engine state on the main thread."""
    self._engine_state = state

def _update_rule_labels(
    self,
    label_updates: list,
    gate_label_updates: list,
) -> None:
    for idx, text, color in label_updates:
        if idx < len(self.rules_list):
            self.rules_list[idx]["signal_label"].configure(text=text, text_color=color)
    for idx, text, color in gate_label_updates:
        if idx < len(self.gate_rules_list):
            self.gate_rules_list[idx]["signal_label"].configure(text=text, text_color=color)

def _update_primary_scores(self, primary_data: dict) -> None:
    # ... logic carved from _waterfall_done lines 1271–1285 ...

def _update_signal_rows(self, all_signals: dict) -> None:
    # ... logic carved from _waterfall_done lines 1288–1383 ...

def _update_charts(self, event: WaterfallResultEvent) -> None:
    # ... logic carved from _waterfall_done lines 1386–1401 ...

def _update_atr(self, atr_val: float | None, atr_tf: str) -> None:
    # ... logic carved from _waterfall_done lines 1404–1417 ...

def _update_status_done(self, status_text: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    self.update_status(f"{status_text}\n⏱️ Updated: {ts}")
    self.run_btn.configure(state="normal", text="CHECK LIVE SENTIMENT")
```

### 5.4 State access compatibility

Any engine.py code that previously read `self.asset_states[key]` now reads
`self._engine_state.asset_states.get(key, TradeState.NONE.value)`.

The `check_loop` method: no change needed (it just calls `run_waterfall_threaded()`).

---

## Edge Cases

### EC-1: Worker fires before previous event is drained
The `_waterfall_running` guard already prevents concurrent workers. No extra handling
needed, but the guard must remain in place through the refactor.

### EC-2: App closes while worker is running
Worker publishes to `self.bus._queue`. After `bus.stop()`, the drain loop stops.
Events in the queue are never processed — no widget access after destroy. Safe by design.

### EC-3: `EngineState` key initialization
Worker must call `a_states.setdefault(state_key, TradeState.NONE.value)` etc. for new
assets — same as current `new_states.setdefault(...)` pattern. No behavior change.

### EC-4: `_FakeVar` usage in `_build_mtf_sentiment_df` placeholder entries
The `{"_placeholder": True, "_is_adx": ..., "_logic": ...}` dicts are internal to
`_build_mtf_sentiment_df` and are NOT rule snapshots. They do not use `.get()`.
Leave them as plain dicts with their current keys.

### EC-5: `restore_paper_from_waterfall` also calls `self.after(0, ...)`
This worker is out of scope for Phase B. Leave its `self.after(0, ...)` pattern
unchanged. It does NOT use the event bus.

### EC-6: `_parse_strategy_config` receives a list of raw JSON dicts
`rules_raw` items are plain Python `dict` with string/int values (no `.get()` on a var).
The migration replaces `_FakeVar(int(r.get("active", 0)))` with `int(r.get("active", 0))`
directly in the `RuleSnapshot(...)` constructor call. Clean.

### EC-7: `get_sentiment_score` accepts `rules_snap` from multiple callers
Currently accepts `list[dict]` or `None` (falls back to `self.rules_list`).
After migration: accepts `list[RuleSnapshot] | None`. The fallback path
`self.rules_list` still contains Tkinter vars — guard this path:

```python
# get_sentiment_score guard for legacy rules_list (still Tkinter vars on main thread)
_rules_src = rules_snap if rules_snap is not None else self.rules_list
```

Only daemonized code paths pass a pre-snapshotted `rules_snap`. The main-thread
live-scoring path (if any) continues using `self.rules_list` directly. No change
to non-threaded callers.

### EC-8: `_waterfall_running = False` timing
Currently set in `finally` block of `_worker_with_cleanup`. After Phase B:
- On success: set in `_on_waterfall_result` handler (main thread).
- On error: set in `_on_waterfall_error` handler (main thread).
- Remove from the `finally` block in `_worker_with_cleanup` — the worker no longer resets it.
- **Risk:** if the event bus drain loop is stopped before the events are processed, the
  flag stays `True` permanently. Mitigated by: stop bus AFTER calling `self.destroy()` in
  `_on_closing`, so Tkinter events (including the drain tick) can still run during cleanup.

---

## Execution Order (Post Sign-Off)

```
1.  Write test_event_bus.py
2.  Run tests → confirm RED
3.  Write engine_events.py
4.  Write event_bus.py
5.  Run tests → confirm GREEN
6.  Refactor pass on engine_events.py and event_bus.py
7.  Run tests → still GREEN
8.  Modify engine.py:
    a. Delete _FakeVar
    b. Update _scope_filter
    c. Update _snapshot_rules, _snapshot_gate_rules, _snapshot_mtf_behavior_rules
    d. Update _parse_strategy_config
    e. Global rule caller migration (all .get() → attribute access)
    f. Update run_waterfall_threaded (snap EngineState, pass bus)
    g. Update _waterfall_worker (publish events)
    h. Delete _waterfall_done
9.  Modify main.py:
    a. Add _engine_state + bus init
    b. Remove four old state dicts
    c. Add _subscribe_bus_handlers, bus.start, bus.stop
    d. Add five focused handler methods
10. Run: python -m pytest test_event_bus.py -v   (still GREEN)
11. Launch app: python main.py — smoke test waterfall button
12. Verify: All Signals tab updates, chart renders, status bar messages, run button re-enables
```

---

## Verification Checklist

- [ ] `python -m pytest test_event_bus.py -v` — all GREEN
- [ ] `grep -r "_FakeVar" *.py` — zero results
- [ ] `grep -r "_waterfall_done" *.py` — zero results
- [ ] `grep -rn '\.get()' engine.py` — zero results from rule dict access (only allowed in snapshot methods reading live Tkinter vars)
- [ ] App launches without error
- [ ] "CHECK LIVE SENTIMENT" button runs, status bar shows progress messages, re-enables on completion
- [ ] All Signals tab populates with correct data
- [ ] MTF/STF score labels update on primary asset panel
- [ ] Rule signal labels (BULL/BEAR/NEUT) update in Strategy Builder
- [ ] Embedded charts render
- [ ] ATR badge updates
- [ ] App closes cleanly (no crash, no thread leak)
- [ ] Paper trading restore still works (unchanged worker path)
