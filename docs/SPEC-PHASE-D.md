# SPEC-PHASE-D — QA Automation Ecosystem
## No-Code Quant Bot v3.6 — Self-Healing Testing Infrastructure

---

## Context

Phases A–C established governance scaffolding and full async transitioning of the execution
path. Phase D builds the quality-assurance layer that makes the system self-healing:
a security review agent that fires automatically on sensitive changes, a visual screenshot
harness that verifies UI correctness against injected test data, and a Claude skill that
closes the loop between code change → screenshot → AI analysis → pass/fail verdict.

**Nothing in this phase modifies application logic. Phase D is pure QA infrastructure.**

---

## Deliverables

| # | Artifact | Purpose |
|---|----------|---------|
| 1 | `.claude/agents/security-reviewer.md` | Subagent: race conditions, secret leaks, logic flaws |
| 2 | `visual_qa.py` | Headful screenshot harness with mock data injection |
| 3 | `.claude/commands/visual-test.md` | `/visual-test` skill: run → capture → AI analyse |
| 4 | `CLAUDE.md` (updated) | Governance rule: auto-invoke security-reviewer |

---

## Deliverable 1 — Security Reviewer Agent

**File:** `.claude/agents/security-reviewer.md`

**Trigger:** Invoked automatically by Claude after any edit to:
`execution_engine.py`, `bybit_client.py`, `risk_manager.py`,
`live_bridge.py`, `signal_consumer.py`, `order_manager.py`

**Mandate:** The agent receives the diff of the changed file(s) and the full
file content. It is NOT a general linter — it looks specifically for three
failure classes that the existing test suite cannot detect:

### 1A — Race Condition Checklist

| Check ID | Pattern | Why Dangerous |
|----------|---------|--------------|
| RC-1 | Mutable `dict` or `list` mutated on `self` between two `await` points without a lock | Concurrent coroutines can interleave writes; lost update or key error under load |
| RC-2 | `asyncio.Lock` acquired inside a hot path that calls `await` on a second `asyncio.Lock` for the same object | Deadlock potential if call order ever reverses |
| RC-3 | `threading.Lock` used inside any `async def` function | Blocks the event loop; degrades to single-threaded throughput |
| RC-4 | `_symbol_locks` dict written (`[symbol] = Lock()`) outside an `async with self._locks_mutex` equivalent | Two concurrent `_get_symbol_lock("BTCUSDT")` calls could create two distinct locks |
| RC-5 | `self._balance_cache`, `self._pnl_cache`, or `self._closs_cache` read outside the corresponding `asyncio.Lock` in a write path | Double-checked locking only safe if outer read is truly atomic (in CPython it is; flag for awareness) |

### 1B — API Key / Secret Exposure Checklist

| Check ID | Pattern | Why Dangerous |
|----------|---------|--------------|
| AK-1 | `api_key` or `api_secret` value appears in any `logger.*` call | Key leaks into `trading_bot.log` and stdout |
| AK-2 | `BybitConfig` constructed with literal string credentials rather than `BybitConfig.from_env()` | Hardcoded secret in source code |
| AK-3 | `X-BAPI-SIGN` or `X-BAPI-API-KEY` header values logged at any level | Signature replay attack surface |
| AK-4 | `.env` file read directly with `open()` instead of `python-dotenv` or `os.environ` | Bypasses the project's established credential loading contract |
| AK-5 | `BybitConfig.api_secret` passed as a positional argument (not keyword) to any function | Risk of accidental inclusion in `*args` logs or tracebacks |

### 1C — Execution Logic Flaw Checklist

| Check ID | Pattern | Why Dangerous |
|----------|---------|--------------|
| EL-1 | Any call to an `async def` method without `await` (missing `await` on coroutine) | Silent no-op; order never placed, no exception raised |
| EL-2 | `BybitRateLimitError` caught by a broad `except BybitClientError` before the `_async_retryable` decorator sees it | Rate-limit errors silently converted to failed results; no retry |
| EL-3 | `asyncio.CancelledError` caught by a broad `except Exception` or `except BaseException` | Task cancellation suppressed; graceful shutdown breaks |
| EL-4 | `ExecutionEngine.on_signal()` or `close()` called recursively (directly or indirectly via consumer) while the per-symbol lock is held | D-1: asyncio.Lock is not reentrant; instant deadlock |
| EL-5 | `RiskManager.evaluate()` called without `await` from an async call site | Silent skip of the full 9-step gate; trade opens without risk check |
| EL-6 | DRC `evaluate_trade_risk()` result's `action` field not checked before proceeding to trade submission | REJECT verdict ignored; trade placed despite R analytics veto |
| EL-7 | `time.sleep()` called inside any `async def` function | Blocks event loop; all pending coroutines stall for the sleep duration |

**Output format:**
```
## Security Review — <filename> — <date>

### ✅ PASS / ⚠️ ADVISORY / ❌ FAIL

| Check | Status | Evidence |
|-------|--------|---------|
| RC-1  | ✅ | No unprotected dict mutations found |
| AK-1  | ✅ | api_key only referenced in _sign(); not logged |
| EL-2  | ❌ | line 1022: except BybitClientError catches BybitRateLimitError |
```

A `❌ FAIL` finding must be fixed before the next PR is merged.
An `⚠️ ADVISORY` finding is documented but does not block.

---

## Deliverable 2 — Visual QA Script (`visual_qa.py`)

### Design Goals
- Zero real API calls: fully mocked data bridge and Telegram notifier
- Deterministic: same scenario → same expected visual output, always
- Self-contained: one CLI invocation → screenshot file at known path
- CI-compatible: fails fast with clear exit code if window not found

### Architecture

```
visual_qa.py
│
├── MockWaterfallResult        ← pre-computed WaterfallResultEvent payloads
│   ├── BULL_SINGLE            ← one asset, BULL signal, all gates PASS
│   ├── BEAR_SINGLE            ← one asset, BEAR signal, gates mixed
│   ├── NEUTRAL                ← NONE signal (no direction)
│   ├── GATE_FAIL_BULL         ← BULL signal with gate_bull=False
│   ├── MULTI_ASSET            ← 3 assets × 2 TFs, mixed signals
│   └── ATR_PRECISION          ← high-value (BTC) and low-value (SHIB) ATR
│
├── VisualQAApp (extends QuantBotApp)
│   ├── __init__:  injects MockBybitBridge, NullTelegramNotifier
│   └── inject_scenario(name): publishes WaterfallResultEvent after 600ms
│
└── capture_and_save(window_title, out_path)
    ├── win32gui.EnumWindows   ← find by window title substring
    ├── win32gui.GetWindowRect ← bounding box
    └── PIL.ImageGrab.grab(bbox) ← capture
```

### Mock Data Injection Strategy

Rather than mocking the full waterfall pipeline, `visual_qa.py` constructs a
`WaterfallResultEvent` directly and publishes it on the app's EventBus:

```python
# After self.after(600, ...) to let the UI render its initial state
self.bus.publish(WaterfallResultEvent(
    engine_state   = EngineState.empty(),
    status_text    = "BULL SIGNAL — BTCUSDT",
    label_updates  = [...],    # from scenario definition
    all_signals    = {...},    # asset → tf → {display, mtf, stf, ...}
    ...
))
```

This is the exact same data path as a real waterfall run — the UI handlers
(`_on_waterfall_result`, `_update_signal_rows`, etc.) process mock data
identically to live data.  No internal mocking of UI code is required.

### CLI Interface

```
python visual_qa.py --scenario BULL_SINGLE --out screenshots/bull_single.png
python visual_qa.py --scenario MULTI_ASSET --out screenshots/multi_asset.png
python visual_qa.py --list                  # print available scenario names
```

Exit codes: `0` = screenshot saved, `1` = window not found, `2` = scenario unknown

### Platform Constraint

`PIL.ImageGrab` and `win32gui` are Windows-only.  The script includes a
platform guard and a clear `sys.exit()` with a message on non-Windows platforms.
CI pipelines on Linux/Mac must skip or use a virtual display (e.g., Xvfb).

### Expected Color Contract

The visual test compares **named regions** of the screenshot, not pixel-perfect
coordinates (which would break on different DPI settings).  Regions are defined
by scanning for the signal row's label text and then sampling the row background.

| Signal State | Expected Row Background (approx) | Expected Text Color |
|---|---|---|
| `📈 BULL LONG` | `#1a2a1a` (dark green) | `#26a69a` (teal) |
| `📉 BEAR SHORT` | `#2a1a1a` (dark red) | `#ef5350` (red) |
| `⚪ NEUTRAL` | `#1a1a2a` (dark blue-grey) | `#aaaaaa` (grey) |
| Gate `🟩 Pass` | — | `#28a745` (green) |
| Gate `🟥 Fail` | — | `#dc3545` (red) |
| ADX `✅ Pass` | — | `#26a69a` (teal) |
| ADX `❌ Fail` | — | `#6c757d` (grey) |

Exact hex values sourced from `main.py:_disp_bg()` and `engine.py:_disp_color()`.
The test tolerates ±15 in each RGB channel to handle sub-pixel anti-aliasing.

---

## Deliverable 3 — `/visual-test` Claude Skill

**File:** `.claude/commands/visual-test.md`

### Workflow

When the user types `/visual-test [scenario]` (or just `/visual-test`):

```
Step 1: Run  python visual_qa.py --scenario <scenario> --out screenshots/<scenario>.png
Step 2: Read screenshots/<scenario>.png  (Claude vision)
Step 3: Analyse image against the Expected Color Contract table in SPEC-PHASE-D.md
Step 4: Report verdict as a structured table
```

### Skill Prompt Template (stored in the file)

```markdown
You are a visual QA analyst for No-Code Quant Bot v3.6.

1. Run: `python visual_qa.py --scenario {{args|default("BULL_SINGLE")}} --out screenshots/vqa_latest.png`
2. Read the resulting image at `screenshots/vqa_latest.png`
3. For each signal row visible in the screenshot:
   a. Identify the asset label, TF, signal text, M%, S%, ADX badge, Gate badge
   b. Sample the row background colour
   c. Compare against the Expected Color Contract in SPEC-PHASE-D.md
4. Report your findings in this format:

## Visual QA — {{scenario}} — {{timestamp}}

| Row | Signal Text | Bg Colour | Expected Bg | ADX Badge | Gate Badge | Status |
|-----|-------------|-----------|-------------|-----------|------------|--------|
| ... | ...         | ...       | ...         | ...       | ...        | ✅/❌  |

**Overall: PASS / FAIL**
Failure details (if any): <specific mismatch>
```

### Why Claude Vision Instead of Pixel Hashing

Pixel-exact hashing breaks under:
- Font rendering differences between Windows versions
- DPI scaling (125%, 150%, 200%)
- CustomTkinter theme changes

Claude vision is DPI-invariant and reads rendered text directly, which means
the test verifies semantic correctness ("this row says BULL and looks green")
rather than exact bitmap equality.  This is more robust for a desktop GUI.

---

## Deliverable 4 — CLAUDE.md Update

Add to the **Hard Rules** section:

```markdown
### 5. Security Review Trigger
After any change to: execution_engine.py, bybit_client.py, risk_manager.py,
live_bridge.py, signal_consumer.py, order_manager.py — Claude MUST invoke
.claude/agents/security-reviewer.md before reporting the task as complete.
The review's ❌ FAIL items must be resolved in the same session.
```

---

## Testing Pipeline — End-to-End Flow

```
Developer edits execution_engine.py
       │
       ▼
PostToolUse hook → post_tool_lint.py (ruff + mypy)
       │
       ▼
Claude auto-invokes security-reviewer agent
       │
       ├── ❌ FAIL items found → Claude fixes before closing task
       └── ✅ All clear → proceeds
       │
       ▼
Developer runs /visual-test BULL_SINGLE
       │
       ├── visual_qa.py launches headful QuantBotApp (mock data, 0 API calls)
       ├── WaterfallResultEvent injected after 600ms
       ├── Screenshot captured after 1200ms, saved to screenshots/
       └── Claude reads image → analyses → reports PASS/FAIL
       │
       ▼
Developer runs pytest test_phase_c.py test_event_bus.py
       │
       └── 92/92 GREEN → task complete
```

---

## Open Scenarios — Prioritization Required

The following E2E scenarios have been identified. **Please indicate which to
implement first** (ranked 1–N or as a priority tier):

### Tier A — Signal Rendering (Core Visual Tests)
| ID | Scenario | What It Validates |
|----|----------|------------------|
| VQA-1 | `BULL_SINGLE` | Single asset BULL signal: green row, correct M%/S%, gate PASS |
| VQA-2 | `BEAR_SINGLE` | Single asset BEAR signal: red row, negative scores |
| VQA-3 | `NEUTRAL` | NONE signal: grey/neutral row, no direction label |
| VQA-4 | `GATE_FAIL_BULL` | BULL signal but gate blocks: row shows "🟥 Bull" gate badge |

### Tier B — Complex Layout Tests
| ID | Scenario | What It Validates |
|----|----------|------------------|
| VQA-5 | `MULTI_ASSET` | 3 assets × 2 TFs = 6 rows, mixed BULL/BEAR/NEUTRAL, no duplicates |
| VQA-6 | `ADX_MIXED` | Same asset: ADX pass on primary TF, ADX fail on secondary TF |
| VQA-7 | `ATR_PRECISION` | BTC ATR (e.g. 1250.3 → "1250.3"), SHIB ATR (e.g. 0.0000023 → "0.000002") |

### Tier C — Edge Case / Regression Tests
| ID | Scenario | What It Validates |
|----|----------|------------------|
| VQA-8 | `STATUS_UPDATE` | Status bar text and timestamp update correctly after waterfall |
| VQA-9 | `CHART_TF_LABEL` | Chart panel TF label matches dropdown selection |
| VQA-10 | `DARK_LIGHT_THEME` | All signal colours readable against light mode background (CTk default) |

---

## Risk Register

| Risk | Likelihood | Mitigation |
|------|-----------|-----------|
| Window not found (app crashed on launch) | Medium | Exit code 1 + `visual_qa.py` prints full traceback before capture |
| DPI scaling causes bbox misalignment | Medium | Use `win32api.GetSystemMetrics` to detect scale; adjust bbox |
| MockBybitBridge import fails (circular import) | Low | Defined inline in `visual_qa.py`, no cross-file dependency |
| WaterfallResultEvent schema drift invalidates mock payloads | Low | Mock payloads use `WaterfallResultEvent` dataclass directly; mypy catches field renames |
| `/visual-test` skill fails on headless CI | High | Add platform guard; skill gracefully skips with a note on non-Windows |

---

## Execution Order (Post-Approval)

1. Confirm E2E scenario prioritization with user.
2. Create `.claude/agents/` directory.
3. Write `.claude/agents/security-reviewer.md` (Deliverable 1).
4. Write `visual_qa.py` with agreed scenario subset (Deliverable 2).
5. Create `screenshots/` directory (gitignored).
6. Write `.claude/commands/visual-test.md` (Deliverable 3).
7. Update `CLAUDE.md` Hard Rules → Rule 5 (Deliverable 4).

**Files NOT modified:** Any `.py` application logic file, any `.json` strategy
file, any `.db` file, any `.R` file, `settings.local.json`.
