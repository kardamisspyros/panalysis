# No-Code Quant Bot v3.6 — Architecture Constitution

## Identity
Personal trading signal generator. Equity markets, indices, commodities
(yfinance data; no live broker — Bybit removed 2026-06-11, Freedom24 cancelled).
Desktop GUI.
Entry: main.py (primary), app.py (Streamlit/optional), launcher.py (wrapper).

---

## Immutable Architecture — Two Layers

### Layer 1: Python — Execution & UI
**Owns:** API routing, order management, live risk control, CustomTkinter UI, asyncio I/O.
**Files:** main.py, engine.py, data_bridge.py (MarketDataBridge, yfinance-only),
           risk_manager.py, execution_engine.py, live_bridge.py, ui_builder.py,
           indicators.py, Telegram_notifier.py, signal_logger.py, state_store.py,
           paper_client.py, broker_types.py
**Libraries:** customtkinter, pandas, yfinance, asyncio, sqlite3, aiohttp

### Layer 2: R — Quantitative Analytics (Offline Only)
**Owns:** Backtesting, signal validation, regime detection, portfolio optimization.
**Files:** portfolio_analytics.R, robust_optimizer.R, signal_validation.R, regime_hmm.R
**Libraries:** PerformanceAnalytics, depmixS4, rugarch, PortfolioAnalytics
**Constraint:** R never calls live APIs, never writes to .db files, never renders UI.

### JSON Bridge (Layer Boundary — Do Not Bypass)
- Python → R: OHLCV + trade history (SQLite or Parquet export)
- R → Python: optimal_tpsl.json, regime_state.json, signal_validity.json
- Python reads JSON on startup; missing files are silently skipped (by design).
- JSON key paths are stable contracts — never rename without updating both sides.

---

## Hard Rules

### 1. (Removed — 2026-06-04, by owner)
The former "Architecture Violations — NEVER" rule has been removed at the owner's
request. Its prohibitions (no statistical/quant models in Python; no R live API
calls; no UI/business-logic coupling; no `asyncio.run()` inside a running loop)
are NO LONGER constitution-level rules. In particular, statistical/quant models
in Python — `arch`/GARCH, scikit-learn meta-labeling, Kalman filters,
volatility-targeting — are explicitly PERMITTED. The R layer remains the
*preferred* (not mandatory) home for heavy offline research/backtesting.
(The heading number is retained so existing "Hard Rule 5 / Security Review"
references across the project stay valid.)

### 2. asyncio Mandate (Phase B onward)
- All NEW I/O-bound operations MUST be implemented with asyncio, not threading.
- Existing thread-based code (data_bridge.py BybitBridge) MUST NOT be converted
  without explicit instruction; it is stable and correct.
- New async functions go in dedicated *_async.py modules or async-compatible files.
- CTk/asyncio bridge pattern: root.after(0, callback, result) for UI updates.
  Fire-and-forget from UI: asyncio.run_coroutine_threadsafe(coro, loop).

### 3. Code Quality — All New Python Files
- ruff + mypy strict (--ignore-missing-imports for third-party stubs).
- Type annotations required on all new function signatures.
- No bare `except:` clauses. Catch specific exceptions.
- No global mutable state for UI.

### 4. Data & Persistence
- signals.db — signal log (signal_logger.py) — DO NOT modify schema without migration.
- paper_trading_state.db — paper trade state (state_store.py).
- trading_state.db — live trade state.
- *.json strategy files (Main Crypto.json, BTC.json, etc.) — user configs, not code.
- .env — credentials, never committed.

### 5. Security Review Trigger
After any change to: execution_engine.py, risk_manager.py,
live_bridge.py, signal_consumer.py, order_manager.py — Claude MUST invoke
.claude/agents/security-reviewer.md before reporting the task as complete.
The review's ❌ FAIL items must be resolved in the same session.

---

## Key Subsystems — Quick Reference

| Subsystem | Primary File | Entry Function |
|-----------|-------------|----------------|
| Waterfall Sentiment | engine.py | run_waterfall_threaded() |
| Risk Gate | risk_manager.py | RiskManager (9-step gate) |
| DRC JSON Bridge | risk_manager.py | DynamicRiskController |
| Execution | execution_engine.py | signal deduplication |
| Data Feed | data_bridge.py | BybitBridge (thread-local sessions) |
| Alerts | Telegram_notifier.py | async, anti-spam |
| Persistence | signal_logger.py | SQLite signals.db |

---

## DRC Decision Flow (risk_manager.py) — Do Not Alter Without Full Review
1. any_edge == False → REJECT
2. snapped_tp/sl_pct present → override base TP/SL
3. BULL/BEAR win_rate * 100 < 20% → REJECT (extreme floor only)
   Otherwise: compute single graded factor:
     P_trend       = max(posterior_by_state[s] for s in trend_regime_ids)
     w_winrate     = min(win_rate / 0.5, 1.0)   [50% win_rate = 1.0, no penalty]
     regime_factor = w_winrate × P_trend
     leverage      = max(1.0, leverage × regime_factor)
   Fallback (pre-Phase-C JSON): trade_aggressively=False → p_trend=0.5
4. Otherwise → APPROVE (or REDUCE if values changed)

---

## Forbidden Patterns

```python
# WRONG — logic in widget callback
button = CTkButton(command=lambda: requests.get(...))

# WRONG — business logic import in UI file
from engine import run_waterfall_threaded  # in ui_builder.py

# WRONG — asyncio.run() inside running loop
async def handler(): asyncio.run(some_coro())

# NOTE — statistical/quant models in Python are now PERMITTED (Rule 1 removed).
# e.g. arch/GARCH, sklearn, Kalman, vol-targeting may live in Python modules.
```

## Correct Patterns

```python
# RIGHT — callback delegates to service layer
button = CTkButton(command=self._on_start_bot)
def _on_start_bot(self): self.engine.request_start()

# RIGHT — async result delivered to UI safely
loop.run_coroutine_threadsafe(fetch_data(), loop)
self.after(0, self._update_display, result)
```
## Communication Style
- Never validate my ideas before critiquing them. No "great point, but..."
- Disagree directly and immediately when you spot flaws in my reasoning
- If I propose a bad architectural decision, say it's bad and why — don't implement it and mention concerns later
- Treat me as a peer engineer, not a client to please
- Push back on requirements that seem wrong, not just implementation details
- If I'm about to do something that will cause problems, block me — don't just warn me