# Freedom24 Migration — Bybit/Crypto Inventory (Task 1 Deliverable)

**Generated:** 2026-06-04  ·  **Status:** ANALYSIS ONLY — no code changed, nothing deleted.
**Scope:** Active source tree only. `_backups/**` excluded (snapshots, not live code).

> ⚠️ This is the deliverable for *NEXT DIRECTION Task 1*. Per the pending-tasks rule,
> **do NOT remove any crypto code until this is reviewed with the user.** Several
> "crypto-looking" files are actually asset-agnostic and must be KEPT.

---

## TL;DR — The migration seam already exists

1. **One wiring chokepoint.** `live_bridge.py → build_execution_engine()` is the *only*
   place the live broker client is constructed and injected. The entire execution stack
   (OrderManager, RiskManager, SignalConsumer, ExecutionEngine) talks to the broker
   **through the client interface only** — they never import `bybit_client`'s concrete class
   except for the typed result objects. Swap the client here → swap the broker.

2. **The interface is already documented by two implementations.**
   `BybitClient`/`AsyncBybitClient` (real) and `PaperBybitClient` (paper) expose the *same*
   method set. A `Freedom24Client` mirroring it drops straight in. The contract is:
   `place_order · cancel_order · get_order_status · get_positions · get_open_orders ·
   get_wallet_balance_usdt · get_closed_pnl(_list) · get_mark_price · set_trading_stop · ping`.

3. **Asset classification already exists.** `engine.py:189-197` defines
   `_CRYPTO_QUOTES = ("USDT","USDC","USD","PERP")` + an `endswith` classifier. Stocks already
   flow through the yfinance path in `data_bridge.py`. The codebase is *already partly
   asset-aware*.

**Bottom line:** This is an *additive* migration (new client + new factory + label cleanup),
not a rip-out. Estimated true crypto-only deletable surface is small; most of the stack is shared.

---

## Category A — CRYPTO-ONLY (Bybit-specific; replace/retire once F24 lands)

| File / region | What it is | Disposition |
|---|---|---|
| `bybit_client.py` (whole file, ~1300 ln) | `BybitClient` + `AsyncBybitClient` + Bybit error taxonomy, HMAC `_sign`/`_auth_headers`, `BybitConfig.from_env` (`BYBIT_*`) | **Replace** with `freedom24_client.py` mirroring the interface. Keep as reference template until F24 client is verified. |
| `paper_client.py` → `PaperBybitClient` | Paper sim, but pulls **Bybit public mark price** (`_fetch_mark_price`, `_get_public_session`) | **Adapt** — keep the paper-fill engine (`_apply_fill`, `restore_from_store`); repoint price source to F24 market data. |
| `data_bridge.py` — Bybit methods only | `_paginate_bybit`, `get_funding_history`, `get_closed_pnl`, `get_open_positions`, `get_fee_rates`, `get_usdt_balance`, `category:"linear"` params, the `_bybit_blacklist` | **Retire/replace** the Bybit-linear-perp methods. ⚠️ `get_prices` itself is SHARED (see Cat. B). |
| Bybit-perp concepts in `engine.py` | `leverage` default 5.0, funding, `uPnL/contract`, `set_trading_stop` TP/SL-pct path | **Adapt** — stocks: leverage→1 (or margin acct), no funding, no contracts. Logic stays; perp assumptions change. |
| `.env` keys `BYBIT_API_KEY` / `BYBIT_API_SECRET` | Credentials read in `live_bridge.py:81-82` | **Add** `FREEDOM24_*` keys alongside; never commit. |

## Category B — SHARED / ASSET-AGNOSTIC (KEEP — do NOT delete)

| File | Why it's broker-neutral |
|---|---|
| `order_manager.py` | Generic order lifecycle: `TradeIntent`, `OrderRecord`, idempotency keys, fill reconciliation. Talks to client via interface. **Keep as-is.** |
| `signal_consumer.py` | Signal → order translation + position close. Broker-agnostic. **Keep.** |
| `execution_engine.py` | Signal dedup / dispatch. **Keep.** |
| `risk_manager.py` | 9-step gate, notional/margin/leverage sizing. The math is generic — **only the `_usdt` suffixes are cosmetic naming**, not crypto coupling. **Keep**; optional later rename `*_usdt` → `*_ccy`. |
| `state_store.py` | SQLite trade-state persistence. Schema is broker-neutral. **Keep.** |
| `data_bridge.py` — `get_prices` / yfinance path | Dual-path OHLCV: Bybit-first, **yfinance fallback already serves stocks/ETFs** (the recently-fixed candle-limit path). `_map_interval_yf`, `_tf_to_minutes`. **Keep — this is core to F24 too.** |
| `engine.py` — waterfall / MTF / `_CRYPTO_QUOTES` classifier | Signal generation is asset-agnostic; already distinguishes crypto vs stock symbols. **Keep the bulk.** |
| `pnf_chart.py`, `pnf_store.py` | Point & Figure engine — pure price logic. **Keep.** |
| `indicators.py`, `event_bus.py`, `engine_events.py`, `signal_logger.py`, `Telegram_notifier.py`, `candle_cache.py`, `async_loop.py`, `constants.py`, `breadth_analyzer.py` | No broker coupling. **Keep.** |

## Category C — WIRING CHOKEPOINT (the migration touch-point)

| File | Role |
|---|---|
| `live_bridge.py` | `build_execution_engine()` (live) + `build_paper_engine()` (paper) — **the single seam.** Reads `BYBIT_*`, builds `AsyncBybitClient`, `ping()`s, wires the whole stack. **Add** a `build_execution_engine` path (or `broker=` param) that constructs the Freedom24 client instead. This is where 90% of the "connect" work lands. ⚠️ security-review-trigger file (Hard Rule 5). |

## Category D — UI (crypto markers are mostly labels/defaults)

| File | Crypto coupling | Disposition |
|---|---|---|
| `main.py`, `ui_builder.py` | "USDT" labels, default symbol `BTCUSDT`, P&F/live tab strings | **Relabel** — strings & defaults only; no logic change. |
| `live_trading_app.py` | `_worker` account-refresh, balance/PnL display in USDT | **Adapt** display denomination; ⚠️ also the UX-perf 2.3 target + security-trigger. |
| `breadth_ui.py`, `charts.py` | minor symbol/label refs | Low-touch relabel. |

## Category E — CONFIG / NON-CODE (not part of code migration)

- Strategy JSONs: crypto (`SOL.json`, `BTC.*`, `scanner_Portfolio.json`) vs stock
  (`Stocks.json`, `Stocks 1.json`, `Stocks SMA.json`) — **user configs, not code.**
- `app.py` (Streamlit, optional) instantiates `BybitBridge` — secondary entry; migrate after main.
- JSON bridges (`pnf_signal.json`, `optimal_tpsl.json`, etc.) — broker-neutral contracts, keep.

---

## Security note (Hard Rule 5)

Files in the migration path that **trigger mandatory `security-reviewer`** on change:
`live_bridge.py`, `signal_consumer.py`, `order_manager.py`, `risk_manager.py`,
`execution_engine.py`, plus the new `freedom24_client.py` (live-money path, per Task 2).
**No edits to these are made in this Task-1 analysis** — review is required before any future change.

## Recommended migration order (for user review)

1. Write `freedom24_client.py` (sync + async) mirroring the documented interface — **no wiring yet.**
2. Add a Freedom24 branch in `live_bridge.py` (security-review on this change).
3. Repoint `paper_client.py` price source; verify paper path end-to-end.
4. Adapt perp assumptions in `engine.py` (leverage=1, drop funding/contracts for stocks).
5. Relabel UI denomination strings.
6. Retire Bybit-only `data_bridge.py` methods **last**, only after F24 equivalents are proven.

## Open questions for the user (block before Task 2)

- Keep Bybit as a *selectable broker* (dual-broker) or full replacement?
- Does Freedom24 expose: live positions, closed-PnL history, mark/last price, OHLCV? (Determines
  how much of the `data_bridge` Bybit surface needs an F24 equivalent vs. staying on yfinance.)
- Margin/leverage model on F24 (cash vs margin account) → drives `risk_manager` config defaults.
