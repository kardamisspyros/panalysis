# Equity Migration Plan — Remove Bybit/Crypto, Focus on Equities/Indices/Commodities

## Στόχος
Αφαίρεση όλης της λειτουργικότητας Bybit/crypto.
Εστίαση αποκλειστικά σε: **equity markets, indices, commodities**.

---

## ΟΜΑΔΑ 1 — Πλήρης Διαγραφή (100% crypto/Bybit, μηδέν equity αξία)

### Αρχεία προς διαγραφή:
- `bybit_client.py` — Ολόκληρο το Bybit API (HMAC auth, endpoints, error types, AsyncBybitClient)
- `_backups/` (φάκελος) — Παλιά snapshots προ-migration, άχρηστα πλέον
- `BTC.json` — Crypto strategy config
- `Main Crypto.json` — Crypto strategy config
- `Secondary Crypto.json` — Crypto strategy config
- `SOL.json` — Crypto strategy config
- `scanner_Crypto.json` — Crypto scanner config
- `ml_meta_BTCUSDT.json` — Crypto ML config
- `ml_meta_SOLUSDT.json` — Crypto ML config
- `test_phase_c.py` — 100% Bybit-specific test suite
- `FREEDOM24_MIGRATION_INVENTORY.md` — Outdated migration doc (αντικαθίσταται από αυτό το αρχείο)

---

## ΟΜΑΔΑ 2 — Μεγάλη Επανεγγραφή

### `data_bridge.py`
**Τι αφαιρείται:**
- `BybitBridge` class ολόκληρη
- `from pybit.unified_trading import HTTP` import
- `_paginate_bybit()` method
- `get_funding_history()` method
- `get_closed_pnl()` method
- `get_open_positions()` method
- `get_fee_rates()` method
- `get_usdt_balance()` method
- Thread-local pybit session management (`_local`, `_bybit_blacklist`)
- Όλες οι αναφορές σε category `"linear"` (USDT perpetuals)

**Τι κρατείται / μετονομάζεται:**
- Το yfinance path (`get_prices()`) κρατείται — ήδη υποστηρίζει stocks, ETFs, indices
- Η class μετονομάζεται: `BybitBridge` → `MarketDataBridge`
- Ενημέρωση όλων των import στο project: `from data_bridge import BybitBridge` → `from data_bridge import MarketDataBridge`

---

### `paper_client.py`
**Τι αφαιρείται:**
- Import από `bybit_client` (`OrderResult`, `PositionInfo`, κ.λπ.)
- `_fetch_mark_price()` που καλεί Bybit public API
- `_get_public_session()` Bybit session

**Τι αντικαθίσταται:**
- Price source: Bybit mark price → **yfinance** real-time/delayed price
- Τα paper fill simulation internals (balance, positions logic) **κρατούνται** — είναι broker-agnostic

---

### `live_bridge.py`
**Τι αφαιρείται:**
- `from bybit_client import AsyncBybitClient, BybitConfig`
- `BybitConfig.from_env()` (BYBIT_API_KEY / BYBIT_API_SECRET)
- Bybit `ping()` connectivity check
- `build_execution_engine()` Bybit wiring
- `build_paper_engine()` Bybit wiring

**Τι αντικαθίσταται:**
- Προσωρινά: placeholder για Freedom24 broker client
- Ο broker client θα εγχυθεί όταν είναι έτοιμο το Freedom24 API
- Το wiring (OrderManager, RiskManager, SignalConsumer, ExecutionEngine) **κρατείται** — είναι broker-agnostic

> ⚠️ Αυτό το αρχείο απαιτεί security review (Hard Rule 5) μετά την αλλαγή.

---

## ΟΜΑΔΑ 3 — Χειρουργικές Επεμβάσεις (Τοπικές αλλαγές ανά αρχείο)

### `engine.py`
**Αφαίρεση:**
- `_CRYPTO_QUOTES = ("USDT", "USDC", "USD", "PERP")` (line ~194)
- `_is_crypto_symbol(sym)` function (line ~197)
- leverage defaults: `5.0` → `1.0` (equities δεν έχουν margin leverage by default)
- funding rate display / `uPnL/contract` formatting
- `fetch_bybit_fee_rate` method (line ~2329)
- `fetch_bybit_balance` method (line ~2352) + comment "Fetch live USDT balance from Bybit"

**Ενημέρωση:**
- Παντού που καλείται `_is_crypto_symbol()` → αφαίρεση ή αντικατάσταση με equity-specific logic

---

### `live_trading_app.py`
**Αφαίρεση:**
- Perp risk panel (`push_perp_risk`, lines ~18, ~620, ~1685-1686, ~2191-2202)
- Perp-specific UI widgets

**Relabeling:**
- `"Balance (USDT)"` → `"Account Balance"`
- `"Margin (USDT)"` → `"Margin"`
- `"Risk (USDT)"` → `"Risk"`

**Default symbol:**
- `"BTCUSDT"` → `"SPY"` (ή άλλο equity symbol κατά προτίμηση)

---

### `ui_builder.py`
**Αφαίρεση:**
- Κουμπί "Fetch Bybit fee rate" (line ~1880)
- Κουμπί "Fetch Bybit balance" (line ~1889)

---

### `main.py`
**Αλλαγή:**
- `from data_bridge import BybitBridge` → `from data_bridge import MarketDataBridge`
- `BybitBridge()` → `MarketDataBridge()`

---

### `app.py` (Streamlit entry)
**Αλλαγή:**
- `from data_bridge import BybitBridge` → `from data_bridge import MarketDataBridge`
- `bridge = BybitBridge()` → `bridge = MarketDataBridge()`

---

### `order_manager.py`
**Αλλαγή:**
- Bybit `orderStatus` mapping (lines ~70-78: Created, New, PartiallyFilled, Filled, Cancelled, Rejected, Deactivated)
- → Αντικατάσταση με generic / Freedom24 equivalents όταν είναι γνωστά τα Freedom24 status strings

---

### `test_execution.py`
**Αλλαγή:**
- `from bybit_client import BybitClient, BybitConfig, OrderResult` → generic equivalents
- Test doubles: `"bybit-oid-1"` → `"order-001"` (ή Freedom24 format)

---

### `risk_manager.py`
**Αλλαγή (cosmetic, αλλά καθαρό):**
- Μετονομασία `_usdt` suffixes → `_ccy` σε variable names
- Δεν αλλάζει λογική — η 9-step gate είναι ήδη broker-agnostic

---

### `portfolio_analytics.R`
**Αλλαγή:**
- Lines ~114, ~472, ~489: annualization scale
- `365` (crypto, ημερολογιακές μέρες) → `252` (equities, trading days)

---

### `CLAUDE.md`
**Αλλαγή:**
- Identity section: `"Bybit markets"` → `"equity markets, indices, commodities"`
- Security review trigger list: αφαίρεση αναφοράς `bybit_client.py` (θα διαγραφεί)
- Layer 1 files list: αφαίρεση `bybit_client.py`, ενημέρωση `data_bridge.py` → `MarketDataBridge`

---

## ΟΜΑΔΑ 4 — Δεν αγγίζουμε (0% Bybit coupling — ήδη asset-agnostic)

Τα παρακάτω αρχεία **δεν χρειάζονται καμία αλλαγή**:

- `execution_engine.py`
- `signal_consumer.py`
- `risk_manager.py` (η λογική — μόνο cosmetic renaming παραπάνω)
- `event_bus.py`
- `indicators.py`
- `ml_pipeline.py`
- `vol_targeting.py`
- `strategy_backtest.py`
- `candle_cache.py`
- `breadth_analyzer.py`
- `breadth_ui.py` (minor label μόνο)
- `pnf_store.py`
- `pnf_chart.py` (minor label μόνο)
- `signal_logger.py`
- `state_store.py`
- `Telegram_notifier.py`
- `async_loop.py`
- `event_bus.py`
- `regime_hmm.R`
- `robust_optimizer.R`
- `signal_validation.R`
- `Stocks.json`, `Stocks 1.json`, `Stocks SMA.json`, `scanner_Stocks.json`, `STF_Only.json`
- `test_event_bus.py`, `test_rsi_bounce.py`, `test_meta_labeling.py`, `test_quant_parity.py`, `test_vol_targeting_sizing.py`

---

## ΟΜΑΔΑ 5 — Νέα Αρχεία

- Strategy JSON templates για equity/index/commodity symbols

> **Freedom24 client:** Θα υλοποιηθεί μαζί με τον user όταν είναι διαθέσιμο το API.
> Προς το παρόν: **yfinance** είναι ο αποκλειστικός data source (ήδη υποστηρίζει stocks, ETFs, indices, commodities).
> Το live trading μέσω broker αναβάλλεται μέχρι τότε.

---

## Σειρά Εκτέλεσης

```
Βήμα 1 — Διαγραφή Ομάδας 1 (irreversible — git commit πρώτα)
Βήμα 2 — Επανεγγραφή data_bridge.py → MarketDataBridge (yfinance-only)
Βήμα 3 — Επανεγγραφή paper_client.py (yfinance pricing)
Βήμα 4 — Χειρουργικές επεμβάσεις engine.py
Βήμα 5 — UI: live_trading_app.py + ui_builder.py
Βήμα 6 — Wiring: live_bridge.py + order_manager.py (+ security review)
Βήμα 7 — main.py + app.py (import updates)
Βήμα 8 — Tests: test_execution.py
Βήμα 9 — risk_manager.py (cosmetic rename)
Βήμα 10 — portfolio_analytics.R (annualization fix)
Βήμα 11 — CLAUDE.md (identity update)
```

> **Σημείωση:** Freedom24 client γίνεται ξεχωριστά, μαζί με τον user, όταν είναι έτοιμο το API.

---

## Σημειώσεις

- **Πριν ξεκινήσει το Βήμα 1:** `git commit` όλα τα τρέχοντα changes ώστε να υπάρχει rollback point.
- **live_bridge.py** απαιτεί **security review** μετά την αλλαγή (CLAUDE.md Hard Rule 5).
- **Freedom24 API credentials / documentation** απαιτούνται για το Βήμα 12.
- Τα αρχεία Ομάδας 4 δεν χρειάζονται καμία αλλαγή και μπορούν να χρησιμοποιηθούν αυτούσια με equities.
