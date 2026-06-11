# SPEC-PHASE-C — Async Execution Layer
## No-Code Quant Bot v3.6 — Full asyncio Transition for Execution, Risk, and Transport

---

## 0. Governing Rules (from CLAUDE.md / async-python.md)

- All NEW I/O-bound operations: `asyncio`, never `threading`.
- `asyncio.run()` only at top-level entry points.
- `time.sleep()` in a coroutine → **VIOLATION**. Must be `await asyncio.sleep()`.
- `requests.get()` in a coroutine → **VIOLATION**. Must be `aiohttp.ClientSession`.
- `asyncio.CancelledError` must never be suppressed — always re-raise.
- Blocking file I/O → `loop.run_in_executor()` or `aiofiles`.
- Thread interop: `asyncio.run_coroutine_threadsafe(coro, loop)` for CTk → async calls.
- Existing `data_bridge.py BybitBridge` (thread-local pybit) — **DO NOT TOUCH**.

---

## 1. Current-State Inventory

### 1.1 `bybit_client.py`

| Item | Current | Problem |
|------|---------|---------|
| HTTP transport | pybit `HTTP` (synchronous) | Blocks event loop |
| Per-thread session | `threading.local()` | Meaningless in single-threaded asyncio |
| Retry back-off | `time.sleep()` in `_retryable` | Blocks event loop |
| All public methods | Synchronous `def` | Cannot be awaited |

`BybitClient` is used exclusively by:
- `risk_manager.py` → `RiskManager`
- `execution_engine.py` → passed as `client` parameter
- `live_bridge.py` → live execution path

It is **NOT** used by `data_bridge.py BybitBridge` — safe to make fully async.

---

### 1.2 `risk_manager.py`

| Item | Current | Problem |
|------|---------|---------|
| `evaluate()` | Synchronous `def` | Calls blocking API methods |
| `_get_balance()` | Calls `self._client.get_wallet_balance_usdt()` | Blocking I/O |
| `_get_daily_loss_usdt()` | Calls `self._client.get_closed_pnl()` | Blocking I/O |
| `_get_consecutive_losses()` | Calls `self._client._call()` | Blocking I/O |
| Cache fields | Simple tuples `(val, ts)` | No concurrency protection |
| `DynamicRiskController._load_json()` | `open(path)` | Blocks event loop |
| `DynamicRiskController._fresh()` | Synchronous | Must be `async def` |
| StateStore calls | `self._store.get_orders_by_status()` → SQLite | Blocking I/O |

---

### 1.3 `execution_engine.py`

| Item | Current | Problem |
|------|---------|---------|
| Per-symbol locks | `dict[str, threading.Lock]` | Wrong primitive for asyncio |
| Lock registry mutex | `self._locks_mutex = threading.Lock()` | Redundant in single-threaded event loop |
| `on_signal()` | Synchronous `def` with `with lock:` | Cannot be awaited |
| `close()` | Synchronous `def` with `with lock:` | Cannot be awaited |
| `_get_mark_price()` | Calls `self._client.get_mark_price()` | Blocking I/O |
| `SignalConsumer.consume()` | Synchronous call | Will need async counterpart (Phase C dependency) |

---

## 2. New Dependencies

```
aiohttp>=3.9       # async HTTP client (replaces pybit HTTP in execution path)
aiofiles>=23.0     # async file I/O (replaces blocking open() in DRC)
pytest-asyncio>=0.23  # async test support
```

Install: `pip install aiohttp aiofiles pytest-asyncio`

---

## 3. Migration Plan — File by File

### 3.1 `bybit_client.py` — Drop pybit, adopt aiohttp

#### What changes

- Add `AsyncBybitClient` class **alongside** `BybitClient` (backward-compat: existing sync users keep working).
- `AsyncBybitClient` uses a single `aiohttp.ClientSession` (opened on first call, closed via `async def close()`).
- Bybit v5 REST signing is implemented manually (HMAC-SHA256):

```
param_str  = f"{timestamp}{api_key}{recv_window}{body_or_query}"
signature  = HMAC-SHA256(api_secret.encode(), param_str.encode()).hexdigest()
```

Headers sent on every authenticated request:
```
X-BAPI-API-KEY: api_key
X-BAPI-TIMESTAMP: <unix_ms>
X-BAPI-SIGN: <signature>
X-BAPI-RECV-WINDOW: <recv_window>
Content-Type: application/json
```

- `_retryable` becomes an async decorator using `await asyncio.sleep()`.
- All public methods become `async def`.
- `threading.local()` is removed entirely — one session, no thread concern.

#### Endpoint mapping (Bybit v5 REST)

| Method | HTTP | Endpoint |
|--------|------|----------|
| `place_order` | POST | `/v5/order/create` |
| `cancel_order` | POST | `/v5/order/cancel` |
| `get_order_status` | GET | `/v5/order/history` |
| `get_positions` | GET | `/v5/position/list` |
| `get_open_orders` | GET | `/v5/order/realtime` |
| `get_wallet_balance_usdt` | GET | `/v5/account/wallet-balance` |
| `get_closed_pnl` | GET | `/v5/position/closed-pnl` |
| `get_mark_price` | GET | `/v5/market/tickers` (public) |
| `set_trading_stop` | POST | `/v5/position/trading-stop` |

Base URLs:
```
testnet: https://api-testnet.bybit.com
mainnet: https://api.bybit.com
```

#### Session lifecycle

```python
class AsyncBybitClient:
    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                json_serialize=json.dumps,
                connector=aiohttp.TCPConnector(ssl=True),
            )
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
```

Called from `QuantBotApp._on_closing()` via:
```python
asyncio.run_coroutine_threadsafe(self._async_client.close(), self._async_loop).result(timeout=2)
```

---

### 3.2 `risk_manager.py` — Async evaluate() + cache locks + async file I/O

#### `RiskManager` changes

`evaluate()` → `async def evaluate()`. All private helpers → `async def`.

**Cache stampede prevention:** Each of the three caches gets an `asyncio.Lock`:

```python
self._balance_lock = asyncio.Lock()
self._pnl_lock     = asyncio.Lock()
self._closs_lock   = asyncio.Lock()
```

Pattern for each cache refresh (double-checked locking equivalent for asyncio):
```python
async def _get_balance(self) -> Optional[float]:
    async with self._balance_lock:
        cached_val, cached_ts = self._balance_cache
        if cached_val > 0 and (time.monotonic() - cached_ts) < self._cfg.balance_cache_ttl:
            return cached_val
        balance = await self._client.get_wallet_balance_usdt()
        if balance is not None:
            self._balance_cache = (balance, time.monotonic())
        return balance
```

This is safe: only one coroutine refreshes the cache at a time; others wait at the lock and get the fresh value immediately after.

**StateStore calls** (`_count_open_positions`, `_cooldown_remaining`) read from SQLite via synchronous `StateStore`. SQLite blocks.
**Fix (Phase C):** Wrap with `asyncio.to_thread()`:

```python
async def _count_open_positions(self) -> int:
    from order_manager import OrderStatus
    rows = await asyncio.to_thread(
        self._store.get_orders_by_status, tuple(OrderStatus.BLOCKING))
    return len(rows)
```

> ⚠️ **Phase D item:** Migrate `StateStore` fully to `aiosqlite` to eliminate the thread-pool hop.

#### `DynamicRiskController` changes

`_load_json()` → `async def _load_json()` using `aiofiles`:

```python
@staticmethod
async def _load_json(path: str) -> tuple[dict, float]:
    try:
        async with aiofiles.open(path, "r", encoding="utf-8") as fh:
            content = await fh.read()
        return json.loads(content), time.monotonic()
    except FileNotFoundError:
        logger.debug("DRC: %s not found — R analysis not yet run", path)
    except Exception as exc:
        logger.warning("DRC: failed to load %s: %s", path, exc)
    return {}, 0.0
```

`_fresh()` → `async def _fresh()`.
`evaluate_trade_risk()` → `async def evaluate_trade_risk()`.
`load_r_analytics()` → `async def load_r_analytics()`.

One `asyncio.Lock` per JSON file to prevent concurrent reloads:
```python
self._file_locks: dict[str, asyncio.Lock] = {k: asyncio.Lock() for k in self._paths}
```

---

### 3.3 `execution_engine.py` — asyncio.Lock, all methods async

#### Lock replacement

```python
# REMOVE:
self._symbol_locks: dict[str, threading.Lock] = {}
self._locks_mutex   = threading.Lock()

# REPLACE WITH:
self._symbol_locks: dict[str, asyncio.Lock] = {}
# No registry mutex needed — single-threaded event loop serialises dict access
```

```python
def _get_symbol_lock(self, symbol: str) -> asyncio.Lock:
    if symbol not in self._symbol_locks:
        self._symbol_locks[symbol] = asyncio.Lock()
    return self._symbol_locks[symbol]
```

`_locks_mutex` is removed entirely. In a single-threaded event loop, two coroutines cannot race on the dict write because cooperative scheduling means only one runs between `await` points.

#### Method signatures

All of the following become `async def`:

```
on_signal()      close()          open()
_decide()        _action_open()   _action_reverse()
_submit_close()  _get_mark_price()
```

Context manager switch:
```python
# BEFORE:
with self._get_symbol_lock(symbol):
    return self._decide(...)

# AFTER:
async with self._get_symbol_lock(symbol):
    return await self._decide(...)
```

#### SignalConsumer dependency

`self._consumer.consume(event)` and `self._consumer.close_position(...)` are called inside `_action_open` and `_submit_close` respectively. `SignalConsumer` is **not in Phase C scope** but must be made async before the execution path goes live.

> ⚠️ **Phase C gating dependency:** `signal_consumer.py` must expose `async def consume()` and `async def close_position()`. These must be mocked in Phase C tests. The spec for `SignalConsumer` async migration is a prerequisite before any production deployment.

---

## 4. Deadlock Risk Matrix

| Risk | File | Scenario | Severity | Mitigation |
|------|------|----------|----------|-----------|
| **D-1: asyncio.Lock re-entry** | `execution_engine.py` | `on_signal` holds symbol lock → awaits something that calls `on_signal` for the same symbol | 💀 FATAL | Never call `on_signal/close` for the same symbol from within a held symbol lock. All paths audited — not present in current code. Unit test: attempt reentrant acquire → confirm deadlock never reached. |
| **D-2: Cache lock ordering** | `risk_manager.py` | `evaluate()` acquires balance_lock, then inside that coroutine tries to acquire pnl_lock | 💀 FATAL | **Rule: never hold two cache locks simultaneously.** Each `_get_*` method is fully independent. `evaluate()` calls them sequentially, releasing each before calling the next. |
| **D-3: DRC file lock cross-dependency** | `risk_manager.py` | `load_r_analytics()` holds all three file locks at once and calls `_fresh()` which tries to acquire the same lock | 💀 FATAL | `load_r_analytics()` iterates keys and calls `_fresh()` which holds only that key's lock. Never nested. **Implementation rule: each file_lock acquired and released before next.** |
| **D-4: Shutdown ordering** | `bybit_client.py` | `aiohttp.ClientSession` closed while a coroutine is awaiting a response | 🟠 HIGH | Call `await client.close()` only after cancelling all in-flight tasks. Use a shutdown flag `_closing: bool`. Requests check this flag; if set, raise `asyncio.CancelledError`. |
| **D-5: Lock created outside loop** | `execution_engine.py` | `asyncio.Lock()` instantiated in `__init__` before event loop starts (Python < 3.10) | 🟡 MEDIUM | Python 3.14 (current environment) lifts this restriction. For safety: create symbol locks lazily inside coroutines only. |
| **D-6: asyncio.to_thread starvation** | `risk_manager.py` | Many concurrent `evaluate()` calls all blocking the thread pool with StateStore SQLite reads | 🟡 MEDIUM | Set `loop.set_default_executor(ThreadPoolExecutor(max_workers=4))`. Phase D: move to `aiosqlite`. |
| **D-7: CTk thread → async loop re-entry** | `main.py` → engine path | Tkinter callback calls `asyncio.run()` to get a mark price, but a loop is already running | 💀 FATAL | Per CLAUDE.md: use `asyncio.run_coroutine_threadsafe(coro, loop)` from CTk callbacks. Never `asyncio.run()` from Tkinter. |
| **D-8: CancelledError suppression** | All | `except Exception` clauses catching `asyncio.CancelledError` | 🟠 HIGH | All `except Exception` blocks: add `except asyncio.CancelledError: raise` **before** the generic handler, or use `except (BybitClientError, aiohttp.ClientError)` specifically. |

---

## 5. TDD Plan — `test_phase_c.py`

Write all tests first. Confirm RED (module not found / not async). Implement. Confirm GREEN.

### 5.1 `TestAsyncBybitClient` (8 tests)

```python
@pytest.mark.asyncio
async def test_place_order_sends_signed_post():
    # Mock aiohttp response; verify HMAC headers present, endpoint correct

@pytest.mark.asyncio
async def test_rate_limit_retries_with_asyncio_sleep():
    # First call raises BybitRateLimitError; second succeeds
    # Assert asyncio.sleep called, NOT time.sleep (which would block)

@pytest.mark.asyncio
async def test_transient_error_retries_max_times_then_raises():

@pytest.mark.asyncio
async def test_auth_error_does_not_retry():

@pytest.mark.asyncio
async def test_get_wallet_balance_usdt_parses_response():

@pytest.mark.asyncio
async def test_get_closed_pnl_sums_list():

@pytest.mark.asyncio
async def test_get_mark_price_returns_float():

@pytest.mark.asyncio
async def test_close_session_closes_aiohttp_session():
```

Tools: `aioresponses` (mocks aiohttp at URL level) or `unittest.mock.AsyncMock` for `ClientSession.post/get`.

### 5.2 `TestAsyncRiskManagerEvaluate` (6 tests)

```python
@pytest.mark.asyncio
async def test_evaluate_approve_path_all_checks_pass():

@pytest.mark.asyncio
async def test_evaluate_rejects_on_leverage_cap():

@pytest.mark.asyncio
async def test_evaluate_rejects_when_balance_api_fails():

@pytest.mark.asyncio
async def test_balance_cache_prevents_duplicate_api_calls():
    # Two concurrent evaluate() calls → only one _get_balance API call

@pytest.mark.asyncio
async def test_cache_lock_prevents_stampede():
    # Simulate 10 concurrent evaluate() calls; client.get_wallet_balance_usdt
    # called exactly once during the TTL window

@pytest.mark.asyncio
async def test_evaluate_is_coroutine():
    # inspect.iscoroutinefunction(RiskManager.evaluate) is True
```

### 5.3 `TestDRCAsyncIO` (4 tests)

```python
@pytest.mark.asyncio
async def test_load_json_reads_file_with_aiofiles():
    # tmp_path fixture writes a JSON file; assert aiofiles.open used

@pytest.mark.asyncio
async def test_load_json_returns_empty_on_missing_file():
    # FileNotFoundError → ({}, 0.0)

@pytest.mark.asyncio
async def test_evaluate_trade_risk_is_coroutine():

@pytest.mark.asyncio
async def test_stale_cache_triggers_async_reload():
```

### 5.4 `TestAsyncExecutionEngine` (8 tests)

```python
@pytest.mark.asyncio
async def test_on_signal_returns_engine_result():

@pytest.mark.asyncio
async def test_symbol_lock_is_asyncio_lock():
    engine = AsyncExecutionEngine(...)
    lock = engine._get_symbol_lock("BTCUSDT")
    assert isinstance(lock, asyncio.Lock)

@pytest.mark.asyncio
async def test_concurrent_signals_same_symbol_serialised():
    # Two concurrent on_signal("BTCUSDT") calls:
    # assert only ONE position opened (not two)

@pytest.mark.asyncio
async def test_on_signal_none_returns_nothing():

@pytest.mark.asyncio
async def test_close_returns_nothing_when_flat():

@pytest.mark.asyncio
async def test_reverse_sequence_close_then_open():

@pytest.mark.asyncio
async def test_on_signal_is_coroutine():
    assert inspect.iscoroutinefunction(AsyncExecutionEngine.on_signal)

@pytest.mark.asyncio
async def test_threading_lock_not_used():
    import threading
    engine = AsyncExecutionEngine(...)
    for attr in vars(engine).values():
        assert not isinstance(attr, threading.Lock), \
            f"threading.Lock found: {attr}"
```

### 5.5 Pytest configuration (`pytest.ini` or `pyproject.toml`)

```ini
[pytest]
asyncio_mode = auto
```

---

## 6. Execution Order (Post-Approval)

```
Step 1:  pip install aiohttp aiofiles pytest-asyncio
Step 2:  Write test_phase_c.py  → confirm RED (imports fail or not-async errors)
Step 3:  Migrate bybit_client.py  → add AsyncBybitClient class
         → confirm relevant tests GREEN
Step 4:  Migrate risk_manager.py  → async evaluate(), cache locks, aiofiles for DRC
         → confirm relevant tests GREEN
Step 5:  Migrate execution_engine.py  → asyncio.Lock, all methods async
         → confirm all 26 tests GREEN
Step 6:  Update main.py / live_bridge.py:
         - Instantiate AsyncBybitClient instead of BybitClient in live execution path
         - Start async event loop alongside Tkinter event loop (Phase D concern:
           currently main.py uses root.after() — the async event loop must be
           run in a background thread with asyncio.run())
Step 7:  Smoke test: run the app, verify waterfall still works (sync path),
         verify live trading path calls async methods correctly
```

> **Note on Step 6:** Running an `asyncio` event loop alongside Tkinter requires a pattern like:
> ```python
> self._async_loop = asyncio.new_event_loop()
> self._async_thread = threading.Thread(
>     target=self._async_loop.run_forever, daemon=True)
> self._async_thread.start()
> ```
> This is the **only** place `threading` is used in the async path — it hosts the event loop, not the business logic. All async business logic runs inside the event loop on its dedicated thread.

---

## 7. Files NOT Modified in Phase C

| File | Reason |
|------|--------|
| `data_bridge.py` | BybitBridge uses pybit thread-local sessions — stable, correct, CLAUDE.md mandates no conversion |
| `engine.py` | Phase B scope; uses EventBus for thread→main bridging; no execution-layer I/O |
| `main.py` | Only minor addition: start async loop thread + store reference; no business logic change |
| `signal_consumer.py` | Out of scope; needs async counterpart before Phase C is production-live (gating dependency D above) |
| `state_store.py` | Phase D: migrate to `aiosqlite`; Phase C uses `asyncio.to_thread()` bridge |
| All `.R` files | Layer 2 — never modified |
| All `.json` strategy files | User configs, not code |

---

## 8. Verification Checklist

After implementation, before sign-off:

- [ ] `pytest test_phase_c.py` — all 26 tests GREEN
- [ ] `python -c "import bybit_client; import risk_manager; import execution_engine"` — no import errors
- [ ] `grep -n "time.sleep" bybit_client.py` — zero results in async methods
- [ ] `grep -n "threading.Lock" execution_engine.py` — zero results
- [ ] `grep -n "open(" risk_manager.py` — zero results in DRC (replaced by aiofiles)
- [ ] `grep -n "asyncio.CancelledError" bybit_client.py` — `raise` present in exception handlers
- [ ] App launches; waterfall button works; run button re-enables after scan
- [ ] Live path: `AsyncBybitClient.ping()` returns True against testnet

---

## 9. Risk Acceptance Criteria

Phase C is complete when:
1. All 26 `test_phase_c.py` tests pass.
2. No `threading.Lock` in `execution_engine.py`.
3. No `time.sleep()` in any async method across all three files.
4. `DynamicRiskController._load_json` uses `aiofiles.open`, not `open()`.
5. All three files parse cleanly: `python -c "import ast; ast.parse(open(f).read())"`.
6. Existing Phase B tests (`test_event_bus.py`) still 39/39 GREEN.
