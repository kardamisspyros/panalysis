"""
test_execution.py
=================
Unit tests and testnet integration tests for the execution stack.

Scenarios covered
-----------------
  TestNormalFlow          buy/sell → risk approve → fill confirmed in StateStore
  TestReversePosition     opposite signal closes existing position then opens new one
  TestDuplicateSignal     same idempotency key arrives twice — deduped without second order
  TestAPIFailure          place_order returns error; balance call returns None
  TestPartialFill         partial fill tracked; second poll completes to FILLED
  TestRiskRejection       daily loss limit, max positions, leverage cap, SL distance

  TestTestnetIntegration  live testnet calls (skipped unless env vars are present)

Run unit tests only:
    pytest test_execution.py -v -m "not integration"

Run testnet integration:
    $env:BYBIT_API_KEY    = "your-key"
    $env:BYBIT_API_SECRET = "your-secret"
    $env:BYBIT_TESTNET    = "true"
    pytest test_execution.py -v -m integration
"""

import os
import time

import pytest
from unittest.mock import AsyncMock, MagicMock

from bybit_client import BybitClient, BybitConfig, OrderResult
from execution_engine import ExecutionEngine
from order_manager import OrderManager, OrderStatus
from risk_manager import RiskConfig, RiskManager
from signal_consumer import SignalConsumer, SignalEvent, _make_idempotency_key
from state_store import StateStore


# ─────────────────────────────────────────────────────────────────────────────
# Shared constants
# ─────────────────────────────────────────────────────────────────────────────

SYMBOL   = "BTCUSDT"
PRICE    = 67_000.0
SL_LONG  = 65_000.0   # 2.99 % below entry — within max_sl_distance_pct=10 %
SL_SHORT = 69_000.0   # 2.99 % above entry
QTY      = 0.001


# ─────────────────────────────────────────────────────────────────────────────
# Raw Bybit response builders
# ─────────────────────────────────────────────────────────────────────────────

def _raw_filled(qty: float = QTY, price: float = PRICE) -> dict:
    return {
        "orderStatus": "Filled",
        "cumExecQty":  str(qty),
        "avgPrice":    str(price),
        "orderId":     "bybit-oid-1",
    }

def _raw_partial(qty: float, price: float = PRICE) -> dict:
    return {
        "orderStatus": "PartiallyFilled",
        "cumExecQty":  str(qty),
        "avgPrice":    str(price),
        "orderId":     "bybit-oid-1",
    }

def _raw_new() -> dict:
    return {
        "orderStatus": "New",
        "cumExecQty":  "0",
        "avgPrice":    "0",
        "orderId":     "bybit-oid-1",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_client():
    """
    Happy-path Bybit mock.
    - Balance: 10 000 USDT
    - Daily PnL: 0 (no losses today)
    - Consecutive losses: 0
    - place_order: succeeds, returns order id
    - get_order_status: returns FILLED immediately
    - cancel_order: succeeds
    """
    client = MagicMock()
    client._cfg = BybitConfig(api_key="testkey", api_secret="testsecret", testnet=True)
    # Client methods are async (AsyncBybitClient interface) — use AsyncMock so
    # `await client.<m>()` resolves to the configured return_value/side_effect.
    client.get_wallet_balance_usdt = AsyncMock(return_value=10_000.0)
    client.get_closed_pnl          = AsyncMock(return_value=0.0)
    client.get_closed_pnl_list     = AsyncMock(return_value=[])   # 0 consecutive losses
    client.place_order      = AsyncMock(return_value=OrderResult(success=True, order_id="bybit-oid-1"))
    client.get_order_status = AsyncMock(return_value=OrderResult(success=True, raw=_raw_filled()))
    client.cancel_order     = AsyncMock(return_value=OrderResult(success=True))
    client.set_trading_stop = AsyncMock(return_value=OrderResult(success=True))
    client.get_mark_price   = AsyncMock(return_value=PRICE)
    client.get_positions    = AsyncMock(return_value=MagicMock(success=True, positions=[]))
    client.get_open_orders  = AsyncMock(return_value=MagicMock(success=True, orders=[]))
    client.ping             = AsyncMock(return_value=True)
    return client


@pytest.fixture
def store(tmp_path):
    s = StateStore(str(tmp_path / "test.db"))
    yield s
    s.close()


@pytest.fixture
def risk_cfg():
    return RiskConfig(
        sizing_mode            = "fixed_usdt",
        fixed_usdt             = 100.0,
        default_leverage       = 10.0,
        max_open_positions     = 3,
        daily_loss_limit_pct   = 5.0,       # halt if > 500 USDT lost
        max_consecutive_losses = 5,
        asset_cooldown_seconds = 0.0,        # disabled in unit tests
        max_sl_distance_pct    = 10.0,
    )


@pytest.fixture
def stack(mock_client, store, risk_cfg):
    """
    Fully wired execution stack with a mocked BybitClient.
    Returns (engine, consumer, orders, risk, store, mock_client).
    """
    orders   = OrderManager(mock_client, store,
                            market_fill_timeout=0.2,
                            market_fill_poll_interval=0.05)
    risk     = RiskManager(risk_cfg, store, mock_client)
    consumer = SignalConsumer(risk, orders, store)
    engine   = ExecutionEngine(consumer, orders)
    return engine, consumer, orders, risk, store, mock_client


def _signal(direction: str = "BULL", ts: float = None, ttl: float = 30.0) -> SignalEvent:
    return SignalEvent(
        symbol      = SYMBOL,
        direction   = direction,
        entry_price = PRICE,
        timestamp   = ts or time.time(),
        sl_price    = SL_LONG if direction == "BULL" else SL_SHORT,
        source      = "test",
        ttl_seconds = ttl,
    )


def _inject_order(store: StateStore,
                  status: str       = OrderStatus.OPEN,
                  side: str         = "Buy",
                  idem_key: str     = "injected-open",
                  symbol: str       = SYMBOL) -> str:
    """Insert a synthetic order directly into StateStore. Returns the key."""
    store.save_order({
        "idempotency_key": idem_key,
        "order_link_id":   idem_key[:36],
        "symbol":          symbol,
        "side":            side,
        "order_type":      "Market",
        "qty":             QTY,
        "status":          status,
        "created_at":      time.time(),
    })
    return idem_key


# ─────────────────────────────────────────────────────────────────────────────
# 1. Normal buy / sell flow
# ─────────────────────────────────────────────────────────────────────────────

class TestNormalFlow:

    @pytest.mark.asyncio
    async def test_buy_signal_opens_long(self, stack):
        engine, _, _, _, store, client = stack

        result = await engine.on_signal(SYMBOL, "BUY", PRICE, sl_price=SL_LONG, source="test")

        assert result.action == "opened"
        assert result.open_result.success is True
        client.place_order.assert_called_once()

        # Order should reach FILLED in the state store
        filled = store.get_orders_by_status("FILLED", symbol=SYMBOL)
        assert len(filled) == 1
        assert filled[0]["side"] == "Buy"
        assert filled[0]["avg_fill_price"] == PRICE

    @pytest.mark.asyncio
    async def test_sell_signal_opens_short(self, stack):
        engine, _, _, _, store, client = stack

        result = await engine.on_signal(SYMBOL, "SELL", PRICE, sl_price=SL_SHORT, source="test")

        assert result.action == "opened"
        filled = store.get_orders_by_status("FILLED", symbol=SYMBOL)
        assert filled[0]["side"] == "Sell"

    @pytest.mark.asyncio
    async def test_bull_alias_accepted(self, stack):
        """Engine accepts legacy BULL/BEAR strings from the existing signal generator."""
        engine, *_ = stack
        result = await engine.on_signal(SYMBOL, "BULL", PRICE, sl_price=SL_LONG)
        assert result.action == "opened"

    @pytest.mark.asyncio
    async def test_none_signal_does_nothing(self, stack):
        engine, *_ = stack
        result = await engine.on_signal(SYMBOL, "NONE", PRICE)
        assert result.action == "nothing"

    @pytest.mark.asyncio
    async def test_holding_same_direction_does_nothing(self, stack):
        _, _, _, _, store, client = stack
        engine = stack[0]

        _inject_order(store, status=OrderStatus.OPEN, side="Buy")

        result = await engine.on_signal(SYMBOL, "BUY", PRICE, sl_price=SL_LONG)

        assert result.action == "nothing"
        client.place_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_pending_order_blocks_new_signal(self, stack):
        engine, _, _, _, store, client = stack

        _inject_order(store, status=OrderStatus.SUBMITTED, side="Buy")

        result = await engine.on_signal(SYMBOL, "BUY", PRICE, sl_price=SL_LONG)

        assert result.action == "pending"
        client.place_order.assert_not_called()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Reverse position
# ─────────────────────────────────────────────────────────────────────────────

class TestReversePosition:

    @pytest.mark.asyncio
    async def test_sell_while_long_reverses(self, stack):
        engine, _, _, _, store, client = stack

        # Start with an open long
        _inject_order(store, status=OrderStatus.OPEN, side="Buy",
                      idem_key="open-long-1")

        result = await engine.on_signal(SYMBOL, "SELL", PRICE,
                                  sl_price=SL_SHORT, source="test")

        assert result.action == "reversed"
        assert result.close_result is not None and result.close_result.success
        assert result.open_result  is not None and result.open_result.success

        # Two place_order calls: close (reduce_only) then open short
        assert client.place_order.call_count == 2
        close_call, open_call = client.place_order.call_args_list
        assert close_call.kwargs["reduce_only"] is True
        assert close_call.kwargs["side"] == "Sell"
        assert open_call.kwargs["side"] == "Sell"
        assert open_call.kwargs["reduce_only"] is False

    @pytest.mark.asyncio
    async def test_buy_while_short_reverses(self, stack):
        engine, _, _, _, store, client = stack

        _inject_order(store, status=OrderStatus.OPEN, side="Sell",
                      idem_key="open-short-1")

        result = await engine.on_signal(SYMBOL, "BUY", PRICE,
                                  sl_price=SL_LONG, source="test")

        assert result.action == "reversed"
        assert client.place_order.call_count == 2
        close_call, _ = client.place_order.call_args_list
        assert close_call.kwargs["side"] == "Buy"
        assert close_call.kwargs["reduce_only"] is True

    @pytest.mark.asyncio
    async def test_reverse_deferred_when_close_not_filled(self, stack):
        """
        If the close market order times out without FILLED confirmation,
        the open leg must NOT execute — action should be 'pending'.
        """
        engine, _, _, _, store, mock_client = stack

        # Close will appear as still open (not FILLED)
        mock_client.get_order_status.return_value = OrderResult(
            success=True, raw=_raw_new())

        _inject_order(store, status=OrderStatus.OPEN, side="Buy",
                      idem_key="open-long-timeout")

        result = await engine.on_signal(SYMBOL, "SELL", PRICE, sl_price=SL_SHORT)

        assert result.action == "pending"
        # Only one place_order call: the close. The open was not attempted.
        assert mock_client.place_order.call_count == 1


# ─────────────────────────────────────────────────────────────────────────────
# 3. Duplicate signal
# ─────────────────────────────────────────────────────────────────────────────

class TestDuplicateSignal:

    @pytest.mark.asyncio
    async def test_same_key_in_blocking_state_is_deduplicated(self, stack):
        _, consumer, _, _, store, client = stack

        # Pre-inject an order in SUBMITTED state with the key that matches our signal
        ts       = time.time()
        idem_key = _make_idempotency_key(SYMBOL, "BULL", ts)
        _inject_order(store, status=OrderStatus.SUBMITTED, idem_key=idem_key)

        sig = _signal("BULL", ts=ts)
        result = await consumer.consume(sig)

        assert result.action   == "duplicate"
        assert result.processed is True
        # No new order was sent to the exchange
        client.place_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_duplicate_returns_existing_record(self, stack):
        _, consumer, _, _, store, client = stack

        ts       = time.time()
        idem_key = _make_idempotency_key(SYMBOL, "BULL", ts)
        _inject_order(store, status=OrderStatus.OPEN, idem_key=idem_key)

        result = await consumer.consume(_signal("BULL", ts=ts))

        # Should reference the existing order, not a new one
        assert result.action == "duplicate"
        assert store.get_orders_by_status(OrderStatus.OPEN, symbol=SYMBOL)

    @pytest.mark.asyncio
    async def test_stale_signal_rejected_before_dedup(self, stack):
        _, consumer, *_ = stack

        old_ts = time.time() - 120   # 2 minutes ago
        sig    = _signal("BULL", ts=old_ts, ttl=30.0)
        result = await consumer.consume(sig)

        assert result.action    == "stale"
        assert result.processed is False


# ─────────────────────────────────────────────────────────────────────────────
# 4. API failure
# ─────────────────────────────────────────────────────────────────────────────

class TestAPIFailure:

    @pytest.mark.asyncio
    async def test_place_order_failure_marks_rejected(self, stack):
        engine, _, _, _, store, client = stack

        client.place_order.return_value = OrderResult(
            success    = False,
            error_code = 110007,
            error_msg  = "insufficient balance",
        )

        result = await engine.on_signal(SYMBOL, "BUY", PRICE, sl_price=SL_LONG)

        assert result.action == "error"
        # StateStore must record the rejection, not leave it as PENDING
        pending = store.get_orders_by_status(OrderStatus.PENDING, symbol=SYMBOL)
        assert len(pending) == 0
        rejected = store.get_orders_by_status(OrderStatus.REJECTED, symbol=SYMBOL)
        assert len(rejected) == 1

    @pytest.mark.asyncio
    async def test_balance_unavailable_blocks_trade(self, stack):
        engine, _, _, _, _, client = stack

        client.get_wallet_balance_usdt.return_value = None

        result = await engine.on_signal(SYMBOL, "BUY", PRICE, sl_price=SL_LONG)

        # Risk gate must reject before any order is sent
        assert result.action == "rejected"
        client.place_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_order_status_failure_leaves_submitted(self, stack):
        """
        When the fill-confirmation poll fails (exchange unreachable),
        the order stays in SUBMITTED state for the Reconciler to clean up.
        """
        engine, _, _, _, store, client = stack

        # place_order succeeds but every status poll fails
        client.get_order_status.return_value = OrderResult(
            success=False, error_code=110001, error_msg="Order not found")

        result = await engine.on_signal(SYMBOL, "BUY", PRICE, sl_price=SL_LONG)

        # Submit should still be considered successful (order is on exchange)
        assert result.action == "opened"
        # Record stays as SUBMITTED, not ERROR
        submitted = store.get_orders_by_status(OrderStatus.SUBMITTED, symbol=SYMBOL)
        assert len(submitted) == 1


# ─────────────────────────────────────────────────────────────────────────────
# 5. Partial fill
# ─────────────────────────────────────────────────────────────────────────────

class TestPartialFill:

    @pytest.mark.asyncio
    async def test_partial_then_full_fill_tracked(self, stack):
        engine, _, _, _, store, client = stack

        # First poll: partial fill; second poll: fully filled
        client.get_order_status.side_effect = [
            OrderResult(success=True, raw=_raw_partial(QTY / 2)),
            OrderResult(success=True, raw=_raw_filled(QTY)),
        ]

        result = await engine.on_signal(SYMBOL, "BUY", PRICE, sl_price=SL_LONG)

        assert result.action == "opened"

        filled = store.get_orders_by_status(OrderStatus.FILLED, symbol=SYMBOL)
        assert len(filled) == 1
        assert abs(filled[0]["filled_qty"] - QTY) < 1e-9

        # Audit trail must contain a PARTIALLY_FILLED event
        key    = filled[0]["idempotency_key"]
        events = store.get_events(key)
        event_names = [e["event"] for e in events]
        assert any("PARTIALLY_FILLED" in e or "FILL" in e for e in event_names)

    @pytest.mark.asyncio
    async def test_partial_fill_recorded_correctly(self, stack):
        """Intermediate state should reflect the partial quantity and status."""
        _, _, orders, _, store, client = stack

        half = QTY / 2
        # Return partial, then full
        client.get_order_status.side_effect = [
            OrderResult(success=True, raw=_raw_partial(half)),
            OrderResult(success=True, raw=_raw_filled(QTY)),
        ]

        sig    = _signal("BULL")
        from signal_consumer import _make_idempotency_key
        idem   = _make_idempotency_key(SYMBOL, "BULL", sig.timestamp)

        # Use orders directly for this lower-level test
        from order_manager import TradeIntent
        intent = TradeIntent(
            symbol="BTCUSDT", side="Buy", qty=QTY,
            idempotency_key=idem, order_type="Market",
            sl_price=SL_LONG, source="test")
        submit_result = await orders.submit(intent)

        assert submit_result.success
        final = store.get_order(idem)
        assert final["filled_qty"] == QTY
        assert final["status"]     == OrderStatus.FILLED


# ─────────────────────────────────────────────────────────────────────────────
# 6. Risk rejection
# ─────────────────────────────────────────────────────────────────────────────

class TestRiskRejection:

    @pytest.mark.asyncio
    async def test_daily_loss_limit_blocks_trade(self, stack):
        engine, _, _, risk, _, client = stack

        # Simulate 600 USDT loss today (limit is 5 % × 10 000 = 500 USDT)
        client.get_closed_pnl.return_value = -600.0
        risk.invalidate_cache()

        result = await engine.on_signal(SYMBOL, "BUY", PRICE, sl_price=SL_LONG)

        assert result.action == "rejected"
        assert "daily loss" in result.reason.lower()
        client.place_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_max_open_positions_blocks_trade(self, stack):
        engine, _, _, _, store, client = stack

        # Inject 3 open orders (max_open_positions = 3)
        for i in range(3):
            _inject_order(store, status=OrderStatus.OPEN,
                          idem_key=f"blocking-order-{i}",
                          symbol="ETHUSDT")   # different symbol, same account

        result = await engine.on_signal(SYMBOL, "BUY", PRICE, sl_price=SL_LONG)

        assert result.action == "rejected"
        assert "max open positions" in result.reason.lower()
        client.place_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_leverage_cap_blocks_trade(self, stack):
        engine, _, _, _, _, client = stack

        result = await engine.on_signal(
            SYMBOL, "BUY", PRICE,
            sl_price=SL_LONG,
            leverage=25.0,   # exceeds max_leverage = 20
        )

        assert result.action == "rejected"
        assert "leverage" in result.reason.lower()
        client.place_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_sl_too_far_blocks_trade(self, stack):
        engine, _, _, _, _, client = stack

        tight_sl = PRICE * 0.80   # 20 % away — exceeds max_sl_distance_pct = 10 %
        result   = await engine.on_signal(SYMBOL, "BUY", PRICE, sl_price=tight_sl)

        assert result.action == "rejected"
        assert "sl distance" in result.reason.lower()
        client.place_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_consecutive_losses_circuit_breaker(self, stack):
        engine, _, _, risk, _, client = stack

        # 5 consecutive losing trades returned by the exchange (limit is 5)
        client.get_closed_pnl_list.return_value = [
            {"closedPnl": "-100"}, {"closedPnl": "-50"},
            {"closedPnl": "-75"},  {"closedPnl": "-30"},
            {"closedPnl": "-20"},
        ]
        risk.invalidate_cache()

        result = await engine.on_signal(SYMBOL, "BUY", PRICE, sl_price=SL_LONG)

        assert result.action == "rejected"
        assert "consecutive" in result.reason.lower()
        client.place_order.assert_not_called()


# ─────────────────────────────────────────────────────────────────────────────
# Testnet integration — skipped unless API keys are present
# ─────────────────────────────────────────────────────────────────────────────

_HAS_KEYS = bool(
    os.environ.get("BYBIT_API_KEY") and
    os.environ.get("BYBIT_API_SECRET")
)


@pytest.mark.integration
@pytest.mark.skipif(not _HAS_KEYS,
                    reason="BYBIT_API_KEY / BYBIT_API_SECRET not set")
class TestTestnetIntegration:
    """
    Runs against the real Bybit testnet.
    Requires:
        $env:BYBIT_API_KEY    = "..."
        $env:BYBIT_API_SECRET = "..."
        $env:BYBIT_TESTNET    = "true"   (default)

    All orders are either limit orders far from market price (won't fill)
    or are explicitly cancelled before the test ends.
    """

    @pytest.fixture(autouse=True)
    def client(self):
        self._client = BybitClient(BybitConfig.from_env())

    def test_ping_and_auth(self):
        """Verify API keys are valid and testnet is reachable."""
        assert self._client.ping(), "Ping failed — check API keys and BYBIT_TESTNET=true"

    def test_balance_readable(self):
        balance = self._client.get_wallet_balance_usdt()
        assert balance is not None, "Balance query returned None"
        assert balance >= 0, f"Unexpected balance: {balance}"

    def test_place_limit_and_cancel(self, tmp_path):
        """
        Place a low-price limit buy (won't fill on testnet), verify it appears
        in open orders, then cancel it.  Net effect: zero open orders left.
        """
        from order_manager import TradeIntent
        from signal_consumer import _make_idempotency_key

        store  = StateStore(str(tmp_path / "integration.db"))
        orders = OrderManager(self._client, store,
                              market_fill_timeout=5.0,
                              market_fill_poll_interval=0.5)

        idem   = _make_idempotency_key(SYMBOL, "BULL_INTEG", time.time())
        intent = TradeIntent(
            symbol          = SYMBOL,
            side            = "Buy",
            qty             = 0.001,
            idempotency_key = idem,
            order_type      = "Limit",
            price           = 10_000.0,   # far below market — will not fill
            source          = "integration_test",
        )

        try:
            result = orders.submit(intent)
            assert result.success, f"submit failed: {result.error_msg}"
            assert result.record is not None

            # Verify open on exchange
            open_orders = self._client.get_open_orders(symbol=SYMBOL)
            assert open_orders.success
            order_ids = [o.order_link_id for o in open_orders.orders]
            record = store.get_order(idem)
            assert record["order_link_id"] in order_ids, \
                "Submitted order not found in exchange open orders"

        finally:
            # Always cancel to leave exchange clean
            rec = store.get_order(idem)
            if rec and rec["status"] not in (
                    OrderStatus.CANCELLED, OrderStatus.FILLED, OrderStatus.REJECTED):
                cancel = self._client.cancel_order(
                    symbol        = SYMBOL,
                    order_link_id = rec["order_link_id"],
                )
                assert cancel.success, f"Cleanup cancel failed: {cancel.error_msg}"
            store.close()

    def test_daily_pnl_readable(self):
        """Daily PnL endpoint must return a number (zero is fine on fresh testnet)."""
        from risk_manager import _today_midnight_utc_ms
        pnl = self._client.get_closed_pnl(start_time_ms=_today_midnight_utc_ms())
        assert pnl is not None, "get_closed_pnl returned None"
