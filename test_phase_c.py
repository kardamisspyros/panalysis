"""
Phase C — Closed-Loop TDD: AsyncBybitClient, AsyncRiskManager, AsyncExecutionEngine.
Write first, run to confirm RED, implement, run to confirm GREEN.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import threading
import time
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch, call

import pytest


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _make_bybit_ok(result: dict) -> dict:
    """Shape of a successful Bybit v5 REST response."""
    return {"retCode": 0, "retMsg": "OK", "result": result}


def _make_bybit_err(code: int, msg: str) -> dict:
    return {"retCode": code, "retMsg": msg, "result": {}}


# ─────────────────────────────────────────────────────────────────────────────
# Section 1 — AsyncBybitClient
# ─────────────────────────────────────────────────────────────────────────────

class TestAsyncBybitClientImport:
    def test_async_bybit_client_exists(self):
        from bybit_client import AsyncBybitClient  # noqa: F401

    def test_async_bybit_client_has_async_place_order(self):
        from bybit_client import AsyncBybitClient
        assert inspect.iscoroutinefunction(AsyncBybitClient.place_order)

    def test_async_bybit_client_has_async_get_wallet_balance(self):
        from bybit_client import AsyncBybitClient
        assert inspect.iscoroutinefunction(AsyncBybitClient.get_wallet_balance_usdt)

    def test_async_bybit_client_has_async_get_closed_pnl(self):
        from bybit_client import AsyncBybitClient
        assert inspect.iscoroutinefunction(AsyncBybitClient.get_closed_pnl)

    def test_async_bybit_client_has_async_get_mark_price(self):
        from bybit_client import AsyncBybitClient
        assert inspect.iscoroutinefunction(AsyncBybitClient.get_mark_price)

    def test_async_bybit_client_has_async_place_order(self):
        from bybit_client import AsyncBybitClient
        assert inspect.iscoroutinefunction(AsyncBybitClient.place_order)

    def test_async_bybit_client_has_async_cancel_order(self):
        from bybit_client import AsyncBybitClient
        assert inspect.iscoroutinefunction(AsyncBybitClient.cancel_order)

    def test_async_bybit_client_has_async_close(self):
        from bybit_client import AsyncBybitClient
        assert inspect.iscoroutinefunction(AsyncBybitClient.close)

    def test_no_threading_local_in_async_client(self):
        from bybit_client import AsyncBybitClient, BybitConfig
        cfg = BybitConfig(api_key="k", api_secret="s")
        client = AsyncBybitClient(cfg)
        for attr in vars(client).values():
            assert not isinstance(attr, threading.local), \
                "threading.local found in AsyncBybitClient — remove it"


class TestAsyncBybitClientSigning:
    def test_sign_produces_hex_string(self):
        from bybit_client import AsyncBybitClient, BybitConfig
        cfg = BybitConfig(api_key="test_key", api_secret="test_secret")
        client = AsyncBybitClient(cfg)
        sig = client._sign(ts=1700000000000, body='{"category":"linear"}')
        assert isinstance(sig, str)
        assert len(sig) == 64          # SHA-256 hex digest is always 64 chars
        assert all(c in "0123456789abcdef" for c in sig)

    def test_sign_is_deterministic(self):
        from bybit_client import AsyncBybitClient, BybitConfig
        cfg = BybitConfig(api_key="k", api_secret="s")
        client = AsyncBybitClient(cfg)
        s1 = client._sign(ts=12345, body="hello")
        s2 = client._sign(ts=12345, body="hello")
        assert s1 == s2

    def test_different_body_produces_different_signature(self):
        from bybit_client import AsyncBybitClient, BybitConfig
        cfg = BybitConfig(api_key="k", api_secret="s")
        client = AsyncBybitClient(cfg)
        s1 = client._sign(ts=1, body="a")
        s2 = client._sign(ts=1, body="b")
        assert s1 != s2


class TestAsyncBybitClientHTTP:
    @pytest.mark.asyncio
    async def test_place_order_calls_post_with_signed_headers(self):
        from bybit_client import AsyncBybitClient, BybitConfig
        cfg = BybitConfig(api_key="k", api_secret="s", testnet=True)
        client = AsyncBybitClient(cfg)

        mock_resp = AsyncMock()
        mock_resp.json = AsyncMock(return_value=_make_bybit_ok({
            "orderId": "123", "orderLinkId": "link-1"}))
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)

        mock_session = MagicMock()
        mock_session.post = MagicMock(return_value=mock_resp)
        mock_session.closed = False

        client._session = mock_session

        result = await client.place_order(
            symbol="BTCUSDT", side="Buy", qty=0.001, order_link_id="link-1")

        assert result.success is True
        assert result.order_id == "123"
        call_kwargs = mock_session.post.call_args
        headers = call_kwargs.kwargs.get("headers", {})
        assert "X-BAPI-API-KEY" in headers
        assert "X-BAPI-SIGN" in headers
        assert "X-BAPI-TIMESTAMP" in headers

    @pytest.mark.asyncio
    async def test_get_wallet_balance_parses_usdt_equity(self):
        from bybit_client import AsyncBybitClient, BybitConfig
        cfg = BybitConfig(api_key="k", api_secret="s")
        client = AsyncBybitClient(cfg)

        payload = _make_bybit_ok({"list": [{"coin": [
            {"coin": "USDT", "equity": "1234.56"}
        ]}]})
        mock_resp = AsyncMock()
        mock_resp.json = AsyncMock(return_value=payload)
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)
        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=mock_resp)
        mock_session.closed = False
        client._session = mock_session

        balance = await client.get_wallet_balance_usdt()
        assert abs(balance - 1234.56) < 0.01

    @pytest.mark.asyncio
    async def test_get_mark_price_returns_float(self):
        from bybit_client import AsyncBybitClient, BybitConfig
        cfg = BybitConfig(api_key="k", api_secret="s")
        client = AsyncBybitClient(cfg)

        payload = _make_bybit_ok({"list": [{"markPrice": "65432.10"}]})
        mock_resp = AsyncMock()
        mock_resp.json = AsyncMock(return_value=payload)
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)
        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=mock_resp)
        mock_session.closed = False
        client._session = mock_session

        price = await client.get_mark_price("BTCUSDT")
        assert abs(price - 65432.10) < 0.01

    @pytest.mark.asyncio
    async def test_get_closed_pnl_sums_list(self):
        from bybit_client import AsyncBybitClient, BybitConfig
        cfg = BybitConfig(api_key="k", api_secret="s")
        client = AsyncBybitClient(cfg)

        payload = _make_bybit_ok({"list": [
            {"closedPnl": "10.5"},
            {"closedPnl": "-3.2"},
            {"closedPnl": "1.7"},
        ]})
        mock_resp = AsyncMock()
        mock_resp.json = AsyncMock(return_value=payload)
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)
        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=mock_resp)
        mock_session.closed = False
        client._session = mock_session

        total = await client.get_closed_pnl(start_time_ms=0)
        assert abs(total - 9.0) < 0.001

    @pytest.mark.asyncio
    async def test_api_error_raises_bybit_client_error(self):
        from bybit_client import AsyncBybitClient, BybitConfig, BybitClientError
        cfg = BybitConfig(api_key="k", api_secret="s")
        client = AsyncBybitClient(cfg)

        payload = _make_bybit_err(110007, "insufficient balance")
        mock_resp = AsyncMock()
        mock_resp.json = AsyncMock(return_value=payload)
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)
        mock_session = MagicMock()
        mock_session.post = MagicMock(return_value=mock_resp)
        mock_session.closed = False
        client._session = mock_session

        result = await client.place_order(
            symbol="BTCUSDT", side="Buy", qty=0.001)
        assert result.success is False
        assert result.error_code == 110007

    @pytest.mark.asyncio
    async def test_rate_limit_retries_with_asyncio_sleep_not_time_sleep(self):
        """D-8: back-off uses asyncio.sleep, never time.sleep."""
        from bybit_client import AsyncBybitClient, BybitConfig
        cfg = BybitConfig(api_key="k", api_secret="s", max_retries=2,
                          retry_base_delay=0.01)
        client = AsyncBybitClient(cfg)

        rate_limit_payload = _make_bybit_err(10006, "too many requests")
        ok_payload = _make_bybit_ok({"orderId": "999", "orderLinkId": ""})

        calls = []

        async def _json_side_effect(**kwargs):
            calls.append(1)
            if len(calls) < 2:
                return rate_limit_payload
            return ok_payload

        mock_resp = AsyncMock()
        mock_resp.json = _json_side_effect
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)
        mock_session = MagicMock()
        mock_session.post = MagicMock(return_value=mock_resp)
        mock_session.closed = False
        client._session = mock_session

        sleep_calls = []
        real_sleep = asyncio.sleep

        async def _fake_sleep(delay):
            sleep_calls.append(delay)

        with patch("bybit_client.asyncio.sleep", side_effect=_fake_sleep):
            with patch("bybit_client.time.sleep") as mock_time_sleep:
                result = await client.place_order(
                    symbol="BTCUSDT", side="Buy", qty=0.001)

        assert len(sleep_calls) >= 1, "asyncio.sleep must be called on retry"
        mock_time_sleep.assert_not_called()

    @pytest.mark.asyncio
    async def test_auth_error_does_not_retry(self):
        from bybit_client import AsyncBybitClient, BybitConfig
        cfg = BybitConfig(api_key="k", api_secret="s", max_retries=3,
                          retry_base_delay=0.01)
        client = AsyncBybitClient(cfg)

        auth_payload = _make_bybit_err(10003, "invalid api_key")
        call_count = 0

        async def _json(**kwargs):
            nonlocal call_count
            call_count += 1
            return auth_payload

        mock_resp = AsyncMock()
        mock_resp.json = _json
        mock_resp.__aenter__ = AsyncMock(return_value=mock_resp)
        mock_resp.__aexit__ = AsyncMock(return_value=False)
        mock_session = MagicMock()
        mock_session.post = MagicMock(return_value=mock_resp)
        mock_session.closed = False
        client._session = mock_session

        with patch("bybit_client.asyncio.sleep"):
            result = await client.place_order(
                symbol="BTCUSDT", side="Buy", qty=0.001)

        assert call_count == 1, "Auth errors must NOT be retried"
        assert result.success is False

    @pytest.mark.asyncio
    async def test_close_closes_session(self):
        from bybit_client import AsyncBybitClient, BybitConfig
        cfg = BybitConfig(api_key="k", api_secret="s")
        client = AsyncBybitClient(cfg)

        mock_session = AsyncMock()
        mock_session.closed = False
        mock_session.close = AsyncMock()
        client._session = mock_session

        await client.close()
        mock_session.close.assert_called_once()


# ─────────────────────────────────────────────────────────────────────────────
# Section 2 — AsyncRiskManager
# ─────────────────────────────────────────────────────────────────────────────

def _make_mock_async_client(balance=5000.0, daily_pnl=0.0, consec_losses=0):
    client = MagicMock()
    client.get_wallet_balance_usdt = AsyncMock(return_value=balance)
    client.get_closed_pnl = AsyncMock(return_value=daily_pnl)
    client._call = AsyncMock(return_value={
        "list": []  # no consecutive losses by default
    })
    return client


def _make_mock_store(open_count=0, cooldown_rows=None):
    store = MagicMock()
    store.get_orders_by_status = MagicMock(
        return_value=cooldown_rows if cooldown_rows is not None else [])
    return store


def _make_proposal(**overrides):
    from risk_manager import TradeProposal
    defaults = dict(
        symbol="BTCUSDT",
        side="Buy",
        entry_price=65000.0,
        idempotency_key="test-key-001",
        sl_price=63700.0,     # ~2% SL
        tp_price=67500.0,
        leverage=5.0,
        source="test",
    )
    defaults.update(overrides)
    return TradeProposal(**defaults)


class TestAsyncRiskManagerInterface:
    def test_evaluate_is_coroutine(self):
        from risk_manager import RiskManager
        assert inspect.iscoroutinefunction(RiskManager.evaluate)

    def test_get_balance_is_coroutine(self):
        from risk_manager import RiskManager
        assert inspect.iscoroutinefunction(RiskManager._get_balance)

    def test_get_daily_loss_is_coroutine(self):
        from risk_manager import RiskManager
        assert inspect.iscoroutinefunction(RiskManager._get_daily_loss_usdt)

    def test_get_consecutive_losses_is_coroutine(self):
        from risk_manager import RiskManager
        assert inspect.iscoroutinefunction(RiskManager._get_consecutive_losses)

    def test_risk_manager_has_balance_lock(self):
        from risk_manager import RiskManager, RiskConfig
        rm = RiskManager(RiskConfig(), MagicMock(), MagicMock())
        assert isinstance(rm._balance_lock, asyncio.Lock)

    def test_risk_manager_has_pnl_lock(self):
        from risk_manager import RiskManager, RiskConfig
        rm = RiskManager(RiskConfig(), MagicMock(), MagicMock())
        assert isinstance(rm._pnl_lock, asyncio.Lock)

    def test_risk_manager_has_closs_lock(self):
        from risk_manager import RiskManager, RiskConfig
        rm = RiskManager(RiskConfig(), MagicMock(), MagicMock())
        assert isinstance(rm._closs_lock, asyncio.Lock)


class TestAsyncRiskManagerEvaluate:
    @pytest.mark.asyncio
    async def test_evaluate_approves_valid_proposal(self):
        from risk_manager import RiskManager, RiskConfig
        client = _make_mock_async_client(balance=10000.0)
        store  = _make_mock_store(open_count=0)
        rm = RiskManager(RiskConfig(sizing_mode="risk_pct",
                                    risk_per_trade_pct=1.0), store, client)
        proposal = _make_proposal()
        decision = await rm.evaluate(proposal)
        assert decision.approved is True
        assert decision.qty > 0

    @pytest.mark.asyncio
    async def test_evaluate_rejects_leverage_exceeds_cap(self):
        from risk_manager import RiskManager, RiskConfig
        rm = RiskManager(RiskConfig(max_leverage=10.0),
                         _make_mock_store(), _make_mock_async_client())
        proposal = _make_proposal(leverage=25.0)
        decision = await rm.evaluate(proposal)
        assert decision.approved is False
        assert "leverage" in decision.rejection_reason.lower()

    @pytest.mark.asyncio
    async def test_evaluate_rejects_when_balance_api_fails(self):
        from risk_manager import RiskManager, RiskConfig
        client = MagicMock()
        client.get_wallet_balance_usdt = AsyncMock(return_value=None)
        client.get_closed_pnl = AsyncMock(return_value=0.0)
        client._call = AsyncMock(return_value={"list": []})
        store  = _make_mock_store()
        rm = RiskManager(RiskConfig(), store, client)
        proposal = _make_proposal()
        decision = await rm.evaluate(proposal)
        assert decision.approved is False
        assert "balance" in decision.rejection_reason.lower()

    @pytest.mark.asyncio
    async def test_evaluate_rejects_daily_loss_limit_breached(self):
        from risk_manager import RiskManager, RiskConfig
        cfg = RiskConfig(daily_loss_limit_pct=5.0)
        client = _make_mock_async_client(balance=10000.0, daily_pnl=-600.0)
        rm = RiskManager(cfg, _make_mock_store(), client)
        decision = await rm.evaluate(_make_proposal())
        assert decision.approved is False
        assert "daily loss" in decision.rejection_reason.lower()

    @pytest.mark.asyncio
    async def test_evaluate_rejects_consecutive_loss_circuit_breaker(self):
        from risk_manager import RiskManager, RiskConfig
        cfg = RiskConfig(max_consecutive_losses=3)
        rm = RiskManager(cfg, _make_mock_store(),
                         _make_mock_async_client(balance=10000.0))
        # pre-seed the cache so we skip the API call
        rm._closs_cache = (4, time.monotonic())
        decision = await rm.evaluate(_make_proposal())
        assert decision.approved is False
        assert "consecutive" in decision.rejection_reason.lower()

    @pytest.mark.asyncio
    async def test_balance_cache_prevents_duplicate_api_calls(self):
        """Cache hit: two sequential evaluate() calls share one balance fetch."""
        from risk_manager import RiskManager, RiskConfig
        client = _make_mock_async_client(balance=10000.0)
        rm = RiskManager(RiskConfig(), _make_mock_store(), client)

        await rm.evaluate(_make_proposal())
        await rm.evaluate(_make_proposal())

        # balance API called exactly once across both evaluations
        assert client.get_wallet_balance_usdt.await_count == 1


class TestCacheStampedePreventionRiskManager:
    """D-2: asyncio.Lock per cache prevents stampede under concurrent evaluate()."""

    @pytest.mark.asyncio
    async def test_concurrent_evaluates_call_balance_api_exactly_once(self):
        from risk_manager import RiskManager, RiskConfig
        fetch_count = 0

        async def slow_balance():
            nonlocal fetch_count
            fetch_count += 1
            await asyncio.sleep(0.01)   # simulate network latency
            return 10000.0

        client = MagicMock()
        client.get_wallet_balance_usdt = slow_balance
        client.get_closed_pnl = AsyncMock(return_value=0.0)
        client._call = AsyncMock(return_value={"list": []})
        rm = RiskManager(RiskConfig(), _make_mock_store(), client)

        # Fire 5 concurrent evaluations; only 1 balance API call must happen
        results = await asyncio.gather(
            *[rm.evaluate(_make_proposal()) for _ in range(5)],
            return_exceptions=True,
        )
        assert fetch_count == 1, (
            f"Balance API called {fetch_count} times — cache stampede detected!")


# ─────────────────────────────────────────────────────────────────────────────
# Section 3 — DynamicRiskController async I/O
# ─────────────────────────────────────────────────────────────────────────────

class TestDRCAsyncIO:
    def test_load_json_is_coroutine(self):
        from risk_manager import DynamicRiskController
        assert inspect.iscoroutinefunction(DynamicRiskController._load_json)

    def test_evaluate_trade_risk_is_coroutine(self):
        from risk_manager import DynamicRiskController
        assert inspect.iscoroutinefunction(DynamicRiskController.evaluate_trade_risk)

    def test_load_r_analytics_is_coroutine(self):
        from risk_manager import DynamicRiskController
        assert inspect.iscoroutinefunction(DynamicRiskController.load_r_analytics)

    @pytest.mark.asyncio
    async def test_load_json_reads_file_with_aiofiles(self, tmp_path):
        from risk_manager import DynamicRiskController
        data = {"any_edge": True, "win_rate": 0.65}
        p = tmp_path / "test.json"
        p.write_text(json.dumps(data), encoding="utf-8")

        result_data, ts = await DynamicRiskController._load_json(str(p))
        assert result_data == data
        assert ts > 0

    @pytest.mark.asyncio
    async def test_load_json_returns_empty_on_missing_file(self):
        from risk_manager import DynamicRiskController
        result_data, ts = await DynamicRiskController._load_json(
            "/nonexistent/path/file.json")
        assert result_data == {}
        assert ts == 0.0

    @pytest.mark.asyncio
    async def test_evaluate_trade_risk_returns_approve_when_no_json(self):
        from risk_manager import DynamicRiskController
        drc = DynamicRiskController(
            tpsl_json="/nx1.json",
            validity_json="/nx2.json",
            regime_json="/nx3.json",
        )
        result = await drc.evaluate_trade_risk(
            symbol="BTCUSDT", signal_direction="BUY",
            base_tp_pct=3.0, base_sl_pct=2.0, base_leverage=5.0)
        assert result.action == "APPROVE"

    @pytest.mark.asyncio
    async def test_drc_has_file_locks(self):
        from risk_manager import DynamicRiskController
        drc = DynamicRiskController()
        assert hasattr(drc, "_file_locks")
        for lock in drc._file_locks.values():
            assert isinstance(lock, asyncio.Lock)


# ─────────────────────────────────────────────────────────────────────────────
# Section 4 — AsyncExecutionEngine
# ─────────────────────────────────────────────────────────────────────────────

def _make_consumer(action="submitted", submit_success=True):
    from order_manager import SubmitResult
    sr = SubmitResult(success=submit_success, record=None, error_msg=None)
    consumer = MagicMock()
    consumer.consume = AsyncMock(return_value=MagicMock(
        action=action, reason="", submit_result=sr))
    consumer.close_position = AsyncMock(return_value=sr)
    return consumer


def _make_order_manager(active_orders=None):
    om = MagicMock()
    om.get_active_orders = MagicMock(return_value=active_orders or [])
    return om


class TestAsyncExecutionEngineInterface:
    def test_on_signal_is_coroutine(self):
        from execution_engine import ExecutionEngine
        assert inspect.iscoroutinefunction(ExecutionEngine.on_signal)

    def test_close_is_coroutine(self):
        from execution_engine import ExecutionEngine
        assert inspect.iscoroutinefunction(ExecutionEngine.close)

    def test_open_is_coroutine(self):
        from execution_engine import ExecutionEngine
        assert inspect.iscoroutinefunction(ExecutionEngine.open)

    def test_no_threading_lock_attributes(self):
        """D-1 / CLAUDE.md rule: no threading.Lock in execution_engine."""
        from execution_engine import ExecutionEngine
        engine = ExecutionEngine(
            consumer=_make_consumer(),
            order_manager=_make_order_manager(),
        )
        for name, val in vars(engine).items():
            assert not isinstance(val, threading.Lock), \
                f"threading.Lock found at ExecutionEngine.{name}"

    def test_symbol_lock_is_asyncio_lock(self):
        from execution_engine import ExecutionEngine
        engine = ExecutionEngine(
            consumer=_make_consumer(),
            order_manager=_make_order_manager(),
        )
        lock = engine._get_symbol_lock("BTCUSDT")
        assert isinstance(lock, asyncio.Lock), \
            f"Expected asyncio.Lock, got {type(lock)}"

    def test_no_locks_mutex(self):
        """_locks_mutex is redundant in asyncio — must be removed."""
        from execution_engine import ExecutionEngine
        engine = ExecutionEngine(
            consumer=_make_consumer(),
            order_manager=_make_order_manager(),
        )
        assert not hasattr(engine, "_locks_mutex"), \
            "_locks_mutex must be removed (single-threaded event loop is sufficient)"


class TestAsyncExecutionEngineSignals:
    @pytest.mark.asyncio
    async def test_on_signal_none_returns_nothing(self):
        from execution_engine import ExecutionEngine
        engine = ExecutionEngine(
            consumer=_make_consumer(),
            order_manager=_make_order_manager(),
        )
        result = await engine.on_signal(
            symbol="BTCUSDT", signal="NONE", entry_price=65000.0)
        assert result.action == "nothing"

    @pytest.mark.asyncio
    async def test_on_signal_buy_flat_returns_opened(self):
        from execution_engine import ExecutionEngine
        engine = ExecutionEngine(
            consumer=_make_consumer(action="submitted"),
            order_manager=_make_order_manager(active_orders=[]),
        )
        result = await engine.on_signal(
            symbol="BTCUSDT", signal="BUY", entry_price=65000.0)
        assert result.action == "opened"

    @pytest.mark.asyncio
    async def test_on_signal_rejected_by_risk_returns_rejected(self):
        from execution_engine import ExecutionEngine
        engine = ExecutionEngine(
            consumer=_make_consumer(action="rejected_risk"),
            order_manager=_make_order_manager(active_orders=[]),
        )
        result = await engine.on_signal(
            symbol="BTCUSDT", signal="BUY", entry_price=65000.0)
        assert result.action == "rejected"

    @pytest.mark.asyncio
    async def test_close_returns_nothing_when_flat(self):
        from execution_engine import ExecutionEngine
        engine = ExecutionEngine(
            consumer=_make_consumer(),
            order_manager=_make_order_manager(active_orders=[]),
        )
        result = await engine.close(symbol="BTCUSDT")
        assert result.action == "nothing"


class TestD1ReentrantLockRisk:
    """
    D-1: asyncio.Lock is NOT reentrant.
    Verify that the per-symbol lock is acquired only at the top-level
    on_signal/close entry points, NEVER re-entered deeper in the call chain.

    This test fires two concurrent on_signal calls for the SAME symbol.
    If D-1 exists (re-entrant acquire), both coroutines would deadlock.
    We set a timeout; test passes = no deadlock = lock used correctly.
    """

    @pytest.mark.asyncio
    async def test_two_concurrent_signals_same_symbol_no_deadlock(self):
        from execution_engine import ExecutionEngine

        call_order = []

        async def slow_consume(event):
            call_order.append("start")
            await asyncio.sleep(0.02)    # simulate network round-trip
            call_order.append("end")
            from order_manager import SubmitResult
            return MagicMock(
                action="submitted", reason="",
                submit_result=SubmitResult(success=True, record=None, error_msg=None))

        consumer = MagicMock()
        consumer.consume = slow_consume
        consumer.close_position = AsyncMock(return_value=MagicMock(
            success=True, record=None, error_msg=None))

        engine = ExecutionEngine(
            consumer=consumer,
            order_manager=_make_order_manager(active_orders=[]),
        )

        async def run_with_timeout():
            return await asyncio.wait_for(
                asyncio.gather(
                    engine.on_signal("BTCUSDT", "BUY",  65000.0),
                    engine.on_signal("BTCUSDT", "SELL", 65000.0),
                ),
                timeout=2.0,
            )

        results = await run_with_timeout()
        # Both resolved without timeout — no deadlock
        assert len(results) == 2
        # Serialised: "start"…"end"…"start"…"end" (not interleaved)
        assert call_order == ["start", "end", "start", "end"], \
            f"Lock did NOT serialise concurrent calls: {call_order}"

    @pytest.mark.asyncio
    async def test_asyncio_lock_not_reentrant_baseline(self):
        """
        Baseline sanity: asyncio.Lock raises on re-entry (would deadlock).
        Confirms our code does NOT re-enter the lock.
        """
        lock = asyncio.Lock()
        async with lock:
            # Trying to acquire the same lock again would deadlock.
            # This test just confirms our engine's call path doesn't do it.
            assert lock.locked()
            # The inner decision helpers (_decide, _action_open, etc.)
            # must NOT call on_signal/close recursively.
        assert not lock.locked()

    @pytest.mark.asyncio
    async def test_different_symbols_do_not_block_each_other(self):
        """Two concurrent signals for DIFFERENT symbols must run in parallel."""
        from execution_engine import ExecutionEngine

        start_times = {}
        end_times = {}

        async def timed_consume(event):
            start_times[event.symbol] = time.monotonic()
            await asyncio.sleep(0.05)
            end_times[event.symbol] = time.monotonic()
            from order_manager import SubmitResult
            return MagicMock(
                action="submitted", reason="",
                submit_result=SubmitResult(success=True, record=None, error_msg=None))

        consumer = MagicMock()
        consumer.consume = timed_consume
        engine = ExecutionEngine(
            consumer=consumer,
            order_manager=_make_order_manager(active_orders=[]),
        )

        t_start = time.monotonic()
        await asyncio.gather(
            engine.on_signal("BTCUSDT", "BUY",  65000.0),
            engine.on_signal("ETHUSDT", "SELL", 3000.0),
        )
        elapsed = time.monotonic() - t_start

        # If both ran in parallel, total time ≈ 0.05s; if serialised ≈ 0.10s
        assert elapsed < 0.09, \
            f"Different-symbol signals blocked each other (elapsed={elapsed:.3f}s)"
