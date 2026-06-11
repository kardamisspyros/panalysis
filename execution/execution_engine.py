"""
execution_engine.py
===================
Orchestration layer: maps incoming signals to concrete execution decisions.

Responsibilities
----------------
- Receive a signal (BUY / SELL / NONE) for a symbol.
- Query current position state from the StateStore via OrderManager.
- Decide the correct action:
    open      — no active position, signal has a direction.
    reverse   — active position in the opposite direction.
    close     — explicit close request (via engine.close()).
    nothing   — already in same direction, or NONE signal.
    pending   — an order is already in flight; act on the next cycle.
    rejected  — RiskManager vetoed the trade.
    error     — unexpected failure during execution.
- Route every entry through SignalConsumer (risk gate → order submission).
- Route every exit through SignalConsumer.close_position() (reduce-only,
  no risk gate — you must always be able to exit).

Design principles
-----------------
- Single source of truth: position state is read from StateStore every call,
  never cached inside this class.
- Per-symbol lock: two concurrent signals for the same symbol are serialised
  so they cannot both pass the "flat" check and both open a position.
- Signal logic is kept strictly outside this module — the engine receives a
  normalised string; strategy and ML decisions live in the caller.
- Reverse is atomic from the caller's perspective: close is submitted first,
  and the open only proceeds if the close confirms as FILLED.  If the close
  is still in flight, action="pending" is returned and the next signal cycle
  will re-evaluate cleanly.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Optional

from order_manager import OrderManager, OrderRecord, OrderStatus, SubmitResult
from signal_consumer import SignalConsumer, SignalEvent

logger = logging.getLogger(__name__)

# Accepts both naming conventions from the existing engine
_SIGNAL_TO_SIDE: dict[str, str] = {
    "BUY":  "Buy",
    "BULL": "Buy",
    "SELL": "Sell",
    "BEAR": "Sell",
}

# Priority order for choosing the "most live" order when multiple exist
_STATUS_PRIORITY: dict[str, int] = {
    OrderStatus.OPEN:             0,
    OrderStatus.PARTIALLY_FILLED: 1,
    OrderStatus.SUBMITTED:        2,
    OrderStatus.PENDING:          3,
    OrderStatus.CANCELLING:       4,
}


# ── Result type ───────────────────────────────────────────────────────────────

@dataclass
class EngineResult:
    """
    Describes the outcome of one on_signal() or close() call.

    ``action`` values
    -----------------
    "opened"    New position was submitted (may still be filling).
    "reversed"  Existing position closed and opposite submitted.
    "closed"    Explicit close submitted.
    "nothing"   No action: same direction already open, or NONE signal.
    "pending"   An order is in a transitional state; try again next cycle.
    "rejected"  RiskManager refused the trade.
    "error"     An unexpected failure occurred during execution.

    ``close_result`` / ``open_result`` are populated whenever those steps ran.
    """

    action:       str
    symbol:       str
    signal:       str
    reason:       str            = ""
    close_result: Optional[SubmitResult] = None
    open_result:  Optional[SubmitResult] = None

    def __bool__(self) -> bool:
        return self.action in ("opened", "reversed", "closed")


# ── Execution Engine ──────────────────────────────────────────────────────────

class ExecutionEngine:
    """
    Maps normalised signals to execution actions.

    Parameters
    ----------
    consumer
        SignalConsumer — routes entries through risk gate and order submission.
    order_manager
        OrderManager — used to query the current position state.
    default_ttl_seconds
        How old a signal can be before it is considered stale and discarded.
        Passed to SignalEvent; the SignalConsumer enforces it.

    Decision table
    --------------
    Signal  Active position   Action
    ------  ----------------  ------
    BUY     None              open long
    BUY     long (OPEN)       nothing
    BUY     long (PENDING)    pending
    BUY     short             reverse → close short, open long
    SELL    None              open short
    SELL    short (OPEN)      nothing
    SELL    short (PENDING)   pending
    SELL    long              reverse → close long, open short
    NONE    any               nothing
    """

    def __init__(
        self,
        consumer:            SignalConsumer,
        order_manager:       OrderManager,
        default_ttl_seconds: float = 30.0,
        allow_reverse:       bool  = True,
        client               = None,
    ) -> None:
        self._consumer      = consumer
        self._orders        = order_manager
        self._ttl           = default_ttl_seconds
        self._allow_reverse = allow_reverse
        self._client        = client

        # Per-symbol asyncio.Lock: serialises concurrent on_signal/close calls per symbol.
        # No _locks_mutex needed — cooperative scheduling serialises dict writes between awaits.
        self._symbol_locks: dict[str, asyncio.Lock] = {}

    # ── Primary entry points ──────────────────────────────────────────────────

    async def on_signal(
        self,
        symbol:      str,
        signal:      str,            # "BUY" | "SELL" | "NONE" (or "BULL" / "BEAR")
        entry_price: float,
        tp_price:    Optional[float] = None,
        sl_price:    Optional[float] = None,
        leverage:    Optional[float] = None,
        source:      str             = "",
        p_meta:      Optional[float] = None,  # B3: ML win-probability
    ) -> EngineResult:
        """
        Process one signal.  Per-symbol asyncio.Lock serialises concurrent calls.

        Parameters
        ----------
        symbol      : e.g. "BTCUSDT"
        signal      : "BUY" / "SELL" / "NONE"  (also accepts "BULL" / "BEAR")
        entry_price : Price at which the signal fired (candle Close).
        tp_price    : Optional take-profit level.
        sl_price    : Optional stop-loss level.
        leverage    : Override leverage (None → RiskConfig.default_leverage).
        source      : Audit label, e.g. "strategy_bt", "ml_signal".
        p_meta      : B3 — ML win-probability from MLPipeline (None = model absent).
        """
        sig_upper = signal.strip().upper()
        side      = _SIGNAL_TO_SIDE.get(sig_upper)

        if side is None:
            return EngineResult(
                action = "nothing",
                symbol = symbol,
                signal = signal,
                reason = f"NONE or unrecognised signal: {signal!r}",
            )

        async with self._get_symbol_lock(symbol):
            return await self._decide(
                symbol, sig_upper, side,
                entry_price, tp_price, sl_price, leverage, source, p_meta,
            )

    async def open(
        self,
        symbol:   str,
        signal:   str,                     # "BUY" | "SELL"
        source:   str             = "",
        leverage: Optional[float] = None,
        tp_price: Optional[float] = None,
        sl_price: Optional[float] = None,
    ) -> EngineResult:
        """
        Manually open a position at the current mark price.

        Fetches the live mark price via the attached client, then delegates
        to on_signal() so the full risk gate and order flow runs normally.
        """
        mark = await self._get_mark_price(symbol)
        if mark is None:
            return EngineResult(
                action="error", symbol=symbol, signal=signal,
                reason=f"could not fetch mark price for {symbol}")
        return await self.on_signal(
            symbol      = symbol,
            signal      = signal,
            entry_price = mark,
            tp_price    = tp_price,
            sl_price    = sl_price,
            leverage    = leverage,
            source      = source,
        )

    async def close(
        self,
        symbol: str,
        source: str            = "",
        qty:    Optional[float] = None,
    ) -> EngineResult:
        """
        Explicitly close any active position for ``symbol``.

        Use for manual exits, end-of-session flat, or emergency stops.
        Pass ``qty`` for a partial close; omit (or None) for a full close.
        Returns action="nothing" if no active position exists.
        """
        async with self._get_symbol_lock(symbol):
            current = self._active_position(symbol)

            if current is None:
                return EngineResult(
                    action="nothing", symbol=symbol, signal="CLOSE",
                    reason="no active position to close")

            if current.status in (OrderStatus.PENDING, OrderStatus.CANCELLING):
                return EngineResult(
                    action="pending", symbol=symbol, signal="CLOSE",
                    reason=f"order already {current.status}, cannot close yet")

            result = await self._submit_close(current, source, qty=qty)
            return EngineResult(
                action       = "closed" if result.success else "error",
                symbol       = symbol,
                signal       = "CLOSE",
                reason       = result.error_msg or "",
                close_result = result,
            )

    async def set_sl(self, symbol: str, price: float, source: str = "") -> bool:
        """
        Set or update the stop-loss for an open position directly on the exchange.

        Returns True on success, False if the client is not attached or the
        API call fails.  Does not go through the order flow — fires directly
        at the exchange via set_trading_stop().
        """
        if self._client is None:
            logger.warning("set_sl: no client attached to engine (%s)", symbol)
            return False
        try:
            result = await self._client.set_trading_stop(symbol, sl_price=price)
            ok = getattr(result, "success", bool(result))
            if ok:
                logger.info("set_sl  %s  sl=%.4f  source=%s", symbol, price, source)
            else:
                logger.warning("set_sl failed  %s  sl=%.4f  err=%s",
                               symbol, price, getattr(result, "error_msg", ""))
            return ok
        except Exception as exc:
            logger.error("set_sl error  %s: %s", symbol, exc)
            return False

    # ── Core decision logic ───────────────────────────────────────────────────

    async def _decide(
        self,
        symbol:      str,
        sig_upper:   str,
        side:        str,
        entry_price: float,
        tp_price:    Optional[float],
        sl_price:    Optional[float],
        leverage:    Optional[float],
        source:      str,
        p_meta:      Optional[float] = None,
    ) -> EngineResult:
        current = self._active_position(symbol)

        # Flat → open
        if current is None:
            return await self._action_open(
                symbol, sig_upper, side,
                entry_price, tp_price, sl_price, leverage, source, p_meta,
            )

        # Order in flight → hold off
        if current.status in (
            OrderStatus.PENDING,
            OrderStatus.SUBMITTED,
            OrderStatus.CANCELLING,
        ):
            reason = (f"{current.status} order in flight  "
                      f"key={current.idempotency_key[:12]}…")
            logger.info("on_signal: pending — %s  %s", symbol, reason)
            return EngineResult(
                action="pending", symbol=symbol, signal=sig_upper, reason=reason)

        # Same direction → already positioned, do nothing
        if current.side == side:
            reason = (f"already {current.side} on {symbol}  "
                      f"status={current.status}")
            logger.info("on_signal: nothing — %s", reason)
            return EngineResult(
                action="nothing", symbol=symbol, signal=sig_upper, reason=reason)

        # Opposite direction → reverse (if allowed) or hold
        if not self._allow_reverse:
            logger.info("on_signal: reverse disabled — holding %s on %s",
                        current.side, symbol)
            return EngineResult(
                action="nothing", symbol=symbol, signal=sig_upper,
                reason=f"reverse disabled — holding {current.side} on {symbol}")
        return await self._action_reverse(
            current, symbol, sig_upper, side,
            entry_price, tp_price, sl_price, leverage, source, p_meta,
        )

    # ── Action helpers ────────────────────────────────────────────────────────

    async def _action_open(
        self,
        symbol:      str,
        sig_upper:   str,
        side:        str,
        entry_price: float,
        tp_price:    Optional[float],
        sl_price:    Optional[float],
        leverage:    Optional[float],
        source:      str,
        p_meta:      Optional[float] = None,
    ) -> EngineResult:
        """Route a new entry through the SignalConsumer (risk gate + submission)."""
        direction = "BULL" if side == "Buy" else "BEAR"
        event = SignalEvent(
            symbol      = symbol,
            direction   = direction,
            entry_price = entry_price,
            timestamp   = time.time(),
            tp_price    = tp_price,
            sl_price    = sl_price,
            leverage    = leverage,
            source      = source,
            ttl_seconds = self._ttl,
            p_meta      = p_meta,
        )

        consume = await self._consumer.consume(event)
        logger.info(
            "on_signal → open  %s %s  action=%s  reason=%s",
            side, symbol, consume.action, consume.reason,
        )

        if consume.action == "submitted":
            return EngineResult(
                action      = "opened",
                symbol      = symbol,
                signal      = sig_upper,
                open_result = consume.submit_result,
            )
        if consume.action in ("duplicate", "pending"):
            return EngineResult(
                action="pending", symbol=symbol, signal=sig_upper,
                reason=consume.reason)
        if consume.action == "rejected_risk":
            return EngineResult(
                action="rejected", symbol=symbol, signal=sig_upper,
                reason=consume.reason)
        return EngineResult(
            action="error", symbol=symbol, signal=sig_upper,
            reason=consume.reason or "unknown error during open")

    async def _action_reverse(
        self,
        current:     OrderRecord,
        symbol:      str,
        sig_upper:   str,
        side:        str,
        entry_price: float,
        tp_price:    Optional[float],
        sl_price:    Optional[float],
        leverage:    Optional[float],
        source:      str,
        p_meta:      Optional[float] = None,
    ) -> EngineResult:
        """
        Close the current position, then open the opposite.

        The open only proceeds when the close confirms as FILLED.
        If the close is still in flight, action="pending" is returned so
        the next signal cycle re-evaluates from a clean state.
        """
        logger.info(
            "on_signal → reverse  %s: %s → %s",
            symbol, current.side, side,
        )

        # ── Step 1: close existing ────────────────────────────────────────────
        close_result = await self._submit_close(current, source=source + ":rev_close", qty=None)

        if not close_result.success:
            logger.warning(
                "reverse: close failed  %s  — %s", symbol, close_result.error_msg)
            return EngineResult(
                action       = "error",
                symbol       = symbol,
                signal       = sig_upper,
                reason       = f"reverse close failed: {close_result.error_msg}",
                close_result = close_result,
            )

        # Close submitted but market order not yet confirmed FILLED — do not open
        if close_result.record and not close_result.record.is_filled:
            reason = (
                f"close submitted ({close_result.record.status}) "
                f"but not yet filled — deferring {side} open to next cycle"
            )
            logger.info("reverse: %s  %s", symbol, reason)
            return EngineResult(
                action       = "pending",
                symbol       = symbol,
                signal       = sig_upper,
                reason       = reason,
                close_result = close_result,
            )

        # ── Step 2: open opposite ─────────────────────────────────────────────
        open_result = await self._action_open(
            symbol, sig_upper, side,
            entry_price, tp_price, sl_price, leverage,
            source + ":rev_open",
            p_meta,
        )

        if open_result.action == "opened":
            return EngineResult(
                action       = "reversed",
                symbol       = symbol,
                signal       = sig_upper,
                close_result = close_result,
                open_result  = open_result.open_result,
            )

        # Close succeeded but open was rejected or errored
        logger.warning(
            "reverse: close OK, open %s failed (%s): %s",
            side, open_result.action, open_result.reason,
        )
        return EngineResult(
            action       = open_result.action,   # "rejected" or "error"
            symbol       = symbol,
            signal       = sig_upper,
            reason       = f"reverse: close OK, open failed — {open_result.reason}",
            close_result = close_result,
        )

    async def _submit_close(
        self,
        current: OrderRecord,
        source:  str            = "",
        qty:     Optional[float] = None,
    ) -> SubmitResult:
        """
        Build and submit a reduce-only Market order to close ``current``.
        Does not pass through the risk gate — exits must always be possible.
        Pass ``qty`` for a partial close; omit (or None) for a full close.
        """
        close_side = "Sell" if current.side == "Buy" else "Buy"
        close_key  = current.idempotency_key + ":close"
        if qty is None or qty <= 0:
            qty = current.remaining_qty if current.remaining_qty > 0 else current.qty

        return await self._consumer.close_position(
            symbol          = current.symbol,
            qty             = qty,
            side            = close_side,
            idempotency_key = close_key,
            source          = source,
        )

    async def _get_mark_price(self, symbol: str) -> Optional[float]:
        """Fetch current mark price via the attached client; returns None on failure."""
        if self._client is None:
            return None
        try:
            return await self._client.get_mark_price(symbol)
        except Exception as exc:
            logger.warning("_get_mark_price %s: %s", symbol, exc)
            return None

    # ── Position state ────────────────────────────────────────────────────────

    def _active_position(self, symbol: str) -> Optional[OrderRecord]:
        """
        Return the most live BLOCKING order for ``symbol``, or None if flat.

        When multiple BLOCKING orders exist, the one in the highest-priority
        state (OPEN > PARTIALLY_FILLED > SUBMITTED > PENDING > CANCELLING)
        is returned.  In practice this is a single order at any given time.
        """
        orders = self._orders.get_active_orders(symbol)
        if not orders:
            return None
        orders.sort(key=lambda r: _STATUS_PRIORITY.get(r.status, 9))
        return orders[0]

    # ── Lock helpers ──────────────────────────────────────────────────────────

    def _get_symbol_lock(self, symbol: str) -> asyncio.Lock:
        if symbol not in self._symbol_locks:
            self._symbol_locks[symbol] = asyncio.Lock()
        return self._symbol_locks[symbol]
