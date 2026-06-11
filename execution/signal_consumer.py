"""
signal_consumer.py
==================
Bridge between the signal generator and the execution stack.

Responsibilities
----------------
- Accept a SignalEvent from the engine (engine.py calls consume()).
- Reject stale signals that exceed the configured TTL before touching the exchange.
- Derive a stable idempotency_key so the same candle-close signal can never be
  submitted twice, even if the engine fires it more than once (restart-safe).
- Build a TradeProposal and route it through RiskManager.evaluate().
- On approval, build a TradeIntent and call OrderManager.submit().
- Provide close_position() for reduce-only closes (reversals, manual exits).

Design principles
-----------------
- Thin: contains zero strategy logic. Takes signal → hands it to the risk gate.
- Thread-safe: no mutable instance state; all persistence lives in StateStore.
- The engine is a black box: SignalEvent is the only coupling point.
- Every rejection and every submission is logged at INFO or WARNING level for
  easy post-hoc auditing.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from order_manager import OrderManager, OrderStatus, SubmitResult, TradeIntent
from risk_manager import RiskDecision, RiskManager, TradeProposal
from state_store import StateStore

logger = logging.getLogger(__name__)

# BULL / BEAR → broker side string
_DIRECTION_TO_SIDE: dict[str, str] = {
    "BULL": "Buy",
    "BEAR": "Sell",
}


# ── Public data types ─────────────────────────────────────────────────────────

@dataclass
class SignalEvent:
    """
    A normalised signal emitted by the engine.

    The SignalConsumer treats this as the sole input.  The engine layer is
    responsible for populating it; this module does not validate strategy logic.

    Fields
    ------
    symbol      : Exchange symbol, e.g. "BTCUSDT".
    direction   : "BULL" (go long / Buy) or "BEAR" (go short / Sell).
    entry_price : Price at which the signal fired (typically the candle Close).
    timestamp   : Unix float when the signal was generated.
                  Used for TTL check and idempotency key derivation.
    tp_price    : Optional take-profit price.
    sl_price    : Optional stop-loss price.
    leverage    : Override leverage (None → use RiskConfig.default_leverage).
    source      : Free-form label written to the audit trail ("strategy_bt",
                  "ml_signal", etc.).
    ttl_seconds : Reject the signal if ``time.time() - timestamp`` exceeds this.
                  Prevents acting on a stale signal after a reconnect or lag.
    """

    symbol:      str
    direction:   str             # "BULL" | "BEAR"
    entry_price: float
    timestamp:   float           # Unix epoch float

    tp_price:    Optional[float] = None
    sl_price:    Optional[float] = None
    leverage:    Optional[float] = None
    source:      str             = ""
    ttl_seconds: float           = 30.0
    p_meta:      Optional[float] = None   # B3: ML win-probability (None = model absent)


@dataclass
class ConsumeResult:
    """
    Result returned by SignalConsumer.consume().

    ``processed`` is True when the signal passed TTL and dedup checks and a
    submission attempt was made (regardless of whether it was approved by risk
    or filled by the exchange).

    ``action`` carries a machine-readable disposition string:
        "submitted"       — OrderManager.submit() was called.
        "duplicate"       — idempotency_key already in a BLOCKING state.
        "stale"           — signal age exceeded ttl_seconds.
        "invalid"         — direction / side not recognised.
        "rejected_risk"   — RiskManager rejected the proposal.
        "submit_error"    — submit() returned success=False.

    ``risk_decision``   is populated whenever RiskManager.evaluate() ran.
    ``submit_result``   is populated whenever OrderManager.submit() ran.
    ``reason``          is a human-readable explanation for every non-submitted case.
    """

    processed:     bool
    action:        str
    risk_decision: Optional[RiskDecision] = None
    submit_result: Optional[SubmitResult] = None
    reason:        str = ""

    def __bool__(self) -> bool:
        return self.processed and self.action == "submitted"


# ── Signal Consumer ───────────────────────────────────────────────────────────

class SignalConsumer:
    """
    Routes SignalEvents through the risk gate into the order layer.

    Usage
    -----
        consumer = SignalConsumer(risk_manager, order_manager, store)

        # On every signal from the engine (coroutine — await it):
        result = await consumer.consume(signal)
        if not result:
            logger.info("Signal not acted on: %s — %s", result.action, result.reason)

        # For explicit position close (e.g. reverse-on-signal):
        ok = await consumer.close_position(
            symbol          = "BTCUSDT",
            qty             = open_order.qty,
            side            = "Sell",   # closing a long
            idempotency_key = open_order.idempotency_key + ":close",
            source          = "reverse",
        )
    """

    def __init__(
        self,
        risk_manager:  RiskManager,
        order_manager: OrderManager,
        store:         StateStore,
    ) -> None:
        self._risk    = risk_manager
        self._orders  = order_manager
        self._store   = store

    # ── Primary entry point ───────────────────────────────────────────────────

    async def consume(self, signal: SignalEvent) -> ConsumeResult:
        """
        Process one SignalEvent end-to-end.

        Steps
        -----
        1. Validate direction string.
        2. TTL check — reject if signal is too old.
        3. Derive idempotency_key and check for duplicates in StateStore.
        4. Build TradeProposal and run through RiskManager.
        5. On approval, build TradeIntent and submit via OrderManager.
        """
        # ── 1. Direction → side ───────────────────────────────────────────────
        side = _DIRECTION_TO_SIDE.get(signal.direction)
        if side is None:
            msg = f"unknown direction: {signal.direction!r}"
            logger.warning("consume: %s  symbol=%s", msg, signal.symbol)
            return ConsumeResult(processed=False, action="invalid", reason=msg)

        # ── 2. TTL check ──────────────────────────────────────────────────────
        age = time.time() - signal.timestamp
        if age > signal.ttl_seconds:
            msg = (f"signal age {age:.1f}s exceeds TTL {signal.ttl_seconds}s  "
                   f"symbol={signal.symbol}  direction={signal.direction}")
            logger.warning("consume: stale signal — %s", msg)
            return ConsumeResult(processed=False, action="stale", reason=msg)

        # ── 3. Idempotency / dedup check ──────────────────────────────────────
        idem_key = _make_idempotency_key(signal.symbol, signal.direction,
                                         signal.timestamp)

        existing = self._store.get_order(idem_key)
        if existing and existing["status"] in OrderStatus.BLOCKING:
            msg = (f"duplicate signal key={idem_key[:12]}…  "
                   f"existing status={existing['status']}")
            logger.info("consume: %s", msg)
            return ConsumeResult(
                processed = True,
                action    = "duplicate",
                reason    = msg,
            )

        # ── 4. Risk evaluation ────────────────────────────────────────────────
        proposal = TradeProposal(
            symbol          = signal.symbol,
            side            = side,
            entry_price     = signal.entry_price,
            idempotency_key = idem_key,
            sl_price        = signal.sl_price,
            tp_price        = signal.tp_price,
            leverage        = signal.leverage,
            source          = signal.source,
            p_meta          = signal.p_meta,
        )

        decision = await self._risk.evaluate(proposal)

        if not decision.approved:
            logger.info(
                "consume: risk rejected  symbol=%s  reason=%s",
                signal.symbol, decision.rejection_reason)
            return ConsumeResult(
                processed     = True,
                action        = "rejected_risk",
                risk_decision = decision,
                reason        = decision.rejection_reason,
            )

        # ── 5. Build intent and submit ────────────────────────────────────────
        intent = TradeIntent(
            symbol          = signal.symbol,
            side            = side,
            qty             = decision.qty,
            idempotency_key = idem_key,
            order_type      = "Market",
            tp_price        = signal.tp_price,
            sl_price        = signal.sl_price,
            source          = signal.source,
        )

        logger.info(
            "consume: submitting  %s %s  qty=%.6f  entry=%.4f  "
            "sl=%s  tp=%s  key=%s…",
            side, signal.symbol, decision.qty, signal.entry_price,
            signal.sl_price, signal.tp_price, idem_key[:12])

        result = await self._orders.submit(intent)

        action = "submitted" if result.success else "submit_error"
        return ConsumeResult(
            processed     = True,
            action        = action,
            risk_decision = decision,
            submit_result = result,
            reason        = result.error_msg or "",
        )

    # ── Position close ────────────────────────────────────────────────────────

    async def close_position(
        self,
        symbol:          str,
        qty:             float,
        side:            str,           # "Sell" to close a long; "Buy" to close a short
        idempotency_key: str,
        source:          str = "",
    ) -> SubmitResult:
        """
        Submit a reduce_only Market order to close (or partially close) a position.

        Parameters
        ----------
        symbol          : e.g. "BTCUSDT"
        qty             : Size to close (usually the full remaining qty).
        side            : Opposite of the open position's side.
                          "Sell" closes a Buy/long; "Buy" closes a Sell/short.
        idempotency_key : Unique key for this close event.
                          Convention: ``open_order.idempotency_key + ":close"``
        source          : Audit label, e.g. "reverse", "manual", "sl_triggered".

        Returns
        -------
        SubmitResult — callers should check ``.success``.
        """
        if side not in ("Buy", "Sell"):
            return SubmitResult(
                success   = False,
                error_msg = f"close_position: side must be 'Buy' or 'Sell', got {side!r}",
            )
        if qty <= 0:
            return SubmitResult(
                success   = False,
                error_msg = f"close_position: qty must be > 0, got {qty}",
            )

        # Dedup: if a close for the same key is already in flight, return it
        existing = self._store.get_order(idempotency_key)
        if existing and existing["status"] in OrderStatus.BLOCKING:
            logger.info(
                "close_position: duplicate key=%s…  status=%s",
                idempotency_key[:12], existing["status"])
            from order_manager import OrderRecord
            return SubmitResult(
                success   = True,
                record    = OrderRecord.from_dict(existing),
                duplicate = True,
            )

        intent = TradeIntent(
            symbol          = symbol,
            side            = side,
            qty             = qty,
            idempotency_key = idempotency_key,
            order_type      = "Market",
            reduce_only     = True,
            source          = source,
        )

        logger.info(
            "close_position: %s %s qty=%.6f  key=%s…",
            side, symbol, qty, idempotency_key[:12])

        return await self._orders.submit(intent)

    # ── Convenience: close by idempotency_key lookup ──────────────────────────

    async def close_by_key(
        self,
        open_idempotency_key: str,
        source:               str = "",
    ) -> SubmitResult:
        """
        Look up an open order by its idempotency_key and close it.

        Convenience wrapper around close_position() for callers that only
        have the original order key and want the consumer to resolve the rest.

        Returns a failed SubmitResult if the order is not found or is already
        in a terminal state.
        """
        record = self._orders.get_order(open_idempotency_key)
        if record is None:
            return SubmitResult(
                success   = False,
                error_msg = f"close_by_key: order not found  key={open_idempotency_key}",
            )
        if record.is_terminal:
            return SubmitResult(
                success   = False,
                error_msg = (f"close_by_key: order already terminal "
                             f"({record.status})  key={open_idempotency_key}"),
            )

        close_side = "Sell" if record.side == "Buy" else "Buy"
        close_key  = open_idempotency_key + ":close"

        return await self.close_position(
            symbol          = record.symbol,
            qty             = record.remaining_qty if record.remaining_qty > 0
                              else record.qty,
            side            = close_side,
            idempotency_key = close_key,
            source          = source,
        )


# ── Idempotency key derivation ────────────────────────────────────────────────

def _make_idempotency_key(symbol: str, direction: str, timestamp: float) -> str:
    """
    Produce a stable, collision-resistant key for one signal event.

    The timestamp is floored to the second so that the same candle-close
    signal arriving with slight jitter (e.g. 14:30:00.500 vs 14:30:00.600)
    maps to the same key.  At the candle timeframes this system targets
    (≥1 minute), two distinct signals on the same symbol cannot share a
    second boundary.

    The resulting key is a 40-character lowercase hex string, safe for
    use as a SQLite text key and short enough to log readably.
    """
    raw = f"{symbol}:{direction}:{int(timestamp)}"
    return hashlib.sha256(raw.encode()).hexdigest()[:40]
