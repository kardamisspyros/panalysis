"""
order_manager.py
================
Order lifecycle management — from trade intent to confirmed fill.

Responsibilities
----------------
- Accept a validated TradeIntent and drive it through the full order lifecycle.
- Generate deterministic, exchange-safe idempotency keys (order_link_id).
- Prevent duplicate orders: identical intent within a blocking window returns
  the existing record without touching the exchange.
- Track every order through its state machine:
    PENDING → SUBMITTED → OPEN / PARTIALLY_FILLED → FILLED
                       ↘ REJECTED
                       ↘ ERROR
    OPEN → CANCELLING → CANCELLED
- Poll market orders for fill confirmation before returning.
- Provide sync_order() so the Reconciler can refresh any order on demand.

This module has NO knowledge of signals or strategy.
It only knows: "execute this trade intent on Bybit."
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from bybit_client import (
    BybitClient,
    BybitAuthError,
    BybitBadParamsError,
    BybitClientError,
    BybitTransientError,
)
from state_store import StateStore

logger = logging.getLogger(__name__)


# ── Order status constants ────────────────────────────────────────────────────

class OrderStatus:
    PENDING          = "PENDING"           # intent recorded, not yet sent
    SUBMITTED        = "SUBMITTED"         # sent to exchange, awaiting ack
    OPEN             = "OPEN"              # live on exchange, not yet filled
    PARTIALLY_FILLED = "PARTIALLY_FILLED"  # some qty filled, remainder open
    FILLED           = "FILLED"            # fully filled
    CANCELLING       = "CANCELLING"        # cancel request sent
    CANCELLED        = "CANCELLED"         # confirmed cancelled
    REJECTED         = "REJECTED"          # exchange refused (bad params)
    ERROR            = "ERROR"             # unexpected failure, needs review

    # States where a new order with the same key must NOT be submitted.
    BLOCKING: frozenset[str] = frozenset({
        PENDING, SUBMITTED, OPEN, PARTIALLY_FILLED, CANCELLING,
    })

    # States where an order is definitively closed and a new one may proceed.
    TERMINAL: frozenset[str] = frozenset({
        FILLED, CANCELLED, REJECTED, ERROR,
    })


# Bybit orderStatus → internal OrderStatus
_BYBIT_STATUS: dict[str, str] = {
    "Created":         OrderStatus.SUBMITTED,
    "New":             OrderStatus.OPEN,
    "PartiallyFilled": OrderStatus.PARTIALLY_FILLED,
    "Filled":          OrderStatus.FILLED,
    "Cancelled":       OrderStatus.CANCELLED,
    "Rejected":        OrderStatus.REJECTED,
    "Deactivated":     OrderStatus.CANCELLED,
}


# ── Public data types ─────────────────────────────────────────────────────────

@dataclass
class TradeIntent:
    """
    A fully-validated instruction to place one trade.

    The caller (RiskGate / SignalConsumer) is responsible for validation.
    OrderManager trusts the values here and does not re-validate strategy logic.

    Fields
    ------
    idempotency_key : Stable key identifying this specific trade decision.
                      Typically a hash of (asset, direction, signal_timestamp).
                      Used to detect duplicates across restarts.
    source          : Free-form label for audit trail (e.g. "strategy_bt",
                      "ml_signal", "manual").
    """

    symbol:          str
    side:            str              # "Buy" | "Sell"
    qty:             float
    idempotency_key: str
    order_type:      str              = "Market"   # "Market" | "Limit"
    price:           Optional[float]  = None       # required for Limit
    tp_price:        Optional[float]  = None
    sl_price:        Optional[float]  = None
    reduce_only:     bool             = False
    source:          str              = ""


@dataclass
class OrderRecord:
    """
    Full snapshot of one order's current state.
    Populated from the StateStore dict; returned to callers.
    """

    idempotency_key: str
    order_link_id:   str
    symbol:          str
    side:            str
    order_type:      str
    qty:             float
    status:          str

    exchange_id:     Optional[str]   = None
    price:           Optional[float] = None
    tp_price:        Optional[float] = None
    sl_price:        Optional[float] = None
    reduce_only:     bool            = False

    filled_qty:      float           = 0.0
    avg_fill_price:  Optional[float] = None

    source:          str             = ""
    error_msg:       Optional[str]   = None

    created_at:      Optional[float] = None
    submitted_at:    Optional[float] = None
    filled_at:       Optional[float] = None
    closed_at:       Optional[float] = None

    @property
    def is_filled(self) -> bool:
        return self.status == OrderStatus.FILLED

    @property
    def is_open(self) -> bool:
        return self.status in (OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED)

    @property
    def is_terminal(self) -> bool:
        return self.status in OrderStatus.TERMINAL

    @property
    def remaining_qty(self) -> float:
        return max(0.0, self.qty - self.filled_qty)

    @classmethod
    def from_dict(cls, d: dict) -> "OrderRecord":
        return cls(
            idempotency_key = d["idempotency_key"],
            order_link_id   = d["order_link_id"],
            symbol          = d["symbol"],
            side            = d["side"],
            order_type      = d["order_type"],
            qty             = float(d["qty"]),
            status          = d["status"],
            exchange_id     = d.get("exchange_id"),
            price           = d.get("price"),
            tp_price        = d.get("tp_price"),
            sl_price        = d.get("sl_price"),
            reduce_only     = bool(d.get("reduce_only", 0)),
            filled_qty      = float(d.get("filled_qty") or 0),
            avg_fill_price  = d.get("avg_fill_price"),
            source          = d.get("source", ""),
            error_msg       = d.get("error_msg"),
            created_at      = d.get("created_at"),
            submitted_at    = d.get("submitted_at"),
            filled_at       = d.get("filled_at"),
            closed_at       = d.get("closed_at"),
        )


@dataclass
class SubmitResult:
    """
    Returned by OrderManager.submit().

    ``duplicate`` is True when the same idempotency_key was already in a
    blocking state — the existing record is returned, nothing was sent.
    """

    success:   bool
    record:    Optional[OrderRecord] = None
    duplicate: bool                  = False
    error_msg: Optional[str]         = None

    def __bool__(self) -> bool:
        return self.success


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_order_link_id(idempotency_key: str) -> str:
    """
    Derive a Bybit-safe order_link_id from an arbitrary idempotency key.

    Bybit accepts up to 36 alphanumeric chars (plus - _ .).
    SHA-256 hex is [0-9a-f], so 36 chars is safe and collision-resistant
    for our trade volume.
    """
    return hashlib.sha256(idempotency_key.encode()).hexdigest()[:36]


def _parse_fill(raw: dict) -> tuple[float, Optional[float], str]:
    """
    Extract (filled_qty, avg_fill_price, bybit_status) from a raw order dict.
    Returns safe defaults when fields are absent or empty.
    """
    bybit_status    = raw.get("orderStatus", "")
    filled_qty      = float(raw.get("cumExecQty") or raw.get("cumExecValue") or 0)
    avg_fill_price  = None
    avg_raw         = raw.get("avgPrice") or raw.get("cumExecValue")
    if avg_raw:
        try:
            avg_fill_price = float(avg_raw)
        except (ValueError, TypeError):
            pass
    return filled_qty, avg_fill_price, bybit_status


# ── Order Manager ─────────────────────────────────────────────────────────────

class OrderManager:
    """
    Drives orders from intent to confirmed terminal state.

    Parameters
    ----------
    client          : BybitClient instance (already authenticated).
    store           : StateStore instance.
    market_fill_timeout : Seconds to wait for a market order fill confirmation.
                          Market orders usually fill in < 500ms on Bybit;
                          5s is a generous ceiling.
    market_fill_poll_interval : How often (seconds) to poll during the wait.
    on_fill         : Optional callback(record: OrderRecord) fired on FILLED.
    on_error        : Optional callback(record: OrderRecord) fired on ERROR.
    """

    def __init__(
        self,
        client:                      BybitClient,
        store:                       StateStore,
        market_fill_timeout:         float = 5.0,
        market_fill_poll_interval:   float = 0.5,
        on_fill:  Optional[Callable[[OrderRecord], None]] = None,
        on_error: Optional[Callable[[OrderRecord], None]] = None,
    ) -> None:
        self._client    = client
        self._store     = store
        self._mf_timeout   = market_fill_timeout
        self._mf_interval  = market_fill_poll_interval
        self._on_fill   = on_fill
        self._on_error  = on_error

    # ── Primary entry point ───────────────────────────────────────────────────

    async def submit(self, intent: TradeIntent) -> SubmitResult:
        """
        Submit a TradeIntent to Bybit.

        Flow
        ----
        1. Validate basic fields.
        2. Check StateStore for an existing order with the same idempotency_key.
           If one is in a blocking state, return it without hitting the exchange.
        3. Write a PENDING record to StateStore.
        4. Send the order to Bybit via BybitClient.
        5. On success:
           - Update record to SUBMITTED with exchange_id.
           - For Market orders: poll until FILLED or timeout.
           - For Limit orders:  confirm OPEN and return.
        6. On failure:
           - REJECTED  for bad-params / auth errors.
           - ERROR     for transient exhaustion or unexpected exceptions.
        7. Fire callbacks and return SubmitResult.
        """
        # ── 1. Basic validation ───────────────────────────────────────────────
        err = self._validate(intent)
        if err:
            return SubmitResult(success=False, error_msg=err)

        # ── 2. Duplicate check ────────────────────────────────────────────────
        existing = self._store.get_order(intent.idempotency_key)
        if existing and existing["status"] in OrderStatus.BLOCKING:
            logger.info(
                "submit: duplicate intent %s — existing order %s in status %s",
                intent.idempotency_key,
                existing["order_link_id"],
                existing["status"])
            return SubmitResult(
                success   = True,
                record    = OrderRecord.from_dict(existing),
                duplicate = True,
            )

        # ── 3. Persist PENDING record ─────────────────────────────────────────
        order_link_id = _make_order_link_id(intent.idempotency_key)
        now           = time.time()

        self._store.save_order({
            "idempotency_key": intent.idempotency_key,
            "order_link_id":   order_link_id,
            "symbol":          intent.symbol,
            "side":            intent.side,
            "order_type":      intent.order_type,
            "qty":             intent.qty,
            "price":           intent.price,
            "tp_price":        intent.tp_price,
            "sl_price":        intent.sl_price,
            "reduce_only":     int(intent.reduce_only),
            "status":          OrderStatus.PENDING,
            "source":          intent.source,
            "created_at":      now,
        })
        logger.info(
            "submit  %-8s %-10s qty=%-10s link=%s",
            intent.side, intent.symbol, intent.qty, order_link_id)

        # ── 4. Place on exchange ──────────────────────────────────────────────
        result = await self._client.place_order(
            symbol        = intent.symbol,
            side          = intent.side,
            qty           = intent.qty,
            order_type    = intent.order_type,
            price         = intent.price,
            tp_price      = intent.tp_price,
            sl_price      = intent.sl_price,
            reduce_only   = intent.reduce_only,
            order_link_id = order_link_id,
        )

        # ── 5a. Exchange rejected / auth error ────────────────────────────────
        if not result.success:
            terminal = OrderStatus.REJECTED
            self._store.transition(
                intent.idempotency_key,
                from_status = OrderStatus.PENDING,
                to_status   = terminal,
                error_msg   = result.error_msg,
                closed_at   = time.time(),
            )
            record = self._load_record(intent.idempotency_key)
            if self._on_error:
                self._on_error(record)
            return SubmitResult(
                success   = False,
                record    = record,
                error_msg = result.error_msg,
            )

        # ── 5b. Order accepted by exchange ────────────────────────────────────
        self._store.transition(
            intent.idempotency_key,
            from_status  = OrderStatus.PENDING,
            to_status    = OrderStatus.SUBMITTED,
            exchange_id  = result.order_id,
            submitted_at = time.time(),
        )

        # ── 5c. Wait for fill (market) / confirm open (limit) ─────────────────
        if intent.order_type == "Market":
            record = await self._await_market_fill(
                intent.idempotency_key,
                intent.symbol,
                order_link_id,
            )
        else:
            record = await self._confirm_limit_open(
                intent.idempotency_key,
                intent.symbol,
                order_link_id,
            )

        if record.is_filled and self._on_fill:
            self._on_fill(record)
        if record.status == OrderStatus.ERROR and self._on_error:
            self._on_error(record)

        return SubmitResult(
            success   = record.status not in (OrderStatus.ERROR, OrderStatus.REJECTED),
            record    = record,
            error_msg = record.error_msg,
        )

    # ── Cancel ────────────────────────────────────────────────────────────────

    async def cancel(
        self,
        idempotency_key: str,
        reason:          str = "",
    ) -> bool:
        """
        Cancel an open order identified by its idempotency_key.
        Returns True if cancelled (or already gone), False on failure.
        """
        row = self._store.get_order(idempotency_key)
        if row is None:
            logger.warning("cancel: order not found  key=%s", idempotency_key)
            return False

        if row["status"] in OrderStatus.TERMINAL:
            logger.info("cancel: order already terminal (%s)  key=%s",
                        row["status"], idempotency_key)
            return True

        # Mark CANCELLING so concurrent threads don't also try to cancel
        moved = self._store.transition(
            idempotency_key,
            from_status = row["status"],
            to_status   = OrderStatus.CANCELLING,
        )
        if not moved:
            logger.warning("cancel: concurrent transition for %s — skipping",
                           idempotency_key)
            return False

        result = await self._client.cancel_order(
            symbol        = row["symbol"],
            order_id      = row.get("exchange_id"),
            order_link_id = row["order_link_id"],
        )

        # cancel_order treats "already gone" codes as success
        final = OrderStatus.CANCELLED if result.success else OrderStatus.ERROR
        self._store.transition(
            idempotency_key,
            from_status = OrderStatus.CANCELLING,
            to_status   = final,
            closed_at   = time.time(),
            error_msg   = result.error_msg if not result.success else None,
        )
        logger.info("cancel → %s  key=%s reason=%s", final, idempotency_key, reason)
        return result.success

    # ── Sync / query ──────────────────────────────────────────────────────────

    async def sync_order(self, idempotency_key: str) -> Optional[OrderRecord]:
        """
        Refresh one order's state from the exchange.

        Used by the Reconciler to detect fills or cancellations that occurred
        while the process was offline or between polls.
        Returns None if the order is not in the StateStore.
        """
        row = self._store.get_order(idempotency_key)
        if row is None:
            return None

        if row["status"] in OrderStatus.TERMINAL:
            return OrderRecord.from_dict(row)   # nothing to sync

        result = await self._client.get_order_status(
            symbol        = row["symbol"],
            order_id      = row.get("exchange_id"),
            order_link_id = row["order_link_id"],
        )

        if not result.success:
            logger.warning("sync_order: could not fetch %s from exchange — %s",
                           idempotency_key, result.error_msg)
            return OrderRecord.from_dict(row)

        self._apply_exchange_update(idempotency_key, row["status"], result.raw)
        return self._load_record(idempotency_key)

    async def sync_all_open(self) -> int:
        """
        Sync every non-terminal order from the exchange.
        Returns the number of records updated.
        Called by the Reconciler on startup and periodically.
        """
        open_statuses = (
            OrderStatus.SUBMITTED,
            OrderStatus.OPEN,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.CANCELLING,
        )
        rows    = self._store.get_orders_by_status(open_statuses)
        updated = 0
        for row in rows:
            before = row["status"]
            await self._apply_exchange_update_by_row(row)
            after  = self._store.get_order(row["idempotency_key"])
            if after and after["status"] != before:
                updated += 1
        logger.info("sync_all_open: checked %d orders, %d updated",
                    len(rows), updated)
        return updated

    def get_active_orders(self, symbol: Optional[str] = None) -> list[OrderRecord]:
        """Return all orders currently in a non-terminal state."""
        rows = self._store.get_orders_by_status(
            tuple(OrderStatus.BLOCKING), symbol=symbol)
        return [OrderRecord.from_dict(r) for r in rows]

    def get_order(self, idempotency_key: str) -> Optional[OrderRecord]:
        """Retrieve a single order by its idempotency key."""
        row = self._store.get_order(idempotency_key)
        return OrderRecord.from_dict(row) if row else None

    # ── Internal helpers ──────────────────────────────────────────────────────

    async def _await_market_fill(
        self,
        idempotency_key: str,
        symbol:          str,
        order_link_id:   str,
    ) -> OrderRecord:
        """
        Poll the exchange until a market order is FILLED or the timeout elapses.

        Market orders on Bybit almost always fill in < 200ms for liquid pairs.
        The timeout (default 5s) exists only as a safety net.
        If the poll exhausts without a fill, the record is left as SUBMITTED
        and the Reconciler will clean it up on the next sync cycle.
        """
        deadline    = time.monotonic() + self._mf_timeout
        current_row = self._store.get_order(idempotency_key)
        current_status = current_row["status"] if current_row else OrderStatus.SUBMITTED

        while time.monotonic() < deadline:
            result = await self._client.get_order_status(
                symbol        = symbol,
                order_link_id = order_link_id,
            )

            if not result.success:
                # Exchange can't find it yet — wait and retry
                await asyncio.sleep(self._mf_interval)
                continue

            filled_qty, avg_price, bybit_status = _parse_fill(result.raw)
            new_status = _BYBIT_STATUS.get(bybit_status, current_status)

            if new_status == OrderStatus.FILLED:
                self._store.update_fill(
                    idempotency_key,
                    filled_qty     = filled_qty,
                    avg_fill_price = avg_price,
                    new_status     = OrderStatus.FILLED,
                    filled_at      = time.time(),
                )
                logger.info(
                    "Market order FILLED  key=%s qty=%.6f avgPrice=%s",
                    idempotency_key, filled_qty, avg_price)
                return self._load_record(idempotency_key)

            if new_status in OrderStatus.TERMINAL:
                # Rejected or cancelled before fill — unexpected for a market order
                self._store.transition(
                    idempotency_key,
                    from_status = current_status,
                    to_status   = new_status,
                    closed_at   = time.time(),
                    error_msg   = f"Unexpected terminal status: {bybit_status}",
                )
                logger.warning(
                    "Market order reached terminal status %s  key=%s",
                    new_status, idempotency_key)
                return self._load_record(idempotency_key)

            if new_status == OrderStatus.PARTIALLY_FILLED:
                self._store.update_fill(
                    idempotency_key,
                    filled_qty     = filled_qty,
                    avg_fill_price = avg_price,
                    new_status     = OrderStatus.PARTIALLY_FILLED,
                )
                current_status = OrderStatus.PARTIALLY_FILLED
                logger.debug("Partial fill  key=%s filled=%.6f", idempotency_key, filled_qty)

            await asyncio.sleep(self._mf_interval)

        # Timeout — leave as SUBMITTED for the Reconciler
        logger.warning(
            "Market order fill timeout after %.1fs  key=%s  link=%s — "
            "Reconciler will sync on next cycle",
            self._mf_timeout, idempotency_key, order_link_id)
        return self._load_record(idempotency_key)

    async def _confirm_limit_open(
        self,
        idempotency_key: str,
        symbol:          str,
        order_link_id:   str,
    ) -> OrderRecord:
        """
        For limit orders: confirm the order is OPEN on the exchange.
        Does not wait for a fill — that is the Reconciler's job.
        """
        result = await self._client.get_order_status(
            symbol        = symbol,
            order_link_id = order_link_id,
        )
        if result.success:
            _, _, bybit_status = _parse_fill(result.raw)
            new_status = _BYBIT_STATUS.get(bybit_status, OrderStatus.OPEN)
            self._store.transition(
                idempotency_key,
                from_status = OrderStatus.SUBMITTED,
                to_status   = new_status,
            )
        return self._load_record(idempotency_key)

    def _apply_exchange_update(
        self,
        idempotency_key: str,
        current_status:  str,
        raw:             dict,
    ) -> None:
        """Apply a raw Bybit order dict to the local StateStore."""
        filled_qty, avg_price, bybit_status = _parse_fill(raw)
        new_status = _BYBIT_STATUS.get(bybit_status, current_status)

        if new_status == current_status and filled_qty == 0:
            return  # nothing changed

        if new_status == OrderStatus.FILLED:
            self._store.update_fill(
                idempotency_key,
                filled_qty     = filled_qty,
                avg_fill_price = avg_price,
                new_status     = OrderStatus.FILLED,
                filled_at      = time.time(),
            )
        elif new_status != current_status:
            updates: dict = {"filled_qty": filled_qty}
            if avg_price:
                updates["avg_fill_price"] = avg_price
            if new_status in OrderStatus.TERMINAL:
                updates["closed_at"] = time.time()
            self._store.transition(
                idempotency_key,
                from_status = current_status,
                to_status   = new_status,
                **updates,
            )

    async def _apply_exchange_update_by_row(self, row: dict) -> None:
        result = await self._client.get_order_status(
            symbol        = row["symbol"],
            order_link_id = row["order_link_id"],
            order_id      = row.get("exchange_id"),
        )
        if result.success:
            self._apply_exchange_update(
                row["idempotency_key"], row["status"], result.raw)

    def _load_record(self, idempotency_key: str) -> OrderRecord:
        row = self._store.get_order(idempotency_key)
        if row is None:
            raise RuntimeError(f"Record disappeared from store: {idempotency_key}")
        return OrderRecord.from_dict(row)

    @staticmethod
    def _validate(intent: TradeIntent) -> Optional[str]:
        if not intent.symbol:
            return "symbol is required"
        if intent.side not in ("Buy", "Sell"):
            return f"side must be 'Buy' or 'Sell', got: {intent.side!r}"
        if intent.qty <= 0:
            return f"qty must be > 0, got: {intent.qty}"
        if intent.order_type not in ("Market", "Limit"):
            return f"order_type must be 'Market' or 'Limit', got: {intent.order_type!r}"
        if intent.order_type == "Limit" and not intent.price:
            return "price is required for Limit orders"
        if not intent.idempotency_key:
            return "idempotency_key is required"
        return None
