"""
paper_client.py
===============
Simulated broker client for paper trading — fills orders at real market
prices (via yfinance) but never submits actual orders.

Every Market order fills immediately at the current market price.
Balance and positions are tracked in-memory.  State resets on process
restart (unless persisted via state_store).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from typing import Optional

from broker_types import (
    OrderResult,
    PositionInfo, PositionsResult,
    OpenOrderInfo, OpenOrdersResult,
)

logger = logging.getLogger(__name__)


def _fetch_mark_price(symbol: str) -> Optional[float]:
    """Return the current market price via yfinance (delayed for equities)."""
    try:
        import yfinance as yf  # lazy: avoid import cost on app startup
        price = yf.Ticker(symbol).fast_info.last_price
        return float(price) if price else None
    except Exception as exc:
        logger.warning("paper: price fetch failed %s: %s", symbol, exc)
    return None


# ── Paper client ──────────────────────────────────────────────────────────────

class PaperBrokerClient:
    """
    Simulated broker client for paper trading.

    - Fetches real market prices via yfinance.
    - All orders fill immediately at the current market price.
    - Nothing touches any exchange/broker.
    - Balance starts at ``paper_balance`` and adjusts on every closed trade.
    """

    def __init__(self, paper_balance: float = 10_000.0) -> None:
        self._paper_balance = paper_balance
        self._lock          = threading.Lock()

        # order_link_id → fill-info dict
        self._orders: dict[str, dict] = {}
        # symbol → position dict
        self._positions: dict[str, dict] = {}
        self._daily_pnl: float = 0.0

    # ── Ping ─────────────────────────────────────────────────────────────────

    async def ping(self) -> bool:
        logger.info("Paper client: ping OK (no authentication required)")
        return True

    # ── Orders ────────────────────────────────────────────────────────────────

    async def place_order(
        self,
        symbol:         str,
        side:           str,
        qty:            float,
        order_type:     str             = "Market",
        price:          Optional[float] = None,
        tp_price:       Optional[float] = None,
        sl_price:       Optional[float] = None,
        tp_trigger_by:  str             = "MarkPrice",
        sl_trigger_by:  str             = "MarkPrice",
        reduce_only:    bool            = False,
        order_link_id:  Optional[str]   = None,
        time_in_force:  str             = "GTC",
        raise_on_error: bool            = False,
    ) -> OrderResult:
        if order_type == "Limit" and price:
            fill_price = price
        else:
            # to_thread: yfinance fetch is blocking HTTP — keep it off the loop.
            fill_price = await asyncio.to_thread(_fetch_mark_price, symbol)

        if not fill_price or fill_price <= 0:
            # A failed price fetch must REJECT, never fill at 0.0 (would
            # corrupt paper PnL on the closing leg).
            logger.warning("Paper order rejected — no price for %s", symbol)
            return OrderResult(
                success    = False,
                error_code = 10090,
                error_msg  = f"price unavailable for {symbol}",
            )

        fake_id = f"paper-{uuid.uuid4().hex[:12]}"
        if order_link_id is None:
            order_link_id = fake_id

        with self._lock:
            self._orders[order_link_id] = {
                "order_id":    fake_id,
                "symbol":      symbol,
                "side":        side,
                "qty":         qty,
                "fill_price":  fill_price,
                "tp_price":    tp_price,
                "sl_price":    sl_price,
                "reduce_only": reduce_only,
            }
            self._apply_fill(symbol, side, qty, fill_price,
                             reduce_only, tp_price, sl_price)

        logger.info(
            "Paper order filled  %-6s %-10s qty=%-8s @ %-10.4f  link=%s",
            side, symbol, qty, fill_price, order_link_id)
        return OrderResult(
            success       = True,
            order_id      = fake_id,
            order_link_id = order_link_id,
            raw           = {"orderId": fake_id, "orderLinkId": order_link_id},
        )

    async def cancel_order(
        self,
        symbol:         str,
        order_id:       Optional[str] = None,
        order_link_id:  Optional[str] = None,
        raise_on_error: bool          = False,
    ) -> OrderResult:
        logger.info("Paper cancel (no-op)  %s  link=%s", symbol, order_link_id)
        return OrderResult(
            success       = True,
            order_id      = order_id,
            order_link_id = order_link_id,
        )

    async def get_order_status(
        self,
        symbol:         str,
        order_id:       Optional[str] = None,
        order_link_id:  Optional[str] = None,
        raise_on_error: bool          = False,
    ) -> OrderResult:
        key = order_link_id or order_id
        with self._lock:
            stored = self._orders.get(key) if key else None

        if stored is None:
            return OrderResult(
                success    = False,
                error_code = 110001,
                error_msg  = "Paper order not found",
            )

        raw = {
            "orderId":      stored["order_id"],
            "orderLinkId":  key,
            "orderStatus":  "Filled",
            "avgPrice":     str(stored["fill_price"]),
            "cumExecQty":   str(stored["qty"]),
            "cumExecValue": str(stored["qty"] * stored["fill_price"]),
        }
        return OrderResult(
            success       = True,
            order_id      = stored["order_id"],
            order_link_id = key,
            raw           = raw,
        )

    # ── Account ───────────────────────────────────────────────────────────────

    async def get_wallet_balance_usdt(self, raise_on_error: bool = False) -> Optional[float]:
        with self._lock:
            return round(self._paper_balance, 2)

    async def get_positions(
        self,
        symbol:         Optional[str] = None,
        raise_on_error: bool          = False,
    ) -> PositionsResult:
        with self._lock:
            snapshot = {k: dict(v) for k, v in self._positions.items()
                        if v.get("size", 0) > 1e-9}

        syms = [s for s in snapshot if not (symbol and s != symbol)]
        # Fetch every position's mark price concurrently — each _fetch_mark_price
        # is a blocking yfinance HTTP call, so a serial loop made refresh latency
        # scale with the number of open positions. gather + to_thread collapses
        # N round-trips into one concurrent batch. return_exceptions=True keeps a
        # single symbol's failure from aborting the whole batch (and is robust
        # even if _fetch_mark_price's blanket except is ever narrowed); any
        # exception is coerced to None below, matching the no-price path.
        marks = await asyncio.gather(
            *(asyncio.to_thread(_fetch_mark_price, s) for s in syms),
            return_exceptions=True,
        )

        result: list[PositionInfo] = []
        for sym, mark in zip(syms, marks):
            if isinstance(mark, BaseException):
                mark = None
            pos = snapshot[sym]
            upnl = 0.0
            if mark is not None:
                upnl = (
                    (mark - pos["avg_price"]) * pos["size"]
                    if pos["side"] == "Buy"
                    else (pos["avg_price"] - mark) * pos["size"]
                )
            result.append(PositionInfo(
                symbol         = sym,
                side           = pos["side"],
                size           = pos["size"],
                avg_price      = pos["avg_price"],
                unrealised_pnl = round(upnl, 4),
                liq_price      = 0.0,
                leverage       = pos.get("leverage", 1.0),
                tp_price       = pos.get("tp_price"),
                sl_price       = pos.get("sl_price"),
                mark_price     = mark,
            ))
        return PositionsResult(success=True, positions=result)

    async def get_open_orders(
        self,
        symbol:         Optional[str] = None,
        raise_on_error: bool          = False,
    ) -> OpenOrdersResult:
        return OpenOrdersResult(success=True, orders=[])

    async def get_closed_pnl(
        self,
        start_time_ms:  int,
        symbol:         Optional[str] = None,
        raise_on_error: bool          = False,
    ) -> Optional[float]:
        with self._lock:
            return round(self._daily_pnl, 4)

    async def get_closed_pnl_list(
        self,
        limit:          int,
        start_time_ms:  int,
        symbol:         Optional[str] = None,
        raise_on_error: bool          = False,
    ) -> Optional[list]:
        """Paper trading keeps only an aggregate daily PnL, not per-trade rows,
        so there is no closed-trade history to drive the consecutive-loss
        breaker. Return an empty list (breaker stays inert in paper mode)."""
        return []

    async def get_mark_price(
        self,
        symbol:         str,
        raise_on_error: bool = False,
    ) -> Optional[float]:
        """Return the current market price (yfinance)."""
        return await asyncio.to_thread(_fetch_mark_price, symbol)

    async def set_trading_stop(
        self,
        symbol:         str,
        sl_price:       Optional[float] = None,
        tp_price:       Optional[float] = None,
        sl_trigger_by:  str             = "MarkPrice",
        tp_trigger_by:  str             = "MarkPrice",
        raise_on_error: bool            = False,
    ) -> "OrderResult":
        """Update SL/TP on the in-memory position (no broker call)."""
        with self._lock:
            pos = self._positions.get(symbol)
            if pos is not None:
                if sl_price is not None:
                    pos["sl_price"] = sl_price
                if tp_price is not None:
                    pos["tp_price"] = tp_price
        logger.info("Paper set_trading_stop  %s  sl=%s  tp=%s",
                    symbol, sl_price, tp_price)
        return OrderResult(
            success = True,
            raw     = {"symbol": symbol, "sl": sl_price, "tp": tp_price},
        )

    # ── Session restore ───────────────────────────────────────────────────────

    def restore_from_store(self, store) -> list[str]:
        """
        Replay FILLED orders from ``store`` to reconstruct any net open
        positions that survived from a previous session.

        Returns a list of human-readable lines suitable for the trading log.
        Does NOT update _paper_balance or _daily_pnl — those reset each session.
        """
        from collections import defaultdict

        try:
            filled = store.get_orders_by_status("FILLED")
        except Exception as exc:
            logger.warning("paper restore: store read failed: %s", exc)
            return [f"Paper restore: store read failed — {exc}"]

        if not filled:
            return ["Paper restore: no previous trades found"]

        by_symbol: dict[str, list[dict]] = defaultdict(list)
        for order in filled:
            by_symbol[order["symbol"]].append(order)

        log_lines: list[str] = []
        restored = 0

        for symbol, orders in by_symbol.items():
            orders.sort(key=lambda o: o.get("created_at") or 0)

            pos: Optional[dict] = None
            for o in orders:
                qty         = float(o.get("filled_qty") or o.get("qty") or 0)
                price       = float(o.get("avg_fill_price") or 0)
                side        = o["side"]
                reduce_only = bool(o.get("reduce_only", 0))

                if qty <= 0 or price <= 0:
                    continue

                if pos is None:
                    if not reduce_only:
                        pos = {
                            "side":      side,
                            "size":      qty,
                            "avg_price": price,
                            "tp_price":  o.get("tp_price"),
                            "sl_price":  o.get("sl_price"),
                            "leverage":  1.0,
                        }
                elif pos["side"] == side and not reduce_only:
                    total          = pos["size"] + qty
                    pos["avg_price"] = (pos["avg_price"] * pos["size"] + price * qty) / total
                    pos["size"]    = total
                    if o.get("tp_price"):
                        pos["tp_price"] = o["tp_price"]
                    if o.get("sl_price"):
                        pos["sl_price"] = o["sl_price"]
                else:
                    closed      = min(qty, pos["size"])
                    pos["size"] -= closed
                    remaining   = qty - closed
                    if pos["size"] <= 1e-9:
                        pos = None
                    if remaining > 1e-9 and not reduce_only:
                        pos = {
                            "side":      side,
                            "size":      remaining,
                            "avg_price": price,
                            "tp_price":  o.get("tp_price"),
                            "sl_price":  o.get("sl_price"),
                            "leverage":  1.0,
                        }

            if pos is not None and pos.get("size", 0) > 1e-9:
                with self._lock:
                    self._positions[symbol] = pos
                restored += 1

                entry = pos["avg_price"]
                size  = pos["size"]
                side  = pos["side"]
                mark  = _fetch_mark_price(symbol)
                if mark is not None:
                    upnl = ((mark - entry) * size if side == "Buy"
                            else (entry - mark) * size)
                    log_lines.append(
                        f"  ↳ {side} {symbol}  qty={size}  "
                        f"entry={entry:.4f}  mark={mark:.4f}  "
                        f"uPnL={upnl:+.2f} USDT")
                else:
                    log_lines.append(
                        f"  ↳ {side} {symbol}  qty={size}  "
                        f"entry={entry:.4f}  (mark price unavailable)")

        if restored == 0:
            log_lines.append("Paper restore: no open positions in history")
        else:
            log_lines.insert(
                0, f"Paper restore: {restored} position(s) recovered from last session")

        return log_lines

    # ── Internal ──────────────────────────────────────────────────────────────

    def _apply_fill(
        self,
        symbol:      str,
        side:        str,
        qty:         float,
        fill_price:  float,
        reduce_only: bool,
        tp_price:    Optional[float],
        sl_price:    Optional[float],
    ) -> None:
        """Update position and balance after a fill.  Caller must hold self._lock."""
        pos = self._positions.get(symbol)
        has_pos = pos is not None and pos.get("size", 0) > 1e-9

        if not has_pos:
            if reduce_only:
                return
            self._positions[symbol] = {
                "side":      side,
                "size":      qty,
                "avg_price": fill_price,
                "tp_price":  tp_price,
                "sl_price":  sl_price,
                "leverage":  1.0,
            }
            return

        if pos["side"] == side:
            # Adding to existing position — recalculate avg price
            total            = pos["size"] + qty
            pos["avg_price"] = (pos["avg_price"] * pos["size"] + fill_price * qty) / total
            pos["size"]      = total
        else:
            # Closing (or reversing) against existing position
            closed = min(qty, pos["size"])
            pnl    = (
                (fill_price - pos["avg_price"]) * closed
                if pos["side"] == "Buy"
                else (pos["avg_price"] - fill_price) * closed
            )
            self._daily_pnl     += pnl
            self._paper_balance += pnl
            pos["size"] -= closed

            if pos["size"] <= 1e-9:
                del self._positions[symbol]

            remaining = qty - closed
            if remaining > 1e-9:
                # Open reversed position with leftover qty
                self._positions[symbol] = {
                    "side":      side,
                    "size":      remaining,
                    "avg_price": fill_price,
                    "tp_price":  tp_price,
                    "sl_price":  sl_price,
                    "leverage":  1.0,
                }


# Backward-compat alias (pre-equity-migration name).
PaperBybitClient = PaperBrokerClient
