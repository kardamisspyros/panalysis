"""
broker_types.py — Broker-agnostic typed result objects for the execution layer.

Extracted from the former bybit_client.py during the equity migration so the
execution wiring (OrderManager, RiskManager, SignalConsumer, ExecutionEngine,
PaperClient) stays decoupled from any specific broker. A future broker client
returns these same types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class OrderResult:
    """Returned by place_order, cancel_order, and get_order_status."""

    success:       bool
    order_id:      Optional[str] = None   # broker-assigned
    order_link_id: Optional[str] = None   # client-supplied idempotency key
    error_code:    Optional[int] = None
    error_msg:     Optional[str] = None
    raw:           dict          = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.success


@dataclass
class PositionInfo:
    """Normalised representation of a single open position."""

    symbol:         str
    side:           str            # "Buy" | "Sell" | "None"
    size:           float          # contract/share quantity
    avg_price:      float
    unrealised_pnl: float
    liq_price:      float
    leverage:       float
    tp_price:       Optional[float] = None
    sl_price:       Optional[float] = None
    raw:            dict            = field(default_factory=dict)
    # Current mark price used to derive unrealised_pnl, exposed so callers
    # (e.g. trailing-SL) can reuse it instead of issuing a second price fetch.
    mark_price:     Optional[float] = None


@dataclass
class PositionsResult:
    """Returned by get_positions."""

    success:    bool
    positions:  list[PositionInfo] = field(default_factory=list)
    error_code: Optional[int]      = None
    error_msg:  Optional[str]      = None

    def __bool__(self) -> bool:
        return self.success


@dataclass
class OpenOrderInfo:
    """Normalised representation of a single open order."""

    order_id:      str
    order_link_id: str
    symbol:        str
    side:          str             # "Buy" | "Sell"
    order_type:    str             # "Market" | "Limit"
    qty:           float
    price:         Optional[float]
    status:        str
    created_time:  int             # unix milliseconds
    raw:           dict            = field(default_factory=dict)


@dataclass
class OpenOrdersResult:
    """Returned by get_open_orders."""

    success:    bool
    orders:     list[OpenOrderInfo] = field(default_factory=list)
    error_code: Optional[int]       = None
    error_msg:  Optional[str]       = None

    def __bool__(self) -> bool:
        return self.success


__all__ = [
    "OrderResult",
    "PositionInfo",
    "PositionsResult",
    "OpenOrderInfo",
    "OpenOrdersResult",
]
