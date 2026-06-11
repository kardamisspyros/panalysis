"""
bybit_client.py
===============
Thin, production-ready wrapper around Bybit API v5 for order execution.

Responsibilities
----------------
- Authentication via environment variables (BYBIT_API_KEY / BYBIT_API_SECRET)
- Place, cancel, and query orders
- Fetch open positions and open orders
- Classify every API error into a typed exception
- Retry transient / rate-limit errors with exponential back-off
- Thread-safe: one pybit HTTP session per thread (threading.local)

This module has NO knowledge of signals, strategy, or execution logic.
It is a pure transport layer.

Environment variables
---------------------
  BYBIT_API_KEY       required
  BYBIT_API_SECRET    required
  BYBIT_TESTNET       "true" | "false"   (default: "true")
  BYBIT_CATEGORY      "linear" | ...     (default: "linear")
  BYBIT_MAX_RETRIES   integer            (default: "3")
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json as _json_mod
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from functools import wraps
from typing import Optional

import aiohttp
from pybit.unified_trading import HTTP

logger = logging.getLogger(__name__)


# ── Configuration ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class BybitConfig:
    """Immutable runtime configuration for the Bybit client."""

    api_key:          str
    api_secret:       str
    testnet:          bool  = True
    category:         str   = "linear"   # linear = USDT perpetuals
    recv_window:      int   = 5000       # ms
    max_retries:      int   = 3
    retry_base_delay: float = 1.0        # seconds
    retry_max_delay:  float = 16.0       # seconds (hard cap)

    @classmethod
    def from_env(cls) -> "BybitConfig":
        """
        Build config from environment variables.
        Raises EnvironmentError if required keys are absent.
        """
        key    = os.environ.get("BYBIT_API_KEY",    "").strip()
        secret = os.environ.get("BYBIT_API_SECRET", "").strip()

        if not key or not secret:
            raise EnvironmentError(
                "BYBIT_API_KEY and BYBIT_API_SECRET must be set in the environment.")

        return cls(
            api_key          = key,
            api_secret       = secret,
            testnet          = os.environ.get("BYBIT_TESTNET",     "true").lower() != "false",
            category         = os.environ.get("BYBIT_CATEGORY",    "linear"),
            max_retries      = int(os.environ.get("BYBIT_MAX_RETRIES", "3")),
        )


# ── Typed result objects ──────────────────────────────────────────────────────

@dataclass
class OrderResult:
    """Returned by place_order, cancel_order, and get_order_status."""

    success:       bool
    order_id:      Optional[str] = None   # exchange-assigned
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
    size:           float          # contract quantity
    avg_price:      float
    unrealised_pnl: float
    liq_price:      float
    leverage:       float
    tp_price:       Optional[float] = None
    sl_price:       Optional[float] = None
    raw:            dict            = field(default_factory=dict)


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


# ── Exception hierarchy ───────────────────────────────────────────────────────

class BybitClientError(Exception):
    """Base class for all Bybit API errors."""

    def __init__(self, code: int, msg: str):
        self.code = code
        self.msg  = msg
        super().__init__(f"[{code}] {msg}")


class BybitAuthError(BybitClientError):
    """Invalid API key / signature — do NOT retry."""


class BybitBadParamsError(BybitClientError):
    """Malformed request or invalid parameters — do NOT retry."""


class BybitRateLimitError(BybitClientError):
    """Too many requests — retry with back-off."""


class BybitTransientError(Exception):
    """Network failure or 5xx server error — retry with back-off."""


# ── Error code classification ─────────────────────────────────────────────────
# Non-exhaustive — covers the codes most relevant to order execution.

_AUTH_CODES: frozenset[int] = frozenset({
    10003,  # invalid api_key
    10004,  # invalid sign
    10005,  # permission denied
})

_RATE_LIMIT_CODES: frozenset[int] = frozenset({
    10006,  # too many requests (order rate limit)
    10018,  # ip rate limit
})

_BAD_PARAMS_CODES: frozenset[int] = frozenset({
    10001,  # parameter error
    110001, # order does not exist
    110007, # insufficient balance
    110009, # order price deviates from mark price
    110012, # order already cancelled
    110013, # cannot be cancelled (filled or expired)
    110014, # reduce-only order qty exceeds position
    110017, # reduce-only but no open position
    110025, # position mode not modified (already set)
})


def _classify_error(code: int, msg: str) -> BybitClientError:
    """Map a Bybit retCode to the appropriate exception subclass."""
    if code in _AUTH_CODES:
        return BybitAuthError(code, msg)
    if code in _RATE_LIMIT_CODES:
        return BybitRateLimitError(code, msg)
    if code in _BAD_PARAMS_CODES:
        return BybitBadParamsError(code, msg)
    return BybitClientError(code, msg)


# ── Retry decorator ───────────────────────────────────────────────────────────

def _retryable(method):
    """
    Decorator: retry BybitRateLimitError and BybitTransientError with
    exponential back-off.  BybitClientError subclasses (auth, bad params)
    propagate immediately — they will not succeed on retry.
    """
    @wraps(method)
    def wrapper(self: "BybitClient", *args, **kwargs):
        cfg   = self._cfg
        delay = cfg.retry_base_delay

        for attempt in range(1, cfg.max_retries + 1):
            try:
                return method(self, *args, **kwargs)

            except BybitRateLimitError as exc:
                wait = min(delay * (2 ** attempt), cfg.retry_max_delay)
                logger.warning(
                    "Rate limit [%d] on %s — backing off %.1fs "
                    "(attempt %d/%d)",
                    exc.code, method.__name__, wait,
                    attempt, cfg.max_retries)
                time.sleep(wait)

            except BybitTransientError as exc:
                if attempt == cfg.max_retries:
                    raise
                wait = min(delay * (2 ** (attempt - 1)), cfg.retry_max_delay)
                logger.warning(
                    "Transient error on %s: %s — retry in %.1fs (%d/%d)",
                    method.__name__, exc, wait,
                    attempt, cfg.max_retries)
                time.sleep(wait)

            # BybitClientError (auth / bad params) reaches here and
            # exits the loop immediately because it is not caught above.

        raise BybitTransientError(
            f"{method.__name__}: max retries ({cfg.max_retries}) exceeded")

    return wrapper


# ── Client ────────────────────────────────────────────────────────────────────

class BybitClient:
    """
    Thread-safe Bybit API v5 execution client.

    Quick start
    -----------
        client = BybitClient.from_env()       # reads BYBIT_* env vars
        ok     = client.ping()                # verify auth + connectivity

        result = client.place_order(
            symbol        = "BTCUSDT",
            side          = "Buy",
            qty           = 0.001,
            order_type    = "Market",
            tp_price      = 70000.0,
            sl_price      = 60000.0,
            order_link_id = "exec-20240101-001",   # idempotency key
        )
        if result:
            print(result.order_id)

    Error handling
    --------------
    All public methods return a typed Result object by default.
    Pass raise_on_error=True to raise BybitClientError instead.
    """

    def __init__(self, cfg: BybitConfig) -> None:
        self._cfg   = cfg
        self._local = threading.local()   # one HTTP session per thread

    @classmethod
    def from_env(cls) -> "BybitClient":
        """Construct from environment variables. Testnet by default."""
        return cls(BybitConfig.from_env())

    # ── Session ───────────────────────────────────────────────────────────────

    @property
    def _session(self) -> HTTP:
        """Return (or lazily create) the per-thread pybit HTTP session."""
        if not hasattr(self._local, "session"):
            self._local.session = HTTP(
                testnet     = self._cfg.testnet,
                api_key     = self._cfg.api_key,
                api_secret  = self._cfg.api_secret,
                recv_window = self._cfg.recv_window,
            )
            logger.debug(
                "New pybit session — thread=%s testnet=%s",
                threading.current_thread().name, self._cfg.testnet)
        return self._local.session

    # ── Internal transport layer ──────────────────────────────────────────────

    def _call(self, fn, **params) -> dict:
        """
        Execute a pybit call and return the inner ``result`` dict on success.

        pybit v5 raises an exception (with a ``status_code`` attribute equal
        to Bybit's retCode) for non-zero responses.  Network failures raise
        standard library exceptions (ConnectionError, Timeout, etc.).

        This method normalises both paths into the project's exception types.
        It never returns a failed response silently.
        """
        try:
            resp = fn(**params)
            # pybit did not raise → retCode == 0, response is good
            return resp.get("result", {})

        except Exception as exc:
            # Distinguish Bybit API errors (have status_code) from network errors
            code = getattr(exc, "status_code", None)
            msg  = getattr(exc, "message",     str(exc))

            if isinstance(code, int) and code > 0:
                raise _classify_error(code, msg) from exc

            # No Bybit error code → network / unexpected failure
            raise BybitTransientError(str(exc)) from exc

    # ── Orders ────────────────────────────────────────────────────────────────

    @_retryable
    def place_order(
        self,
        symbol:         str,
        side:           str,           # "Buy" | "Sell"
        qty:            float,
        order_type:     str            = "Market",
        price:          Optional[float] = None,    # required for Limit
        tp_price:       Optional[float] = None,
        sl_price:       Optional[float] = None,
        tp_trigger_by:  str            = "MarkPrice",
        sl_trigger_by:  str            = "MarkPrice",
        reduce_only:    bool           = False,
        order_link_id:  Optional[str]  = None,
        time_in_force:  str            = "GTC",
        raise_on_error: bool           = False,
    ) -> OrderResult:
        """
        Place a new order on Bybit.

        Idempotency
        -----------
        Always supply ``order_link_id`` (generated by the OrderManager layer).
        Bybit will reject a second submission with the same active
        ``orderLinkId``, so the caller can safely retry after verifying the
        original order does not already exist — preventing duplicate fills.

        Position mode
        -------------
        Assumes one-way mode (positionIdx=0).  Hedge mode is not supported
        in this layer; add positionIdx handling in a subclass if needed.
        """
        params: dict = {
            "category":    self._cfg.category,
            "symbol":      symbol,
            "side":        side,
            "orderType":   order_type,
            "qty":         str(qty),
            "timeInForce": time_in_force,
            "reduceOnly":  reduce_only,
            "positionIdx": 0,           # one-way mode
        }

        if price is not None:
            params["price"] = str(price)
        if tp_price is not None:
            params["takeProfit"]  = str(tp_price)
            params["tpTriggerBy"] = tp_trigger_by
        if sl_price is not None:
            params["stopLoss"]    = str(sl_price)
            params["slTriggerBy"] = sl_trigger_by
        if order_link_id is not None:
            params["orderLinkId"] = order_link_id

        try:
            result = self._call(self._session.place_order, **params)
            logger.info(
                "Order placed  %-8s %-10s %-6s qty=%-10s id=%s link=%s",
                side, symbol, order_type, qty,
                result.get("orderId"), order_link_id)
            return OrderResult(
                success       = True,
                order_id      = result.get("orderId"),
                order_link_id = result.get("orderLinkId"),
                raw           = result,
            )

        except BybitClientError as exc:
            logger.error(
                "place_order failed [%d]: %s  %s %s qty=%s link=%s",
                exc.code, exc.msg, side, symbol, qty, order_link_id)
            if raise_on_error:
                raise
            return OrderResult(
                success    = False,
                error_code = exc.code,
                error_msg  = exc.msg,
            )

    @_retryable
    def cancel_order(
        self,
        symbol:         str,
        order_id:       Optional[str] = None,
        order_link_id:  Optional[str] = None,
        raise_on_error: bool          = False,
    ) -> OrderResult:
        """
        Cancel an open order by exchange ``order_id`` or client ``order_link_id``.
        At least one identifier must be provided.

        "Already gone" treatment
        ------------------------
        Error codes 110001 (order not found) and 110012 (already cancelled)
        are treated as success — the goal (order not active) is achieved
        regardless of the path taken.
        """
        if not order_id and not order_link_id:
            raise ValueError("cancel_order requires order_id or order_link_id")

        params: dict = {
            "category": self._cfg.category,
            "symbol":   symbol,
        }
        if order_id:
            params["orderId"] = order_id
        if order_link_id:
            params["orderLinkId"] = order_link_id

        try:
            result = self._call(self._session.cancel_order, **params)
            logger.info("Order cancelled  %-10s id=%s link=%s",
                        symbol, order_id, order_link_id)
            return OrderResult(
                success       = True,
                order_id      = result.get("orderId"),
                order_link_id = result.get("orderLinkId"),
                raw           = result,
            )

        except BybitBadParamsError as exc:
            if exc.code in {110001, 110012}:
                # Order is already gone — cancel goal is satisfied
                logger.info(
                    "cancel_order: order already inactive [%d] %s — %s",
                    exc.code, symbol, exc.msg)
                return OrderResult(
                    success       = True,
                    order_id      = order_id,
                    order_link_id = order_link_id,
                    error_code    = exc.code,
                    error_msg     = exc.msg,
                )
            logger.error("cancel_order failed [%d]: %s  %s",
                         exc.code, exc.msg, symbol)
            if raise_on_error:
                raise
            return OrderResult(
                success    = False,
                error_code = exc.code,
                error_msg  = exc.msg,
            )

        except BybitClientError as exc:
            logger.error("cancel_order failed [%d]: %s  %s",
                         exc.code, exc.msg, symbol)
            if raise_on_error:
                raise
            return OrderResult(
                success    = False,
                error_code = exc.code,
                error_msg  = exc.msg,
            )

    @_retryable
    def get_order_status(
        self,
        symbol:         str,
        order_id:       Optional[str] = None,
        order_link_id:  Optional[str] = None,
        raise_on_error: bool          = False,
    ) -> OrderResult:
        """
        Query a specific order from the recent order history.

        Primary use: verify that a submitted order actually exists on the
        exchange BEFORE retrying place_order — preventing duplicate fills.
        """
        if not order_id and not order_link_id:
            raise ValueError("get_order_status requires order_id or order_link_id")

        params: dict = {
            "category": self._cfg.category,
            "symbol":   symbol,
            "limit":    1,
        }
        if order_id:
            params["orderId"] = order_id
        if order_link_id:
            params["orderLinkId"] = order_link_id

        try:
            result = self._call(self._session.get_order_history, **params)
            orders = result.get("list", [])
            if not orders:
                return OrderResult(
                    success    = False,
                    error_code = 110001,
                    error_msg  = "Order not found in history",
                )
            o = orders[0]
            return OrderResult(
                success       = True,
                order_id      = o.get("orderId"),
                order_link_id = o.get("orderLinkId"),
                raw           = o,
            )

        except BybitClientError as exc:
            if raise_on_error:
                raise
            return OrderResult(
                success    = False,
                error_code = exc.code,
                error_msg  = exc.msg,
            )

    # ── Positions & open orders ───────────────────────────────────────────────

    @_retryable
    def get_positions(
        self,
        symbol:         Optional[str] = None,
        raise_on_error: bool          = False,
    ) -> PositionsResult:
        """
        Return all open positions (USDT perpetuals).
        Zero-size entries are filtered out automatically.
        Pass ``symbol`` to query a single instrument.
        """
        params: dict = {"category": self._cfg.category}
        if symbol:
            params["symbol"] = symbol
        else:
            params["settleCoin"] = "USDT"

        try:
            result    = self._call(self._session.get_positions, **params)
            positions = [
                self._parse_position(p)
                for p in result.get("list", [])
                if float(p.get("size", 0) or 0) != 0
            ]
            return PositionsResult(success=True, positions=positions)

        except BybitClientError as exc:
            logger.error("get_positions failed [%d]: %s", exc.code, exc.msg)
            if raise_on_error:
                raise
            return PositionsResult(
                success    = False,
                error_code = exc.code,
                error_msg  = exc.msg,
            )

    @_retryable
    def get_open_orders(
        self,
        symbol:         Optional[str] = None,
        raise_on_error: bool          = False,
    ) -> OpenOrdersResult:
        """
        Return all currently open (unfilled) orders.
        Pass ``symbol`` to filter to a single instrument.
        """
        params: dict = {
            "category":   self._cfg.category,
            "openOnly":   0,
            "limit":      50,
        }
        if symbol:
            params["symbol"] = symbol
        else:
            params["settleCoin"] = "USDT"

        try:
            result = self._call(self._session.get_open_orders, **params)
            orders = [self._parse_open_order(o) for o in result.get("list", [])]
            return OpenOrdersResult(success=True, orders=orders)

        except BybitClientError as exc:
            logger.error("get_open_orders failed [%d]: %s", exc.code, exc.msg)
            if raise_on_error:
                raise
            return OpenOrdersResult(
                success    = False,
                error_code = exc.code,
                error_msg  = exc.msg,
            )

    # ── Account queries (read-only, used by RiskManager) ─────────────────────

    @_retryable
    def get_wallet_balance_usdt(self, raise_on_error: bool = False) -> Optional[float]:
        """
        Return the available USDT equity from the Unified account.
        Returns None on failure.
        """
        try:
            result = self._call(
                self._session.get_wallet_balance,
                accountType="UNIFIED")
            for coin in result.get("list", [{}])[0].get("coin", []):
                if coin.get("coin") == "USDT":
                    return float(coin.get("equity") or coin.get("walletBalance") or 0)
            return 0.0
        except BybitClientError as exc:
            logger.error("get_wallet_balance_usdt failed [%d]: %s", exc.code, exc.msg)
            if raise_on_error:
                raise
            return None

    @_retryable
    def get_closed_pnl(
        self,
        start_time_ms:  int,
        symbol:         Optional[str] = None,
        raise_on_error: bool          = False,
    ) -> Optional[float]:
        """
        Sum all realised PnL (USDT) for closed positions since ``start_time_ms``
        (Unix milliseconds).  Returns None on API failure.
        Used by RiskManager for the daily loss circuit-breaker.
        """
        params: dict = {
            "category":  self._cfg.category,
            "limit":     200,
            "startTime": str(start_time_ms),
        }
        if symbol:
            params["symbol"] = symbol

        try:
            result     = self._call(self._session.get_closed_pnl, **params)
            total_pnl  = sum(
                float(r.get("closedPnl") or 0)
                for r in result.get("list", []))
            return round(total_pnl, 4)
        except BybitClientError as exc:
            logger.error("get_closed_pnl failed [%d]: %s", exc.code, exc.msg)
            if raise_on_error:
                raise
            return None

    # ── Trading-stop & mark price ─────────────────────────────────────────────

    @_retryable
    def get_mark_price(
        self,
        symbol:         str,
        raise_on_error: bool = False,
    ) -> Optional[float]:
        """Return the current mark price for ``symbol``. Returns None on failure."""
        try:
            result = self._call(
                self._session.get_tickers,
                category = self._cfg.category,
                symbol   = symbol,
            )
            items = result.get("list", [])
            if items:
                v = items[0].get("markPrice") or items[0].get("lastPrice")
                return float(v) if v else None
            return None
        except BybitClientError as exc:
            logger.error("get_mark_price failed [%d]: %s  %s",
                         exc.code, exc.msg, symbol)
            if raise_on_error:
                raise
            return None

    @_retryable
    def set_trading_stop(
        self,
        symbol:         str,
        sl_price:       Optional[float] = None,
        tp_price:       Optional[float] = None,
        sl_trigger_by:  str             = "MarkPrice",
        tp_trigger_by:  str             = "MarkPrice",
        raise_on_error: bool            = False,
    ) -> OrderResult:
        """
        Set or update the stop-loss / take-profit for an open position.

        At least one of ``sl_price`` or ``tp_price`` must be provided.
        To cancel an existing SL pass ``sl_price=0`` (Bybit convention).
        """
        if sl_price is None and tp_price is None:
            return OrderResult(
                success   = False,
                error_msg = "set_trading_stop: sl_price or tp_price required",
            )

        params: dict = {
            "category":    self._cfg.category,
            "symbol":      symbol,
            "positionIdx": 0,
        }
        if sl_price is not None:
            params["stopLoss"]    = str(sl_price)
            params["slTriggerBy"] = sl_trigger_by
        if tp_price is not None:
            params["takeProfit"]  = str(tp_price)
            params["tpTriggerBy"] = tp_trigger_by

        try:
            result = self._call(self._session.set_trading_stop, **params)
            logger.info("set_trading_stop  %-10s  sl=%s  tp=%s",
                        symbol, sl_price, tp_price)
            return OrderResult(success=True, raw=result)
        except BybitClientError as exc:
            logger.error("set_trading_stop failed [%d]: %s  %s",
                         exc.code, exc.msg, symbol)
            if raise_on_error:
                raise
            return OrderResult(
                success    = False,
                error_code = exc.code,
                error_msg  = exc.msg,
            )

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def ping(self) -> bool:
        """
        Verify connectivity and authentication by making an authenticated
        wallet-balance call.  Returns True on success, False on any failure.
        Logs the active environment (testnet / mainnet).
        """
        try:
            self._call(
                self._session.get_wallet_balance,
                accountType="UNIFIED")
            env = "TESTNET" if self._cfg.testnet else "MAINNET"
            logger.info("Bybit client connected [%s]  key=...%s",
                        env, self._cfg.api_key[-4:])
            return True
        except Exception as exc:
            logger.error("Bybit ping failed: %s", exc)
            return False

    # ── Parsers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_position(raw: dict) -> PositionInfo:
        def _f(key: str) -> float:
            return float(raw.get(key) or 0)

        tp = _f("takeProfit")
        sl = _f("stopLoss")

        return PositionInfo(
            symbol         = raw.get("symbol",        ""),
            side           = raw.get("side",          "None"),
            size           = _f("size"),
            avg_price      = _f("avgPrice"),
            unrealised_pnl = _f("unrealisedPnl"),
            liq_price      = _f("liqPrice"),
            leverage       = _f("leverage"),
            tp_price       = tp if tp else None,
            sl_price       = sl if sl else None,
            raw            = raw,
        )

    @staticmethod
    def _parse_open_order(raw: dict) -> OpenOrderInfo:
        price_raw = raw.get("price")
        return OpenOrderInfo(
            order_id      = raw.get("orderId",      ""),
            order_link_id = raw.get("orderLinkId",  ""),
            symbol        = raw.get("symbol",        ""),
            side          = raw.get("side",          ""),
            order_type    = raw.get("orderType",     ""),
            qty           = float(raw.get("qty")     or 0),
            price         = float(price_raw) if price_raw and float(price_raw) else None,
            status        = raw.get("orderStatus",   ""),
            created_time  = int(raw.get("createdTime") or 0),
            raw           = raw,
        )


# ── Async Bybit Client (aiohttp — execution path only) ────────────────────────

_TESTNET_URL = "https://api-testnet.bybit.com"
_MAINNET_URL = "https://api.bybit.com"


def _async_retryable(method):
    """
    Async retry decorator: backs off with asyncio.sleep on rate-limit / transient errors.

    Design: retriable exceptions (BybitRateLimitError, BybitTransientError) must
    propagate OUT of each public method's own try/except so this decorator sees them.
    Public methods re-raise BybitRateLimitError explicitly before catching the broader
    BybitClientError.  BybitTransientError is not a BybitClientError subclass so it
    already propagates automatically.
    """
    @wraps(method)
    async def wrapper(self: "AsyncBybitClient", *args, **kwargs):
        cfg   = self._cfg
        delay = cfg.retry_base_delay
        for attempt in range(1, cfg.max_retries + 1):
            try:
                return await method(self, *args, **kwargs)
            except asyncio.CancelledError:
                raise                          # D-8: never suppress
            except BybitRateLimitError as exc:
                if attempt == cfg.max_retries:
                    raise
                wait = min(delay * (2 ** attempt), cfg.retry_max_delay)
                logger.warning(
                    "Rate limit [%d] on %s — asyncio.sleep %.1fs (attempt %d/%d)",
                    exc.code, method.__name__, wait, attempt, cfg.max_retries)
                await asyncio.sleep(wait)
            except BybitTransientError as exc:
                if attempt == cfg.max_retries:
                    raise
                wait = min(delay * (2 ** (attempt - 1)), cfg.retry_max_delay)
                logger.warning(
                    "Transient error on %s: %s — retry in %.1fs (%d/%d)",
                    method.__name__, exc, wait, attempt, cfg.max_retries)
                await asyncio.sleep(wait)
        raise BybitTransientError(
            f"{method.__name__}: max retries ({cfg.max_retries}) exceeded")
    return wrapper


class AsyncBybitClient:
    """
    Async Bybit v5 execution client using aiohttp.

    Replaces BybitClient in the execution path (risk_manager, execution_engine).
    Does NOT replace data_bridge.BybitBridge which uses pybit thread-local sessions.

    Usage
    -----
        client = AsyncBybitClient(BybitConfig.from_env())
        await client.ping()
        result = await client.place_order(symbol="BTCUSDT", side="Buy", qty=0.001)
        await client.close()
    """

    def __init__(self, cfg: BybitConfig) -> None:
        self._cfg     = cfg
        self._session: Optional[aiohttp.ClientSession] = None
        self._base    = _TESTNET_URL if cfg.testnet else _MAINNET_URL

    @classmethod
    def from_env(cls) -> "AsyncBybitClient":
        return cls(BybitConfig.from_env())

    # ── Session ───────────────────────────────────────────────────────────────

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def close(self) -> None:
        """Close the underlying aiohttp session. Call on app shutdown."""
        if self._session and not self._session.closed:
            await self._session.close()

    # ── Signing ───────────────────────────────────────────────────────────────

    def _sign(self, ts: int, body: str) -> str:
        """
        Bybit v5 HMAC-SHA256 signature.
        param_str = timestamp + api_key + recv_window + body_or_query
        """
        param_str = f"{ts}{self._cfg.api_key}{self._cfg.recv_window}{body}"
        return hmac.new(
            self._cfg.api_secret.encode("utf-8"),
            param_str.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def _auth_headers(self, ts: int, body: str) -> dict:
        return {
            "X-BAPI-API-KEY":    self._cfg.api_key,
            "X-BAPI-TIMESTAMP":  str(ts),
            "X-BAPI-SIGN":       self._sign(ts, body),
            "X-BAPI-RECV-WINDOW": str(self._cfg.recv_window),
            "Content-Type":      "application/json",
        }

    # ── Transport ─────────────────────────────────────────────────────────────

    async def _post(self, endpoint: str, params: dict) -> dict:
        """Signed POST → returns result dict or raises BybitClientError / BybitTransientError."""
        session   = await self._get_session()
        ts        = int(time.time() * 1000)
        body_str  = _json_mod.dumps(params)
        headers   = self._auth_headers(ts, body_str)
        url       = self._base + endpoint
        try:
            async with session.post(url, data=body_str, headers=headers) as resp:
                data = await resp.json(content_type=None)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise BybitTransientError(str(exc)) from exc
        return self._unwrap(data)

    async def _get(self, endpoint: str, params: dict, *, public: bool = False) -> dict:
        """Signed GET → returns result dict or raises BybitClientError / BybitTransientError."""
        session  = await self._get_session()
        ts       = int(time.time() * 1000)
        qs       = "&".join(f"{k}={v}" for k, v in params.items())
        headers  = {} if public else self._auth_headers(ts, qs)
        url      = self._base + endpoint
        try:
            async with session.get(url, params=params, headers=headers) as resp:
                data = await resp.json(content_type=None)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise BybitTransientError(str(exc)) from exc
        return self._unwrap(data)

    @staticmethod
    def _unwrap(data: dict) -> dict:
        code = data.get("retCode", 0)
        msg  = data.get("retMsg", "")
        if code != 0:
            raise _classify_error(code, msg)
        return data.get("result", {})

    # ── Orders ────────────────────────────────────────────────────────────────

    @_async_retryable
    async def place_order(
        self,
        symbol:        str,
        side:          str,
        qty:           float,
        order_type:    str            = "Market",
        price:         Optional[float] = None,
        tp_price:      Optional[float] = None,
        sl_price:      Optional[float] = None,
        tp_trigger_by: str            = "MarkPrice",
        sl_trigger_by: str            = "MarkPrice",
        reduce_only:   bool           = False,
        order_link_id: Optional[str]  = None,
        time_in_force: str            = "GTC",
        raise_on_error: bool          = False,
    ) -> OrderResult:
        params: dict = {
            "category":    self._cfg.category,
            "symbol":      symbol,
            "side":        side,
            "orderType":   order_type,
            "qty":         str(qty),
            "timeInForce": time_in_force,
            "reduceOnly":  reduce_only,
            "positionIdx": 0,
        }
        if price is not None:
            params["price"] = str(price)
        if tp_price is not None:
            params["takeProfit"]  = str(tp_price)
            params["tpTriggerBy"] = tp_trigger_by
        if sl_price is not None:
            params["stopLoss"]    = str(sl_price)
            params["slTriggerBy"] = sl_trigger_by
        if order_link_id is not None:
            params["orderLinkId"] = order_link_id
        try:
            result = await self._post("/v5/order/create", params)
            logger.info("Order placed  %-8s %-10s qty=%-10s id=%s link=%s",
                        side, symbol, qty, result.get("orderId"), order_link_id)
            return OrderResult(
                success       = True,
                order_id      = result.get("orderId"),
                order_link_id = result.get("orderLinkId"),
                raw           = result,
            )
        except asyncio.CancelledError:
            raise
        except BybitRateLimitError:
            raise  # Let _async_retryable handle retries
        except BybitClientError as exc:
            logger.error("place_order failed [%d]: %s  %s %s qty=%s",
                         exc.code, exc.msg, side, symbol, qty)
            if raise_on_error:
                raise
            return OrderResult(success=False, error_code=exc.code, error_msg=exc.msg)

    @_async_retryable
    async def cancel_order(
        self,
        symbol:        str,
        order_id:      Optional[str] = None,
        order_link_id: Optional[str] = None,
        raise_on_error: bool         = False,
    ) -> OrderResult:
        if not order_id and not order_link_id:
            raise ValueError("cancel_order requires order_id or order_link_id")
        params: dict = {"category": self._cfg.category, "symbol": symbol}
        if order_id:
            params["orderId"] = order_id
        if order_link_id:
            params["orderLinkId"] = order_link_id
        try:
            result = await self._post("/v5/order/cancel", params)
            return OrderResult(
                success=True,
                order_id=result.get("orderId"),
                order_link_id=result.get("orderLinkId"),
                raw=result,
            )
        except asyncio.CancelledError:
            raise
        except BybitRateLimitError:
            raise  # Let _async_retryable handle retries
        except BybitBadParamsError as exc:
            if exc.code in {110001, 110012}:
                return OrderResult(success=True, order_id=order_id,
                                   order_link_id=order_link_id,
                                   error_code=exc.code, error_msg=exc.msg)
            if raise_on_error:
                raise
            return OrderResult(success=False, error_code=exc.code, error_msg=exc.msg)
        except BybitClientError as exc:
            if raise_on_error:
                raise
            return OrderResult(success=False, error_code=exc.code, error_msg=exc.msg)

    @_async_retryable
    async def get_order_status(
        self,
        symbol:        str,
        order_id:      Optional[str] = None,
        order_link_id: Optional[str] = None,
        raise_on_error: bool         = False,
    ) -> OrderResult:
        if not order_id and not order_link_id:
            raise ValueError("get_order_status requires order_id or order_link_id")
        params: dict = {"category": self._cfg.category, "symbol": symbol, "limit": "1"}
        if order_id:
            params["orderId"] = order_id
        if order_link_id:
            params["orderLinkId"] = order_link_id
        try:
            result = await self._get("/v5/order/history", params)
            orders = result.get("list", [])
            if not orders:
                return OrderResult(success=False, error_code=110001,
                                   error_msg="Order not found in history")
            o = orders[0]
            return OrderResult(success=True, order_id=o.get("orderId"),
                               order_link_id=o.get("orderLinkId"), raw=o)
        except asyncio.CancelledError:
            raise
        except BybitRateLimitError:
            raise
        except BybitClientError as exc:
            if raise_on_error:
                raise
            return OrderResult(success=False, error_code=exc.code, error_msg=exc.msg)

    # ── Positions & open orders ───────────────────────────────────────────────

    @_async_retryable
    async def get_positions(
        self,
        symbol:        Optional[str] = None,
        raise_on_error: bool         = False,
    ) -> PositionsResult:
        params: dict = {"category": self._cfg.category}
        if symbol:
            params["symbol"] = symbol
        else:
            params["settleCoin"] = "USDT"
        try:
            result    = await self._get("/v5/position/list", params)
            positions = [
                BybitClient._parse_position(p)
                for p in result.get("list", [])
                if float(p.get("size", 0) or 0) != 0
            ]
            return PositionsResult(success=True, positions=positions)
        except asyncio.CancelledError:
            raise
        except BybitRateLimitError:
            raise
        except BybitClientError as exc:
            if raise_on_error:
                raise
            return PositionsResult(success=False, error_code=exc.code, error_msg=exc.msg)

    @_async_retryable
    async def get_open_orders(
        self,
        symbol:        Optional[str] = None,
        raise_on_error: bool         = False,
    ) -> OpenOrdersResult:
        params: dict = {"category": self._cfg.category, "openOnly": "0", "limit": "50"}
        if symbol:
            params["symbol"] = symbol
        else:
            params["settleCoin"] = "USDT"
        try:
            result = await self._get("/v5/order/realtime", params)
            orders = [BybitClient._parse_open_order(o) for o in result.get("list", [])]
            return OpenOrdersResult(success=True, orders=orders)
        except asyncio.CancelledError:
            raise
        except BybitRateLimitError:
            raise
        except BybitClientError as exc:
            if raise_on_error:
                raise
            return OpenOrdersResult(success=False, error_code=exc.code, error_msg=exc.msg)

    # ── Account queries ───────────────────────────────────────────────────────

    @_async_retryable
    async def get_wallet_balance_usdt(self, raise_on_error: bool = False) -> Optional[float]:
        try:
            result = await self._get("/v5/account/wallet-balance",
                                     {"accountType": "UNIFIED"})
            for coin in result.get("list", [{}])[0].get("coin", []):
                if coin.get("coin") == "USDT":
                    return float(coin.get("equity") or coin.get("walletBalance") or 0)
            return 0.0
        except asyncio.CancelledError:
            raise
        except BybitRateLimitError:
            raise
        except BybitClientError as exc:
            logger.error("get_wallet_balance_usdt failed [%d]: %s", exc.code, exc.msg)
            if raise_on_error:
                raise
            return None

    @_async_retryable
    async def get_closed_pnl(
        self,
        start_time_ms:  int,
        symbol:         Optional[str] = None,
        raise_on_error: bool          = False,
    ) -> Optional[float]:
        params: dict = {
            "category":  self._cfg.category,
            "limit":     "200",
            "startTime": str(start_time_ms),
        }
        if symbol:
            params["symbol"] = symbol
        try:
            result    = await self._get("/v5/position/closed-pnl", params)
            total_pnl = sum(
                float(r.get("closedPnl") or 0)
                for r in result.get("list", []))
            return round(total_pnl, 4)
        except asyncio.CancelledError:
            raise
        except BybitRateLimitError:
            raise
        except BybitClientError as exc:
            logger.error("get_closed_pnl failed [%d]: %s", exc.code, exc.msg)
            if raise_on_error:
                raise
            return None

    async def get_closed_pnl_list(
        self,
        limit:          int,
        start_time_ms:  int,
        symbol:         Optional[str] = None,
        raise_on_error: bool          = False,
    ) -> Optional[list]:
        """Return the raw closed-PnL records (most-recent first), not the sum.

        Used by RiskManager's consecutive-loss circuit breaker. Returns None on
        error so the caller can degrade gracefully (skip the check).
        """
        params: dict = {
            "category":  self._cfg.category,
            "limit":     str(int(limit)),
            "startTime": str(start_time_ms),
        }
        if symbol:
            params["symbol"] = symbol
        try:
            result = await self._get("/v5/position/closed-pnl", params)
            return result.get("list", [])
        except asyncio.CancelledError:
            raise
        except BybitRateLimitError:
            raise
        except BybitClientError as exc:
            logger.error("get_closed_pnl_list failed [%d]: %s", exc.code, exc.msg)
            if raise_on_error:
                raise
            return None

    # ── Mark price & trading stop ─────────────────────────────────────────────

    @_async_retryable
    async def get_mark_price(
        self,
        symbol:        str,
        raise_on_error: bool = False,
    ) -> Optional[float]:
        try:
            result = await self._get(
                "/v5/market/tickers",
                {"category": self._cfg.category, "symbol": symbol},
                public=True,
            )
            items = result.get("list", [])
            if items:
                v = items[0].get("markPrice") or items[0].get("lastPrice")
                return float(v) if v else None
            return None
        except asyncio.CancelledError:
            raise
        except BybitRateLimitError:
            raise
        except BybitClientError as exc:
            logger.error("get_mark_price failed [%d]: %s  %s",
                         exc.code, exc.msg, symbol)
            if raise_on_error:
                raise
            return None

    @_async_retryable
    async def set_trading_stop(
        self,
        symbol:        str,
        sl_price:      Optional[float] = None,
        tp_price:      Optional[float] = None,
        sl_trigger_by: str             = "MarkPrice",
        tp_trigger_by: str             = "MarkPrice",
        raise_on_error: bool           = False,
    ) -> OrderResult:
        if sl_price is None and tp_price is None:
            return OrderResult(success=False,
                               error_msg="set_trading_stop: sl_price or tp_price required")
        params: dict = {"category": self._cfg.category, "symbol": symbol, "positionIdx": 0}
        if sl_price is not None:
            params["stopLoss"]    = str(sl_price)
            params["slTriggerBy"] = sl_trigger_by
        if tp_price is not None:
            params["takeProfit"]  = str(tp_price)
            params["tpTriggerBy"] = tp_trigger_by
        try:
            result = await self._post("/v5/position/trading-stop", params)
            return OrderResult(success=True, raw=result)
        except asyncio.CancelledError:
            raise
        except BybitRateLimitError:
            raise
        except BybitClientError as exc:
            if raise_on_error:
                raise
            return OrderResult(success=False, error_code=exc.code, error_msg=exc.msg)

    # ── Diagnostics ───────────────────────────────────────────────────────────

    async def ping(self) -> bool:
        try:
            await self.get_wallet_balance_usdt(raise_on_error=True)
            env = "TESTNET" if self._cfg.testnet else "MAINNET"
            logger.info("AsyncBybitClient connected [%s]  key=...%s",
                        env, self._cfg.api_key[-4:])
            return True
        except Exception as exc:
            logger.error("AsyncBybitClient ping failed: %s", exc)
            return False
