"""
risk_manager.py
===============
Pre-trade risk gate. Evaluates every TradeProposal before any order is placed.

Responsibilities
----------------
- Calculate position size from account balance (three sizing modes).
- Enforce daily loss limit as % of account equity.
- Enforce maximum concurrent open positions.
- Enforce maximum consecutive losses (circuit breaker).
- Enforce per-asset cooldown after a closed trade.
- Enforce hard notional and leverage caps.
- Validate SL distance is within acceptable range.

Design principles
-----------------
- Pure gate: evaluate() is the only entry point. It is called by the layer
  above (SignalConsumer / ExecutionEngine). It never places or modifies orders.
- Read-only access to BybitClient (balance + closed PnL queries only).
- Read-only access to StateStore (open position count + cooldown check).
- All API results are cached with a short TTL to avoid per-signal API spam.
- Every rejection carries a human-readable reason for the audit log.
- All limits are configurable via RiskConfig; no magic numbers in logic.
"""

from __future__ import annotations

import asyncio
import calendar
import json
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

import aiofiles

from bybit_client import BybitClient
from quant_overlay import _meta_step
from state_store import StateStore

if TYPE_CHECKING:
    import pandas as pd
    from vol_targeting import VolatilityTargetSizer

logger = logging.getLogger(__name__)


# ── Configuration ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RiskConfig:
    """
    All risk parameters in one place.  Pass to RiskManager at startup.
    Values can be loaded from a YAML / env-var layer; the defaults here are
    conservative and suitable for a testnet starting point.

    Sizing modes
    ------------
    "fixed_usdt"   Use a fixed USDT margin per trade regardless of balance.
                   Simple but does not scale with account growth.

    "account_pct"  Allocate a fixed % of account equity as margin each trade.
                   Position grows with the account; simple to reason about.

    "risk_pct"     Size the position so that a SL hit loses exactly
                   ``risk_per_trade_pct`` % of account equity.
                   Requires a valid sl_price in the TradeProposal.
                   Most professional approach for futures.
    """

    # ── Sizing ────────────────────────────────────────────────────────────────
    sizing_mode:        str   = "risk_pct"   # "fixed_usdt" | "account_pct" | "risk_pct"
    fixed_usdt:         float = 100.0        # margin per trade (fixed_usdt mode)
    account_pct:        float = 5.0          # % of equity used as margin (account_pct mode)
    risk_per_trade_pct: float = 1.0          # % of equity risked per trade (risk_pct mode)
    default_leverage:   float = 5.0          # applied when TradeProposal.leverage is None
    default_sl_pct:     float = 2.0          # fallback SL distance % when sl_price absent
                                             # only used in risk_pct mode with no SL provided

    # ── Hard caps ─────────────────────────────────────────────────────────────
    max_leverage:         float = 20.0       # reject if intent requests higher
    max_position_usdt:    float = 5_000.0    # notional cap per trade
    min_position_usdt:    float = 10.0       # below this notional → reject
    max_sl_distance_pct:  float = 10.0       # SL > 10% from entry → reject

    # ── Concurrent exposure ───────────────────────────────────────────────────
    max_open_positions: int = 3              # count of non-terminal orders

    # ── Loss limits ───────────────────────────────────────────────────────────
    daily_loss_limit_pct:   float = 5.0      # % of account equity lost today → halt
    max_consecutive_losses: int   = 5        # N consecutive losers → halt

    # ── Cooldown ──────────────────────────────────────────────────────────────
    asset_cooldown_seconds: float = 300.0    # min gap between trades on same asset

    # ── API cache TTL (seconds) ───────────────────────────────────────────────
    balance_cache_ttl:      float = 30.0
    pnl_cache_ttl:          float = 60.0
    consec_loss_cache_ttl:  float = 120.0

    # ── Volatility targeting ───────────────────────────────────────────────────
    use_vol_targeting: bool  = False   # enable GARCH/rolling-std size scaling
    target_vol_pct:    float = 1.0     # neutral per-bar vol (%); multiplier = 1.0 at this level

    # ── Meta-Labeling (B3) ────────────────────────────────────────────────────
    use_meta:    bool  = False  # enable f(p_meta) graded sizing
    meta_p0:     float = 0.5    # calibration floor: f(p) = clamp((p-p0)/(1-p0), 0, 1)
    meta_p_skip: float = 0.0    # extreme floor: reject when p_meta < meta_p_skip (0 = disabled)


# ── Input / output types ──────────────────────────────────────────────────────

@dataclass
class TradeProposal:
    """
    A signal-layer request for a trade, before risk validation or sizing.

    The RiskManager evaluates this and — if approved — returns a RiskDecision
    containing the calculated ``qty`` and other sizing fields.  The calling
    layer then builds a TradeIntent from those values.
    """

    symbol:          str
    side:            str             # "Buy" | "Sell"
    entry_price:     float
    idempotency_key: str
    sl_price:        Optional[float] = None
    tp_price:        Optional[float] = None
    leverage:        Optional[float] = None   # None → use RiskConfig.default_leverage
    source:          str             = ""
    p_meta:          Optional[float] = None   # B3: ML win-probability (None = model absent → permissive)


@dataclass
class RiskDecision:
    """
    The verdict returned by RiskManager.evaluate().

    When ``approved=True``, all sizing fields are populated and ready for the
    OrderManager to use directly.

    When ``approved=False``, ``rejection_reason`` explains why.
    ``checks_passed`` records which checks passed before the rejection
    (useful for debugging thresholds).
    """

    approved:             bool
    rejection_reason:     str              = ""

    # Populated only when approved=True
    qty:                  float            = 0.0
    notional_usdt:        float            = 0.0    # qty × entry_price
    margin_usdt:          float            = 0.0    # notional / leverage
    risk_usdt:            float            = 0.0    # loss if SL hit (after fees est.)
    risk_pct_of_account:  float            = 0.0
    leverage:             float            = 1.0

    # Audit
    checks_passed:        list[str]        = field(default_factory=list)
    account_balance_usdt: float            = 0.0

    def __bool__(self) -> bool:
        return self.approved


@dataclass
class RiskOverride:
    """
    Verdict returned by DynamicRiskController.evaluate_trade_risk().

    action   "APPROVE" — pass through unchanged
             "REDUCE"  — pass through with modified tp_pct / sl_pct / leverage
             "REJECT"  — block the trade entirely

    tp_pct / sl_pct / leverage are None when no change was applied.
    """
    action:   str                   # "APPROVE" | "REDUCE" | "REJECT"
    reason:   str             = ""
    tp_pct:   Optional[float] = None
    sl_pct:   Optional[float] = None
    leverage: Optional[float] = None


# ── Rejection factory helpers (keeps evaluate() readable) ────────────────────

def _reject(reason: str, passed: list[str]) -> RiskDecision:
    logger.warning("Risk rejected: %s  (passed: %s)", reason, passed)
    return RiskDecision(approved=False, rejection_reason=reason,
                        checks_passed=passed)


def _approve(
    qty:      float,
    notional: float,
    margin:   float,
    risk:     float,
    risk_pct: float,
    leverage: float,
    balance:  float,
    passed:   list[str],
) -> RiskDecision:
    logger.info(
        "Risk approved  qty=%.6f  notional=%.2f  margin=%.2f  "
        "risk=%.2f (%.2f%% acct)  lev=%.1fx",
        qty, notional, margin, risk, risk_pct, leverage)
    return RiskDecision(
        approved             = True,
        qty                  = qty,
        notional_usdt        = notional,
        margin_usdt          = margin,
        risk_usdt            = risk,
        risk_pct_of_account  = risk_pct,
        leverage             = leverage,
        account_balance_usdt = balance,
        checks_passed        = passed,
    )


# ── Risk Manager ──────────────────────────────────────────────────────────────

class RiskManager:
    """
    Stateless gate (with short-lived API caches) that validates every
    TradeProposal before it becomes a TradeIntent.

    Usage
    -----
        cfg     = RiskConfig(sizing_mode="risk_pct", risk_per_trade_pct=1.0, ...)
        rm      = RiskManager(cfg, store, client)
        decision= rm.evaluate(proposal)

        if decision:
            intent = TradeIntent(
                symbol          = proposal.symbol,
                side            = proposal.side,
                qty             = decision.qty,
                tp_price        = proposal.tp_price,
                sl_price        = proposal.sl_price,
                ...
            )
    """

    def __init__(
        self,
        config: RiskConfig,
        store:  StateStore,
        client: BybitClient,
    ) -> None:
        self._cfg    = config
        self._store  = store
        self._client = client

        # (cached_value, cache_timestamp) — populated lazily
        self._balance_cache:    tuple[float, float] = (0.0, 0.0)
        self._pnl_cache:        tuple[float, float] = (0.0, 0.0)
        self._closs_cache:      tuple[int,   float] = (0,   0.0)

        # Per-cache asyncio.Lock — prevents stampede under concurrent evaluate() calls (D-2)
        self._balance_lock: asyncio.Lock = asyncio.Lock()
        self._pnl_lock:     asyncio.Lock = asyncio.Lock()
        self._closs_lock:   asyncio.Lock = asyncio.Lock()

        # Vol-targeting sizer — instantiated once here; None when feature is disabled.
        # Import is deferred so that a missing vol_targeting.py does not break the
        # module when use_vol_targeting=False.
        self._vol_sizer: Optional["VolatilityTargetSizer"] = None
        if config.use_vol_targeting:
            from vol_targeting import VolatilityTargetSizer, VolTargetConfig  # noqa: PLC0415
            self._vol_sizer = VolatilityTargetSizer(
                VolTargetConfig(target_volatility=config.target_vol_pct)
            )

    # ── Primary entry point ───────────────────────────────────────────────────

    async def evaluate(
        self,
        proposal:  TradeProposal,
        price_df:  Optional[pd.DataFrame] = None,
    ) -> RiskDecision:
        """
        Evaluate a TradeProposal against all configured risk rules.

        Checks run in order of cheapness (no I/O first):
            1.  Basic field validation            (local)
            2.  Leverage cap                      (local)
            3.  SL distance                       (local)
            4.  Asset cooldown                    (StateStore)
            5.  Open position count               (StateStore)
            6.  Account balance fetch             (Bybit API, cached)
            7.  Daily loss limit                  (Bybit API, cached)
            8.  Consecutive loss circuit-breaker  (Bybit API, cached)
            9.  Position sizing & notional caps   (local, uses balance)

        ``price_df`` — optional OHLCV DataFrame for the signal's asset.
        When ``RiskConfig.use_vol_targeting=True`` and ``price_df`` is provided,
        the computed qty is scaled by the GARCH/rolling-std inverse-vol multiplier
        before the notional-cap checks.  The min_position_usdt floor is applied
        after scaling so the feature cannot reduce qty below the hard minimum.

        Returns a RiskDecision with ``approved=True`` and all sizing fields
        populated, or ``approved=False`` with a human-readable reason.
        """
        passed: list[str] = []
        cfg    = self._cfg

        leverage = proposal.leverage if proposal.leverage is not None \
                   else cfg.default_leverage

        # ── 1. Field validation ───────────────────────────────────────────────
        err = _validate_proposal(proposal)
        if err:
            return _reject(err, passed)
        passed.append("fields")

        # ── 2. Leverage cap ───────────────────────────────────────────────────
        if leverage > cfg.max_leverage:
            return _reject(
                f"leverage {leverage}x exceeds max {cfg.max_leverage}x", passed)
        passed.append("leverage")

        # ── 3. SL distance ────────────────────────────────────────────────────
        if proposal.sl_price is not None:
            sl_dist_pct = (abs(proposal.entry_price - proposal.sl_price)
                           / proposal.entry_price * 100)
            if sl_dist_pct > cfg.max_sl_distance_pct:
                return _reject(
                    f"SL distance {sl_dist_pct:.2f}% exceeds max "
                    f"{cfg.max_sl_distance_pct}%", passed)
            if sl_dist_pct == 0:
                return _reject("SL price equals entry price", passed)
        passed.append("sl_distance")

        # ── 4. Asset cooldown ─────────────────────────────────────────────────
        cooldown_remaining = await self._cooldown_remaining(proposal.symbol)
        if cooldown_remaining > 0:
            return _reject(
                f"{proposal.symbol} in cooldown — {cooldown_remaining:.0f}s remaining",
                passed)
        passed.append("cooldown")

        # ── 5. Open position count ────────────────────────────────────────────
        open_count = await self._count_open_positions()
        if open_count >= cfg.max_open_positions:
            return _reject(
                f"max open positions reached ({open_count}/{cfg.max_open_positions})",
                passed)
        passed.append("open_positions")

        # ── 6. Account balance ────────────────────────────────────────────────
        balance = await self._get_balance()
        if balance is None:
            return _reject("could not fetch account balance from exchange", passed)
        if balance <= 0:
            return _reject(f"insufficient account balance: {balance:.2f} USDT", passed)
        passed.append("balance")

        # ── 7. Daily loss limit ───────────────────────────────────────────────
        daily_loss = await self._get_daily_loss_usdt()
        if daily_loss is None:
            # Fail open with a warning rather than blocking all trades
            logger.warning("evaluate: daily PnL query failed — skipping daily loss check")
        else:
            loss_limit_usdt = balance * cfg.daily_loss_limit_pct / 100
            if daily_loss < 0 and abs(daily_loss) >= loss_limit_usdt:
                return _reject(
                    f"daily loss limit breached: {daily_loss:.2f} USDT "
                    f"(limit: -{loss_limit_usdt:.2f} USDT)", passed)
        passed.append("daily_loss")

        # ── 8. Consecutive loss circuit-breaker ───────────────────────────────
        consec = await self._get_consecutive_losses()
        if consec is None:
            logger.warning("evaluate: consecutive loss query failed — skipping check")
        elif consec >= cfg.max_consecutive_losses:
            return _reject(
                f"consecutive loss circuit-breaker: {consec} losses in a row "
                f"(limit: {cfg.max_consecutive_losses})", passed)
        passed.append("consecutive_losses")

        # ── Vol-targeting multiplier (computed once, passed into sizing) ─────────
        m_vol = 1.0
        if self._vol_sizer is not None and price_df is not None:
            try:
                est   = await asyncio.to_thread(self._vol_sizer.estimate, price_df)
                m_vol = est.multiplier
                logger.info(
                    "vol_targeting [%s]: σ=%.4f%% method=%s n=%d → ×%.3f",
                    proposal.symbol, est.volatility, est.method, est.n_obs, m_vol,
                )
            except Exception as exc:
                logger.warning(
                    "vol_targeting: estimate failed for %s (%s) — m_vol=1.0",
                    proposal.symbol, exc,
                )
        elif self._vol_sizer is not None and price_df is None:
            logger.debug(
                "vol_targeting enabled but no price_df supplied for %s — m_vol=1.0",
                proposal.symbol,
            )

        # ── 9. Position sizing ────────────────────────────────────────────────
        sizing = self._calculate_sizing(proposal, leverage, balance, m_vol=m_vol)
        if isinstance(sizing, str):   # error message
            return _reject(sizing, passed)

        qty, notional, margin, risk_usdt, risk_pct = sizing
        passed.append("sizing")

        # ── 9b. Meta-labeling graded sizing (B3) ──────────────────────────────
        # p_meta=None means model absent → permissive default (no block, no scale).
        # p_skip check runs only when both use_meta=True and meta_p_skip > 0.
        if cfg.use_meta:
            p_meta = proposal.p_meta
            # Guard: coerce and validate p_meta before arithmetic.
            # float("nan") would pass all notional-cap checks (nan comparisons are
            # always False) and produce a nan qty order sent to the exchange.
            if p_meta is not None:
                try:
                    p_meta = float(p_meta)
                except (TypeError, ValueError):
                    return _reject(
                        f"meta-label p_meta is not numeric: {proposal.p_meta!r}", passed)
                if not math.isfinite(p_meta):
                    return _reject(
                        f"meta-label p_meta is not finite: {p_meta}", passed)
                if not 0.0 <= p_meta <= 1.0:
                    return _reject(
                        f"meta-label p_meta out of [0,1]: {p_meta}", passed)
            if p_meta is not None and cfg.meta_p_skip > 0.0 and p_meta < cfg.meta_p_skip:
                return _reject(
                    f"meta-label p_skip floor: p_meta={p_meta:.3f} < "
                    f"p_skip={cfg.meta_p_skip:.3f}",
                    passed,
                )
            f_meta = 1.0 if p_meta is None else _meta_step(p_meta, cfg.meta_p0)
            if f_meta != 1.0:
                qty      = qty * f_meta
                notional = qty * proposal.entry_price
                margin   = notional / leverage
                # Enforce min-notional floor so meta cannot push below hard minimum
                min_qty = cfg.min_position_usdt / proposal.entry_price
                if qty < min_qty:
                    qty      = min_qty
                    notional = min_qty * proposal.entry_price
                    margin   = notional / leverage
                # Recalculate risk with updated notional
                sl_fraction = (
                    abs(proposal.entry_price - proposal.sl_price) / proposal.entry_price
                    if proposal.sl_price is not None
                    else cfg.default_sl_pct / 100
                )
                risk_usdt = abs(notional * sl_fraction)
                risk_pct  = risk_usdt / balance * 100 if balance else 0.0
                qty      = round(qty,      8)
                notional = round(notional, 4)
                margin   = round(margin,   4)
                risk_usdt = round(risk_usdt, 4)
                risk_pct  = round(risk_pct,  4)
                logger.info(
                    "meta_sizing [%s]: p_meta=%s p0=%.2f → f=%.3f  qty×%.3f → %.6f",
                    proposal.symbol,
                    f"{p_meta:.3f}" if p_meta is not None else "None",
                    cfg.meta_p0, f_meta, f_meta, qty,
                )
        passed.append("meta_sizing")

        # ── 9a. Notional caps ─────────────────────────────────────────────────
        if notional < cfg.min_position_usdt:
            return _reject(
                f"notional {notional:.2f} USDT below minimum {cfg.min_position_usdt} USDT",
                passed)
        if notional > cfg.max_position_usdt:
            return _reject(
                f"notional {notional:.2f} USDT exceeds cap {cfg.max_position_usdt} USDT",
                passed)
        passed.append("notional_caps")

        return _approve(qty, notional, margin, risk_usdt, risk_pct,
                        leverage, balance, passed)

    # ── Sizing logic ──────────────────────────────────────────────────────────

    def _calculate_sizing(
        self,
        proposal: TradeProposal,
        leverage: float,
        balance:  float,
        m_vol:    float = 1.0,
    ) -> tuple[float, float, float, float, float] | str:
        """
        Compute (qty, notional_usdt, margin_usdt, risk_usdt, risk_pct).
        Returns an error string on failure.

        Sizing formulae
        ---------------
        fixed_usdt:
            margin   = fixed_usdt
            notional = margin × leverage
            risk     = margin (total margin at risk at SL, conservative estimate)

        account_pct:
            margin   = balance × account_pct / 100
            notional = margin × leverage
            risk     = margin

        risk_pct  (preferred):
            capital_at_risk = balance × risk_per_trade_pct / 100
            sl_distance     = |entry - sl| / entry  (fraction)
            notional        = capital_at_risk / sl_distance
            margin          = notional / leverage
            risk            = capital_at_risk (exact loss at SL)

            If sl_price is absent, sl_distance falls back to default_sl_pct.
        """
        cfg   = self._cfg
        entry = proposal.entry_price
        mode  = cfg.sizing_mode

        if mode == "fixed_usdt":
            margin   = cfg.fixed_usdt
            notional = margin * leverage

        elif mode == "account_pct":
            margin   = balance * cfg.account_pct / 100
            notional = margin * leverage

        elif mode == "risk_pct":
            if proposal.sl_price is not None:
                sl_dist = abs(entry - proposal.sl_price) / entry
            else:
                sl_dist = cfg.default_sl_pct / 100
                logger.debug(
                    "sizing: no sl_price provided — using default_sl_pct=%.2f%%",
                    cfg.default_sl_pct)

            if sl_dist == 0:
                return "sl_distance is zero — cannot size position"

            capital_at_risk = balance * cfg.risk_per_trade_pct / 100
            notional        = capital_at_risk / sl_dist
            margin          = notional / leverage

        else:
            return f"unknown sizing_mode: {mode!r}"

        if entry <= 0:
            return f"invalid entry_price: {entry}"

        qty = notional / entry

        # Vol-targeting: scale by inverse-vol multiplier, then enforce min-notional floor
        # so that downscaling can never push qty below the hard minimum.
        if m_vol != 1.0:
            qty      = qty * m_vol
            notional = qty * entry
            margin   = notional / leverage
            min_qty  = cfg.min_position_usdt / entry
            if qty < min_qty:
                qty      = min_qty
                notional = min_qty * entry
                margin   = notional / leverage

        sl_fraction = (
            abs(entry - proposal.sl_price) / entry
            if proposal.sl_price is not None
            else cfg.default_sl_pct / 100
        )
        risk_usdt = abs(notional - notional * (1 - sl_fraction))
        risk_pct  = risk_usdt / balance * 100 if balance else 0.0

        return (
            round(qty,      8),
            round(notional, 4),
            round(margin,   4),
            round(risk_usdt, 4),
            round(risk_pct,  4),
        )

    # ── StateStore queries (run in thread pool to avoid blocking the event loop) ─

    async def _count_open_positions(self) -> int:
        """Count orders in any non-terminal state."""
        from order_manager import OrderStatus
        rows = await asyncio.to_thread(
            self._store.get_orders_by_status, tuple(OrderStatus.BLOCKING))
        return len(rows)

    async def _cooldown_remaining(self, symbol: str) -> float:
        """
        Seconds remaining on the post-close cooldown for ``symbol``.
        Returns 0.0 if no cooldown is active.
        """
        from order_manager import OrderStatus
        terminal = tuple(OrderStatus.TERMINAL)
        rows = await asyncio.to_thread(
            self._store.get_orders_by_status, terminal, symbol)
        if not rows:
            return 0.0
        latest_close = max(
            (r["closed_at"] for r in rows if r.get("closed_at")),
            default=None)
        if latest_close is None:
            return 0.0
        elapsed   = time.time() - latest_close
        remaining = self._cfg.asset_cooldown_seconds - elapsed
        return max(0.0, remaining)

    # ── Bybit API queries (with TTL cache + asyncio.Lock per field) ───────────

    async def _get_balance(self) -> Optional[float]:
        """Return USDT equity, refreshing the cache if stale.

        Double-checked locking: fast path skips lock when cache is warm.
        """
        cached_val, cached_ts = self._balance_cache
        if cached_val > 0 and (time.monotonic() - cached_ts) < self._cfg.balance_cache_ttl:
            return cached_val
        async with self._balance_lock:
            cached_val, cached_ts = self._balance_cache  # re-check inside lock
            if cached_val > 0 and (time.monotonic() - cached_ts) < self._cfg.balance_cache_ttl:
                return cached_val
            balance = await self._client.get_wallet_balance_usdt()
            if balance is not None:
                self._balance_cache = (balance, time.monotonic())
                logger.debug("balance refreshed: %.2f USDT", balance)
            return balance

    async def _get_daily_loss_usdt(self) -> Optional[float]:
        """Return total realised PnL (USDT) since UTC midnight today.

        Negative = net loss.  Refreshed at most every pnl_cache_ttl seconds.
        """
        cached_val, cached_ts = self._pnl_cache
        if (time.monotonic() - cached_ts) < self._cfg.pnl_cache_ttl:
            return cached_val
        async with self._pnl_lock:
            cached_val, cached_ts = self._pnl_cache
            if (time.monotonic() - cached_ts) < self._cfg.pnl_cache_ttl:
                return cached_val
            midnight_utc = _today_midnight_utc_ms()
            pnl = await self._client.get_closed_pnl(start_time_ms=midnight_utc)
            if pnl is not None:
                self._pnl_cache = (pnl, time.monotonic())
                logger.debug("daily PnL refreshed: %.4f USDT", pnl)
            return pnl

    async def _get_consecutive_losses(self) -> Optional[int]:
        """Count consecutive losing trades.  Cached for consec_loss_cache_ttl seconds."""
        cached_val, cached_ts = self._closs_cache
        if (time.monotonic() - cached_ts) < self._cfg.consec_loss_cache_ttl:
            return cached_val
        async with self._closs_lock:
            cached_val, cached_ts = self._closs_cache
            if (time.monotonic() - cached_ts) < self._cfg.consec_loss_cache_ttl:
                return cached_val
            lookback_ms = int((time.time() - 7 * 86_400) * 1000)
            try:
                limit  = min(self._cfg.max_consecutive_losses * 2, 50)
                trades = await self._client.get_closed_pnl_list(
                    limit         = limit,
                    start_time_ms = lookback_ms,
                )
                trades = trades or []
            except Exception as exc:
                logger.warning("consecutive loss query failed: %s", exc)
                return None

            streak = 0
            for t in trades:
                pnl = float(t.get("closedPnl") or 0)
                if pnl < 0:
                    streak += 1
                else:
                    break

            self._closs_cache = (streak, time.monotonic())
            logger.debug("consecutive losses: %d", streak)
            return streak

    def invalidate_cache(self) -> None:
        """Force-expire all caches on the next evaluate() call.

        Intentionally lock-free: tuple assignment to a name is atomic under CPython
        (single STORE_ATTR opcode), so a concurrent _get_balance() fast-path read will
        see either the old or the new tuple — never a partial write.  Do NOT add locks
        here; callers are allowed to call this from non-async contexts and the lock
        is not reentrant from within an already-running evaluate() coroutine.
        """
        self._balance_cache = (0.0, 0.0)
        self._pnl_cache     = (0.0, 0.0)
        self._closs_cache   = (0,   0.0)


# ── Dynamic Risk Controller ───────────────────────────────────────────────────

class DynamicRiskController:
    """
    Reads the 3 R analytics JSON outputs and applies dynamic gating/sizing
    before a live trade reaches the execution layer.

    JSON sources (produced offline by R scripts)
    --------------------------------------------
    optimal_tpsl.json          robust_optimizer.R  → snapped TP/SL overrides
    signal_validity.json       signal_validation.R → statistical edge gate
    regime_state_{SYMBOL}.json regime_hmm.R        → regime sizing / rejection (one file per asset)

    Decision flow in evaluate_trade_risk()
    ---------------------------------------
    1. signal_validity.json         any_edge=False               → REJECT
    2. optimal_tpsl.json            snapped_tp/sl_pct            → override base TP/SL
    3. regime_state_{SYMBOL}.json   win_rate * 100 < 20%         → REJECT (extreme floor)
                                    otherwise: single graded factor
                                      P_trend   = max(posterior_by_state[s] for s in trend_regime_ids)
                                      w_winrate = min(win_rate / 0.5, 1.0)
                                      factor    = w_winrate × P_trend
                                      leverage  = max(1.0, leverage × factor)
                                    fallback (pre-Phase-C JSON):
                                      trade_aggressively=False → p_trend=0.5
    4. Otherwise                                                 → APPROVE (with any overrides)

    Missing JSON files are logged at DEBUG and skipped silently — the system
    degrades gracefully before any R analysis has been run.
    """

    # Extreme-floor REJECT: fire only when win_rate is severely poor.
    # The main HMM effect is now the graded regime_factor (see evaluate_trade_risk).
    MIN_REGIME_WIN_RATE: float = 20.0
    # Normalisation anchor: win_rate at or above this value → w_winrate = 1.0 (no penalty).
    NEUTRAL_WIN_RATE: float = 0.5

    def __init__(
        self,
        tpsl_json:     str   = "optimal_tpsl.json",
        validity_json: str   = "signal_validity.json",
        regime_json:   str   = "regime_state_{symbol}.json",
        stale_hours:   float = 24.0,
    ) -> None:
        # Fixed per-strategy files (tpsl + validity)
        self._paths: dict[str, str] = {
            "tpsl":     tpsl_json,
            "validity": validity_json,
        }
        # regime_json is a template; {symbol} is replaced per-call in _fresh_regime()
        # If the template contains no {symbol} placeholder it is used as a literal path
        # (backward-compatible with callers that pass a fixed path).
        self._regime_template: str = regime_json
        self._stale_hours = stale_hours
        self._cache: dict[str, tuple[dict, float]] = {k: ({}, 0.0) for k in self._paths}
        self._file_locks: dict[str, asyncio.Lock]  = {k: asyncio.Lock() for k in self._paths}
        # Per-symbol regime cache and locks (created on first access for each symbol)
        self._regime_cache: dict[str, tuple[dict, float]] = {}
        self._regime_locks: dict[str, asyncio.Lock]       = {}

    # ── Public API ────────────────────────────────────────────────────────────

    async def load_r_analytics(self) -> dict[str, dict]:
        """Force-reload tpsl/validity JSON files; clear per-symbol regime cache.

        Regime files are per-asset (regime_state_{SYMBOL}.json) and are loaded
        lazily on the next evaluate_trade_risk() call for each symbol.
        """
        for key in self._paths:
            self._cache[key] = await self._load_json(self._paths[key])
        # Clear per-symbol regime cache so next access reloads from disk
        self._regime_cache.clear()
        loaded = {k: bool(self._cache[k][0]) for k in self._paths}
        loaded["regime"] = f"<per-symbol: cleared ({len(self._regime_locks)} known symbols)>"
        logger.info("DRC: reloaded R analytics  %s", loaded)
        return {key: self._cache[key][0] for key in self._paths}

    async def evaluate_trade_risk(
        self,
        symbol:           str,
        signal_direction: str,   # "BUY" | "SELL"
        base_tp_pct:      float,
        base_sl_pct:      float,
        base_leverage:    float,
    ) -> RiskOverride:
        """
        Apply R analytics to gate or modify an incoming trade signal.
        Returns a RiskOverride with the final verdict.
        """
        validity = await self._fresh("validity")
        tpsl     = await self._fresh("tpsl")
        regime   = await self._fresh_regime(symbol)

        tp_out  = base_tp_pct
        sl_out  = base_sl_pct
        lev_out = base_leverage

        # ── 1. Statistical edge gate ──────────────────────────────────────
        if validity:
            any_edge = validity.get("overall", {}).get("any_edge")
            if any_edge is False:
                return RiskOverride(
                    action="REJECT",
                    reason="R signal_validation: no statistically significant edge (any_edge=False)",
                )

        # ── 2. Robust TP/SL override ──────────────────────────────────────
        if tpsl:
            dir_key  = "BULL" if signal_direction == "BUY" else "BEAR"
            dir_data = tpsl.get("optimization", {}).get(dir_key, {})
            raw_tp   = dir_data.get("snapped_tp_pct")
            raw_sl   = dir_data.get("snapped_sl_pct")
            if raw_tp is not None:
                try:
                    _tp = float(raw_tp)
                    if math.isfinite(_tp) and _tp > 0:
                        tp_out = _tp
                    elif not math.isfinite(_tp):
                        logger.warning("DRC: non-finite snapped_tp_pct %r — ignoring", raw_tp)
                except (TypeError, ValueError):
                    logger.warning("DRC: non-numeric snapped_tp_pct %r — ignoring", raw_tp)
            if raw_sl is not None:
                try:
                    _sl = float(raw_sl)
                    if math.isfinite(_sl) and _sl > 0:
                        sl_out = _sl
                    elif not math.isfinite(_sl):
                        logger.warning("DRC: non-finite snapped_sl_pct %r — ignoring", raw_sl)
                except (TypeError, ValueError):
                    logger.warning("DRC: non-numeric snapped_sl_pct %r — ignoring", raw_sl)

        # ── 3. Regime sizing — single graded regime_factor ────────────────
        # Formula: regime_factor = w_winrate * P_trend
        #   w_winrate = min(win_rate / NEUTRAL_WIN_RATE, 1.0)  — 50% win_rate → 1.0
        #   P_trend   = max posterior probability over trend regime states (C1 field)
        # Fallback to trade_aggressively flag for pre-Phase-C JSON files.
        if regime:
            current    = regime.get("current_regime", {})
            current_id = str(current.get("id", ""))
            dir_key_r  = "BULL" if signal_direction == "BUY" else "BEAR"
            sig_perf   = regime.get("signal_performance", {})
            regime_row = sig_perf.get(dir_key_r, {}).get(current_id, {})
            raw_wr   = regime_row.get("win_rate")
            win_rate: Optional[float] = None
            if raw_wr is not None:
                try:
                    _wr = float(raw_wr)
                except (TypeError, ValueError):
                    logger.warning(
                        "DRC [%s]: non-numeric win_rate %r in regime JSON — treating as absent",
                        symbol, raw_wr,
                    )
                    _wr = None
                if _wr is not None and not math.isfinite(_wr):
                    logger.warning(
                        "DRC [%s]: non-finite win_rate %r in regime JSON — treating as absent",
                        symbol, _wr,
                    )
                    _wr = None
                win_rate = _wr

            # Extreme floor: REJECT only when win_rate is severely poor
            if win_rate is not None and win_rate * 100 < self.MIN_REGIME_WIN_RATE:
                return RiskOverride(
                    action="REJECT",
                    reason=(
                        f"R regime_hmm: {dir_key_r} win rate in current regime "
                        f"{win_rate * 100:.1f}% < extreme floor "
                        f"{self.MIN_REGIME_WIN_RATE:.0f}%"
                    ),
                )

            # P_trend from C1 posterior fields; fall back to trade_aggressively
            # for regime JSON produced before Phase C.
            posterior_by_state = current.get("posterior_by_state", {})
            trend_ids = [str(i) for i in regime.get("trend_regime_ids", [])]

            p_trend: Optional[float] = None
            if posterior_by_state and trend_ids:
                try:
                    p_trend = max(
                        (float(posterior_by_state.get(s, 0.0)) for s in trend_ids),
                        default=0.0,
                    )
                except (TypeError, ValueError):
                    logger.warning(
                        "DRC regime_factor [%s]: non-numeric posterior — "
                        "using trade_aggressively fallback", symbol)

            if p_trend is not None and math.isfinite(p_trend):
                p_trend = min(p_trend, 1.0)  # posteriors are probabilities; clamp to [0,1]
            else:
                rec = regime.get("trading_recommendation", {})
                p_trend = 1.0 if rec.get("trade_aggressively", True) else 0.5

            # w_winrate: normalise at NEUTRAL_WIN_RATE so 50% win_rate = full leverage
            w_winrate = (
                min(win_rate / self.NEUTRAL_WIN_RATE, 1.0)
                if win_rate is not None
                else 1.0
            )
            regime_factor = w_winrate * p_trend
            lev_out = max(1.0, round(lev_out * regime_factor, 2))
            logger.info(
                "DRC regime_factor [%s %s]: win_rate=%s w_wr=%.3f "
                "p_trend=%.3f → factor=%.3f lev=%.2fx",
                symbol, dir_key_r,
                f"{win_rate * 100:.1f}%" if win_rate is not None else "N/A",
                w_winrate, p_trend, regime_factor, lev_out,
            )

        # ── Build verdict ─────────────────────────────────────────────────
        changes: list[str] = []
        if tp_out  != base_tp_pct:   changes.append(f"TP {base_tp_pct}%→{tp_out}%")
        if sl_out  != base_sl_pct:   changes.append(f"SL {base_sl_pct}%→{sl_out}%")
        if lev_out != base_leverage: changes.append(f"lev {base_leverage}x→{lev_out}x")

        if changes:
            return RiskOverride(
                action   = "REDUCE",
                reason   = "R overrides: " + ", ".join(changes),
                tp_pct   = tp_out,
                sl_pct   = sl_out,
                leverage = lev_out,
            )
        return RiskOverride(
            action   = "APPROVE",
            reason   = "R analytics: ok",
            tp_pct   = tp_out,
            sl_pct   = sl_out,
            leverage = lev_out,
        )

    # ── Internals ─────────────────────────────────────────────────────────────

    async def _fresh(self, key: str) -> dict:
        """Return cached data if younger than stale_hours, else reload with file lock."""
        data, ts = self._cache[key]
        if data and (time.time() - ts) / 3600 < self._stale_hours:
            return data
        async with self._file_locks[key]:
            data, ts = self._cache[key]  # re-check inside lock
            if data and (time.time() - ts) / 3600 < self._stale_hours:
                return data
            self._cache[key] = await self._load_json(self._paths[key])
        return self._cache[key][0]

    async def _fresh_regime(self, symbol: str) -> dict:
        """Return per-asset regime data, refreshing from disk when stale.

        Resolves the path by formatting self._regime_template with the symbol.
        If the template contains no {symbol} placeholder it is used as-is
        (allows callers to pass a literal path for testing or legacy use).
        """
        path = (
            self._regime_template.format(symbol=symbol)
            if "{symbol}" in self._regime_template
            else self._regime_template
        )
        # setdefault is a single CPython opcode — atomic against concurrent first-access
        self._regime_cache.setdefault(symbol, ({}, 0.0))
        self._regime_locks.setdefault(symbol, asyncio.Lock())
        data, ts = self._regime_cache[symbol]
        if data and (time.time() - ts) / 3600 < self._stale_hours:
            return data
        async with self._regime_locks[symbol]:
            data, ts = self._regime_cache[symbol]
            if data and (time.time() - ts) / 3600 < self._stale_hours:
                return data
            self._regime_cache[symbol] = await self._load_json(path)
        return self._regime_cache[symbol][0]

    @staticmethod
    async def _load_json(path: str) -> tuple[dict, float]:
        """Read and parse a JSON file asynchronously via aiofiles."""
        try:
            async with aiofiles.open(path, "r", encoding="utf-8") as fh:
                content = await fh.read()
            return json.loads(content), time.time()
        except FileNotFoundError:
            logger.debug("DRC: %s not found — R analysis not yet run", path)
        except Exception as exc:
            logger.warning("DRC: failed to load %s: %s", path, exc)
        return {}, 0.0


# ── Utilities ─────────────────────────────────────────────────────────────────

def _today_midnight_utc_ms() -> int:
    """Return Unix milliseconds for today's 00:00:00 UTC."""
    now     = datetime.now(timezone.utc)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return int(calendar.timegm(midnight.timetuple()) * 1000)


def _validate_proposal(p: TradeProposal) -> Optional[str]:
    if not p.symbol:
        return "symbol is required"
    if p.side not in ("Buy", "Sell"):
        return f"side must be 'Buy' or 'Sell', got: {p.side!r}"
    if not math.isfinite(p.entry_price) or p.entry_price <= 0:
        return f"entry_price must be a finite number > 0, got: {p.entry_price}"
    if not p.idempotency_key:
        return "idempotency_key is required"
    if p.leverage is not None and (not math.isfinite(p.leverage) or p.leverage <= 0):
        return f"leverage must be a finite number > 0, got: {p.leverage}"
    if p.sl_price is not None and (not math.isfinite(p.sl_price) or p.sl_price <= 0):
        return f"sl_price must be a finite number > 0, got: {p.sl_price}"
    if p.tp_price is not None and (not math.isfinite(p.tp_price) or p.tp_price <= 0):
        return f"tp_price must be a finite number > 0, got: {p.tp_price}"
    return None
