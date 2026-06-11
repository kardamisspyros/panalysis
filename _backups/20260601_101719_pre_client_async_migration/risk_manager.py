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
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import aiofiles

from bybit_client import BybitClient
from state_store import StateStore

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

    # ── Primary entry point ───────────────────────────────────────────────────

    async def evaluate(self, proposal: TradeProposal) -> RiskDecision:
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

        # ── 9. Position sizing ────────────────────────────────────────────────
        sizing = self._calculate_sizing(proposal, leverage, balance)
        if isinstance(sizing, str):   # error message
            return _reject(sizing, passed)

        qty, notional, margin, risk_usdt, risk_pct = sizing
        passed.append("sizing")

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

        qty       = notional / entry
        risk_usdt = abs(notional - (notional * (1 - (
            abs(entry - proposal.sl_price) / entry
            if proposal.sl_price else cfg.default_sl_pct / 100
        ))))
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
                result = await self._client._call(
                    category  = self._client._cfg.category,
                    limit     = limit,
                    startTime = str(lookback_ms),
                )
                trades = result.get("list", [])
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
        """Force-expire all caches on the next evaluate() call."""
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
    optimal_tpsl.json     robust_optimizer.R  → snapped TP/SL overrides
    signal_validity.json  signal_validation.R → statistical edge gate
    regime_state.json     regime_hmm.R        → regime sizing / rejection

    Decision flow in evaluate_trade_risk()
    ---------------------------------------
    1. signal_validity.json  any_edge=False          → REJECT
    2. optimal_tpsl.json     snapped_tp/sl_pct       → override base TP/SL
    3. regime_state.json     win_rate < 40%           → REJECT
                             trade_aggressively=False → halve leverage
    4. Otherwise                                      → APPROVE (with any overrides)

    Missing JSON files are logged at DEBUG and skipped silently — the system
    degrades gracefully before any R analysis has been run.
    """

    MIN_REGIME_WIN_RATE: float = 40.0

    def __init__(
        self,
        tpsl_json:    str   = "optimal_tpsl.json",
        validity_json: str  = "signal_validity.json",
        regime_json:  str   = "regime_state.json",
        stale_hours:  float = 24.0,
    ) -> None:
        self._paths: dict[str, str] = {
            "tpsl":     tpsl_json,
            "validity": validity_json,
            "regime":   regime_json,
        }
        self._stale_hours = stale_hours
        self._cache: dict[str, tuple[dict, float]] = {k: ({}, 0.0) for k in self._paths}
        self._file_locks: dict[str, asyncio.Lock] = {k: asyncio.Lock() for k in self._paths}

    # ── Public API ────────────────────────────────────────────────────────────

    async def load_r_analytics(self) -> dict[str, dict]:
        """Force-reload all 3 JSON files from disk. Returns dict of payloads."""
        for key in self._paths:
            self._cache[key] = await self._load_json(self._paths[key])
        loaded = {k: bool(self._cache[k][0]) for k in self._paths}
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
        regime   = await self._fresh("regime")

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
            if raw_tp is not None and float(raw_tp) > 0:
                tp_out = float(raw_tp)
            if raw_sl is not None and float(raw_sl) > 0:
                sl_out = float(raw_sl)

        # ── 3. Regime gate + leverage scaling ────────────────────────────
        if regime:
            current    = regime.get("current_regime", {})
            current_id = str(current.get("id", ""))
            dir_key_r  = "BULL" if signal_direction == "BUY" else "BEAR"
            sig_perf   = regime.get("signal_performance", {})
            regime_row = sig_perf.get(dir_key_r, {}).get(current_id, {})
            # win_rate stored as 0-1 fraction; convert to % for threshold check
            raw_wr     = regime_row.get("win_rate")
            win_rate_pct = float(raw_wr) * 100 if raw_wr is not None else None

            rec                = regime.get("trading_recommendation", {})
            trade_aggressively = rec.get("trade_aggressively", True)

            if win_rate_pct is not None and win_rate_pct < self.MIN_REGIME_WIN_RATE:
                return RiskOverride(
                    action="REJECT",
                    reason=(
                        f"R regime_hmm: {dir_key_r} win rate in current regime "
                        f"{win_rate_pct:.1f}% < {self.MIN_REGIME_WIN_RATE:.0f}% threshold"
                    ),
                )

            if not trade_aggressively:
                lev_out = max(1.0, round(lev_out * 0.5, 2))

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
    if p.entry_price <= 0:
        return f"entry_price must be > 0, got: {p.entry_price}"
    if not p.idempotency_key:
        return "idempotency_key is required"
    if p.leverage is not None and p.leverage <= 0:
        return f"leverage must be > 0, got: {p.leverage}"
    if p.sl_price is not None and p.sl_price <= 0:
        return f"sl_price must be > 0, got: {p.sl_price}"
    if p.tp_price is not None and p.tp_price <= 0:
        return f"tp_price must be > 0, got: {p.tp_price}"
    return None
