import json as _json_mod
import logging
import customtkinter as ctk
import threading
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from types import MappingProxyType
from zoneinfo import ZoneInfo
from pathlib import Path as _Path
from typing import Optional
from indicators import IndicatorFactory
from quant_overlay import QuantConfig, QuantOverlay, OverlayResult
from constants import (
    WARMUP_CANDLES, MIN_FETCH_CANDLES,
    TradeState,
    COLOR_BULL, COLOR_BEAR, COLOR_NEUTRAL, COLOR_ADX,
    BG_BULL, BG_BEAR, BG_NONE,
)
from engine_events import (
    RuleSnapshot,
    GateRuleSnapshot,
    MtfBehaviorRuleSnapshot,
    EngineState,
    WaterfallProgressEvent,
    WaterfallErrorEvent,
    WaterfallResultEvent,
)
from async_loop import run_sync
from candle_cache import CandleCache, interval_to_timedelta
import relative_strength as _rsr
from app_paths import PROJECT_ROOT, STRATEGIES_DIR

logger = logging.getLogger("QuantBot.Engine")

# Default depth (in closed bars, AFTER indicator warm-up) for the index-wide
# "last entry" historical search. ~3 years on a Daily timeframe.
DEFAULT_BREADTH_LOOKBACK = 750

_PNF_JSON_PATH = PROJECT_ROOT / "pnf_signal.json"
_PNF_STALE_SECS = 3600.0   # treat JSON older than 1 hour as absent


def _load_pnf_signal() -> "dict | None":
    """Read pnf_signal.json; return None if missing, malformed, stale, or invalid.

    Called from _fire_live_signal — fast path: returns None on any error so the
    filter is silently skipped and the trade proceeds normally.
    """
    try:
        if not _PNF_JSON_PATH.exists():
            return None
        payload = _json_mod.loads(_PNF_JSON_PATH.read_text(encoding="utf-8"))
        if not payload.get("valid"):
            return None
        ts_str = payload.get("timestamp", "")
        if ts_str:
            age = (datetime.now() - datetime.fromisoformat(ts_str)).total_seconds()
            if age > _PNF_STALE_SECS:
                return None
        return payload
    except Exception:
        return None


def _scope_filter(
    rules_snap: list[RuleSnapshot], tf_tag: str
) -> tuple[list[RuleSnapshot], list[RuleSnapshot]]:
    """Single source of truth for scope-based rule filtering.

    Returns (rules_mtf, rules_stf) for the given TF tag ("TF1" or "TF2").

    rules_mtf  →  used for MTF score:  BOTH + tf_tag + MTF
    rules_stf  →  used for STF score:  BOTH + tf_tag only (MTF excluded)

    All callers — live waterfall, chart, backtest, optimize, scanner —
    must use this function.  Any future scope logic change goes here only.
    """
    rules_mtf = [r for r in rules_snap if r.scope in ("BOTH", tf_tag, "MTF")]
    rules_stf = [r for r in rules_snap if r.scope in ("BOTH", tf_tag)]
    return rules_mtf, rules_stf


def _parse_strategy_config(strat_data: dict, fetch_candles: int, assets: list) -> dict:
    """Convert a saved strategy JSON into a thread-safe per-asset config dict.

    Keys match the subset of the global `snap` dict that differs per asset:
    threshold_tf1/tf2, trigger_tf1/tf2, entry_mode, filter_op, filter_val,
    rules_snap, gate_rules_snap, and the fetch_requests set for the given assets.
    TF1/TF2 from the strategy file are included but callers may ignore them
    (global header TFs take precedence in the worker).
    """
    import json as _json  # already imported at module level via engine imports
    meta = strat_data.get("meta", {}) if isinstance(strat_data, dict) else {}
    rules_raw = strat_data.get("rules", []) if isinstance(strat_data, dict) else []

    def _int(v, default):
        try: return int(v)
        except (TypeError, ValueError): return default

    def _float(v, default):
        try: return float(v)
        except (TypeError, ValueError): return default

    threshold_tf1 = _int(meta.get("threshold_tf1"), 40)
    threshold_tf2 = _int(meta.get("threshold_tf2"), 40)
    trigger_tf1   = _float(meta.get("trigger_tf1"), 20.0)
    trigger_tf2   = _float(meta.get("trigger_tf2"), 20.0)
    filter_tf1_op   = meta.get("stf_filter_tf1_op", "None") or "None"
    filter_tf1_val  = _float(meta.get("stf_filter_tf1_val"), 75.0)
    filter_tf2_op   = meta.get("stf_filter_tf2_op", "None") or "None"
    filter_tf2_val  = _float(meta.get("stf_filter_tf2_val"), 75.0)
    entry_mode    = meta.get("entry_mode", "MTF Sentiment Crossover")
    tf1           = str(meta.get("chart_tf1", "15"))
    tf2           = str(meta.get("chart_tf2", "15"))

    rules_snap: list[RuleSnapshot] = []
    gate_rules_snap: list[GateRuleSnapshot] = []
    for r in rules_raw:
        if r.get("gate", 0) == 1:
            gate_rules_snap.append(GateRuleSnapshot(
                active    = int(r.get("active", 0)),
                tf        = str(r.get("tf", tf1)),
                ind       = str(r.get("ind", "")),
                params    = str(r.get("params", "")),
                op        = str(r.get("op", ">")),
                val       = str(r.get("val", "50")),
                logic     = str(r.get("logic", "AND")),
                gate_tf   = str(r.get("gate_tf", tf1)),
                direction = str(r.get("direction", "BOTH")),
                source    = str(r.get("source", "Close")),
            ))
        else:
            rules_snap.append(RuleSnapshot(
                active = int(r.get("active", 0)),
                tf     = str(r.get("tf", tf1)),
                ind    = str(r.get("ind", "")),
                params = str(r.get("params", "")),
                op     = str(r.get("op", ">")),
                val    = str(r.get("val", "50")),
                logic  = str(r.get("logic", "AND")),
                locked = int(r.get("locked", 0)),
                sync   = int(r.get("sync", 0)),
                live   = int(r.get("live", 0)),
                scope  = str(r.get("scope", "BOTH")),
                source = str(r.get("source", "Close")),
            ))

    tfs_to_check = [tf1, tf2]
    fetch_requests: set = set()
    for _a in assets:
        for _tf in tfs_to_check:
            fetch_requests.add((_a, _tf, fetch_candles))
        for _r in rules_snap:
            if _r.active == 1:
                fetch_requests.add((_a, _r.tf, fetch_candles))
        for _r in gate_rules_snap:
            if _r.active == 1:
                fetch_requests.add((_a, _r.tf, fetch_candles))

    return {
        "threshold_tf1":  threshold_tf1,
        "threshold_tf2":  threshold_tf2,
        "trigger_tf1":    trigger_tf1,
        "trigger_tf2":    trigger_tf2,
        "filter_tf1_op":  filter_tf1_op,
        "filter_tf1_val": filter_tf1_val,
        "filter_tf2_op":  filter_tf2_op,
        "filter_tf2_val": filter_tf2_val,
        "entry_mode":     entry_mode,
        "tf1":            tf1,
        "tf2":            tf2,
        "tfs_to_check":   tfs_to_check,
        "rules_snap":     rules_snap,
        "gate_rules_snap": gate_rules_snap,
        "fetch_requests": fetch_requests,
    }


def _eval_op(val: float, op: str, target: float) -> bool:
    """Evaluate a single indicator comparison."""
    if op == ">":
        return float(val) > target
    if op == "<":
        return float(val) < target
    return round(float(val), 2) == round(target, 2)



# Indicators that return a multi-point score (e.g. -2…+2) instead of a
# boolean signal.  Their absolute value is used as the contribution weight
# in the sentiment score, so a +2 counts twice as much as a +1.
_SCORE_INDICATORS = frozenset({"StochRSI"})

# Bybit linear/crypto symbols are quoted in these (e.g. BTCUSDT); stock tickers
# (AAPL, MSFT, BRK-B) are not. Used to pick the day-change reference: crypto →
# rolling 24h, stocks → open of the current session.
_CRYPTO_QUOTES = ("USDT", "USDC", "USD", "PERP")


def _is_crypto_symbol(sym: str) -> bool:
    """True for Bybit-style crypto symbols, False for stock tickers."""
    return str(sym).upper().endswith(_CRYPTO_QUOTES)


def _or_chain(pairs) -> bool:
    """AND-chain with OR-pair collapsing over (condition_met, logic_op) pairs."""
    if not pairs:
        return True
    acc = True
    i = 0
    while i < len(pairs):
        cm, lop = pairs[i]
        if lop == "OR" and i + 1 < len(pairs):
            ncm, _ = pairs[i + 1]
            cm = cm or ncm
            i += 2
        else:
            i += 1
        acc = acc and cm
    return acc


def _disp_color(disp: str) -> str:
    """Map a signal display string to its text colour."""
    if "TP HIT"  in disp: return "#28a745"
    if "SL HIT"  in disp: return "#dc3545"
    if "PENDING" in disp: return "#888888"
    if "BULL"    in disp: return COLOR_BULL
    if "BEAR"    in disp: return COLOR_BEAR
    return "gray"


def _disp_bg(disp: str) -> str:
    """Map a signal display string to its row background colour."""
    if "TP HIT"  in disp: return "#0d2818"
    if "SL HIT"  in disp: return "#2d0a0a"
    if "BULL" in disp and "PENDING" not in disp: return BG_BULL
    if "BEAR" in disp and "PENDING" not in disp: return BG_BEAR
    return BG_NONE


def _evaluate_logic_chain(results):
    """AND/OR chain: rule[i].logic connects rule[i] to rule[i+1].
    OR creates a pair (rule[i] OR rule[i+1]); everything else is ANDed.
    Example: R1(AND) R2(AND) R3(OR) R4(AND) R5 → R1 AND R2 AND (R3 OR R4) AND R5
    """
    if not results:
        return False, False
    bull_acc = True
    bear_acc = True
    i = 0
    while i < len(results):
        cond_bull, cond_bear, logic_op = results[i]
        if logic_op == "OR" and i + 1 < len(results):
            next_bull, next_bear, _ = results[i + 1]
            group_bull = cond_bull or next_bull
            group_bear = cond_bear or next_bear
            i += 2
        else:
            group_bull = cond_bull
            group_bear = cond_bear
            i += 1
        bull_acc = bull_acc and group_bull
        bear_acc = bear_acc and group_bear
    return bull_acc, bear_acc


class BotEngineMixin:

    def _snapshot_rules(self) -> list[RuleSnapshot]:
        """Snapshot self.rules_list to immutable RuleSnapshot objects.
        Must be called on the main thread before spawning a worker."""
        snap: list[RuleSnapshot] = []
        for r in self.rules_list:
            try:
                _tf = r["tf"].get()
                snap.append(RuleSnapshot(
                    active  = r["active"].get(),
                    tf      = _tf,
                    rule_tf = _tf,
                    ind     = r["ind"].get(),
                    params  = r["params"].get(),
                    op      = r["op"].get(),
                    val     = r["val"].get(),
                    logic   = r["logic"].get() if "logic" in r else "AND",
                    locked  = r["locked"].get() if "locked" in r else 0,
                    sync    = r["sync"].get() if "sync" in r else 0,
                    live    = (r["live"].get()
                               if "live" in r and r["live"] is not None
                               and hasattr(r["live"], "get") else 0),
                    scope   = r["scope"].get() if "scope" in r else "BOTH",
                    source  = r["source"].get() if "source" in r else "Close",
                ))
            except Exception as e:
                logger.debug("_snapshot_rules: skipped rule — %s", e)
        return snap

    def _snapshot_gate_rules(self) -> list[GateRuleSnapshot]:
        """Snapshot self.gate_rules_list to immutable GateRuleSnapshot objects.
        Must be called on the main thread before spawning a worker."""
        snap: list[GateRuleSnapshot] = []
        for r in self.gate_rules_list:
            try:
                snap.append(GateRuleSnapshot(
                    active    = r["active"].get(),
                    tf        = r["tf"].get(),
                    ind       = r["ind"].get(),
                    params    = r["params"].get(),
                    op        = r["op"].get(),
                    val       = r["val"].get(),
                    logic     = r["logic"].get() if "logic" in r else "AND",
                    gate_tf   = r["gate_tf"].get() if "gate_tf" in r else "5",
                    direction = r["direction"].get() if "direction" in r else "BOTH",
                    source    = r["source"].get() if "source" in r else "Close",
                ))
            except Exception as e:
                logger.debug("_snapshot_gate_rules: skipped rule — %s", e)
        return snap

    def _snapshot_mtf_behavior_rules(self) -> list[MtfBehaviorRuleSnapshot]:
        """Snapshot self.mtf_behavior_rules_list to immutable dataclass objects.
        Must be called on the main thread before spawning a worker."""
        snap: list[MtfBehaviorRuleSnapshot] = []
        for r in getattr(self, "mtf_behavior_rules_list", []):
            try:
                snap.append(MtfBehaviorRuleSnapshot(
                    active      = r["active"].get(),
                    tf          = r["tf"].get(),
                    direction   = r["direction"].get(),
                    logic       = r["logic"].get(),
                    threshold   = str(r["threshold"].get()),
                    min_crosses = str(r["min_crosses"].get()),
                    lookback    = str(r["lookback"].get()),
                ))
            except Exception as e:
                logger.debug("_snapshot_mtf_behavior_rules: skipped rule — %s", e)
        return snap

    def _get_active_tf_weights(self, *args, **kwargs) -> None:
        """Stub: TF weight functionality removed. Always returns None."""
        return None

    def _update_sbt_tf_weight_indicator(self) -> None:
        """Stub: TF weight indicator removed."""
        pass

    def restore_paper_from_waterfall(self, paper_client) -> None:
        """
        After paper connect: replay current waterfall rules on historical data,
        find the most recent BULL/BEAR signal, and inject a synthetic open position
        into paper_client so the engine can reverse correctly on the next signal.
        Must be called on the main thread (reads widget state).
        """
        from constants import WARMUP_CANDLES, MIN_FETCH_CANDLES

        # Snapshot all UI state on the main thread before spawning worker
        try:
            assets = self.get_asset_list()
            if not assets:
                return

            _sel   = getattr(self, "chart_asset_var", None)
            _chart = _sel.get() if _sel is not None else ""
            asset  = _chart if _chart in assets else assets[0]

            tf = self.chart_tf1_menu.get()

            try:
                threshold = int(self.threshold_tf1_entry.get())
            except Exception:
                threshold = 50
            try:
                trigger = float(self.trigger_tf1_entry.get())
                if trigger <= 0:
                    trigger = float(threshold)
            except Exception:
                trigger = float(threshold)
            try:
                limit = int(self.limit_entry.get())
            except Exception:
                limit = 500

            entry_mode      = self.entry_mode_menu.get()
            rules_snap      = self._snapshot_rules()
            gate_rules_snap = self._snapshot_gate_rules()
            fetch_candles   = max(limit + WARMUP_CANDLES, MIN_FETCH_CANDLES)
        except Exception as exc:
            logger.warning("restore_paper_from_waterfall: UI snapshot failed — %s", exc)
            return

        def _dispatch(lines):
            _tlog = getattr(self, "_tlog", None)
            if _tlog:
                for line in lines:
                    _tlog(line)

        def _worker():
            try:
                from strategy_backtest import _detect_signals

                cache = {}
                df = self._build_mtf_sentiment_df(
                    asset, tf, fetch_candles, cache,
                    rules_snap=rules_snap,
                    gate_rules_snap=gate_rules_snap,
                )
                if df.empty:
                    self.after(0, _dispatch, [f"Paper restore: no data for {asset} [{tf}]"])
                    return

                df = df.tail(limit).reset_index(drop=True)
                signals = _detect_signals(df, threshold=threshold,
                                          trigger=trigger, entry_mode=entry_mode)

                sig_mask = signals.isin(["BULL", "BEAR"])
                if not sig_mask.any():
                    self.after(0, _dispatch, [
                        f"Paper restore: no signals found for {asset} [{tf}] "
                        f"(threshold={threshold}) — starting flat"
                    ])
                    return

                last_idx    = int(sig_mask[sig_mask].index[-1])
                last_signal = signals.iloc[last_idx]
                last_row    = df.iloc[last_idx]
                entry_price = float(last_row["Close"])
                try:
                    entry_time = str(last_row["Time"])[:16]
                except Exception:
                    entry_time = f"candle #{last_idx}"

                side = "Buy" if last_signal == "BULL" else "Sell"

                from paper_client import _fetch_mark_price
                mark = _fetch_mark_price(asset)

                with paper_client._lock:
                    paper_client._positions[asset] = {
                        "side":      side,
                        "size":      1.0,
                        "avg_price": entry_price,
                        "tp_price":  None,
                        "sl_price":  None,
                        "leverage":  1.0,
                    }

                dir_lbl = "LONG" if side == "Buy" else "SHORT"
                lines = [
                    f"Paper restore [{asset} {tf}]: last waterfall signal → {dir_lbl}",
                    f"  ↳ entry={entry_price:.4f}  candle {entry_time}",
                ]
                if mark is not None:
                    move_pct = (
                        (mark - entry_price) / entry_price * 100 if side == "Buy"
                        else (entry_price - mark) / entry_price * 100
                    )
                    upnl_per = (mark - entry_price) if side == "Buy" else (entry_price - mark)
                    lines.append(
                        f"  ↳ mark={mark:.4f}  move={move_pct:+.2f}%  "
                        f"uPnL/contract={upnl_per:+.4f} USDT"
                    )
                else:
                    lines.append("  ↳ mark price unavailable")

            except Exception as exc:
                logger.exception("restore_paper_from_waterfall worker error")
                lines = [f"Paper restore error: {exc}"]

            self.after(0, _dispatch, lines)

        threading.Thread(target=_worker, daemon=True).start()

    def check_loop(self):
        if self.is_live:
            self.run_waterfall_threaded()
            if getattr(self, "lt_auto_var", None) and self.lt_auto_var.get() == 1:
                self.refresh_live_positions()
            self._loop_after_id = self.after(10000, self.check_loop)

    def _fire_live_signal(
        self,
        asset:  str,
        signal: str,        # "BUY" | "SELL"
        price:  float,
        conf:   "float | None",   # kept for call-site compatibility; unused
        source: str,
        p_meta: "float | None" = None,  # B3: ML win-probability
    ) -> None:
        """Forward a confirmed ENTRY to the live ExecutionEngine (fire-and-forget).
        No-op when _exec_engine is None (Analysis-only mode).
        Reads _live_trade_config to compute TP/SL prices and leverage."""
        import threading as _th
        engine = getattr(self, "_exec_engine", None)
        if engine is None:
            return

        cfg      = getattr(self, "_live_trade_config", {})
        sl_pct   = float(cfg.get("sl_pct",   2.0))
        tp_pct   = float(cfg.get("tp_pct",   0.0))
        leverage = cfg.get("leverage")

        # ── DRC intercept: gate/modify before prices are computed ─────────────
        drc = getattr(self, "_drc", None)
        if drc is not None:
            # evaluate_trade_risk is a coroutine; dispatch it on the shared
            # background loop (same bridge as on_signal) so the DRC risk gate
            # actually runs and returns a real RiskOverride.
            override = run_sync(drc.evaluate_trade_risk(
                symbol           = asset,
                signal_direction = signal,
                base_tp_pct      = tp_pct,
                base_sl_pct      = sl_pct,
                base_leverage    = float(leverage) if leverage is not None else 5.0,
            ))
            if override.action == "REJECT":
                logger.info("DRC rejected %s %s — %s", signal, asset, override.reason)
                return
            if override.tp_pct   is not None: tp_pct   = override.tp_pct
            if override.sl_pct   is not None: sl_pct   = override.sl_pct
            if override.leverage is not None: leverage = override.leverage
            if override.action != "APPROVE":
                logger.info("DRC %s %s — %s", signal, asset, override.reason)

        # ── P&F direction filter — optional, skipped when JSON is missing/stale ─
        # Active only when pnf_signal.json exists, is fresh (<1 h), valid=True,
        # AND the symbol matches this asset.  Direction mismatch blocks the trade.
        _pnf = _load_pnf_signal()
        if _pnf is not None and _pnf.get("symbol") == asset:
            _pnf_dir = _pnf.get("direction", "").upper().strip()
            if _pnf_dir not in ("BULL", "BEAR"):
                _pnf_dir = ""
            _sig_dir = "BULL" if signal == "BUY" else "BEAR"
            if _pnf_dir and _pnf_dir != _sig_dir:
                logger.info(
                    "P&F filter blocked %s %s — P&F direction=%s, signal=%s",
                    signal, asset, _pnf_dir, _sig_dir,
                )
                return

        # Compute absolute TP/SL prices from entry price + percentages
        if sl_pct > 0:
            if signal == "BUY":
                sl_price = round(price * (1 - sl_pct / 100), 8)
                tp_price = round(price * (1 + tp_pct / 100), 8) if tp_pct > 0 else None
            else:
                sl_price = round(price * (1 + sl_pct / 100), 8)
                tp_price = round(price * (1 - tp_pct / 100), 8) if tp_pct > 0 else None
        else:
            sl_price = tp_price = None

        def _call():
            try:
                # on_signal is a coroutine; run it on the shared background
                # loop and block for the EngineResult. run_coroutine_threadsafe
                # keeps a single long-lived loop alive so ExecutionEngine's
                # cached per-symbol asyncio.Locks remain valid across signals.
                result = run_sync(engine.on_signal(
                    symbol      = asset,
                    signal      = signal,
                    entry_price = price,
                    tp_price    = tp_price,
                    sl_price    = sl_price,
                    leverage    = leverage,
                    source      = source,
                    p_meta      = p_meta,
                ))
                logger.info("LiveExec %s %s → %s  sl=%s tp=%s  %s",
                            signal, asset, result.action, sl_price, tp_price,
                            result.reason)

                # Route EngineResult to the Live Trading UI console (thread-safe).
                # push_signal_result is added by LiveTradingApp; no-op on plain QuantBotApp.
                _push = getattr(self, "push_signal_result", None)
                if _push is not None:
                    self.after(0, _push, result)

                notifier = getattr(self, "notifier", None)
                if notifier and result.action in ("opened", "reversed"):
                    parts = []
                    if tp_price:
                        parts.append(f"TP: {tp_price:.2f}")
                    if sl_price:
                        parts.append(f"SL: {sl_price:.2f}")
                    notifier.notify(
                        f"🔴 EXEC {asset}",
                        f"{signal} → {result.action.upper()}",
                        price, 0, 0,
                        extra_info="  ".join(parts))
            except Exception as exc:
                logger.error("_fire_live_signal: %s", exc)

        _th.Thread(target=_call, daemon=True).start()

    # ── B1: Meta-Labeling inference ───────────────────────────────────────────

    def _get_ml_pipeline(self, asset: str):
        """Lazy-load a per-asset MLPipeline instance; returns None when unavailable.

        Instances are cached in self._ml_pipelines so each asset model is loaded
        only once per session.  Returns None (permissive) when the pkl is absent
        or the model is not yet trained — the waterfall proceeds unblocked.
        """
        key = asset.upper().replace("/", "_")
        if not hasattr(self, "_ml_pipelines"):
            self._ml_pipelines: dict = {}
        if key not in self._ml_pipelines:
            try:
                from ml_pipeline import MLPipeline
                inst = MLPipeline(bridge=self.bridge, asset=asset)
                self._ml_pipelines[key] = inst if inst.is_trained else None
                if inst.is_trained:
                    logger.debug("MLPipeline loaded for %s (conf_thr=%.3f)",
                                 asset, inst.conf_threshold)
            except Exception as exc:
                logger.warning("_get_ml_pipeline(%s): %s", asset, exc)
                self._ml_pipelines[key] = None
        return self._ml_pipelines[key]

    def _predict_meta(
        self,
        asset: str,
        tf: str,
        direction: str,
        rules_snap: list,
        gate_rules_snap: list,
        data_cache: dict,
        limit: int,
    ) -> "float | None":
        """B1 inference hook — call MLPipeline.predict_proba at the bull/bear_can_fire moment.

        Builds a ≥15-bar scored DataFrame from the already-cached raw data (no new I/O).
        The 15-bar minimum ensures _add_price_features can produce valid price_chg_10 at
        iloc[-2]; indicator warm-up still runs over the full cached history.
        Uses the same rules that the waterfall used for this (asset, tf) pair.

        Returns p_meta ∈ [0, 1] or None when the model is absent (permissive default:
        the waterfall proceeds exactly as it did before Phase B).
        """
        try:
            ml = self._get_ml_pipeline(asset)
            if ml is None:
                return None
            # Minimum 15 rows so _add_price_features can compute price_chg_10 at iloc[-2]:
            # pct_change(10) on the 2nd-to-last row needs 10 prior rows in the returned df.
            # Indicator warm-up still runs over the full cached history; only the tail is returned.
            _infer_limit = max(15, limit)
            df_scored = self._build_mtf_sentiment_df(
                asset, tf, _infer_limit, data_cache, rules_snap, gate_rules_snap)
            if df_scored.empty or len(df_scored) < 2:
                return None
            fn = (ml.predict_proba_tf_bull if direction == "BULL"
                  else ml.predict_proba_tf_bear)
            return fn(df_scored)
        except Exception as exc:
            logger.warning("_predict_meta(%s %s %s): %s", asset, tf, direction, exc)
            return None

    def _fetch_cached(self, cache, symbol, interval, limit=WARMUP_CANDLES):
        key = (symbol, interval)
        if key not in cache:
            cache[key] = self.bridge.get_prices(symbol=symbol, interval=interval, limit=limit)
        return cache[key]

    def _add_indicators_rs(self, df, ind_name, params, source, symbol, interval, cache=None):
        """add_indicators wrapper that injects Bench_Close for RSR_Rolling.

        All other indicators pass straight through unchanged.
        ``cache`` is reused to avoid refetching the same benchmark per rule/asset.
        """
        if ind_name in ("RSR_Rolling", "Trinity_RRS"):
            df = _rsr.attach_benchmark(
                df, symbol, interval, self.bridge.get_prices, cache)
        return IndicatorFactory.add_indicators(df, ind_name, params, source)

    def _row_for(self, cache, asset, interval, df, at_time):
        """Return the iloc position of the last CLOSED bar of *df* as of *at_time*.

        Used for historical (timestamp-aligned) evaluation. A bar is considered
        closed when its close-time (Time + interval) is <= *at_time*; aligning on
        close-time prevents look-ahead bias when a higher-TF bar is still forming
        relative to the entry-TF moment being evaluated.

        Returns -1 if no bar has closed yet at *at_time*. The per-interval
        close-time array is memoised in *cache* so it is built once per symbol/TF
        rather than on every bar of the historical walk.
        """
        ckey = ("__ctime__", asset, interval)
        ctime = cache.get(ckey)
        if ctime is None or len(ctime) != len(df):
            ctime = (df["Time"] + interval_to_timedelta(interval)).to_numpy()
            cache[ckey] = ctime
        pos = int(np.searchsorted(ctime, np.datetime64(at_time), side="right")) - 1
        return pos

    # ─────────────────────────────────────────────────────────────────────────
    # Core sentiment scorer — returns 7-tuple
    # (score, bull_count, opp_count, directional_rules, strength_confirmed, final_bull, final_bear)
    # ─────────────────────────────────────────────────────────────────────────
    def get_sentiment_score(self, asset, enforce_tf=None, context_tf=None,
                            cache=None, respect_live=False, rules_snap=None,
                            at_time=None):
        """Score *asset* against the directional rules.

        When *at_time* is None (default) each rule reads the latest forming
        (live) or last-closed candle exactly as the live waterfall/scanner do —
        unchanged behaviour. When *at_time* is a timestamp, each rule instead
        reads the bar that was last closed at that moment (per-TF, close-time
        aligned), enabling historical evaluation for find_last_entry.
        """
        if cache is None:
            cache = {}

        bull_count        = 0
        opp_count         = 0
        directional_rules = 0
        strength_confirmed = True
        adx_rules_checked  = 0
        adx_results         = []  # (condition_met, logic_op)
        directional_results = []  # (cond_bull, cond_bear, logic_op)
        directional_weights = []  # contribution weight per directional entry (1 for normal, abs(score) for score-based)
        _last_dir_logic     = None  # last logic added to directional_results
        _last_adx_logic    = None  # last logic added to adx_results

        _rules_src = rules_snap if rules_snap is not None else self._snapshot_rules()
        for rule in _rules_src:
            if rule.active == 0:
                continue

            ind_name = rule.ind
            is_adx   = ind_name.startswith("ADX")
            logic_op = rule.logic

            if context_tf and rule.locked == 1 and rule.tf != context_tf:
                # Preserve OR-pair structure with False placeholders so the chain
                # stays intact for rules that are NOT filtered.
                if logic_op == "OR":
                    if is_adx:
                        adx_results.append((False, "OR"))
                        _last_adx_logic = "OR"
                    else:
                        directional_results.append((False, False, "OR"))
                        _last_dir_logic = "OR"
                else:
                    # 2nd member of an OR pair — add placeholder so the 1st
                    # member doesn't accidentally pair with the wrong next rule.
                    if is_adx and _last_adx_logic == "OR":
                        adx_results.append((False, "AND"))
                        _last_adx_logic = "AND"
                    elif not is_adx and _last_dir_logic == "OR":
                        directional_results.append((False, False, "AND"))
                        _last_dir_logic = "AND"
                continue

            # Locked rules are pinned to their own TF; enforce_tf applies only to unlocked rules.
            if rule.locked == 1:
                use_tf = rule.tf
            else:
                use_tf = enforce_tf if enforce_tf else rule.tf
            df = self._fetch_cached(cache, asset, use_tf, limit=WARMUP_CANDLES)
            if df.empty:
                logger.warning(
                    "⚠️  Κανόνας παραλείφθηκε: %s [%s] — κενά δεδομένα για %s TF=%s "
                    "(το TF ίσως δεν υποστηρίζεται από yfinance για αυτό το σύμβολο).",
                    ind_name, rule.params, asset, use_tf)
                continue

            df, col  = self._add_indicators_rs(df, ind_name, rule.params, getattr(rule, "source", "Close"), asset, use_tf, cache)
            cache[(asset, use_tf)] = df

            # Live-enabled rules read the forming candle (iloc[-1]);
            # all others use the last closed candle (iloc[-2]).
            # Historical mode (at_time set) instead reads the bar last closed
            # at that moment, aligned per-TF on close-time.
            if at_time is None:
                use_live_candle = (respect_live and rule.live == 1)
                cur = df[col].iloc[-1 if use_live_candle else -2]
            else:
                pos = self._row_for(cache, asset, use_tf, df, at_time)
                if pos < 0:
                    continue  # this TF has no closed bar yet at at_time
                cur = df[col].iloc[pos]
                if pd.isna(cur):
                    continue  # indicator not warmed up at this point
            _val_str = rule.val
            target = float(_val_str) if _val_str.strip() else 0.0
            op     = rule.op

            condition_met = _eval_op(cur, op, target)

            if is_adx:
                adx_rules_checked += 1
                adx_results.append((condition_met, logic_op))
                _last_adx_logic = logic_op
            else:
                directional_rules += 1
                if ind_name in _SCORE_INDICATORS:
                    # Score-based: use the actual value as contribution weight
                    weight        = int(abs(cur))
                    condition_met = cur > 0
                    is_opposing   = cur < 0
                else:
                    weight        = 1
                    condition_met = _eval_op(cur, op, target)
                    is_opposing   = (
                        (cur < target) if op == ">" else
                        (cur > target) if op == "<" else
                        (round(cur, 2) != round(target, 2))
                    )
                bull_count += weight if condition_met else 0
                opp_count  += weight if is_opposing   else 0
                directional_results.append((condition_met, is_opposing, logic_op))
                directional_weights.append(weight)
                _last_dir_logic = logic_op

        if adx_rules_checked == 0:
            strength_confirmed = None
        else:
            strength_confirmed = _or_chain(adx_results)

        # Score με OR-aware grouping. Score-based indicators use their weight (1 or 2).
        g_bull = g_bear = g_total = 0
        i = 0
        while i < len(directional_results):
            cb, cbe, lop = directional_results[i]
            w = directional_weights[i]
            if lop == "OR" and i + 1 < len(directional_results):
                nb, nbe, _ = directional_results[i + 1]
                nw = directional_weights[i + 1]
                cb, cbe = cb or nb, cbe or nbe
                w = max(w, nw)
                i += 2
            else:
                i += 1
            g_total += w
            if cb:  g_bull += w
            if cbe: g_bear += w
        score = ((g_bull - g_bear) / g_total * 100) if g_total > 0 else 0.0

        final_bull, final_bear = _evaluate_logic_chain(directional_results)
        return score, bull_count, opp_count, directional_rules, strength_confirmed, final_bull, final_bear

    # ─────────────────────────────────────────────────────────────────────────
    # Gate rule evaluator — returns (gate_pass_bull, gate_pass_bear).
    # Rules with direction="BULL" only block bull; "BEAR" only bear; "BOTH" blocks both.
    # ─────────────────────────────────────────────────────────────────────────
    def _check_gate_rules(self, asset, entry_tf, cache, gate_rules_snap=None,
                          at_time=None):
        bull_results = []
        bear_results = []

        _gate_src = gate_rules_snap if gate_rules_snap is not None else self._snapshot_gate_rules()
        for rule in _gate_src:
            if rule.active == 0:
                continue
            if rule.gate_tf != entry_tf:
                continue

            dir_val  = rule.direction
            logic_op = rule.logic
            use_tf   = rule.tf
            df       = self._fetch_cached(cache, asset, use_tf, limit=WARMUP_CANDLES)
            if df.empty:
                if dir_val in ("BULL", "BOTH"):
                    bull_results.append((False, logic_op))
                if dir_val in ("BEAR", "BOTH"):
                    bear_results.append((False, logic_op))
                continue

            df, col = self._add_indicators_rs(df, rule.ind, rule.params, getattr(rule, "source", "Close"), asset, use_tf, cache)
            cache[(asset, use_tf)] = df

            if at_time is None:
                cur = df[col].iloc[-2]
            else:
                pos = self._row_for(cache, asset, use_tf, df, at_time)
                if pos < 0:
                    continue  # no closed bar yet at at_time
                cur = df[col].iloc[pos]
                if pd.isna(cur):
                    continue
            _val_str = rule.val
            target = float(_val_str) if _val_str.strip() else 0.0
            op     = rule.op
            condition_met = _eval_op(cur, op, target)
            if dir_val in ("BULL", "BOTH"):
                bull_results.append((condition_met, logic_op))
            if dir_val in ("BEAR", "BOTH"):
                bear_results.append((condition_met, logic_op))

        return _or_chain(bull_results), _or_chain(bear_results)

    # ─────────────────────────────────────────────────────────────────────────
    # Verdict decision — shared by the live snapshot scan (_classify) and the
    # historical entry search (find_last_entry) so the two never drift.
    # ─────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _decide_verdict(*, entry_mode, trigger, filter_op, filter_val,
                        mtf_score, stf_score, directional_rules,
                        strength_confirmed, final_bull, final_bear,
                        gate_pass_bull, gate_pass_bear,
                        bhv_pass_bull: bool = True, bhv_pass_bear: bool = True,
                        quant_overlay: Optional[QuantOverlay] = None,
                        overlay_result: Optional[OverlayResult] = None):
        """Map a fully-scored bar to "BULL" / "BEAR" / "NEUTRAL".

        Single shared entry decision used by the live waterfall, the scanner,
        and historical search (_verdict_at). NEUTRAL is the catch-all when
        neither a bull nor a bear entry condition is fully satisfied.
        bhv_pass_bull/bear default to True so callers that don't evaluate
        MTF-behaviour rules (historical, scanner) are unaffected.

        quant_overlay — optional QuantOverlay (Phase 0.3+). When provided the
        score is smoothed (Kalman) and the threshold is adapted (GARCH) before
        the decision.  None or all-OFF config → identity, behaviour unchanged.
        Phase D will supply a live per-(asset,tf) overlay instance here.
        """
        # ── Quant overlay ─────────────────────────────────────────────────────
        # overlay_result (Phase D3): caller pre-stepped the overlay so we use
        # Ŝ_t consistently for both the hysteresis state machine and the verdict.
        # quant_overlay (Phase 0.3 path): step here (scanner / _verdict_at).
        if overlay_result is not None:
            effective_score   = overlay_result.s_hat
            effective_trigger = overlay_result.T_t
            hmm_gate_pass     = overlay_result.gate_pass
        elif quant_overlay is not None:
            ov = quant_overlay.step(s=float(mtf_score), T_base=float(trigger))
            effective_score   = ov.s_hat
            effective_trigger = ov.T_t
            hmm_gate_pass     = ov.gate_pass
        else:
            effective_score   = float(mtf_score)
            effective_trigger = float(trigger)
            hmm_gate_pass     = True

        adx_ok = (strength_confirmed is not False)

        filter_pass_bull = filter_pass_bear = True
        if filter_op == ">":
            filter_pass_bull = stf_score >  filter_val
            filter_pass_bear = stf_score < -filter_val
        elif filter_op == "<":
            filter_pass_bull = stf_score <  filter_val
            filter_pass_bear = stf_score > -filter_val

        if entry_mode == "MTF Sentiment Crossover":
            wants_bull = (effective_score >= effective_trigger and adx_ok
                          and filter_pass_bull and gate_pass_bull and bhv_pass_bull
                          and hmm_gate_pass)
            wants_bear = (effective_score <= -effective_trigger and adx_ok
                          and filter_pass_bear and gate_pass_bear and bhv_pass_bear
                          and hmm_gate_pass)
        else:
            wants_bull = (directional_rules > 0 and final_bull and adx_ok
                          and filter_pass_bull and gate_pass_bull and bhv_pass_bull
                          and hmm_gate_pass)
            wants_bear = (directional_rules > 0 and final_bear and adx_ok
                          and filter_pass_bear and gate_pass_bear and bhv_pass_bear
                          and hmm_gate_pass)

        return "BULL" if wants_bull else "BEAR" if wants_bear else "NEUTRAL"

    def _verdict_at(self, sym, spec, cache, at_time):
        """Classify *sym* at a single moment (BULL/BEAR/NEUTRAL), or None.

        *at_time* None → live snapshot (latest closed bar); a timestamp →
        historical, close-time aligned. Returns None when no directional rule
        could be evaluated (missing data at that moment).
        """
        tf = spec["tf"]
        (mtf_score, _bc, _oc, directional_rules,
         strength_confirmed, final_bull, final_bear) = self.get_sentiment_score(
            sym, enforce_tf=None, context_tf=tf, cache=cache,
            respect_live=False, rules_snap=spec["rules_mtf"], at_time=at_time)

        if directional_rules == 0:
            return None

        stf_score, *_ = self.get_sentiment_score(
            sym, enforce_tf=tf, context_tf=tf, cache=cache,
            respect_live=False, rules_snap=spec["rules_stf"], at_time=at_time)

        gate_pass_bull, gate_pass_bear = self._check_gate_rules(
            sym, tf, cache, gate_rules_snap=spec["gate_rules_snap"], at_time=at_time)

        verdict = self._decide_verdict(
            entry_mode=spec["entry_mode"], trigger=spec["trigger"],
            filter_op=spec["filter_op"], filter_val=spec["filter_val"],
            mtf_score=mtf_score, stf_score=stf_score,
            directional_rules=directional_rules,
            strength_confirmed=strength_confirmed,
            final_bull=final_bull, final_bear=final_bear,
            gate_pass_bull=gate_pass_bull, gate_pass_bear=gate_pass_bear)
        return verdict, round(float(mtf_score), 2), round(float(stf_score), 2)

    def find_last_entry(self, sym, spec, cache, lookback_bars):
        """Find the most recent BULL/BEAR *entry* (a flip) for *sym*.

        Walks the entry-TF closed bars backward (up to *lookback_bars*) and
        returns the most recent bar where the verdict changed INTO a directional
        state (crossover semantics). Returns None if no flip is found in the
        window, or if data is insufficient.

        Returned dict: {last_entry_dir, last_entry_date, last_entry_price,
        bars_ago}.
        """
        tf = spec["tf"]
        df = cache.get((sym, tf))
        if df is None or df.empty or len(df) < 3:
            return None

        ctime = (df["Time"] + interval_to_timedelta(tf)).to_numpy()
        n = len(df)
        last_closed = n - 2                       # iloc[-1] is the forming bar
        i_start = max(1, last_closed - int(lookback_bars) + 1)

        # Walk downward: at each step compare verdict[i] (next_v) with
        # verdict[i-1] (cur_v). A flip into a directional state at bar i is the
        # entry. Early-exit on the first (most recent) one found.
        nv = self._verdict_at(sym, spec, cache, pd.Timestamp(ctime[last_closed]))
        next_v = nv[0] if nv else None

        i = last_closed
        while i > i_start:
            cv = self._verdict_at(sym, spec, cache, pd.Timestamp(ctime[i - 1]))
            cur_v = cv[0] if cv else None
            if next_v in ("BULL", "BEAR") and next_v != cur_v:
                t_i = pd.Timestamp(df["Time"].iloc[i])
                return {
                    "last_entry_dir":   next_v,
                    "last_entry_date":  t_i.strftime("%Y-%m-%d %H:%M"),
                    "last_entry_price": round(float(df["Close"].iloc[i]), 4),
                    "bars_ago":         last_closed - i,
                }
            next_v = cur_v
            i -= 1
        return None

    # ─────────────────────────────────────────────────────────────────────────
    # Index-wide Strategy Breadth — evaluate ONE strategy across EVERY symbol of
    # an index universe (stateless snapshot) and return an aggregate breadth %.
    #
    # Each symbol is classified BULL / BEAR / NEUTRAL using the exact same
    # decision block as the live Scanner (_scanner_worker), minus the cross-run
    # state machine (no can_fire / IN_BULL persistence). Symbols whose data
    # cannot be fetched are reported as ERROR and excluded from the breadth %.
    #
    #     breadth_pct = (n_bull - n_bear) / (n_bull + n_bear + n_neutral) * 100
    #                   ∈ [-100, +100]
    # ─────────────────────────────────────────────────────────────────────────
    def run_index_strategy_breadth(self, universe, strategy_name, context_tf,
                                   progress_cb=None, should_cancel=None,
                                   max_workers=8,
                                   lookback_bars=DEFAULT_BREADTH_LOOKBACK):
        """Run *strategy_name* over every symbol in *universe* at *context_tf*.

        Parameters
        ----------
        universe : list[str]
            Ticker symbols (e.g. yfinance-compatible S&P 500 components).
        strategy_name : str
            Stem of a saved strategy JSON in the project directory.
        context_tf : str
            Bybit-style interval used as the evaluation context (e.g. "D").
        progress_cb : callable(done:int, total:int) | None
            Called from worker threads after each symbol completes.
        should_cancel : callable() -> bool | None
            Polled before each symbol; truthy aborts remaining work.
        max_workers : int
            Thread-pool width for the I/O-bound per-symbol evaluation.
        lookback_bars : int
            Closed-bar depth (after indicator warm-up) of the historical
            "last entry" search per symbol.

        Returns
        -------
        dict
            Keys: breadth_pct, n_bull, n_bear, n_neutral, n_error, total,
                  per_symbol (list of {symbol, verdict, mtf, stf,
                  last_entry_dir, last_entry_date, last_entry_price,
                  bars_ago}), strategy, tf.

        Raises
        ------
        ValueError
            If the strategy file is missing/unreadable or the universe is empty.
        """
        import json as _json
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from pathlib import Path as _Path

        if not universe:
            raise ValueError("Index universe is empty — nothing to scan.")

        strat_path = STRATEGIES_DIR / f"{strategy_name}.json"
        try:
            strat_data = _json.loads(strat_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(
                f"Could not load strategy '{strategy_name}': {exc}"
            ) from exc

        # _parse_strategy_config needs a fetch_candles value for its (unused
        # here) fetch_requests set; get_sentiment_score does its own fetching
        # with WARMUP_CANDLES, so the exact value is irrelevant.
        cfg = _parse_strategy_config(strat_data, WARMUP_CANDLES, [])

        tf        = str(context_tf)
        scope_tag = "TF1" if tf == cfg["tf1"] else "TF2"
        rules_mtf, rules_stf = _scope_filter(cfg["rules_snap"], scope_tag)
        spec = {
            "tf":              tf,
            "trigger":         cfg["trigger_tf1"]    if scope_tag == "TF1" else cfg["trigger_tf2"],
            "filter_op":       cfg["filter_tf1_op"]  if scope_tag == "TF1" else cfg["filter_tf2_op"],
            "filter_val":      cfg["filter_tf1_val"] if scope_tag == "TF1" else cfg["filter_tf2_val"],
            "entry_mode":      cfg["entry_mode"],
            "rules_mtf":       rules_mtf,
            "rules_stf":       rules_stf,
            "gate_rules_snap": cfg["gate_rules_snap"],
        }

        # All timeframes the strategy touches — pre-loaded once per symbol from
        # the persistent incremental candle cache (deep history fetched once,
        # then only new bars are topped up on subsequent scans).
        needed_tfs = {tf}
        needed_tfs.update(r.tf for r in cfg["rules_snap"] if r.active == 1)
        needed_tfs.update(r.tf for r in cfg["gate_rules_snap"] if r.active == 1)

        candle_cache = CandleCache(self.bridge)

        def _classify(sym):
            # Pre-load deep candles for every TF into a shared per-symbol cache;
            # both the live snapshot and the historical walk read from it.
            cache: dict = {}
            for ntf in needed_tfs:
                cache[(sym, ntf)] = candle_cache.get_candles(sym, ntf, lookback_bars)

            empty = {"last_entry_dir": "", "last_entry_date": "",
                     "last_entry_price": 0.0, "bars_ago": None}

            snap = self._verdict_at(sym, spec, cache, at_time=None)
            if snap is None:
                # No directional rule could be evaluated → data fetch failed.
                return {"symbol": sym, "verdict": "ERROR",
                        "mtf": 0.0, "stf": 0.0, **empty}

            verdict, mtf, stf = snap
            last_entry = self.find_last_entry(sym, spec, cache, lookback_bars) or empty
            return {"symbol": sym, "verdict": verdict,
                    "mtf": mtf, "stf": stf, **last_entry}

        per_symbol: list = []
        counts = {"BULL": 0, "BEAR": 0, "NEUTRAL": 0, "ERROR": 0}
        total     = len(universe)
        completed = 0

        ex = ThreadPoolExecutor(max_workers=max_workers)
        try:
            futures = {ex.submit(_classify, s): s for s in universe}
            for fut in as_completed(futures):
                sym = futures[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    logger.warning("Index breadth: %s failed: %s", sym, exc)
                    res = {"symbol": sym, "verdict": "ERROR", "mtf": 0.0, "stf": 0.0,
                           "last_entry_dir": "", "last_entry_date": "",
                           "last_entry_price": 0.0, "bars_ago": None}
                per_symbol.append(res)
                counts[res["verdict"]] += 1
                completed += 1
                if progress_cb is not None:
                    try:
                        progress_cb(completed, total)
                    except Exception:
                        pass
                if should_cancel is not None and should_cancel():
                    # cancel_futures drops not-yet-started work instead of the
                    # default shutdown() which would block on all 500 symbols.
                    ex.shutdown(wait=False, cancel_futures=True)
                    break
        finally:
            # wait=True so no in-flight worker touches the candle-cache
            # connection after we close it. cancel_futures (above) already
            # dropped not-yet-started work, so this only joins the running few.
            ex.shutdown(wait=True)
            candle_cache.close()

        n_classified = counts["BULL"] + counts["BEAR"] + counts["NEUTRAL"]
        breadth_pct = ((counts["BULL"] - counts["BEAR"]) / n_classified * 100
                       if n_classified else 0.0)

        per_symbol.sort(key=lambda r: r["mtf"], reverse=True)
        return {
            "breadth_pct": round(breadth_pct, 1),
            "n_bull":      counts["BULL"],
            "n_bear":      counts["BEAR"],
            "n_neutral":   counts["NEUTRAL"],
            "n_error":     counts["ERROR"],
            "total":       total,
            "per_symbol":  per_symbol,
            "strategy":    strategy_name,
            "tf":          tf,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # MTF Behavior Rules — count threshold crossings in a lookback window.
    # Returns (pass_bull, pass_bear).  Empty list → (True, True).
    # ─────────────────────────────────────────────────────────────────────────
    def _check_mtf_behavior_rules(self, asset, tf, data_cache, scored_cache,
                                   mtf_snap=None, rules_snap=None, gate_rules_snap=None):
        bull_results = []
        bear_results = []
        _mtf_src = mtf_snap if mtf_snap is not None else self._snapshot_mtf_behavior_rules()

        for rule in _mtf_src:
            if rule.active == 0:
                continue
            if rule.tf != tf:
                continue

            direction = rule.direction   # "BULL" or "BEAR"
            logic_op  = rule.logic
            try:
                threshold   = float(rule.threshold)
            except Exception:
                threshold = 40.0
            try:
                min_crosses = int(rule.min_crosses)
            except Exception:
                min_crosses = 2
            try:
                lookback = int(rule.lookback)
            except Exception:
                lookback = 50

            skey = (asset, tf)
            if skey not in scored_cache:
                scored_cache[skey] = self._build_mtf_sentiment_df(
                    asset, tf, lookback + 50, data_cache, rules_snap, gate_rules_snap)
            sdf = scored_cache[skey]

            if sdf.empty or len(sdf) < 2:
                if direction == "BULL":
                    bull_results.append((False, logic_op))
                else:
                    bear_results.append((False, logic_op))
                continue

            # Use last `lookback` closed candles (exclude forming candle)
            raw_mtf = sdf["MTF_Score"].values
            window  = raw_mtf[-(lookback + 1):-1]

            if direction == "BULL":
                # Upward cross: MTF goes from < +threshold to >= +threshold
                crosses = sum(
                    1 for i in range(1, len(window))
                    if window[i] >= threshold and window[i - 1] < threshold)
                bull_results.append((crosses >= min_crosses, logic_op))
            else:
                # Downward cross: MTF goes from > -threshold to <= -threshold
                crosses = sum(
                    1 for i in range(1, len(window))
                    if window[i] <= -threshold and window[i - 1] > -threshold)
                bear_results.append((crosses >= min_crosses, logic_op))

        return _or_chain(bull_results), _or_chain(bear_results)

    # ─────────────────────────────────────────────────────────────────────────
    # Collect per-rule signal labels for the Strategy Builder "Signal" column.
    # Returns (waterfall_labels, gate_labels) — both are {idx: (text, color)}.
    # ─────────────────────────────────────────────────────────────────────────
    def _collect_rule_labels(self, asset, cache, rules_snap=None, gate_rules_snap=None):
        wf_labels   = {}
        gate_labels = {}
        _rules_src = rules_snap if rules_snap is not None else self._snapshot_rules()
        _gate_src  = gate_rules_snap if gate_rules_snap is not None else self._snapshot_gate_rules()

        for idx, rule in enumerate(_rules_src):
            if rule.active == 0:
                continue
            use_tf   = rule.tf
            df       = self._fetch_cached(cache, asset, use_tf, limit=WARMUP_CANDLES)
            if df.empty:
                continue
            ind_name = rule.ind
            df, col  = self._add_indicators_rs(df, ind_name, rule.params, getattr(rule, "source", "Close"), asset, use_tf, cache)
            cache[(asset, use_tf)] = df

            cur    = df[col].iloc[-2]
            _val_str = rule.val
            target = float(_val_str) if _val_str.strip() else 0.0
            op     = rule.op
            is_adx = ind_name.startswith("ADX")

            condition_met = _eval_op(cur, op, target)

            if is_adx:
                # ADX_Drop: condition_met=True means ADX is FALLING (trend weakening)
                # → invert the label so WEAK shows when drop is active.
                text  = "TRUE ✅"  if condition_met else "FALSE ❌"
                color = COLOR_ADX if condition_met else COLOR_NEUTRAL
            else:
                is_sync  = rule.sync
                inv_op   = op if is_sync == 1 else (
                    "<" if op == ">" else (">" if op == "<" else "=="))
                res_bear = (
                    (cur > target) if inv_op == ">" else
                    (cur < target) if inv_op == "<" else
                    (round(cur, 2) != round(target, 2))
                )
                if condition_met:
                    text, color = "BULL 🟢", COLOR_BULL
                elif res_bear:
                    text, color = "BEAR 🔴", COLOR_BEAR
                else:
                    text, color = "NEUT ⚪", COLOR_NEUTRAL

            wf_labels[idx] = (text, color)

        for idx, rule in enumerate(_gate_src):
            if rule.active == 0:
                continue
            use_tf = rule.tf
            df     = self._fetch_cached(cache, asset, use_tf, limit=WARMUP_CANDLES)
            if df.empty:
                continue
            ind_name = rule.ind
            df, col  = self._add_indicators_rs(df, ind_name, rule.params, getattr(rule, "source", "Close"), asset, use_tf, cache)
            cache[(asset, use_tf)] = df

            cur    = df[col].iloc[-2]
            _val_str = rule.val
            target = float(_val_str) if _val_str.strip() else 0.0
            op     = rule.op
            condition_met = _eval_op(cur, op, target)
            text  = "PASS 🟩" if condition_met else "FAIL 🟥"
            color = "#28a745" if condition_met else "#dc3545"
            gate_labels[idx] = (text, color)

        return wf_labels, gate_labels

    # ─────────────────────────────────────────────────────────────────────────
    def run_waterfall_threaded(self):
        # Guard: drop any 10 s timer tick that fires while the previous worker
        # is still running.  Without this, slow API responses can stack workers
        # and cause data races + unbounded memory growth.
        if getattr(self, "_waterfall_running", False):
            return
        self._waterfall_running = True
        self.run_btn.configure(state="disabled", text="⏳ Calculating...")
        self.update_status("⏳ Validating inputs...")

        # ── 1. Snapshot all UI widget state on the main thread ────────────────
        assets = self.get_asset_list()
        if not self.rules_list or not assets:
            self._waterfall_running = False
            self.run_btn.configure(state="normal", text="CHECK LIVE SENTIMENT")
            return

        try:
            threshold_tf1 = int(self.threshold_tf1_entry.get())
            threshold_tf2 = int(self.threshold_tf2_entry.get())
            if not (1 <= threshold_tf1 <= 100) or not (1 <= threshold_tf2 <= 100):
                raise ValueError("must be 1–100")
        except Exception as e:
            self._waterfall_running = False
            self.update_status(f"❌ Invalid Threshold: {e}")
            self.run_btn.configure(state="normal", text="CHECK LIVE SENTIMENT")
            return

        try:
            trigger_tf1 = float(self.trigger_tf1_entry.get())
        except Exception:
            trigger_tf1 = 0.0
        try:
            trigger_tf2 = float(self.trigger_tf2_entry.get())
        except Exception:
            trigger_tf2 = 0.0

        try:
            limit = int(self.limit_entry.get())
            if limit < 1:
                raise ValueError("must be ≥ 1")
        except Exception as e:
            self._waterfall_running = False
            self.update_status(f"❌ Invalid Candle Limit: {e}")
            self.run_btn.configure(state="normal", text="CHECK LIVE SENTIMENT")
            return

        entry_mode   = self.entry_mode_menu.get()
        tf1          = self.chart_tf1_menu.get()
        tf2          = self.chart_tf2_menu.get()
        tfs_to_check = [tf1, tf2]
        filter_tf1_op    = self.stf_filter_tf1_op.get()
        try:
            filter_tf1_val = float(self.stf_filter_tf1_val.get())
        except Exception:
            filter_tf1_val = 0.0
        filter_tf2_op    = self.stf_filter_tf2_op.get()
        try:
            filter_tf2_val = float(self.stf_filter_tf2_val.get())
        except Exception:
            filter_tf2_val = 0.0

        rules_snap          = self._snapshot_rules()
        gate_rules_snap     = self._snapshot_gate_rules()
        mtf_behavior_snap   = self._snapshot_mtf_behavior_rules()
        fetch_candles       = max(limit + WARMUP_CANDLES, MIN_FETCH_CANDLES)

        # Snapshot Kalman settings from UI widgets (D3)
        _kal_use = False
        _kal_Q   = 1e-4
        _kal_R   = 1e-2
        try:
            _kal_use = bool(getattr(self, "kalman_var", None) and self.kalman_var.get())
            _kal_Q   = float(getattr(self, "kalman_Q_entry", None) and
                             self.kalman_Q_entry.get() or "0.0001")
            _kal_R   = float(getattr(self, "kalman_R_entry", None) and
                             self.kalman_R_entry.get() or "0.01")
        except Exception:
            pass

        fetch_requests: set = set()
        for _a in assets:
            for _tf in tfs_to_check:
                fetch_requests.add((_a, _tf, fetch_candles))
            for _r in rules_snap:
                if _r.active == 1:
                    fetch_requests.add((_a, _r.tf, fetch_candles))
            for _r in gate_rules_snap:
                if _r.active == 1:
                    fetch_requests.add((_a, _r.tf, fetch_candles))

        _sel         = getattr(self, "chart_asset_var", None)
        _chart       = _sel.get() if _sel is not None else ""
        chart_asset  = _chart if _chart in assets else assets[0]
        _atr_tf_menu = getattr(self, "atr_tf_menu", None)
        atr_tf       = _atr_tf_menu.get() if _atr_tf_menu else "15"
        fetch_requests.add((chart_asset, atr_tf, fetch_candles))

        snap = {
            "assets":           assets,
            "threshold_tf1":    threshold_tf1,
            "threshold_tf2":    threshold_tf2,
            "trigger_tf1":      trigger_tf1,
            "trigger_tf2":      trigger_tf2,
            "limit":            limit,
            "entry_mode":       entry_mode,
            "tf1":              tf1,
            "tf2":              tf2,
            "tfs_to_check":     tfs_to_check,
            "filter_tf1_op":    filter_tf1_op,
            "filter_tf1_val":   filter_tf1_val,
            "filter_tf2_op":    filter_tf2_op,
            "filter_tf2_val":   filter_tf2_val,
            "rules_snap":          rules_snap,
            "gate_rules_snap":     gate_rules_snap,
            "mtf_behavior_snap":   mtf_behavior_snap,
            "fetch_candles":       fetch_candles,
            "fetch_requests":   fetch_requests,
            "chart_asset":      chart_asset,
            "atr_tf":           atr_tf,
            "_initial_state":   self._engine_state,
            "_bus":             self.bus,
            "use_kalman":       _kal_use,
            "kalman_Q":         _kal_Q,
            "kalman_R":         _kal_R,
        }

        # ── Per-asset strategy overrides (read on main thread) ────────────────
        import json as _json
        _strat_dir   = STRATEGIES_DIR
        _asset_vars  = getattr(self, "asset_strategy_vars", {})
        per_asset_configs: dict = {}

        for _asset in assets:
            _var   = _asset_vars.get(_asset)
            _sname = _var.get() if _var else "Global"
            if _sname and _sname != "Global":
                _spath = _strat_dir / f"{_sname}.json"
                try:
                    _sdata = _json.loads(_spath.read_text(encoding="utf-8"))
                    _cfg   = _parse_strategy_config(_sdata, fetch_candles, [_asset])
                    per_asset_configs[_asset] = _cfg
                    fetch_requests.update(_cfg["fetch_requests"])
                except Exception as _exc:
                    logger.warning("Per-asset strategy '%s' for %s failed: %s",
                                   _sname, _asset, _exc)

        snap["per_asset_configs"] = per_asset_configs

        # ── 5. Spawn daemon thread ────────────────────────────────────────────
        def _worker_with_cleanup():
            try:
                self._waterfall_worker(snap)
            except Exception as _exc:
                logger.exception("Waterfall worker crashed")
                self.bus.publish(WaterfallErrorEvent(message=f"❌ Error: {_exc}"))

        t = threading.Thread(target=_worker_with_cleanup, daemon=True)
        t.start()

    def run_waterfall(self):
        self.run_waterfall_threaded()

    # ─────────────────────────────────────────────────────────────────────────
    def _waterfall_worker(self, snap: dict):
        # ── 3. Unpack snapshot — NO widget .get() calls in this function ─────
        assets          = snap["assets"]
        threshold_tf1   = snap["threshold_tf1"]
        threshold_tf2   = snap["threshold_tf2"]
        trigger_tf1     = snap["trigger_tf1"]
        trigger_tf2     = snap["trigger_tf2"]
        limit           = snap["limit"]
        entry_mode      = snap["entry_mode"]
        tf1             = snap["tf1"]
        tf2             = snap["tf2"]
        tfs_to_check    = snap["tfs_to_check"]
        filter_tf1_op   = snap["filter_tf1_op"]
        filter_tf1_val  = snap["filter_tf1_val"]
        filter_tf2_op   = snap["filter_tf2_op"]
        filter_tf2_val  = snap["filter_tf2_val"]
        fetch_candles   = snap["fetch_candles"]
        fetch_requests  = snap["fetch_requests"]
        chart_asset     = snap["chart_asset"]
        rules_snap      = snap["rules_snap"]
        gate_rules_snap = snap["gate_rules_snap"]
        # Phase D3: Kalman config
        use_kalman      = snap.get("use_kalman", False)
        kalman_Q        = snap.get("kalman_Q",   1e-4)
        kalman_R        = snap.get("kalman_R",   1e-2)
        # Per-(asset,tf) Kalman overlay instances — persist across waterfall runs
        if not hasattr(self, "_quant_overlays"):
            self._quant_overlays: dict = {}
        # Per-(asset,tf) last-stepped closed-bar marker — so the filter advances
        # exactly once per NEW closed bar (not once per 10 s waterfall tick).
        if not hasattr(self, "_quant_overlay_bar"):
            self._quant_overlay_bar: dict = {}
        _ov_cfg_key = (use_kalman, kalman_Q, kalman_R)

        # ── Fetch (with progress feedback) ───────────────────────────────────
        bus            = snap["_bus"]
        initial_state  = snap["_initial_state"]
        b_fire         = dict(initial_state.bull_can_fire)
        r_fire         = dict(initial_state.bear_can_fire)
        _scored_cache: dict = {}   # (asset, tf) → scored df, for MTF behavior rules

        bus.publish(WaterfallProgressEvent(
            message=f"⏳ Fetching {len(fetch_requests)} data streams for "
                    f"{len(assets)} asset(s)..."))
        logger.info("Batch fetch: %d requests", len(fetch_requests))

        data_cache = {}
        if fetch_requests:
            batch_results = self.bridge.get_prices_batch(list(fetch_requests))
            data_cache.update(batch_results)

        bus.publish(WaterfallProgressEvent(
            message=f"⏳ Calculating signals for {len(assets)} asset(s)..."))

        # ── Per-asset / per-TF processing ────────────────────────────────────

        final_status_parts = []
        a_states       = dict(initial_state.asset_states)
        p_mtf          = dict(initial_state.prev_mtf_sentiment)
        primary_data       = {"tf1": None, "tf2": None}
        all_signals        = {}

        per_asset_configs = snap.get("per_asset_configs", {})

        for asset in assets:
            # ── Per-asset strategy override (falls back to global if not set) ──
            _pa             = per_asset_configs.get(asset)
            _threshold_tf1  = _pa["threshold_tf1"]  if _pa else threshold_tf1
            _threshold_tf2  = _pa["threshold_tf2"]  if _pa else threshold_tf2
            _trigger_tf1    = _pa["trigger_tf1"]    if _pa else trigger_tf1
            _trigger_tf2    = _pa["trigger_tf2"]    if _pa else trigger_tf2
            _entry_mode     = _pa["entry_mode"]     if _pa else entry_mode
            _filter_tf1_op  = _pa["filter_tf1_op"]  if _pa else filter_tf1_op
            _filter_tf1_val = _pa["filter_tf1_val"] if _pa else filter_tf1_val
            _filter_tf2_op  = _pa["filter_tf2_op"]  if _pa else filter_tf2_op
            _filter_tf2_val = _pa["filter_tf2_val"] if _pa else filter_tf2_val
            _rules_snap     = _pa["rules_snap"]     if _pa else rules_snap
            _gate_rules_snap = _pa["gate_rules_snap"] if _pa else gate_rules_snap

            for tf in tfs_to_check:
                state_key = (asset, tf)

                # Ensure state keys exist (handles new assets mid-run)
                a_states.setdefault(state_key, TradeState.NONE.value)
                b_fire.setdefault(state_key, False)
                r_fire.setdefault(state_key, False)

                bull_can_fire = b_fire[state_key]
                bear_can_fire = r_fire[state_key]

                _scope_tag          = "TF1" if tf == tf1 else "TF2"
                _rules_mtf, _rules_stf = _scope_filter(_rules_snap, _scope_tag)

                mtf_score, bull_count, opp_count, directional_rules, strength_confirmed, final_bull, final_bear = \
                    self.get_sentiment_score(
                        asset, enforce_tf=None, context_tf=tf, cache=data_cache,
                        respect_live=False, rules_snap=_rules_mtf)

                stf_score, *_ = self.get_sentiment_score(
                    asset, enforce_tf=tf, context_tf=tf, cache=data_cache,
                    respect_live=False, rules_snap=_rules_stf)

                threshold     = _threshold_tf1 if tf == tf1 else _threshold_tf2
                entry_trigger = _trigger_tf1   if tf == tf1 else _trigger_tf2

                state   = a_states[state_key]
                display = "WAITING..."

                # ── Phase D3: Kalman overlay — step once, share result ────────
                # Creates/reuses a per-(asset,tf) QuantOverlay; resets on cfg change.
                _ov_inst = self._quant_overlays.get(state_key)
                if _ov_inst is None or getattr(_ov_inst, "_cfg_key", None) != _ov_cfg_key:
                    _ov_inst = QuantOverlay(
                        QuantConfig(use_kalman=use_kalman,
                                    kalman_Q=kalman_Q, kalman_R=kalman_R))
                    _ov_inst._cfg_key = _ov_cfg_key   # type: ignore[attr-defined]
                    self._quant_overlays[state_key] = _ov_inst
                _ov_result: OverlayResult = _ov_inst.step(
                    s=float(mtf_score), T_base=float(entry_trigger))
                # Ŝ_t when Kalman ON; equals raw mtf_score when OFF (identity)
                effective_score = _ov_result.s_hat

                # Hysteresis on Ŝ_t (D3: consistent with verdict)
                if effective_score <= 0 and state != TradeState.IN_BULL.value:
                    bull_can_fire = True
                if effective_score >= 0 and state != TradeState.IN_BEAR.value:
                    bear_can_fire = True

                # Use TF1 filter when tf == tf1, else TF2 filter
                _curr_filter_op  = _filter_tf1_op  if tf == tf1 else _filter_tf2_op
                _curr_filter_val = _filter_tf1_val if tf == tf1 else _filter_tf2_val
                gate_pass_bull, gate_pass_bear = self._check_gate_rules(
                    asset, tf, data_cache, gate_rules_snap=_gate_rules_snap)
                bhv_pass_bull, bhv_pass_bear   = self._check_mtf_behavior_rules(
                    asset, tf, data_cache, _scored_cache,
                    mtf_snap=snap.get("mtf_behavior_snap"),
                    rules_snap=_rules_snap,
                    gate_rules_snap=_gate_rules_snap)

                _verdict = self._decide_verdict(
                    entry_mode=_entry_mode, trigger=entry_trigger,
                    filter_op=_curr_filter_op, filter_val=_curr_filter_val,
                    mtf_score=mtf_score, stf_score=stf_score,
                    directional_rules=directional_rules,
                    strength_confirmed=strength_confirmed,
                    final_bull=final_bull, final_bear=final_bear,
                    gate_pass_bull=gate_pass_bull, gate_pass_bear=gate_pass_bear,
                    bhv_pass_bull=bhv_pass_bull, bhv_pass_bear=bhv_pass_bear,
                    overlay_result=_ov_result)
                wants_bull  = (_verdict == "BULL")
                wants_bear  = (_verdict == "BEAR")
                entry_label = "CROSS ENTRY" if _entry_mode == "MTF Sentiment Crossover" else "ENTRY"

                # If state is NONE (WAITING) and the score already indicates a clear
                # direction, auto-initialize to HOLDING so the display never stays
                # stuck on WAITING when the market is already trending.
                if state == TradeState.NONE.value:
                    if effective_score <= -entry_trigger:
                        a_states[state_key] = TradeState.IN_BEAR.value
                        bear_can_fire = False
                        state = TradeState.IN_BEAR.value
                    elif effective_score >= entry_trigger:
                        a_states[state_key] = TradeState.IN_BULL.value
                        bull_can_fire = False
                        state = TradeState.IN_BULL.value

                _df_p     = data_cache.get((asset, tf), pd.DataFrame())
                price_val = (float(_df_p["Close"].iloc[-2])
                             if len(_df_p) >= 2 else None)

                # B1: p_meta is populated at the entry moment; None otherwise.
                p_meta: "float | None" = None

                if wants_bull and bull_can_fire:
                    p_meta = self._predict_meta(
                        asset, tf, "BULL", _rules_mtf, _gate_rules_snap,
                        data_cache, limit)
                    a_states[state_key] = TradeState.IN_BULL.value
                    bull_can_fire = False
                    display = f"🚀 {entry_label} BULL"
                elif wants_bear and bear_can_fire:
                    p_meta = self._predict_meta(
                        asset, tf, "BEAR", _rules_mtf, _gate_rules_snap,
                        data_cache, limit)
                    a_states[state_key] = TradeState.IN_BEAR.value
                    bear_can_fire = False
                    display = f"📉 {entry_label} BEAR"
                elif state == TradeState.IN_BULL.value:
                    display = "HOLDING BULL"
                elif state == TradeState.IN_BEAR.value:
                    display = "HOLDING BEAR"

                b_fire[state_key] = bull_can_fire
                r_fire[state_key] = bear_can_fire

                if asset == chart_asset:
                    slot = "tf1" if tf == tf1 else "tf2"
                    primary_data[slot] = {
                        "asset": asset, "mtf": mtf_score,
                        "stf": stf_score, "display": display,
                    }

                all_signals.setdefault(asset, {})[tf] = {
                    "display":   display,
                    "mtf":       mtf_score,
                    "stf":       stf_score,
                    "adx":       strength_confirmed,
                    "gate_bull": gate_pass_bull,
                    "gate_bear": gate_pass_bear,
                    "p_meta":    p_meta,   # B1: win-probability from MLPipeline (None = model absent)
                }

                p_mtf[state_key] = mtf_score

                # Log confirmed entry signals to SQLite and Telegram
                if "ENTRY" in display:
                    self.signal_logger.log(
                        asset, tf, display, mtf_score, stf_score, price_val)
                    _p_meta_str = (f"  p_meta={p_meta:.3f}" if p_meta is not None else "")
                    logger.info("ENTRY signal: %s [%s] %s MTF=%.1f STF=%.1f%s",
                                asset, tf, display, mtf_score, stf_score, _p_meta_str)
                    self.notifier.notify(
                        f"{asset} ({tf})", display, price_val, mtf_score, stf_score)

                    # ── Live execution hook — only TF1 drives entries ─────────
                    if price_val is not None and tf == tf1:
                        _sig = "BUY" if "BULL" in display else "SELL"
                        self._fire_live_signal(
                            asset, _sig, price_val, None, f"{tf}:single",
                            p_meta=p_meta)

                adx_status = (
                    "N/A"  if strength_confirmed is None  else
                    "Pass" if strength_confirmed           else
                    "Fail"
                )
                final_status_parts.append(
                    f"{asset} [{tf}]: {display} "
                    f"(MTF:{mtf_score:.1f}% | STF:{stf_score:.1f}% | ADX:{adx_status})"
                )

        # ── Per-rule signal labels (all rules, own TF, no context filtering) ──
        raw_wf, raw_gate  = self._collect_rule_labels(chart_asset, data_cache, rules_snap, gate_rules_snap)
        label_updates      = [(idx, t, c) for idx, (t, c) in raw_wf.items()]
        gate_label_updates = [(idx, t, c) for idx, (t, c) in raw_gate.items()]

        _chart_rules_tf1, _ = _scope_filter(rules_snap, "TF1")
        _chart_rules_tf2, _ = _scope_filter(rules_snap, "TF2")
        chart_df1 = self._build_mtf_sentiment_df(chart_asset, tf1, limit, data_cache, _chart_rules_tf1, gate_rules_snap)
        chart_df2 = self._build_mtf_sentiment_df(chart_asset, tf2, limit, data_cache, _chart_rules_tf2, gate_rules_snap)

        # Compute ATR(14) for the independently selected ATR timeframe
        atr_tf     = snap.get("atr_tf", "15")
        atr_val    = None
        try:
            _atr_raw = self._fetch_cached(data_cache, chart_asset, atr_tf, limit=fetch_candles)
            if _atr_raw is not None and not _atr_raw.empty and \
                    all(c in _atr_raw.columns for c in ("High", "Low", "Close")):
                _d      = _atr_raw.tail(300)
                _pc     = _d["Close"].shift(1)
                _tr     = pd.concat([
                    (_d["High"] - _d["Low"]).abs(),
                    (_d["High"] - _pc).abs(),
                    (_d["Low"]  - _pc).abs(),
                ], axis=1).max(axis=1)
                atr_val = float(_tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])
        except Exception:
            pass

        new_engine_state = initial_state.evolve(
            asset_states=a_states,
            bull_can_fire=b_fire,
            bear_can_fire=r_fire,
            prev_mtf_sentiment=p_mtf,
        )
        bus.publish(WaterfallResultEvent(
            engine_state=new_engine_state,
            status_text="\n".join(final_status_parts),
            label_updates=label_updates,
            gate_label_updates=gate_label_updates,
            primary_data=primary_data,
            all_signals=all_signals,
            chart_df1=chart_df1,
            chart_df2=chart_df2,
            chart_asset=chart_asset,
            limit=limit,
            threshold_tf1=threshold_tf1,
            trigger_tf1=trigger_tf1,
            threshold_tf2=threshold_tf2,
            trigger_tf2=trigger_tf2,
            filter_tf1_op=filter_tf1_op,
            filter_tf1_val=filter_tf1_val,
            filter_tf2_op=filter_tf2_op,
            filter_tf2_val=filter_tf2_val,
            atr_val=atr_val,
            atr_tf=atr_tf,
        ))

    # ─────────────────────────────────────────────────────────────────────────
    def _build_mtf_sentiment_df(self, asset, tf, limit, data_cache, rules_snap=None, gate_rules_snap=None, tf_weights=None):
        from constants import TF_MINUTES
        fetch_limit = limit + WARMUP_CANDLES
        df = self._fetch_cached(data_cache, asset, tf, limit=fetch_limit)
        if df.empty:
            return pd.DataFrame()

        df = df.copy().sort_values("Time").reset_index(drop=True)
        df["MTF_Score"] = 0.0
        df["STF_Score"] = 0.0
        df["ADX_State"] = 1

        # Build active_rules preserving OR-pair structure across TF Lock filtering
        # Use the pre-snapshotted rules when called from a daemon thread so we
        # never touch Tkinter variable .get() outside the main thread.
        _rules_src = rules_snap if rules_snap is not None else self._snapshot_rules()
        active_rules = []
        _last_dir_logic = None
        _last_adx_logic = None
        for _r in _rules_src:
            if _r.active != 1:
                continue
            _is_filtered = _r.locked == 1 and _r.tf != tf
            _logic  = _r.logic
            _is_adx = _r.ind.startswith("ADX")
            if _is_filtered:
                if _logic == "OR":
                    active_rules.append({"_placeholder": True,
                                         "_is_adx": _is_adx,
                                         "_logic": "OR"})
                    if _is_adx:
                        _last_adx_logic = "OR"
                    else:
                        _last_dir_logic = "OR"
                else:
                    # 2nd member of OR pair — add placeholder to keep pairing intact
                    if _is_adx and _last_adx_logic == "OR":
                        active_rules.append({"_placeholder": True, "_is_adx": True, "_logic": "AND"})
                        _last_adx_logic = "AND"
                    elif not _is_adx and _last_dir_logic == "OR":
                        active_rules.append({"_placeholder": True, "_is_adx": False, "_logic": "AND"})
                        _last_dir_logic = "AND"
            else:
                active_rules.append(_r)
                if _is_adx:
                    _last_adx_logic = _logic
                else:
                    _last_dir_logic = _logic

        if not any(r for r in active_rules if not (isinstance(r, dict) and r.get("_placeholder"))):
            return df.tail(limit).reset_index(drop=True)

        active_rules_data = []
        # Per-call cache of sorted+copied MTF DataFrames to avoid repeated
        # copy()+sort_values() for the same rule_tf when multiple rules share it.
        mtf_sorted_cache: dict = {}

        for rule in active_rules:
            if isinstance(rule, dict) and rule.get("_placeholder"):
                active_rules_data.append({
                    "filtered": True,
                    "is_adx":   rule["_is_adx"],
                    "logic":    rule["_logic"],
                    "rule_tf":  tf,
                })
                continue

            ind_name = rule.ind
            rule_tf  = rule.tf
            params   = rule.params
            is_adx   = ind_name.startswith("ADX")

            df, col_stf = self._add_indicators_rs(df, ind_name, params, getattr(rule, "source", "Close"), asset, tf, data_cache)

            if rule_tf == tf:
                col_mtf = col_stf
            else:
                if rule_tf not in mtf_sorted_cache:
                    raw = self._fetch_cached(
                        data_cache, asset, rule_tf,
                        limit=max(fetch_limit, WARMUP_CANDLES))
                    mtf_sorted_cache[rule_tf] = (
                        raw.copy().sort_values("Time").reset_index(drop=True)
                        if not raw.empty else pd.DataFrame()
                    )
                df_mtf = mtf_sorted_cache[rule_tf]

                if not df_mtf.empty:
                    df_mtf, orig_col = self._add_indicators_rs(
                        df_mtf, ind_name, params, getattr(rule, "source", "Close"), asset, rule_tf, data_cache)
                    col_mtf = f"{orig_col}_{rule_tf}_Live"

                    if col_mtf not in df.columns:
                        df_mtf_merge = df_mtf.rename(
                            columns={orig_col: col_mtf}).copy()
                        rule_tf_minutes  = TF_MINUTES.get(rule_tf, 60)
                        chart_tf_minutes = TF_MINUTES.get(tf, 1440)
                        df_sub = df_mtf_merge[["Time", col_mtf]].dropna().copy()

                        if rule_tf_minutes < 1440 and chart_tf_minutes >= 1440:
                            # Intraday rule on daily+ chart: daily bars sit at
                            # 00:00 so a plain +rule_tf shift puts all intraday
                            # bars AFTER their own D bar, causing a 1-day lag.
                            # Fix: merge using "end-of-day" anchor on the chart
                            # side so each D bar sees intraday bars of the SAME
                            # calendar day.
                            df_sub["Time"] = (df_sub["Time"] +
                                              pd.to_timedelta(rule_tf_minutes, unit="m"))
                            df_sorted = df.sort_values("Time").copy()
                            df_sorted["_eod"] = (df_sorted["Time"] +
                                                 pd.to_timedelta(chart_tf_minutes - 1, unit="m"))
                            merged = pd.merge_asof(
                                df_sorted.rename(columns={"Time": "_t"})
                                         .rename(columns={"_eod": "Time"}),
                                df_sub.sort_values("Time"),
                                on="Time", direction="backward")
                            df = (merged.rename(columns={"Time": "_eod", "_t": "Time"})
                                        .drop(columns=["_eod"]))
                        else:
                            df_sub["Time"] = (df_sub["Time"] +
                                              pd.to_timedelta(rule_tf_minutes, unit="m"))
                            df = pd.merge_asof(
                                df.sort_values("Time"), df_sub,
                                on="Time", direction="backward")
                        df[col_mtf] = df[col_mtf].ffill()

                    is_live_rule = rule.live == 1
                    # Live cross-TF: store forming candle value so last chart
                    # bar matches get_sentiment_score's iloc[-1].
                    forming_mtf_val = (
                        float(df_mtf[orig_col].iloc[-1])
                        if is_live_rule and len(df_mtf) >= 1 else None
                    )
                else:
                    col_mtf = f"{ind_name}_{rule_tf}_err"
                    df[col_mtf] = 0
                    is_live_rule    = False
                    forming_mtf_val = None

            if rule_tf == tf:
                is_live_rule = rule.live == 1
                forming_mtf_val = None

            _val_str  = rule.val
            _scope_v  = rule.scope
            _rule_tf_min  = TF_MINUTES.get(rule_tf, 60)
            _chart_tf_min = TF_MINUTES.get(tf, 1440)
            active_rules_data.append({
                "col_stf": col_stf, "col_mtf": col_mtf,
                "target": float(_val_str) if _val_str.strip() else 0.0,
                "op": rule.op, "is_adx": is_adx,
                "logic": rule.logic,
                "live": is_live_rule,
                "forming_mtf_val": forming_mtf_val,
                "same_tf": rule_tf == tf,
                "rule_tf": rule_tf,
                "mtf_only": _scope_v == "MTF",
                "intraday_cross_tf": (rule_tf != tf
                                      and _rule_tf_min < 1440
                                      and _chart_tf_min >= 1440),
                "ind_name": ind_name,
            })

        n                 = len(df)
        dir_arrays_mc     = []  # (stf_met, stf_opp, mtf_met, mtf_opp, logic_op)
        adx_arrays_mc     = []  # (mtf_met, logic_op)
        has_real_adx_rule = False

        for r in active_rules_data:
            if r.get("filtered"):
                false_arr = np.zeros(n, dtype=bool)
                if r["is_adx"]:
                    adx_arrays_mc.append((false_arr, r["logic"]))
                else:
                    zero_w = np.zeros(n, dtype=float)
                    dir_arrays_mc.append((false_arr, false_arr, false_arr, false_arr, r["logic"], r.get("rule_tf", tf), zero_w, zero_w))
                continue

            stf_arr = df[r["col_stf"]].values.astype(float)
            mtf_arr = df[r["col_mtf"]].values.astype(float)
            if n >= 2:
                if not r.get("live", False):
                    # Non-live: last bar uses closed candle (iloc[-2]).
                    stf_arr = stf_arr.copy()
                    stf_arr[-1] = stf_arr[-2]
                    if r.get("same_tf", True):
                        mtf_arr = stf_arr
                    elif r.get("intraday_cross_tf", False):
                        # Intraday rule on daily+ chart: the end-of-day merge
                        # may include today's forming intraday bar → use prev.
                        mtf_arr = mtf_arr.copy()
                        mtf_arr[-1] = mtf_arr[-2]
                    # Standard cross-TF (e.g. W on D): time-shifted merge
                    # already gives the closed cross-TF candle — no fix needed.
                elif r.get("forming_mtf_val") is not None:
                    # Live cross-TF: overwrite last bar with forming value
                    # so the chart matches get_sentiment_score's iloc[-1].
                    mtf_arr = mtf_arr.copy()
                    mtf_arr[-1] = r["forming_mtf_val"]
            target   = r["target"]
            op       = r["op"]
            is_score = r.get("ind_name", "") in _SCORE_INDICATORS

            if is_score:
                # Score-based: use actual value as weighted contribution
                stf_met  = np.where(stf_arr > 0, stf_arr, 0.0)
                stf_opp_ = np.where(stf_arr < 0, -stf_arr, 0.0)
                mtf_met  = np.where(mtf_arr > 0, mtf_arr, 0.0)
                mtf_opp_ = np.where(mtf_arr < 0, -mtf_arr, 0.0)
            else:
                if op == ">":
                    stf_met  = stf_arr > target
                    stf_opp_ = stf_arr < target
                    mtf_met  = mtf_arr > target
                    mtf_opp_ = mtf_arr < target
                elif op == "<":
                    stf_met  = stf_arr < target
                    stf_opp_ = stf_arr > target
                    mtf_met  = mtf_arr < target
                    mtf_opp_ = mtf_arr > target
                else:
                    t        = round(target, 2)
                    stf_met  = np.round(stf_arr, 2) == t
                    stf_opp_ = np.round(stf_arr, 2) != t
                    mtf_met  = np.round(mtf_arr, 2) == t
                    mtf_opp_ = np.round(mtf_arr, 2) != t

            # MTF-only rules contribute nothing to the STF score
            if r.get("mtf_only"):
                stf_met  = np.zeros(n, dtype=float)
                stf_opp_ = np.zeros(n, dtype=float)

            # Weight per candle: abs(score) for score-based, 1 for regular.
            # MTF-only rules have zero STF weight so they don't inflate the
            # denominator after their numerator was already zeroed above.
            if is_score:
                stf_w = (stf_met + stf_opp_).astype(float)
                mtf_w = (mtf_met + mtf_opp_).astype(float)
            else:
                stf_w = np.zeros(n, dtype=float) if r.get("mtf_only") else np.ones(n, dtype=float)
                mtf_w = np.ones(n, dtype=float)

            if r["is_adx"]:
                adx_arrays_mc.append((mtf_met, r["logic"]))
                has_real_adx_rule = True
            else:
                dir_arrays_mc.append((stf_met, stf_opp_, mtf_met, mtf_opp_, r["logic"], r.get("rule_tf", tf), stf_w, mtf_w))

        # Collapse OR pairs into groups — identical to backtest and get_sentiment_score.
        stf_bull_groups, stf_opp_groups = [], []
        mtf_bull_groups, mtf_opp_groups = [], []
        stf_weight_groups, mtf_weight_groups = [], []
        group_tfs = []   # TF name for each collapsed group (used for weighted scoring)
        i = 0
        while i < len(dir_arrays_mc):
            sb, so, mb, mo, lop, rtf, sw, mw = dir_arrays_mc[i]
            if lop == "OR" and i + 1 < len(dir_arrays_mc):
                nsb, nso, nmb, nmo, _, _, nsw, nmw = dir_arrays_mc[i + 1]
                sb = np.maximum(sb.astype(float), nsb.astype(float))
                so = np.maximum(so.astype(float), nso.astype(float))
                mb = np.maximum(mb.astype(float), nmb.astype(float))
                mo = np.maximum(mo.astype(float), nmo.astype(float))
                sw = np.maximum(sw, nsw)
                mw = np.maximum(mw, nmw)
                i += 2
            else:
                i += 1
            stf_bull_groups.append(sb)
            stf_opp_groups.append(so)
            mtf_bull_groups.append(mb)
            mtf_opp_groups.append(mo)
            stf_weight_groups.append(sw)
            mtf_weight_groups.append(mw)
            group_tfs.append(rtf)

        dir_rules_count = len(stf_bull_groups)

        adx_strong = np.ones(n, dtype=bool)
        if has_real_adx_rule:
            i = 0
            while i < len(adx_arrays_mc):
                am, lop = adx_arrays_mc[i]
                if lop == "OR" and i + 1 < len(adx_arrays_mc):
                    nam, _ = adx_arrays_mc[i + 1]
                    am = am | nam
                    i += 2
                else:
                    i += 1
                adx_strong &= am

        if dir_rules_count > 0:
            stf_bull_sum = np.sum(stf_bull_groups,   axis=0).astype(float)
            stf_opp_sum  = np.sum(stf_opp_groups,    axis=0).astype(float)
            mtf_bull_sum = np.sum(mtf_bull_groups,   axis=0).astype(float)
            mtf_opp_sum  = np.sum(mtf_opp_groups,    axis=0).astype(float)
            stf_total    = np.sum(stf_weight_groups, axis=0).astype(float)
            mtf_total    = np.sum(mtf_weight_groups, axis=0).astype(float)

            df["STF_Score"] = np.where(stf_total > 0,
                                       (stf_bull_sum - stf_opp_sum) / stf_total * 100, 0.0)

            # Apply per-TF weights if provided, otherwise use equal weighting.
            # Each TF's score = (bull_groups - opp_groups) / weight_total_for_that_TF,
            # then combined as a weighted average across TFs.
            _tw = getattr(self, "_active_tf_weights", None) if tf_weights is None else tf_weights
            if _tw and group_tfs:
                from collections import defaultdict
                _tf_bull: dict  = defaultdict(list)
                _tf_opp:  dict  = defaultdict(list)
                _tf_w:    dict  = defaultdict(list)
                for _gt, _mb, _mo, _mw in zip(group_tfs, mtf_bull_groups, mtf_opp_groups, mtf_weight_groups):
                    _tf_bull[_gt].append(_mb.astype(float))
                    _tf_opp[_gt].append(_mo.astype(float))
                    _tf_w[_gt].append(_mw.astype(float))
                _tw_total = sum(_tw.get(t, 0.0) for t in _tf_bull)
                if _tw_total <= 0:
                    df["MTF_Score"] = np.where(mtf_total > 0,
                                               (mtf_bull_sum - mtf_opp_sum) / mtf_total * 100, 0.0)
                else:
                    _wtd = np.zeros(n, dtype=float)
                    for _gt in _tf_bull:
                        _w_norm  = _tw.get(_gt, 0.0) / _tw_total
                        _t_total = np.sum(_tf_w[_gt], axis=0).astype(float)
                        _tf_avg  = np.where(_t_total > 0,
                                            (np.sum(_tf_bull[_gt], axis=0) - np.sum(_tf_opp[_gt], axis=0)) / _t_total,
                                            0.0)
                        _wtd    += _w_norm * _tf_avg
                    df["MTF_Score"] = _wtd * 100
            else:
                df["MTF_Score"] = np.where(mtf_total > 0,
                                           (mtf_bull_sum - mtf_opp_sum) / mtf_total * 100, 0.0)
        df["ADX_State"] = adx_strong.astype(int)

        # ── Gate_Pass: vectorised evaluation, split by direction ─────────────
        bull_gate_arrays = []  # (g_met_array, logic_op)
        bear_gate_arrays = []  # (g_met_array, logic_op)

        _gate_src = gate_rules_snap if gate_rules_snap is not None else self._snapshot_gate_rules()
        for _r in _gate_src:
            if _r.active != 1:
                continue
            if _r.gate_tf != tf:
                continue
            dir_val  = _r.direction
            logic_op = _r.logic
            ind_name = _r.ind
            rule_tf  = _r.tf
            params   = _r.params
            target   = float(_r.val)
            op       = _r.op

            if rule_tf == tf:
                df, col_g = self._add_indicators_rs(df, ind_name, params, getattr(_r, "source", "Close"), asset, tf, data_cache)
                gate_arr  = df[col_g].values.astype(float)
                # Gate rules always use the closed candle — fix the last bar.
                if n >= 2:
                    gate_arr = gate_arr.copy()
                    gate_arr[-1] = gate_arr[-2]
            else:
                if rule_tf not in mtf_sorted_cache:
                    raw = self._fetch_cached(
                        data_cache, asset, rule_tf,
                        limit=max(fetch_limit, WARMUP_CANDLES))
                    mtf_sorted_cache[rule_tf] = (
                        raw.copy().sort_values("Time").reset_index(drop=True)
                        if not raw.empty else pd.DataFrame())
                df_g = mtf_sorted_cache[rule_tf]
                if df_g.empty:
                    empty = np.zeros(n, dtype=bool)
                    if dir_val in ("BULL", "BOTH"):
                        bull_gate_arrays.append((empty, logic_op))
                    if dir_val in ("BEAR", "BOTH"):
                        bear_gate_arrays.append((empty, logic_op))
                    continue
                df_g, orig_col = self._add_indicators_rs(df_g.copy(), ind_name, params, getattr(_r, "source", "Close"), asset, rule_tf, data_cache)
                col_g_m = f"{orig_col}_{rule_tf}_gate"
                if col_g_m not in df.columns:
                    df_g_merge = df_g.rename(columns={orig_col: col_g_m}).copy()
                    rule_tf_min = TF_MINUTES.get(rule_tf, 60)
                    df_g_merge["Time"] = (df_g_merge["Time"] +
                                          pd.to_timedelta(rule_tf_min, unit="m"))
                    df_sub = df_g_merge[["Time", col_g_m]].dropna()
                    df = pd.merge_asof(df.sort_values("Time"), df_sub,
                                       on="Time", direction="backward")
                    df[col_g_m] = df[col_g_m].ffill()
                gate_arr = df[col_g_m].values.astype(float)

            if op == ">":
                g_met = gate_arr > target
            elif op == "<":
                g_met = gate_arr < target
            else:
                g_met = np.round(gate_arr, 2) == round(target, 2)

            if dir_val in ("BULL", "BOTH"):
                bull_gate_arrays.append((g_met, logic_op))
            if dir_val in ("BEAR", "BOTH"):
                bear_gate_arrays.append((g_met, logic_op))

        def _collapse(arrays):
            result = np.ones(n, dtype=bool)
            i = 0
            while i < len(arrays):
                gm, lop = arrays[i]
                if lop == "OR" and i + 1 < len(arrays):
                    ngm, _ = arrays[i + 1]
                    gm = gm | ngm
                    i += 2
                else:
                    i += 1
                result &= gm
            return result

        gate_bull_arr = _collapse(bull_gate_arrays)
        gate_bear_arr = _collapse(bear_gate_arrays)
        df["Gate_Pass_Bull"] = gate_bull_arr.astype(int)
        df["Gate_Pass_Bear"] = gate_bear_arr.astype(int)
        df["Gate_Pass"]      = (gate_bull_arr & gate_bear_arr).astype(int)

        return df.tail(limit).reset_index(drop=True)

    # ─────────────────────────────────────────────────────────────────────────
    # Strategy Backtest
    # ─────────────────────────────────────────────────────────────────────────

    def fetch_live_trades(self):
        """Fetch closed P&L history from Bybit and populate the Live Trades tab."""
        try:
            symbol = self.lt_symbol_entry.get().strip().upper() or None
            limit  = max(1, int(self.lt_limit_entry.get()))
        except Exception:
            symbol, limit = None, 200

        self.update_status(f"Live Trades: fetching{'  ' + symbol if symbol else ' all assets'}…")

        def _worker():
            df = self.bridge.get_closed_pnl(symbol=symbol, limit=limit)
            self.after(0, _done, df)

        def _done(df):
            if df is None or df.empty:
                self.lt_summary_lbl.configure(
                    text="Δεν βρέθηκαν trades — έλεγξε API keys ή σύμβολο.",
                    text_color="#dc3545")
                self._lt_populate(None)
                return

            closed   = len(df)
            wins     = int((df["net_pnl"] > 0).sum())
            losses   = int((df["net_pnl"] < 0).sum())
            win_rate = round(wins / closed * 100, 1) if closed else 0.0
            total_net   = round(df["net_pnl"].sum(), 2)
            total_fees  = round(df["fees_est"].sum(), 2)
            total_gross = round(df["gross_pnl"].sum(), 2)
            net_color   = "#28a745" if total_net >= 0 else "#dc3545"

            summary = (
                f"Trades: {closed}  |  Win Rate: {win_rate}%  ({wins}W / {losses}L)  |  "
                f"Gross P&L: {total_gross:+.2f} USDT  |  "
                f"Fees: {total_fees:+.2f} USDT  |  "
                f"Net P&L: {total_net:+.2f} USDT"
            )
            self._lt_last_df = df
            self.lt_summary_lbl.configure(text=summary, text_color=net_color)
            self._lt_populate(df)
            self.update_status(f"Live Trades: {closed} trades loaded — Net {total_net:+.2f} USDT")

        threading.Thread(target=_worker, daemon=True).start()

    def refresh_live_positions(self):
        """Fetch open Bybit positions and update the Live Trades → Open Positions section."""
        from datetime import datetime as _dt
        symbol = None
        try:
            symbol = self.lt_symbol_entry.get().strip().upper() or None
        except Exception:
            pass

        # Read taker fee from Strategy BT field (main thread) — default 0.055%
        try:
            taker_fee = float(self.sbt_taker_fee_entry.get())
            if taker_fee <= 0:
                taker_fee = 0.055
        except Exception:
            taker_fee = 0.055

        def _worker():
            import pandas as _pd

            paper_client = getattr(self, "_trade_client", None)
            is_paper     = getattr(self, "_paper_mode", False) and paper_client is not None

            if is_paper:
                result    = run_sync(paper_client.get_positions(symbol=symbol))
                positions = result.positions if result.success else []
                if not positions:
                    df = _pd.DataFrame()
                else:
                    rows = []
                    for p in positions:
                        qty       = p.size
                        entry     = p.avg_price
                        lev       = max(float(p.leverage), 1.0)
                        upnl      = p.unrealised_pnl
                        size_usdt = round(qty * entry, 2)
                        margin    = round(size_usdt / lev, 2)
                        # Derive mark from upnl: Buy→mark=entry+upnl/qty, Sell→entry-upnl/qty
                        mark = (entry + upnl / qty) if p.side == "Buy" else (entry - upnl / qty)
                        margin_safe = margin if margin != 0 else float("nan")
                        rows.append({
                            "symbol":         p.symbol,
                            "direction":      "LONG" if p.side == "Buy" else "SHORT",
                            "leverage":       int(lev),
                            "size_usdt":      size_usdt,
                            "margin":         margin,
                            "entry_price":    entry,
                            "mark_price":     round(mark, 4),
                            "unrealized_pnl": round(upnl, 4),
                            "pnl_pct":        round(upnl / margin_safe * 100, 3) if margin != 0 else 0.0,
                            "tp_price":       p.tp_price or 0.0,
                            "sl_price":       p.sl_price or 0.0,
                            "liq_price":      p.liq_price,
                        })
                    df = _pd.DataFrame(rows)
            else:
                df = self.bridge.get_open_positions(symbol=symbol)

            if df is not None and not df.empty:
                # Round-trip fee = 2 × taker_fee% × notional (entry + exit)
                fee_usdt = 2.0 * (taker_fee / 100.0) * df["size_usdt"]
                df["net_if_closed"]     = (df["unrealized_pnl"] - fee_usdt).round(4)
                margin_safe             = df["margin"].replace(0, float("nan"))
                df["net_if_closed_pct"] = (df["net_if_closed"] / margin_safe * 100).round(3)

            self.after(0, _done, df)

        def _done(df):
            self._lt_populate_positions(df)
            now = _dt.now().strftime("%H:%M:%S")
            try:
                self.lt_pos_updated_lbl.configure(
                    text=f"Ανανεώθηκε: {now}  (fee est. {taker_fee:.3f}%)")
            except Exception:
                pass

            if df is not None and not df.empty:
                total_gross  = round(float(df["unrealized_pnl"].sum()), 2)
                total_net    = round(float(df["net_if_closed"].sum()), 2)
                total_margin = round(float(df["margin"].sum()), 2)
                n            = len(df)
                col = "#28a745" if total_net >= 0 else "#dc3545"
                try:
                    self.lt_pos_summary_lbl.configure(
                        text=(f"Ανοιχτές: {n}  |  "
                              f"Gross PnL: {total_gross:+.2f} USDT  |  "
                              f"Net (αν κλείσουν τώρα): {total_net:+.2f} USDT  |  "
                              f"Margin at risk: {total_margin:.2f} USDT"),
                        text_color=col)
                except Exception:
                    pass
            else:
                try:
                    self.lt_pos_summary_lbl.configure(
                        text="Καμία ανοιχτή θέση.", text_color="#888888")
                except Exception:
                    pass

        threading.Thread(target=_worker, daemon=True).start()

    def export_live_trades_csv(self):
        """Export the currently loaded live trades to a CSV file."""
        import tkinter.filedialog as fd
        import pandas as pd

        df = getattr(self, "_lt_last_df", None)
        if df is None or df.empty:
            self.update_status("Live Trades: τίποτα να εξαχθεί — κάνε Refresh πρώτα.")
            return

        path = fd.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            initialfile="live_trades.csv",
            title="Αποθήκευση Live Trades")
        if not path:
            return

        df.to_csv(path, index=False, encoding="utf-8-sig")
        self.update_status(f"Live Trades: εξήχθησαν {len(df)} trades → {path}")

    def fetch_bybit_fee_rate(self):
        """Fetch the actual taker fee rate from Bybit and fill the Taker Fee field."""
        assets = self.get_asset_list()
        symbol = assets[0] if assets else "BTCUSDT"
        self.update_status(f"Fetching fee rate for {symbol}…")

        def _worker():
            rates = self.bridge.get_fee_rates(symbol)
            self.after(0, _done, rates)

        def _done(rates: dict):
            taker = rates.get("taker", 0.0)
            maker = rates.get("maker", 0.0)
            if taker > 0:
                self.sbt_taker_fee_entry.delete(0, "end")
                self.sbt_taker_fee_entry.insert(0, str(taker))
                self.update_status(
                    f"Bybit fee rates — Taker: {taker}%  Maker: {maker}%")
            else:
                self.update_status("Could not fetch fee rate — check API keys.")

        threading.Thread(target=_worker, daemon=True).start()

    def fetch_bybit_balance(self):
        """Fetch live USDT balance from Bybit and fill the Capital field."""
        self.update_status("Fetching Bybit wallet balance…")

        def _worker():
            balance = self.bridge.get_usdt_balance()
            self.after(0, _done, balance)

        def _done(balance: float):
            if balance > 0:
                self.sbt_capital_entry.delete(0, "end")
                self.sbt_capital_entry.insert(0, f"{balance:.2f}")
                self.update_status(f"Bybit balance: {balance:.2f} USDT")
            else:
                self.update_status("Could not fetch balance — check API keys.")

        threading.Thread(target=_worker, daemon=True).start()

    def run_strategy_backtest_threaded(self):
        """Start a strategy backtest in a background thread."""
        try:
            # Asset and date come from the sidebar (same as live trading)
            _all = self.get_asset_list()
            _sv  = getattr(self, "sbt_asset_var", None)
            asset      = (_sv.get() if _sv and _sv.get() in _all else None) or (_all[0] if _all else "")
            start_date = self.get_selected_date().strip() or None
            tf         = self.sbt_tf_var.get()
            sl         = float(self.exec_sl_entry.get())
            direction  = self.sbt_dir_var.get()
            _exit_mode = getattr(self, "exec_exit_mode_var", None)
            _exit_val  = _exit_mode.get() if _exit_mode else "TP / SL"
            reverse    = (_exit_val == "Reverse on Signal")
            # In Reverse-on-Signal mode TP is disabled in the UI; force to a value
            # that will never be reached so only SL and signal-reversal can exit.
            tp = 999.0 if reverse else float(self.exec_tp_entry.get())
            try:
                limit = int(self.sbt_limit_entry.get())
            except ValueError:
                limit = 2000
            try:
                taker_fee = float(self.sbt_taker_fee_entry.get())
            except Exception:
                taker_fee = 0.0
            try:
                leverage = max(1.0, float(self.exec_leverage_entry.get()))
            except Exception:
                leverage = 1.0
            try:
                capital_usdt = max(0.0, float(self.sbt_capital_entry.get()))
            except Exception:
                capital_usdt = 0.0
            include_funding = self.sbt_funding_var.get() == 1
            compound = getattr(self, "sbt_compound_var", None)
            compound = compound.get() == 1 if compound else False
            try:
                if _exit_val == "Partial TP":
                    partial_tp_frac    = max(0.0, min(1.0, float(self.exec_partial_trigger.get()) / 100.0))
                    partial_close_frac = max(0.0, min(1.0, float(self.exec_partial_close.get())   / 100.0))
                else:
                    partial_tp_frac = partial_close_frac = 0.0
            except Exception:
                partial_tp_frac = partial_close_frac = 0.0
            # Update the info label so user sees what's being used
            try:
                self.sbt_info_lbl.configure(
                    text=f"{asset}  from {start_date[:10] if start_date else 'latest'}")
            except Exception:
                pass
        except Exception as e:
            self.update_status(f"Strategy BT: bad input — {e}")
            return

        if not asset:
            self.update_status("Strategy BT: enter an asset symbol.")
            return

        self._sbt_capital_usdt = capital_usdt
        self._sbt_compound     = compound
        self._sbt_reverse      = reverse
        sbt_tf_weights = None  # TF weight optimizer removed
        self.sbt_run_btn.configure(state="disabled", text="⏳ Running…")
        cost_label = (f"  Fee:{taker_fee}% Lev:{leverage}x"
                      f"{' +Funding' if include_funding else ''}"
                      if taker_fee > 0 else "")
        self.update_status(f"Strategy BT: fetching {asset} [{tf}]{cost_label}…")

        # Snapshot all Tkinter widget values on the main thread NOW so the
        # daemon thread never touches widget vars (Tcl/Tk is not thread-safe).
        try:
            threshold_snap = int(self.threshold_tf1_entry.get())
        except Exception:
            threshold_snap = 50
        entry_mode_snap = self.entry_mode_menu.get()
        tf1_snap = self.chart_tf1_menu.get()
        tf2_snap = self.chart_tf2_menu.get()
        rules_snap = self._snapshot_rules()

        def _worker():
            try:
                from strategy_backtest import run_backtest, run_backtest_aligned
                threshold  = threshold_snap
                trigger    = threshold
                entry_mode = entry_mode_snap

                cache = {}

                # Fetch funding history once for the full period if requested
                funding_df = None
                if taker_fee > 0 and include_funding:
                    try:
                        funding_df = self.bridge.get_funding_history(asset)
                        logger.info("Funding history: %d records for %s",
                                    len(funding_df), asset)
                    except Exception as fe:
                        logger.warning("Funding fetch failed: %s", fe)

                if tf == "Aligned":
                    tf1 = tf1_snap
                    tf2 = tf2_snap
                    _rules_tf1, _ = _scope_filter(rules_snap, "TF1")
                    _rules_tf2, _ = _scope_filter(rules_snap, "TF2")
                    df1 = self._build_mtf_sentiment_df(asset, tf1, limit, cache, _rules_tf1, tf_weights=sbt_tf_weights)
                    df2 = self._build_mtf_sentiment_df(asset, tf2, limit, cache, _rules_tf2, tf_weights=sbt_tf_weights)
                    if df1.empty or df2.empty:
                        self.after(0, self._sbt_done, {"error": "No data returned for aligned TFs."})
                        return
                    if start_date:
                        dt = pd.to_datetime(start_date, errors="coerce")
                        if pd.notna(dt):
                            df1 = df1[df1["Time"] >= dt]
                            df2 = df2[df2["Time"] >= dt]
                    result = run_backtest_aligned(
                        df1, df2, tp_pct=tp, sl_pct=sl,
                        threshold=threshold, trigger=trigger,
                        entry_mode=entry_mode, direction_filter=direction,
                        taker_fee_pct=taker_fee, leverage=leverage,
                        funding_df=funding_df,
                        partial_tp_frac=partial_tp_frac,
                        partial_close_frac=partial_close_frac,
                        compound=compound, reverse=reverse)
                else:
                    df_scored = self._build_mtf_sentiment_df(asset, tf, limit, cache, rules_snap, tf_weights=sbt_tf_weights)
                    if df_scored.empty:
                        self.after(0, self._sbt_done, {"error": "No data returned."})
                        return
                    if start_date:
                        dt = pd.to_datetime(start_date, errors="coerce")
                        if pd.notna(dt):
                            df_scored = df_scored[df_scored["Time"] >= dt]
                    result = run_backtest(
                        df_scored, tp_pct=tp, sl_pct=sl,
                        threshold=threshold, trigger=trigger,
                        entry_mode=entry_mode, direction_filter=direction,
                        taker_fee_pct=taker_fee, leverage=leverage,
                        funding_df=funding_df,
                        partial_tp_frac=partial_tp_frac,
                        partial_close_frac=partial_close_frac,
                        compound=compound, reverse=reverse)

                self.after(0, self._sbt_done, result)
            except Exception as exc:
                logger.exception("Strategy BT error")
                self.after(0, self._sbt_done, {"error": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()


    def run_sbt_optimize_threaded(self):
        """Grid-search best TP/SL in a background thread."""
        try:
            # Asset and date come from the sidebar
            _all = self.get_asset_list()
            _sv  = getattr(self, "sbt_asset_var", None)
            asset      = (_sv.get() if _sv and _sv.get() in _all else None) or (_all[0] if _all else "")
            start_date = self.get_selected_date().strip() or None
            tf         = self.sbt_tf_var.get()
            metric     = self.opt_metric_var.get()
            try:
                limit = int(self.sbt_limit_entry.get())
            except ValueError:
                limit = 2000
            try:
                self.sbt_info_lbl.configure(
                    text=f"{asset}  from {start_date[:10] if start_date else 'latest'}")
            except Exception:
                pass

            def _frange(mn, mx, st):
                vals, v = [], float(mn)
                while v <= float(mx) + 1e-9:
                    vals.append(round(v, 3))
                    v += float(st)
                return vals

            tp_vals = _frange(self.opt_tp_min.get(), self.opt_tp_max.get(),
                              self.opt_tp_step.get())
            sl_vals = _frange(self.opt_sl_min.get(), self.opt_sl_max.get(),
                              self.opt_sl_step.get())
        except Exception as e:
            self.update_status(f"Optimize: bad input — {e}")
            return

        if not asset or not tp_vals or not sl_vals:
            self.update_status("Optimize: check asset and range inputs.")
            return

        total_combos = len(tp_vals) * len(sl_vals) * 3
        self.opt_run_btn.configure(state="disabled", text="⏳ Optimizing…")
        self.opt_progress_lbl.configure(
            text=f"0 / {total_combos} combinations…")
        self.update_status(
            f"Optimize: testing {total_combos} TP/SL combinations on {asset} [{tf}]…")

        try:
            threshold_snap = int(self.threshold_tf1_entry.get())
        except Exception:
            threshold_snap = 50
        entry_mode_snap = self.entry_mode_menu.get()
        tf1_snap   = self.chart_tf1_menu.get()
        tf2_snap   = self.chart_tf2_menu.get()
        rules_snap = self._snapshot_rules()
        _exit_mode_v = getattr(self, "exec_exit_mode_var", None)
        opt_reverse  = (_exit_mode_v.get() == "Reverse on Signal") if _exit_mode_v else False

        def _progress(done, total):
            self.after(0, self.opt_progress_lbl.configure,
                       {"text": f"{done} / {total} done…"})

        def _worker():
            try:
                from strategy_backtest import optimize_tp_sl, optimize_tp_sl_aligned
                threshold  = threshold_snap
                entry_mode = entry_mode_snap

                cache = {}

                if tf == "Aligned":
                    tf1 = tf1_snap
                    tf2 = tf2_snap
                    _rules_tf1, _ = _scope_filter(rules_snap, "TF1")
                    _rules_tf2, _ = _scope_filter(rules_snap, "TF2")
                    df1 = self._build_mtf_sentiment_df(asset, tf1, limit, cache, _rules_tf1)
                    df2 = self._build_mtf_sentiment_df(asset, tf2, limit, cache, _rules_tf2)
                    if df1.empty or df2.empty:
                        self.after(0, self._sbt_optimize_done,
                                   {"error": "No data returned for aligned TFs."})
                        return
                    if start_date:
                        dt = pd.to_datetime(start_date, errors="coerce")
                        if pd.notna(dt):
                            df1 = df1[df1["Time"] >= dt]
                            df2 = df2[df2["Time"] >= dt]
                    result = optimize_tp_sl_aligned(
                        df1, df2, tp_values=tp_vals, sl_values=sl_vals,
                        threshold=threshold, trigger=threshold,
                        entry_mode=entry_mode, metric=metric,
                        progress_cb=_progress, reverse=opt_reverse)
                else:
                    df_scored = self._build_mtf_sentiment_df(asset, tf, limit, cache, rules_snap)
                    if df_scored.empty:
                        self.after(0, self._sbt_optimize_done,
                                   {"error": "No data returned."})
                        return
                    if start_date:
                        dt = pd.to_datetime(start_date, errors="coerce")
                        if pd.notna(dt):
                            df_scored = df_scored[df_scored["Time"] >= dt]
                    result = optimize_tp_sl(
                        df_scored, tp_values=tp_vals, sl_values=sl_vals,
                        threshold=threshold, trigger=threshold,
                        entry_mode=entry_mode, metric=metric,
                        progress_cb=_progress, reverse=opt_reverse)

                self.after(0, self._sbt_optimize_done, result)
            except Exception as exc:
                logger.exception("Optimize error")
                self.after(0, self._sbt_optimize_done, {"error": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()


    def _sbt_optimize_done(self, result: dict):
        self.opt_run_btn.configure(state="normal", text="🔍 Find Best TP/SL")
        self.opt_progress_lbl.configure(text="")

        if "error" in result:
            self.opt_results_lbl.configure(
                text=f"❌ {result['error']}", text_color="#dc3545")
            return

        try:
            max_dd_limit = float(self.opt_max_dd_entry.get())
        except Exception:
            max_dd_limit = 0.0

        all_results = result.get("all_results", [])
        metric      = result.get("metric", "")

        # Apply Max DD filter: re-find best per direction among passing combos
        if max_dd_limit > 0 and all_results:
            filtered: dict = {"BULL": None, "BEAR": None, "BOTH": None}
            for r in all_results:
                if r["stats"].get("max_drawdown", 999) > max_dd_limit:
                    continue
                d = r["direction"]
                if filtered[d] is None or r["score"] > filtered[d]["score"]:
                    filtered[d] = r
            best = filtered
            dd_header = f"  ⚠️ Max DD filter: {max_dd_limit:.1f}%\n"
        else:
            best      = result.get("best", {})
            dd_header = ""

        lines = [f"Metric: {metric}   (min 5 closed trades required per combination)\n"
                 + dd_header]

        for direction, label in [("BULL", "BULL"), ("BEAR", "BEAR"), ("BOTH", "COMBINED")]:
            b = best.get(direction)
            if not b:
                no_data = ("no combination within DD limit" if max_dd_limit > 0
                           else "not enough data")
                lines.append(f"  {label}: {no_data}")
                continue
            s  = b["stats"]
            pf = s["profit_factor"]
            pf_s = f"{pf:.2f}" if pf != float("inf") else "∞"
            ev = s['win_rate'] / 100 * s['avg_win_pct'] - \
                 (1 - s['win_rate'] / 100) * s['avg_loss_pct']
            lines.append(
                f"  {label}:  TP={b['tp']:.1f}%  SL={b['sl']:.1f}%  →  "
                f"Trades={s['closed_trades']}  WinRate={s['win_rate']}%  "
                f"PF={pf_s}  Net={s['net_pnl_pct']:+.2f}%  "
                f"MaxDD={s['max_drawdown']:.2f}%  EV={ev:+.3f}%/trade")

        self.opt_results_lbl.configure(
            text="\n".join(lines),
            text_color="#ffcc80" if max_dd_limit > 0 else "#a5d6a7")

        # Auto-fill BT tab TP/SL based on selected direction
        selected_dir = self.sbt_dir_var.get()
        b_sel = best.get(selected_dir)
        if b_sel:
            self.exec_tp_entry.delete(0, "end")
            self.exec_tp_entry.insert(0, f"{b_sel['tp']:.1f}")
            self.exec_sl_entry.delete(0, "end")
            self.exec_sl_entry.insert(0, f"{b_sel['sl']:.1f}")

        # Auto-fill sidebar TP/SL with COMBINED best
        b_both = best.get("BOTH")
        if b_both:
            try:
                self.tp_entry.delete(0, "end")
                self.tp_entry.insert(0, f"{b_both['tp']:.1f}")
                self.sl_entry.delete(0, "end")
                self.sl_entry.insert(0, f"{b_both['sl']:.1f}")
            except Exception:
                pass

        self.update_status("Optimize complete — best TP/SL found for Bull / Bear / Combined.")

    def _sbt_done(self, result: dict):
        """Called on the main thread when the backtest completes."""
        self.sbt_run_btn.configure(state="normal", text="▶ Run Backtest")

        if "error" in result:
            self.sbt_stats_lbl.configure(
                text=f"❌ {result['error']}", text_color="#dc3545")
            return

        stats  = result.get("stats", {})
        trades = result.get("trades", [])

        if not stats:
            self.sbt_stats_lbl.configure(
                text="No trades found.", text_color="#888888")
            return

        pnl = stats["net_pnl_pct"]
        if stats.get("compound_mode"):
            cpnl = stats.get("compound_return_pct", pnl)
            self.sbt_stats_lbl.configure(
                text=f"✅ {stats['closed_trades']} trades  |  Win Rate {stats['win_rate']}%  |  Compound Return {cpnl:+.2f}%  — δες λεπτομέρειες στο παράθυρο",
                text_color="#28a745" if cpnl >= 0 else "#dc3545")
            self.update_status(
                f"Strategy BT complete — {stats['closed_trades']} trades, "
                f"win rate {stats['win_rate']}%, compound return {cpnl:+.2f}%")
        else:
            self.sbt_stats_lbl.configure(
                text=f"✅ {stats['closed_trades']} trades  |  Win Rate {stats['win_rate']}%  |  Net P&L {pnl:+.2f}%  — δες λεπτομέρειες στο παράθυρο",
                text_color="#28a745" if pnl >= 0 else "#dc3545")
            self.update_status(
                f"Strategy BT complete — {stats['closed_trades']} trades, "
                f"win rate {stats['win_rate']}%, net P&L {pnl:+.2f}%")

        self._open_sbt_results_window(stats, trades)

    def _open_sbt_results_window(self, stats: dict, trades: list):
        """Open a standalone popup with full backtest results."""
        import customtkinter as ctk
        import tkinter.filedialog as fd
        import csv

        capital_usdt  = getattr(self, "_sbt_capital_usdt", 0.0)
        compound_mode = stats.get("compound_mode", False)

        try:
            max_dd_limit = float(self.opt_max_dd_entry.get())
        except Exception:
            max_dd_limit = 0.0

        dd_exceeded = max_dd_limit > 0 and stats["max_drawdown"] > max_dd_limit

        def _usdt(pct: float) -> str:
            if capital_usdt > 0 and not compound_mode:
                return f"  ({pct / 100 * capital_usdt:+.2f} USDT)"
            return ""

        win = ctk.CTkToplevel(self)
        win.title("📊 Αποτελέσματα Strategy Backtest")
        win.geometry("860x680")
        win.resizable(True, True)
        win.lift()
        win.focus_force()

        pf   = stats["profit_factor"]
        pf_s = f"{pf:.2f}" if pf != float("inf") else "∞"
        pnl  = stats["net_pnl_pct"]

        stats_frame = ctk.CTkFrame(win, fg_color="#1a1a1a", corner_radius=10)
        stats_frame.pack(fill="x", padx=16, pady=(14, 6))

        def _section(parent, title):
            ctk.CTkLabel(parent, text=title,
                         font=("Arial", 11, "bold"),
                         text_color="#888888").pack(
                anchor="w", padx=14, pady=(10, 2))
            sep = ctk.CTkFrame(parent, height=1, fg_color="#333333")
            sep.pack(fill="x", padx=14, pady=(0, 6))

        def _row(parent, label, value, val_color="#ffffff"):
            row = ctk.CTkFrame(parent, fg_color="transparent")
            row.pack(fill="x", padx=14, pady=2)
            ctk.CTkLabel(row, text=label, width=220,
                         font=("Arial", 12), text_color="#aaaaaa",
                         anchor="w").pack(side="left")
            ctk.CTkLabel(row, text=value,
                         font=("Arial", 12, "bold"), text_color=val_color,
                         anchor="w").pack(side="left")

        pnl_col      = "#28a745" if pnl >= 0 else "#dc3545"
        dd_col       = "#dc3545" if dd_exceeded else "#ffaa00"
        reverse_mode = getattr(self, "_sbt_reverse", False)

        _section(stats_frame, "  Γενικά")
        if reverse_mode:
            _row(stats_frame, "Λειτουργία:", "Reverse on Signal  (REV)", "#26c6da")
        _row(stats_frame, "Κλειστά Trades:",
             f"{stats['closed_trades']}  ({stats['wins']}W / {stats['losses']}L)")
        _row(stats_frame, "Win Rate:", f"{stats['win_rate']}%",
             "#28a745" if stats["win_rate"] >= 50 else "#dc3545")
        _row(stats_frame, "Profit Factor:", pf_s,
             "#28a745" if pf >= 1 else "#dc3545")
        _row(stats_frame, "Net P&L (απλό άθροισμα):" if compound_mode else "Net P&L:",
             f"{pnl:+.2f}%{_usdt(pnl)}", pnl_col)
        if compound_mode:
            cpnl = stats.get("compound_return_pct", pnl)
            cpnl_col = "#28a745" if cpnl >= 0 else "#dc3545"
            _row(stats_frame, "Compound Return:", f"{cpnl:+.2f}%", cpnl_col)
            if capital_usdt > 0:
                final_cap = capital_usdt * stats.get("final_capital_pct", 100.0) / 100
                gain_usdt = final_cap - capital_usdt
                _row(stats_frame, "Τελικό Κεφάλαιο:",
                     f"{final_cap:,.2f} USDT  ({gain_usdt:+.2f} USDT)",
                     "#28a745" if gain_usdt >= 0 else "#dc3545")
        _row(stats_frame, "Max Drawdown:",
             f"-{stats['max_drawdown']:.2f}%{_usdt(-stats['max_drawdown'])}"
             + ("  ⚠️ υπερβαίνει όριο" if dd_exceeded else ""), dd_col)
        _row(stats_frame, "Avg Win:",
             f"+{stats['avg_win_pct']:.2f}%{_usdt(stats['avg_win_pct'])}", "#28a745")
        _row(stats_frame, "Avg Loss:",
             f"-{stats['avg_loss_pct']:.2f}%{_usdt(-stats['avg_loss_pct'])}", "#dc3545")

        if stats.get("costs_enabled"):
            total_fees    = stats.get("total_fees_pct", 0.0)
            total_funding = stats.get("total_funding_pct", 0.0)
            net_drag      = total_fees + total_funding
            _section(stats_frame, "  Κόστη")
            _row(stats_frame, "Fees (σύνολο):",
                 f"-{total_fees:.3f}%{_usdt(-total_fees)}", "#cc8844")
            _row(stats_frame, "Funding (σύνολο):",
                 f"{total_funding:+.3f}%{_usdt(-total_funding)}",
                 "#28a745" if total_funding < 0 else "#cc8844")
            _row(stats_frame, "Συνολικό drag:",
                 f"-{net_drag:.3f}%{_usdt(-net_drag)}", "#dc3545")

        ctk.CTkLabel(win, text="Αναλυτικά Trades",
                     font=("Arial", 12, "bold"),
                     text_color="#888888").pack(anchor="w", padx=16, pady=(8, 0))

        hdr = ctk.CTkFrame(win, fg_color="#111111", corner_radius=0)
        hdr.pack(fill="x", padx=16, pady=(4, 0))
        _net_col_w = 100 if compound_mode and capital_usdt > 0 else 80
        _hdr_cols = [
            (0,  30, "#"),
            (1, 130, "Entry"),
            (2, 130, "Exit"),
            (3,  60, "Dir"),
            (4,  90, "Entry px"),
            (5,  90, "Exit px"),
            (6,  80, "Gross %"),
            (7,  _net_col_w, "Net %"),
            (8,  70, "Result"),
        ]
        if compound_mode:
            _hdr_cols.append((9, 90, "Capital %"))
        for col, cw, lbl in _hdr_cols:
            ctk.CTkLabel(hdr, text=lbl, width=cw,
                         font=("Arial", 10, "bold"),
                         text_color="#666666").grid(
                row=0, column=col, padx=4, pady=4, sticky="w")

        scroll = ctk.CTkScrollableFrame(win, fg_color="#1a1a1a")
        scroll.pack(fill="both", expand=True, padx=16, pady=(0, 4))

        BATCH = 40
        op_id = object()
        self._sbt_win_op = op_id

        def _add_batch(start: int):
            if getattr(self, "_sbt_win_op", None) is not op_id:
                return
            end = min(start + BATCH, len(trades))
            for i in range(start, end):
                t      = trades[i]
                bg     = "#1e1e1e" if i % 2 == 0 else "#232323"
                row    = ctk.CTkFrame(scroll, fg_color=bg, corner_radius=3)
                row.pack(fill="x", pady=1)

                res      = t["result"]
                _rev_win = res == "REV" and t["net_pnl_pct"] > 0
                _rev_los = res == "REV" and t["net_pnl_pct"] <= 0
                r_col  = ("#28a745" if res == "TP"    else
                          "#ff9800" if res == "P+TP"  else
                          "#ff7043" if res == "P+SL"  else
                          "#dc3545" if res == "SL"    else
                          "#26c6da" if _rev_win       else
                          "#ff7043" if _rev_los       else "#888888")
                d_col  = "#26a69a" if t["direction"] == "BULL" else "#ef5350"
                gross  = t.get("gross_pnl_pct", t["pnl_pct"])
                net    = t["net_pnl_pct"]
                n_col  = "#28a745" if net > 0 else "#dc3545" if net < 0 else "#888888"

                if compound_mode and "capital_before" in t and capital_usdt > 0:
                    usdt_gain = (t.get("capital_after", 100) - t["capital_before"]) / 100 * capital_usdt
                    net_text  = f"{net:+.2f}%  ({usdt_gain:+.0f}U)"
                else:
                    net_text  = f"{net:+.2f}%{_usdt(net)}"
                _row_cols = [
                    (0,  30,  str(i + 1),                                 "#555555"),
                    (1, 130,  t["entry_time"].strftime("%Y-%m-%d %H:%M"), "#cccccc"),
                    (2, 130,  t["exit_time"].strftime("%Y-%m-%d %H:%M"),  "#cccccc"),
                    (3,  60,  t["direction"],                              d_col),
                    (4,  90,  f"{t['entry_price']:,.4f}",                 "#aaaaaa"),
                    (5,  90,  f"{t['exit_price']:,.4f}",                  "#aaaaaa"),
                    (6,  80,  f"{gross:+.2f}%",
                              "#28a745" if gross > 0 else "#dc3545"),
                    (7, 100,  net_text,                                   n_col),
                    (8,  70,  res,                                        r_col),
                ]
                if compound_mode and "capital_after" in t:
                    cap = t["capital_after"]
                    cap_ret = cap - 100.0
                    cap_col = "#28a745" if cap_ret >= 0 else "#dc3545"
                    cap_txt = f"{cap:.2f}%"
                    if capital_usdt > 0:
                        cap_txt += f" ({capital_usdt * cap / 100:,.0f})"
                    _row_cols.append((9, 90, cap_txt, cap_col))
                for col, cw, text, tc in _row_cols:
                    ctk.CTkLabel(row, text=text, width=cw,
                                 font=("Arial", 10), text_color=tc
                                 ).grid(row=0, column=col, padx=4, pady=3, sticky="w")
            if end < len(trades):
                self.after(0, _add_batch, end)

        _add_batch(0)

        btn_row = ctk.CTkFrame(win, fg_color="transparent")
        btn_row.pack(fill="x", padx=16, pady=(4, 12))

        def _export():
            path = fd.asksaveasfilename(
                defaultextension=".csv",
                filetypes=[("CSV", "*.csv")],
                initialfile="backtest_trades.csv",
                title="Αποθήκευση trades")
            if not path:
                return
            keys = ["entry_time", "exit_time", "direction",
                    "entry_price", "exit_price",
                    "pnl_pct", "gross_pnl_pct", "net_pnl_pct", "result",
                    "fee_cost_pct", "fund_cost_pct"]
            if compound_mode:
                keys += ["capital_before", "capital_after"]
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(trades)
            self.update_status(f"Exported {len(trades)} trades → {path}")

        ctk.CTkButton(btn_row, text="⬇ Export CSV", width=130,
                      command=_export).pack(side="left", padx=(0, 10))
        ctk.CTkButton(btn_row, text="✕ Κλείσιμο", width=110,
                      fg_color="#555555", hover_color="#333333",
                      command=win.destroy).pack(side="right")

    # ─────────────────────────────────────────────────────────────────────────
    # Scanner
    # ─────────────────────────────────────────────────────────────────────────

    def run_scanner_threaded(self):
        if getattr(self, "_scanner_running", False):
            return

        entries = list(getattr(self, "_scanner_entries", []))
        if not entries:
            self.scanner_status_lbl.configure(text="⚠️  Πρόσθεσε assets πρώτα.")
            return

        try:
            candles = max(50, int(self.scanner_candles_var.get()))
        except Exception:
            candles = 300
        fetch_candles = candles + WARMUP_CANDLES

        # ── Read per-row strategy on main thread ──────────────────────────────
        import json as _json
        per_entry_cfgs: dict = {}
        fetch_requests: set  = set()
        bad_rows: list       = []

        for e in entries:
            sym, tf = e["symbol"], e["tf"]
            key      = (sym, tf)
            row_data = self._scanner_rows.get(key, {})
            strat_var = row_data.get("strategy_var")
            strat_name = strat_var.get() if strat_var else "—"

            if not strat_name or strat_name == "—":
                bad_rows.append(sym)
                continue

            strat_path = STRATEGIES_DIR / f"{strat_name}.json"
            try:
                strat_data = _json.loads(strat_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Scanner: cannot load strategy '%s' for %s: %s",
                               strat_name, sym, exc)
                bad_rows.append(sym)
                continue

            cfg = _parse_strategy_config(strat_data, fetch_candles, [sym])
            per_entry_cfgs[key] = cfg

            fetch_requests.add((sym, tf, fetch_candles))
            for r in cfg["rules_snap"]:
                if r.active == 1:
                    fetch_requests.add((sym, r.tf, fetch_candles))
            for r in cfg["gate_rules_snap"]:
                if r.active == 1:
                    fetch_requests.add((sym, r.gate_tf, fetch_candles))

        valid_entries = [e for e in entries
                         if (e["symbol"], e["tf"]) in per_entry_cfgs]

        if not valid_entries:
            msg = "⚠️  " + ", ".join(bad_rows) + ": επίλεξε στρατηγική."
            self.scanner_status_lbl.configure(text=msg)
            return

        if bad_rows:
            logger.warning("Scanner: skipping rows without strategy: %s", bad_rows)

        snap = {
            "entries":          valid_entries,
            "per_entry_cfgs":   per_entry_cfgs,
            "fetch_requests":   fetch_requests,
            "fetch_candles":    fetch_candles,
        }

        self._scanner_running = True
        self.scanner_run_btn.configure(state="disabled", text="⏳ Scanning…")
        self.scanner_status_lbl.configure(text="⏳ Εκκίνηση…")

        def _worker():
            try:
                self._scanner_worker(snap)
            except Exception as exc:
                logger.exception("Scanner worker error")
                self.after(0, self.scanner_status_lbl.configure,
                           {"text": f"❌ Σφάλμα: {exc}"})
            finally:
                self._scanner_running = False
                self.after(0, self.scanner_run_btn.configure,
                           {"state": "normal", "text": "▶  Scan All"})
                if getattr(self, "scanner_auto_var", None) and self.scanner_auto_var.get() == 1:
                    self.after(0, self.run_scanner_threaded)

        threading.Thread(target=_worker, daemon=True).start()

    def _scanner_worker(self, snap: dict):
        entries          = snap["entries"]
        per_entry_cfgs   = snap["per_entry_cfgs"]
        fetch_requests   = snap["fetch_requests"]

        self.after(0, self.scanner_status_lbl.configure,
                   {"text": f"⏳ Λήψη {len(fetch_requests)} streams…"})

        data_cache: dict = {}
        if fetch_requests:
            data_cache.update(self.bridge.get_prices_batch(list(fetch_requests)))

        self.after(0, self.scanner_status_lbl.configure,
                   {"text": "⏳ Υπολογισμός signals…"})

        scanner_states = dict(getattr(self, "_scanner_states", {}))
        scanner_bull   = dict(getattr(self, "_scanner_bull_can_fire", {}))
        scanner_bear   = dict(getattr(self, "_scanner_bear_can_fire", {}))

        results: dict = {}

        for e in entries:
            sym, tf = e["symbol"], e["tf"]
            key = (sym, tf)
            cfg = per_entry_cfgs[key]

            rules_snap      = cfg["rules_snap"]
            gate_rules_snap = cfg["gate_rules_snap"]
            tf1             = cfg["tf1"]
            tf2             = cfg["tf2"]
            _scope_tag      = "TF1" if tf == tf1 else "TF2"
            threshold       = cfg["threshold_tf1"] if tf == tf1 else cfg["threshold_tf2"]
            trigger         = cfg["trigger_tf1"]   if tf == tf1 else cfg["trigger_tf2"]
            filter_op       = cfg["filter_tf1_op"] if tf == tf1 else cfg["filter_tf2_op"]
            filter_val      = cfg["filter_tf1_val"] if tf == tf1 else cfg["filter_tf2_val"]
            entry_mode      = cfg["entry_mode"]

            _rules_mtf, _rules_stf = _scope_filter(rules_snap, _scope_tag)

            scanner_states.setdefault(key, TradeState.NONE.value)
            scanner_bull  .setdefault(key, False)
            scanner_bear  .setdefault(key, False)

            bull_can_fire = scanner_bull[key]
            bear_can_fire = scanner_bear[key]
            state         = scanner_states[key]

            mtf_score, _, _, directional_rules, strength_confirmed, final_bull, final_bear = \
                self.get_sentiment_score(sym, enforce_tf=None, context_tf=tf,
                                         cache=data_cache, respect_live=False,
                                         rules_snap=_rules_mtf)

            stf_score, *_ = self.get_sentiment_score(
                sym, enforce_tf=tf, context_tf=tf,
                cache=data_cache, respect_live=False, rules_snap=_rules_stf)

            gate_pass_bull, gate_pass_bear = self._check_gate_rules(
                sym, tf, data_cache, gate_rules_snap=gate_rules_snap)

            if mtf_score <= 0 and state != TradeState.IN_BULL.value:
                bull_can_fire = True
            if mtf_score >= 0 and state != TradeState.IN_BEAR.value:
                bear_can_fire = True

            if state == TradeState.NONE.value:
                if mtf_score <= -trigger:
                    state = TradeState.IN_BEAR.value
                    scanner_states[key] = state
                    bear_can_fire = False
                elif mtf_score >= trigger:
                    state = TradeState.IN_BULL.value
                    scanner_states[key] = state
                    bull_can_fire = False

            _verdict = self._decide_verdict(
                entry_mode=entry_mode, trigger=trigger,
                filter_op=filter_op, filter_val=filter_val,
                mtf_score=mtf_score, stf_score=stf_score,
                directional_rules=directional_rules,
                strength_confirmed=strength_confirmed,
                final_bull=final_bull, final_bear=final_bear,
                gate_pass_bull=gate_pass_bull, gate_pass_bear=gate_pass_bear)
            wants_bull  = (_verdict == "BULL")
            wants_bear  = (_verdict == "BEAR")
            entry_label = "CROSS ENTRY" if entry_mode == "MTF Sentiment Crossover" else "ENTRY"

            display = "WAITING..."
            new_entry = False
            if wants_bull and bull_can_fire:
                scanner_states[key] = TradeState.IN_BULL.value
                bull_can_fire = False
                display = f"🚀 {entry_label} BULL"
                new_entry = True
            elif wants_bear and bear_can_fire:
                scanner_states[key] = TradeState.IN_BEAR.value
                bear_can_fire = False
                display = f"📉 {entry_label} BEAR"
                new_entry = True
            elif state == TradeState.IN_BULL.value:
                display = "HOLDING BULL"
            elif state == TradeState.IN_BEAR.value:
                display = "HOLDING BEAR"

            price_val  = None
            day_change = None
            try:
                _df_price = data_cache.get((sym, tf))
                if _df_price is not None and not _df_price.empty and len(_df_price) >= 2:
                    price_val = float(_df_price["Close"].iloc[-1])
                    if _is_crypto_symbol(sym):
                        # Crypto trades 24/7 → rolling 24-hour change.
                        target_time = datetime.now(ZoneInfo("Europe/Athens")).replace(tzinfo=None) - timedelta(hours=24)
                        diffs = (_df_price["Time"] - target_time).abs()
                        ref_price = float(_df_price["Close"].iloc[diffs.idxmin()])
                        if ref_price != 0:
                            day_change = (price_val - ref_price) / ref_price * 100
                    else:
                        # Stocks → change from the open of the most recent
                        # session (the first bar sharing the last bar's date).
                        last_date = _df_price["Time"].iloc[-1].date()
                        same_day  = _df_price[_df_price["Time"].dt.date == last_date]
                        if not same_day.empty:
                            day_open = float(same_day["Open"].iloc[0])
                            if day_open != 0:
                                day_change = (price_val - day_open) / day_open * 100
            except Exception:
                pass

            if new_entry:
                self.notifier.notify(
                    f"{sym} ({tf})", display, price_val, mtf_score, stf_score)

            scanner_bull[key] = bull_can_fire
            scanner_bear[key] = bear_can_fire

            results[key] = {
                "display":    display,
                "mtf":        mtf_score,
                "stf":        stf_score,
                "adx":        strength_confirmed,
                "gate_bull":  gate_pass_bull,
                "gate_bear":  gate_pass_bear,
                "price":      price_val,
                "day_change": day_change,
            }

        self._scanner_states        = scanner_states
        self._scanner_bull_can_fire = scanner_bull
        self._scanner_bear_can_fire = scanner_bear

        ts = datetime.now().strftime("%H:%M:%S")
        self.after(0, self._scanner_update_ui, results, ts)

    def _scanner_update_ui(self, results: dict, ts: str):
        for key, sig in results.items():
            row = self._scanner_rows.get(key)
            if not row:
                continue

            display    = sig["display"]
            mtf        = sig["mtf"]
            stf        = sig["stf"]
            adx        = sig["adx"]
            gate_bull  = sig["gate_bull"]
            gate_bear  = sig["gate_bear"]
            price      = sig.get("price")
            day_change = sig.get("day_change")

            sig_color = _disp_color(display)
            mtf_color = "#00ccff" if mtf >= 0 else "#ff4444"
            stf_color = "#ffaa00" if stf >= 0 else "#ff6666"

            if adx is None:
                adx_text, adx_color = "— N/A", "#888888"
            elif adx:
                adx_text, adx_color = "✅ Pass", COLOR_ADX
            else:
                adx_text, adx_color = "❌ Fail", "#6c757d"

            if gate_bull and gate_bear:
                gate_text, gate_color = "🟩 Pass", "#28a745"
            elif not gate_bull and not gate_bear:
                gate_text, gate_color = "🟥 Fail", "#dc3545"
            elif not gate_bull:
                gate_text, gate_color = "🟥 Bull", "#dc3545"
            else:
                gate_text, gate_color = "🟥 Bear", "#dc3545"

            if price is not None:
                price_text = f"{price:,.2f}" if price >= 1 else f"{price:.6f}"
            else:
                price_text = "—"

            if day_change is not None:
                chg_text  = f"{day_change:+.2f}%"
                chg_color = "#28a745" if day_change > 0 else ("#dc3545" if day_change < 0 else "#aaaaaa")
            else:
                chg_text  = "—"
                chg_color = "#aaaaaa"

            row["sig"]  .configure(text=display,        text_color=sig_color)
            row["mtf"]  .configure(text=f"{mtf:+.1f}%", text_color=mtf_color)
            row["stf"]  .configure(text=f"{stf:+.1f}%", text_color=stf_color)
            row["adx"]  .configure(text=adx_text,        text_color=adx_color)
            row["gate"] .configure(text=gate_text,        text_color=gate_color)
            row["price"].configure(text=price_text,       text_color="#aaaaaa")
            row["chg"]  .configure(text=chg_text,         text_color=chg_color)

        n = len(results)
        bull_n = sum(1 for s in results.values() if "BULL" in s["display"])
        bear_n = sum(1 for s in results.values() if "BEAR" in s["display"])
        self.scanner_status_lbl.configure(
            text=f"✓ {ts}  —  {n} assets  |  🟢 {bull_n} Bull  🔴 {bear_n} Bear")
