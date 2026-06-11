"""
strategy_backtest.py
====================
Full strategy backtest with trade management.

Replays the engine's MTF signal-detection logic over a pre-scored DataFrame,
enforces one-trade-at-a-time, and checks TP/SL against candle High/Low
(not Close) for realistic fills.

Entry:  the Close of the signal candle.
TP/SL:  evaluated against High (bull TP, bear SL) and Low (bull SL, bear TP)
        of every subsequent candle — whichever is hit first wins.
"""

import numpy as np
import pandas as pd
from quant_overlay import QuantConfig, QuantOverlay, detect_signals_vec


# ── Trading cost helpers ──────────────────────────────────────────────────────

def _trade_costs(entry_time, exit_time, direction: str,
                 taker_fee_pct: float, leverage: float,
                 funding_df: pd.DataFrame) -> tuple:
    """
    Return (fee_cost_pct, funding_cost_pct) as % of deposited margin (capital).

    fee_cost_pct    : round-trip taker fee (entry + exit) × leverage, as % of margin.
                      e.g. taker=0.055%, lev=5 → 2 × 0.055% × 5 = 0.55% of margin.
    funding_cost_pct: net funding paid (+) or received (-) during hold, as % of margin.
                      Each settlement = rate × leverage × 100.

    Funding sign convention (Bybit perpetuals):
        LONG : positive rate → you PAY  (+cost); negative rate → you RECEIVE (−cost)
        SHORT: positive rate → you RECEIVE (−cost); negative rate → you PAY (+cost)
    """
    fee_cost = 2.0 * (taker_fee_pct / 100.0) * leverage * 100.0  # → % of margin

    funding_cost = 0.0
    if funding_df is not None and not funding_df.empty:
        mask  = (funding_df["Time"] > entry_time) & (funding_df["Time"] <= exit_time)
        rates = funding_df.loc[mask, "funding_rate"]
        for rate in rates:
            signed = float(rate) if direction == "BULL" else -float(rate)
            funding_cost += signed * leverage * 100.0  # → %

    return round(fee_cost, 4), round(funding_cost, 4)


# ── Derived price features ────────────────────────────────────────────────────

def _add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add normalized price-action features to a scored DataFrame.

    All features are percent-normalized so they generalise across assets
    and price regimes.  Called by both extract_ml_dataset (training) and
    MLPipeline._extract_features (live inference) to guarantee consistency.

    Added columns:
        ATR_14_pct   — ATR(14) as % of Close  (volatility)
        price_chg_5  — Close pct-change over 5 candles  (short momentum)
        price_chg_10 — Close pct-change over 10 candles (medium momentum)
    """
    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]
    prev  = close.shift(1).bfill()
    tr    = pd.concat([high - low,
                       (high - prev).abs(),
                       (low  - prev).abs()], axis=1).max(axis=1)
    df = df.copy()
    df["ATR_14_pct"]   = tr.rolling(14, min_periods=1).mean() / close * 100
    df["price_chg_5"]  = close.pct_change(5)  * 100
    df["price_chg_10"] = close.pct_change(10) * 100
    return df


# ── Signal detection ──────────────────────────────────────────────────────────

def _detect_signals(df: pd.DataFrame, threshold: float, trigger: float,
                    entry_mode: str = "MTF Sentiment Crossover",
                    quant_cfg: QuantConfig = QuantConfig(),
                    sigma_t_arr: np.ndarray | None = None,
                    sigma_bar: float = 0.0,
                    P_trend_arr: np.ndarray | None = None,
                    p_meta_arr: np.ndarray | None = None) -> pd.Series:
    """
    Replay the engine's can-fire + crossover logic on a scored DataFrame.
    Returns a Series with 'BULL', 'BEAR', or '' for each candle.
    Gate / ADX columns are used when present.

    quant_cfg   — QuantConfig for the overlay (Phase 0.3+). Default all-OFF →
                  identity, behaviour unchanged.
    sigma_t_arr — per-bar conditional volatility for GARCH sizing (None → 0 → inactive).
    sigma_bar   — long-run average vol for GARCH sizing (0 → inactive).
    P_trend_arr — per-bar HMM P(trend) (None → 1.0 → gate always passes).
    p_meta_arr  — per-bar meta-label win probability (None → 1.0 → full size).
    """
    n       = len(df)
    signals = np.full(n, '', dtype=object)
    mtf     = df["MTF_Score"].values

    # Phase 0.2: shared vectorized core (overlay + threshold + ADX + gate + HMM)
    wants_bull, wants_bear = detect_signals_vec(
        df, trigger, entry_mode, quant_cfg,
        sigma_t_arr, sigma_bar, P_trend_arr, p_meta_arr,
    )

    can_bull = can_bear = False

    for i in range(n):
        v = float(mtf[i])

        # Re-arm flags (raw score; smoothing must not affect arming)
        if v <= -threshold:
            can_bull = True
        if v >= threshold:
            can_bear = True

        if wants_bull[i] and can_bull:
            signals[i] = "BULL"
            can_bull = False
        elif wants_bear[i] and can_bear:
            signals[i] = "BEAR"
            can_bear = False

    return pd.Series(signals, index=df.index)


# ── Trade outcome finder ──────────────────────────────────────────────────────

def _find_exit(df: pd.DataFrame, entry_idx: int, entry_price: float,
               direction: str, tp_mult: float, sl_mult: float,
               partial_tp_frac: float = 0.0,
               partial_close_frac: float = 0.0) -> dict:
    """
    Walk candles after entry_idx and return exit details.
    Uses High/Low for TP/SL detection — first hit wins.

    Partial TP parameters (both must be > 0 to activate):
        partial_tp_frac    : fraction of TP distance to trigger partial close
                             (e.g. 0.5 = halfway to TP)
        partial_close_frac : fraction of position closed at partial TP
                             (e.g. 0.5 = 50% of position)

    Weighted P&L when partial is active:
        pnl = partial_close_frac  × partial_move
            + (1-partial_close_frac) × final_move
    """
    use_partial = partial_tp_frac > 0.0 and partial_close_frac > 0.0

    if direction == "BULL":
        tp_price  = entry_price * (1 + tp_mult)
        sl_price  = entry_price * (1 - sl_mult)
        ptp_price = entry_price * (1 + tp_mult * partial_tp_frac) if use_partial else None
    else:
        tp_price  = entry_price * (1 - tp_mult)
        sl_price  = entry_price * (1 + sl_mult)
        ptp_price = entry_price * (1 - tp_mult * partial_tp_frac) if use_partial else None

    highs = df["High"].values
    lows  = df["Low"].values
    times = df["Time"].values
    mtf_arr = df["MTF_Score"].values if "MTF_Score" in df.columns else None
    stf_arr = df["STF_Score"].values if "STF_Score" in df.columns else None

    partial_taken     = False
    partial_pnl_move  = tp_mult * partial_tp_frac * 100 if use_partial else 0.0
    is_bull   = (direction == "BULL")

    for j in range(entry_idx + 1, len(df)):
        h, l = highs[j], lows[j]

        if direction == "BULL":
            tp_hit  = h >= tp_price
            sl_hit  = l <= sl_price
            ptp_hit = (use_partial and not partial_taken and h >= ptp_price)
        else:
            tp_hit  = l <= tp_price
            sl_hit  = h >= sl_price
            ptp_hit = (use_partial and not partial_taken and l <= ptp_price)

        # Partial TP triggered before full TP/SL — mark and continue
        if ptp_hit and not tp_hit and not sl_hit:
            partial_taken = True
            continue

        # If partial and full TP hit on same candle, treat partial as taken
        if ptp_hit and not partial_taken:
            partial_taken = True

        if tp_hit and sl_hit:
            result = "SL"
            exit_p = sl_price
        elif tp_hit:
            result = "TP"
            exit_p = tp_price
        elif sl_hit:
            result = "SL"
            exit_p = sl_price
        else:
            continue

        final_move = (tp_mult if result == "TP" else -sl_mult) * 100

        if partial_taken:
            pnl_pct = (partial_close_frac * partial_pnl_move
                       + (1 - partial_close_frac) * final_move)
            label = ("P+TP" if result == "TP" else "P+SL")
        else:
            pnl_pct = final_move
            label   = result

        return {
            "exit_idx":    j,
            "exit_time":   pd.Timestamp(times[j]),
            "exit_price":  round(exit_p, 6),
            "result":      label,
            "pnl_pct":     round(pnl_pct, 3),
            "partial":     partial_taken,
        }

    # Trade still open at end of data
    last_close = float(df["Close"].values[-1])
    if direction == "BULL":
        open_move = (last_close - entry_price) / entry_price * 100
    else:
        open_move = (entry_price - last_close) / entry_price * 100

    if partial_taken:
        pnl_pct = (partial_close_frac * partial_pnl_move
                   + (1 - partial_close_frac) * open_move)
    else:
        pnl_pct = open_move

    return {
        "exit_idx":   len(df) - 1,
        "exit_time":  pd.Timestamp(times[-1]),
        "exit_price": round(last_close, 6),
        "result":     "OPEN",
        "pnl_pct":    round(pnl_pct, 3),
        "partial":    partial_taken,
    }


def _find_exit_reverse(df: pd.DataFrame, entry_idx: int, entry_price: float,
                       direction: str, signals: pd.Series,
                       tp_mult: float, sl_mult: float) -> dict:
    """
    Walk candles after entry_idx and return exit details with reverse support.

    Priority per candle:
        1. TP/SL via High/Low (intracandle) — same as _find_exit, wins first.
        2. Opposite signal at Close[j] — result="REV", exit at Close price.

    On "REV" the caller is expected to re-enter immediately in the opposite
    direction at the same candle (same Close price = new entry price).
    """
    if direction == "BULL":
        tp_price = entry_price * (1 + tp_mult)
        sl_price = entry_price * (1 - sl_mult)
    else:
        tp_price = entry_price * (1 - tp_mult)
        sl_price = entry_price * (1 + sl_mult)

    highs   = df["High"].values
    lows    = df["Low"].values
    closes  = df["Close"].values
    times   = df["Time"].values
    sigs    = signals.values
    opp     = "BEAR" if direction == "BULL" else "BULL"
    for j in range(entry_idx + 1, len(df)):
        h, l = highs[j], lows[j]

        if direction == "BULL":
            tp_hit = h >= tp_price
            sl_hit = l <= sl_price
        else:
            tp_hit = l <= tp_price
            sl_hit = h >= sl_price

        # TP/SL (intracandle) has priority over end-of-candle reverse signal
        if tp_hit and sl_hit:
            return {"exit_idx": j, "exit_time": pd.Timestamp(times[j]),
                    "exit_price": round(sl_price, 6), "result": "SL",
                    "pnl_pct": round(-sl_mult * 100, 3)}
        elif tp_hit:
            return {"exit_idx": j, "exit_time": pd.Timestamp(times[j]),
                    "exit_price": round(tp_price, 6), "result": "TP",
                    "pnl_pct": round(tp_mult * 100, 3)}
        elif sl_hit:
            return {"exit_idx": j, "exit_time": pd.Timestamp(times[j]),
                    "exit_price": round(sl_price, 6), "result": "SL",
                    "pnl_pct": round(-sl_mult * 100, 3)}

        # Opposite signal fires at Close[j] — reverse
        if sigs[j] == opp:
            close_j = float(closes[j])
            if direction == "BULL":
                pnl = (close_j - entry_price) / entry_price * 100
            else:
                pnl = (entry_price - close_j) / entry_price * 100
            return {"exit_idx": j, "exit_time": pd.Timestamp(times[j]),
                    "exit_price": round(close_j, 6), "result": "REV",
                    "pnl_pct": round(pnl, 3)}

    # Trade still open at end of data
    last_close = float(df["Close"].values[-1])
    if direction == "BULL":
        open_move = (last_close - entry_price) / entry_price * 100
    else:
        open_move = (entry_price - last_close) / entry_price * 100

    return {"exit_idx": len(df) - 1, "exit_time": pd.Timestamp(times[-1]),
            "exit_price": round(last_close, 6), "result": "OPEN",
            "pnl_pct": round(open_move, 3)}


# ── Fast inner loop for the optimizer ────────────────────────────────────────

def _backtest_fast(signals: np.ndarray, highs: np.ndarray, lows: np.ndarray,
                   closes: np.ndarray, tp_mult: float, sl_mult: float,
                   direction_filter: str = "BOTH"):
    """
    Lean optimizer inner loop — no trade dicts, no equity list.

    Uses numpy boolean masks + argmax for exit detection instead of a
    per-candle Python loop, making it ~10-50× faster than run_backtest()
    per (TP, SL, direction) combo.

    Returns a stats dict, or None when fewer than 5 closed trades are found.
    """
    n = len(signals)
    wins = losses = 0
    gross_win = gross_loss = 0.0
    cum_pnl = 0.0
    peak = max_dd = 0.0
    in_trade = False
    exit_idx = -1

    for i in range(n):
        sig = signals[i]

        if in_trade and i <= exit_idx:
            continue
        in_trade = False

        if sig == '' or sig not in ("BULL", "BEAR"):
            continue
        if direction_filter != "BOTH" and sig != direction_filter:
            continue

        entry_price = closes[i]

        if sig == "BULL":
            tp_price = entry_price * (1.0 + tp_mult)
            sl_price = entry_price * (1.0 - sl_mult)
            tp_hit = highs[i + 1:] >= tp_price
            sl_hit = lows[i + 1:]  <= sl_price
        else:
            tp_price = entry_price * (1.0 - tp_mult)
            sl_price = entry_price * (1.0 + sl_mult)
            tp_hit = lows[i + 1:]  <= tp_price
            sl_hit = highs[i + 1:] >= sl_price

        either = tp_hit | sl_hit
        if not either.any():
            # Trade still open at end of data — skip (no definitive label)
            continue

        j_rel = int(np.argmax(either))
        exit_idx = i + 1 + j_rel
        in_trade = True

        if tp_hit[j_rel] and sl_hit[j_rel]:
            # Both hit on the same candle → worst-case (SL)
            result_tp = False
        else:
            result_tp = bool(tp_hit[j_rel])

        if result_tp:
            wins      += 1
            pnl        = tp_mult * 100
            gross_win += pnl
        else:
            losses      += 1
            pnl          = -(sl_mult * 100)
            gross_loss  += sl_mult * 100

        cum_pnl += pnl
        if cum_pnl > peak:
            peak = cum_pnl
        dd = peak - cum_pnl
        if dd > max_dd:
            max_dd = dd

    closed = wins + losses
    if closed < 5:
        return None

    win_rate      = wins / closed * 100
    profit_factor = round(gross_win / gross_loss, 2) if gross_loss else float("inf")

    return {
        "total_trades":  closed,
        "closed_trades": closed,
        "wins":          wins,
        "losses":        losses,
        "open_trades":   0,
        "win_rate":      round(win_rate, 1),
        "net_pnl_pct":   round(cum_pnl, 2),
        "profit_factor": profit_factor,
        "avg_win_pct":   round(gross_win  / wins,   2) if wins   else 0.0,
        "avg_loss_pct":  round(gross_loss / losses, 2) if losses else 0.0,
        "max_drawdown":  round(max_dd, 2),
    }


def _backtest_reverse_fast(df: pd.DataFrame, signals: pd.Series,
                           tp_mult: float, sl_mult: float,
                           direction_filter: str = "BOTH"):
    """
    Optimizer inner loop for Reverse-on-Signal mode.

    Reuses the pre-computed signals Series (the expensive step is done once per
    optimizer run). Runs the same while-loop as run_backtest(reverse=True) but
    without costs / leverage / equity tracking — only what the scorer needs.

    Returns a stats dict compatible with _score(), or None when < 5 closed trades.
    """
    i                 = 0
    n                 = len(df)
    pending_direction = None
    wins = losses     = 0
    gross_win = gross_loss = cum_pnl = 0.0
    peak = max_dd     = 0.0
    equity            = []

    closes = df["Close"].values
    highs  = df["High"].values
    lows   = df["Low"].values
    times  = df["Time"].values
    sigs   = signals.values

    while i < n:
        sig = signals.iloc[i]

        if pending_direction is not None:
            entry_sig         = pending_direction
            pending_direction = None
        else:
            if sig not in ("BULL", "BEAR"):
                i += 1
                continue
            if direction_filter != "BOTH" and sig != direction_filter:
                i += 1
                continue
            entry_sig = sig

        entry_price = float(closes[i])

        # Inline _find_exit_reverse logic (avoids per-trade DataFrame wrapping)
        if entry_sig == "BULL":
            tp_price = entry_price * (1 + tp_mult)
            sl_price = entry_price * (1 - sl_mult)
            opp      = "BEAR"
        else:
            tp_price = entry_price * (1 - tp_mult)
            sl_price = entry_price * (1 + sl_mult)
            opp      = "BULL"

        result = "OPEN"
        exit_i = n - 1
        pnl    = 0.0

        for j in range(i + 1, n):
            h, l = highs[j], lows[j]
            tp_hit = (h >= tp_price) if entry_sig == "BULL" else (l <= tp_price)
            sl_hit = (l <= sl_price) if entry_sig == "BULL" else (h >= sl_price)

            if tp_hit and sl_hit:
                result, exit_i, pnl = "SL", j, -(sl_mult * 100)
                break
            elif tp_hit:
                result, exit_i, pnl = "TP", j, tp_mult * 100
                break
            elif sl_hit:
                result, exit_i, pnl = "SL", j, -(sl_mult * 100)
                break

            if sigs[j] == opp:
                close_j = float(closes[j])
                pnl     = ((close_j - entry_price) / entry_price * 100
                           if entry_sig == "BULL"
                           else (entry_price - close_j) / entry_price * 100)
                result, exit_i = "REV", j
                break

        if result == "OPEN":
            break   # end of data — no definitive label

        is_win = (result == "TP") or (result == "REV" and pnl > 0)
        if is_win:
            wins      += 1
            gross_win += pnl
        else:
            losses      += 1
            gross_loss  += abs(pnl)

        cum_pnl += pnl
        equity.append(cum_pnl)
        if cum_pnl > peak:
            peak = cum_pnl
        dd = peak - cum_pnl
        if dd > max_dd:
            max_dd = dd

        if result == "REV":
            pending_direction = "BEAR" if entry_sig == "BULL" else "BULL"
            i = exit_i
        else:
            i = exit_i + 1

    closed = wins + losses
    if closed < 5:
        return None

    win_rate      = wins / closed * 100
    profit_factor = round(gross_win / gross_loss, 2) if gross_loss else float("inf")

    return {
        "total_trades":  closed,
        "closed_trades": closed,
        "wins":          wins,
        "losses":        losses,
        "open_trades":   0,
        "win_rate":      round(win_rate, 1),
        "net_pnl_pct":   round(cum_pnl, 2),
        "profit_factor": profit_factor,
        "avg_win_pct":   round(gross_win  / wins,   2) if wins   else 0.0,
        "avg_loss_pct":  round(gross_loss / losses, 2) if losses else 0.0,
        "max_drawdown":  round(max_dd, 2),
    }


# ── Main backtest function ────────────────────────────────────────────────────

def run_backtest(df_scored: pd.DataFrame,
                 tp_pct: float, sl_pct: float,
                 threshold: float = 50.0, trigger: float = 50.0,
                 entry_mode: str = "MTF Sentiment Crossover",
                 direction_filter: str = "BOTH",
                 taker_fee_pct: float = 0.0, leverage: float = 1.0,
                 funding_df: pd.DataFrame = None,
                 partial_tp_frac: float = 0.0,
                 partial_close_frac: float = 0.0,
                 compound: bool = False,
                 reverse: bool = False) -> dict:
    """
    Run a full strategy backtest with trade management.

    Parameters
    ----------
    df_scored        : Scored DataFrame (MTF_Score + OHLCV + optional gate/ADX cols).
    tp_pct           : Take-profit % (e.g. 2.0).
    sl_pct           : Stop-loss %  (e.g. 1.0).
    threshold        : MTF score level that arms the can-fire flag.
    trigger          : MTF score level that fires the entry.
    entry_mode       : "MTF Sentiment Crossover" or "100% Consensus".
    direction_filter : "BOTH", "BULL", or "BEAR".

    Returns
    -------
    dict with keys:
        "trades"  : list of trade dicts (entry/exit details + P&L).
        "stats"   : summary statistics dict.
        "equity"  : list of cumulative P&L % values (one per closed trade).
        "error"   : present only when something went wrong.
    """
    required = {"Time", "Open", "High", "Low", "Close", "MTF_Score"}
    if required - set(df_scored.columns):
        return {"error": f"Missing columns: {required - set(df_scored.columns)}"}

    df = df_scored.sort_values("Time").reset_index(drop=True)

    if len(df) < 10:
        return {"error": "Not enough candles for backtest."}

    tp_mult = tp_pct / 100
    sl_mult = sl_pct / 100

    # Detect signals on every candle
    signals = _detect_signals(df, threshold, trigger, entry_mode)

    trades            = []
    cum_pnl           = 0.0
    capital           = 100.0  # running capital for compound mode (starts at 100%)
    equity            = []
    i                 = 0
    pending_direction = None   # forced re-entry direction after a REV

    while i < len(df):
        sig = signals.iloc[i]

        if pending_direction is not None:
            entry_sig         = pending_direction
            pending_direction = None
        else:
            if sig not in ("BULL", "BEAR"):
                i += 1
                continue
            if direction_filter != "BOTH" and sig != direction_filter:
                i += 1
                continue
            entry_sig = sig

        entry_price = float(df["Close"].iloc[i])
        entry_time  = pd.Timestamp(df["Time"].iloc[i])

        if reverse:
            outcome = _find_exit_reverse(df, i, entry_price, entry_sig,
                                         signals, tp_mult, sl_mult)
        else:
            outcome = _find_exit(df, i, entry_price, entry_sig, tp_mult, sl_mult,
                                 partial_tp_frac, partial_close_frac)

        fee_c, fund_c = _trade_costs(
            entry_time, outcome["exit_time"], entry_sig,
            taker_fee_pct, leverage, funding_df)

        # pnl_pct is the raw price movement %; multiply by leverage to get
        # the return on deposited capital (margin), then subtract costs which
        # are already expressed as % of capital (they include leverage).
        gross_pnl = round(outcome["pnl_pct"] * leverage, 4)
        trade = {
            "entry_time":    entry_time,
            "exit_time":     outcome["exit_time"],
            "direction":     entry_sig,
            "entry_price":   round(entry_price, 6),
            "exit_price":    outcome["exit_price"],
            "pnl_pct":       outcome["pnl_pct"],
            "gross_pnl_pct": gross_pnl,
            "result":        outcome["result"],
            "fee_cost_pct":  fee_c,
            "fund_cost_pct": fund_c,
            "net_pnl_pct":   round(gross_pnl - fee_c - fund_c, 4),
        }
        trades.append(trade)

        if outcome["result"] == "OPEN":
            break

        net = trade["net_pnl_pct"]
        cum_pnl += net
        if compound:
            trade["capital_before"] = round(capital, 4)
            capital = round(capital * (1 + net / 100), 6)
            trade["capital_after"]  = capital
            equity.append(round(capital, 3))
        else:
            equity.append(round(cum_pnl, 3))

        if reverse and outcome["result"] == "REV":
            pending_direction = "BEAR" if entry_sig == "BULL" else "BULL"
            i = outcome["exit_idx"]   # re-process same candle as new entry
        else:
            i = outcome["exit_idx"] + 1

    if not trades:
        return {"trades": [], "stats": {}, "equity": [], "error": "No trades found."}

    # ── Summary statistics ────────────────────────────────────────────────────
    closed  = [t for t in trades if t["result"] != "OPEN"]
    wins    = [t for t in closed if t["result"] in ("TP", "P+TP")
               or (t["result"] == "REV" and t["net_pnl_pct"] > 0)]
    losses  = [t for t in closed if t["result"] in ("SL", "P+SL")
               or (t["result"] == "REV" and t["net_pnl_pct"] <= 0)]

    win_rate      = len(wins) / len(closed) * 100 if closed else 0.0
    gross_win     = sum(t["net_pnl_pct"] for t in wins)
    gross_loss    = abs(sum(t["net_pnl_pct"] for t in losses))
    profit_factor = round(gross_win / gross_loss, 2) if gross_loss else float("inf")

    # Max drawdown from equity curve (after costs)
    max_dd = 0.0
    if compound:
        peak = 100.0
        for v in equity:
            if v > peak:
                peak = v
            dd = (peak - v) / peak * 100
            if dd > max_dd:
                max_dd = dd
    else:
        peak = 0.0
        for v in equity:
            if v > peak:
                peak = v
            dd = peak - v
            if dd > max_dd:
                max_dd = dd

    total_fees    = round(sum(t["fee_cost_pct"]  for t in closed), 4)
    total_funding = round(sum(t["fund_cost_pct"] for t in closed), 4)

    stats = {
        "total_trades":    len(trades),
        "closed_trades":   len(closed),
        "wins":            len(wins),
        "losses":          len(losses),
        "open_trades":     len(trades) - len(closed),
        "win_rate":        round(win_rate, 1),
        "net_pnl_pct":     round(cum_pnl, 2),
        "profit_factor":   profit_factor,
        "avg_win_pct":     round(gross_win  / len(wins),   2) if wins   else 0.0,
        "avg_loss_pct":    round(gross_loss / len(losses), 2) if losses else 0.0,
        "max_drawdown":    round(max_dd, 2),
        "total_fees_pct":  total_fees,
        "total_funding_pct": total_funding,
        "costs_enabled":   taker_fee_pct > 0 or (funding_df is not None and not funding_df.empty),
    }

    if compound and equity:
        stats["compound_return_pct"] = round(equity[-1] - 100.0, 2)
        stats["final_capital_pct"]   = round(equity[-1], 2)
        stats["compound_mode"]       = True

    return {"trades": trades, "stats": stats, "equity": equity}


# ── Aligned (Dual-TF) signal detection ───────────────────────────────────────

def _detect_signals_aligned(df: pd.DataFrame, threshold: float, trigger: float,
                             entry_mode: str = "MTF Sentiment Crossover",
                             quant_cfg: QuantConfig = QuantConfig()) -> pd.Series:
    """
    Dual-TF aligned signal detection.
    df must have MTF_Score (TF1) and MTF2_Score (TF2).
    Both TFs must cross trigger simultaneously; either TF pulling back re-arms the flag.

    quant_cfg — QuantConfig for the overlay (Phase 0.3+). Default all-OFF →
    identity, behaviour unchanged.  Two overlays are maintained (one per TF)
    so Kalman state is independent per timeframe.
    """
    n       = len(df)
    signals = np.full(n, '', dtype=object)
    mtf1    = df["MTF_Score"].values
    mtf2    = df["MTF2_Score"].values

    gb1  = df["Gate_Pass_Bull"].values  if "Gate_Pass_Bull"  in df.columns else np.ones(n)
    gbe1 = df["Gate_Pass_Bear"].values  if "Gate_Pass_Bear"  in df.columns else np.ones(n)
    gb2  = df["Gate2_Pass_Bull"].values if "Gate2_Pass_Bull" in df.columns else np.ones(n)
    gbe2 = df["Gate2_Pass_Bear"].values if "Gate2_Pass_Bear" in df.columns else np.ones(n)

    # Independent overlay state per TF (Kalman keyed by TF in live path)
    overlay1 = QuantOverlay(quant_cfg)
    overlay2 = QuantOverlay(quant_cfg)
    can_bull = can_bear = False

    for i in range(n):
        v1  = float(mtf1[i])
        v2  = float(mtf2[i])
        gb  = bool(gb1[i])  and bool(gb2[i])
        gbe = bool(gbe1[i]) and bool(gbe2[i])

        # Apply overlay per TF (identity when all-OFF)
        ov1  = overlay1.step(s=v1, T_base=trigger)
        ov2  = overlay2.step(s=v2, T_base=trigger)
        sv1  = ov1.s_hat
        sv2  = ov2.s_hat
        thr  = ov1.T_t                          # T_t is score-independent; either TF is fine
        hmm  = ov1.gate_pass and ov2.gate_pass  # both TFs must pass the HMM gate

        # Either TF pulling back re-arms the flag (matches live engine logic)
        if v1 <= -threshold or v2 <= -threshold:
            can_bull = True
        if v1 >= threshold or v2 >= threshold:
            can_bear = True

        if entry_mode == "MTF Sentiment Crossover":
            if can_bull and sv1 >= thr and sv2 >= thr and gb and hmm:
                signals[i] = "BULL"
                can_bull = False
            elif can_bear and sv1 <= -thr and sv2 <= -thr and gbe and hmm:
                signals[i] = "BEAR"
                can_bear = False
        else:  # 100% Consensus
            if can_bull and sv1 >= 100 and sv2 >= 100 and gb and hmm:
                signals[i] = "BULL"
                can_bull = False
            elif can_bear and sv1 <= -100 and sv2 <= -100 and gbe and hmm:
                signals[i] = "BEAR"
                can_bear = False

    return pd.Series(signals, index=df.index)


def run_backtest_aligned(df_tf1: pd.DataFrame, df_tf2: pd.DataFrame,
                         tp_pct: float, sl_pct: float,
                         threshold: float = 50.0, trigger: float = 50.0,
                         entry_mode: str = "MTF Sentiment Crossover",
                         direction_filter: str = "BOTH",
                         taker_fee_pct: float = 0.0, leverage: float = 1.0,
                         funding_df: pd.DataFrame = None,
                         partial_tp_frac: float = 0.0,
                         partial_close_frac: float = 0.0,
                         compound: bool = False,
                         reverse: bool = False) -> dict:
    """
    Dual-TF aligned backtest.
    TF1 is the primary (finer) timeline for entries/exits.
    TF2 score is merged into TF1 via backward asof join.
    A signal fires only when both TFs agree simultaneously.
    """
    required = {"Time", "Open", "High", "Low", "Close", "MTF_Score"}
    for df, name in [(df_tf1, "TF1"), (df_tf2, "TF2")]:
        missing = required - set(df.columns)
        if missing:
            return {"error": f"{name} missing columns: {missing}"}

    df1 = df_tf1.sort_values("Time").reset_index(drop=True).copy()
    df2 = df_tf2.sort_values("Time").reset_index(drop=True).copy()

    if len(df1) < 10:
        return {"error": "Not enough TF1 candles for backtest."}
    if len(df2) < 10:
        return {"error": "Not enough TF2 candles for backtest."}

    # Select TF2 columns to merge
    merge_cols = ["Time", "MTF_Score"]
    rename_map = {"MTF_Score": "MTF2_Score"}
    for col, alias in [("Gate_Pass_Bull", "Gate2_Pass_Bull"),
                       ("Gate_Pass_Bear", "Gate2_Pass_Bear")]:
        if col in df2.columns:
            merge_cols.append(col)
            rename_map[col] = alias

    df2_sub = df2[merge_cols].rename(columns=rename_map)

    df = pd.merge_asof(df1.sort_values("Time"), df2_sub, on="Time", direction="backward")
    df["MTF2_Score"] = df["MTF2_Score"].fillna(0)
    for col in ("Gate2_Pass_Bull", "Gate2_Pass_Bear"):
        if col in df.columns:
            df[col] = df[col].fillna(1)
    df = df.reset_index(drop=True)

    tp_mult = tp_pct / 100
    sl_mult = sl_pct / 100

    signals = _detect_signals_aligned(df, threshold, trigger, entry_mode)

    trades            = []
    cum_pnl           = 0.0
    capital           = 100.0  # running capital for compound mode (starts at 100%)
    equity            = []
    i                 = 0
    pending_direction = None   # forced re-entry direction after a REV

    while i < len(df):
        sig = signals.iloc[i]

        if pending_direction is not None:
            entry_sig         = pending_direction
            pending_direction = None
        else:
            if sig not in ("BULL", "BEAR"):
                i += 1
                continue
            if direction_filter != "BOTH" and sig != direction_filter:
                i += 1
                continue
            entry_sig = sig

        entry_price = float(df["Close"].iloc[i])
        entry_time  = pd.Timestamp(df["Time"].iloc[i])

        if reverse:
            outcome = _find_exit_reverse(df, i, entry_price, entry_sig,
                                         signals, tp_mult, sl_mult)
        else:
            outcome = _find_exit(df, i, entry_price, entry_sig, tp_mult, sl_mult,
                                 partial_tp_frac, partial_close_frac)

        fee_c, fund_c = _trade_costs(
            entry_time, outcome["exit_time"], entry_sig,
            taker_fee_pct, leverage, funding_df)

        gross_pnl = round(outcome["pnl_pct"] * leverage, 4)
        trade = {
            "entry_time":    entry_time,
            "exit_time":     outcome["exit_time"],
            "direction":     entry_sig,
            "entry_price":   round(entry_price, 6),
            "exit_price":    outcome["exit_price"],
            "pnl_pct":       outcome["pnl_pct"],
            "gross_pnl_pct": gross_pnl,
            "result":        outcome["result"],
            "fee_cost_pct":  fee_c,
            "fund_cost_pct": fund_c,
            "net_pnl_pct":   round(gross_pnl - fee_c - fund_c, 4),
        }
        trades.append(trade)

        if outcome["result"] == "OPEN":
            break

        net = trade["net_pnl_pct"]
        cum_pnl += net
        if compound:
            trade["capital_before"] = round(capital, 4)
            capital = round(capital * (1 + net / 100), 6)
            trade["capital_after"]  = capital
            equity.append(round(capital, 3))
        else:
            equity.append(round(cum_pnl, 3))

        if reverse and outcome["result"] == "REV":
            pending_direction = "BEAR" if entry_sig == "BULL" else "BULL"
            i = outcome["exit_idx"]   # re-process same candle as new entry
        else:
            i = outcome["exit_idx"] + 1

    if not trades:
        return {"trades": [], "stats": {}, "equity": [], "error": "No trades found."}

    closed  = [t for t in trades if t["result"] != "OPEN"]
    wins    = [t for t in closed if t["result"] in ("TP", "P+TP")
               or (t["result"] == "REV" and t["net_pnl_pct"] > 0)]
    losses  = [t for t in closed if t["result"] in ("SL", "P+SL")
               or (t["result"] == "REV" and t["net_pnl_pct"] <= 0)]
    win_rate      = len(wins) / len(closed) * 100 if closed else 0.0
    gross_win     = sum(t["net_pnl_pct"] for t in wins)
    gross_loss    = abs(sum(t["net_pnl_pct"] for t in losses))
    profit_factor = round(gross_win / gross_loss, 2) if gross_loss else float("inf")

    max_dd = 0.0
    if compound:
        peak = 100.0
        for v in equity:
            if v > peak:
                peak = v
            dd = (peak - v) / peak * 100
            if dd > max_dd:
                max_dd = dd
    else:
        peak = 0.0
        for v in equity:
            if v > peak:
                peak = v
            dd = peak - v
            if dd > max_dd:
                max_dd = dd

    total_fees    = round(sum(t["fee_cost_pct"]  for t in closed), 4)
    total_funding = round(sum(t["fund_cost_pct"] for t in closed), 4)

    stats = {
        "total_trades":      len(trades),
        "closed_trades":     len(closed),
        "wins":              len(wins),
        "losses":            len(losses),
        "open_trades":       len(trades) - len(closed),
        "win_rate":          round(win_rate, 1),
        "net_pnl_pct":       round(cum_pnl, 2),
        "profit_factor":     profit_factor,
        "avg_win_pct":       round(gross_win  / len(wins),   2) if wins   else 0.0,
        "avg_loss_pct":      round(gross_loss / len(losses), 2) if losses else 0.0,
        "max_drawdown":      round(max_dd, 2),
        "total_fees_pct":    total_fees,
        "total_funding_pct": total_funding,
        "costs_enabled":     taker_fee_pct > 0 or (funding_df is not None and not funding_df.empty),
    }

    if compound and equity:
        stats["compound_return_pct"] = round(equity[-1] - 100.0, 2)
        stats["final_capital_pct"]   = round(equity[-1], 2)
        stats["compound_mode"]       = True

    return {"trades": trades, "stats": stats, "equity": equity}


def extract_ml_dataset(df_scored: pd.DataFrame,
                       tp_pct: float, sl_pct: float,
                       threshold: float = 50.0, trigger: float = 50.0,
                       entry_mode: str = "MTF Sentiment Crossover",
                       direction_filter: str = "BOTH",
                       output_path: str = "bt_training_data.csv",
                       reverse: bool = False) -> pd.DataFrame:
    """
    Replay the backtest and produce a labeled ML training dataset.

    For every CLOSED trade the function records:
      - All numeric indicator/score columns from df_scored at the entry candle → features (X).
      - ``direction``  : 1 = BULL entry, 0 = BEAR entry.
      - ``entry_time`` : candle timestamp (metadata, excluded from X by the trainer).
      - ``outcome``    : 1 = TP hit (win), 0 = SL hit (loss) → target (y).

    OPEN trades (not yet resolved at end of data) are skipped — they carry no
    definitive label and should not be included in supervised training.

    Parameters
    ----------
    df_scored       : Pre-scored DataFrame produced by _build_mtf_sentiment_df.
    tp_pct / sl_pct : Take-profit / stop-loss percentages (same as run_backtest).
    threshold       : MTF score that arms the can-fire flag.
    trigger         : MTF score that fires the entry.
    entry_mode      : "MTF Sentiment Crossover" or "100% Consensus".
    direction_filter: "BOTH", "BULL", or "BEAR".
    output_path     : Where to save the CSV. Pass None to skip saving.

    Returns
    -------
    pd.DataFrame with one row per closed trade (empty DataFrame on failure).
    """
    required = {"Time", "Open", "High", "Low", "Close", "MTF_Score"}
    if required - set(df_scored.columns):
        return pd.DataFrame()

    df = df_scored.sort_values("Time").reset_index(drop=True)
    if len(df) < 10:
        return pd.DataFrame()

    # Add normalized price-action features before feature capture
    df = _add_price_features(df)

    tp_mult = tp_pct / 100
    sl_mult = sl_pct / 100

    signals = _detect_signals(df, threshold, trigger, entry_mode)

    # Raw OHLCV columns excluded — price-level info doesn't generalise across assets.
    # ADX family excluded — not part of the user's active rules; DI/ADX computed
    # internally but should not pollute the ML feature space unless explicitly used.
    _raw_cols = {"Time", "Open", "High", "Low", "Close", "Volume", "Turnover"}
    _adx_prefixes = ("ADX_", "DI_plus_", "DI_minus_", "DI_Diff_")
    feature_cols = [c for c in df.columns
                    if c not in _raw_cols
                    and not any(c.startswith(p) for p in _adx_prefixes)
                    and pd.api.types.is_numeric_dtype(df[c])]

    rows              = []
    i                 = 0
    pending_direction = None

    while i < len(df):
        sig = signals.iloc[i]

        if pending_direction is not None:
            entry_sig         = pending_direction
            pending_direction = None
        else:
            if sig not in ("BULL", "BEAR"):
                i += 1
                continue
            if direction_filter != "BOTH" and sig != direction_filter:
                i += 1
                continue
            entry_sig = sig

        entry_price = float(df["Close"].iloc[i])

        if reverse:
            outcome = _find_exit_reverse(df, i, entry_price, entry_sig,
                                         signals, tp_mult, sl_mult)
        else:
            outcome = _find_exit(df, i, entry_price, entry_sig, tp_mult, sl_mult)

        if outcome["result"] == "OPEN":
            break

        feat = {c: float(df[c].iloc[i]) for c in feature_cols}
        feat["direction"]  = 1 if entry_sig == "BULL" else 0
        feat["entry_time"] = df["Time"].iloc[i]
        # In reverse mode a positive P&L on any exit type counts as a win
        if reverse:
            feat["outcome"] = 1 if outcome["pnl_pct"] > 0 else 0
        else:
            feat["outcome"] = 1 if outcome["result"] == "TP" else 0

        rows.append(feat)

        if reverse and outcome["result"] == "REV":
            pending_direction = "BEAR" if entry_sig == "BULL" else "BULL"
            i = outcome["exit_idx"]
        else:
            i = outcome["exit_idx"] + 1

    if not rows:
        return pd.DataFrame()

    result_df = pd.DataFrame(rows)
    if output_path:
        result_df.to_csv(output_path, index=False)
    return result_df


def extract_ml_dataset_aligned(df_tf1: pd.DataFrame, df_tf2: pd.DataFrame,
                               tp_pct: float, sl_pct: float,
                               threshold: float = 50.0, trigger: float = 50.0,
                               entry_mode: str = "MTF Sentiment Crossover",
                               direction_filter: str = "BOTH",
                               output_path: str = "bt_training_data.csv",
                               reverse: bool = False) -> pd.DataFrame:
    """
    Dual-TF variant of extract_ml_dataset.

    TF2's MTF score is merged into TF1 via backward asof-join (same as
    run_backtest_aligned).  All numeric indicator columns from the merged
    DataFrame — including MTF2_Score — are captured as features.
    """
    required = {"Time", "Open", "High", "Low", "Close", "MTF_Score"}
    for df_check, name in [(df_tf1, "TF1"), (df_tf2, "TF2")]:
        missing = required - set(df_check.columns)
        if missing:
            return pd.DataFrame()

    df1 = df_tf1.sort_values("Time").reset_index(drop=True).copy()
    df2 = df_tf2.sort_values("Time").reset_index(drop=True).copy()

    if len(df1) < 10 or len(df2) < 10:
        return pd.DataFrame()

    merge_cols = ["Time", "MTF_Score"]
    rename_map = {"MTF_Score": "MTF2_Score"}
    for col, alias in [("Gate_Pass_Bull", "Gate2_Pass_Bull"),
                       ("Gate_Pass_Bear", "Gate2_Pass_Bear")]:
        if col in df2.columns:
            merge_cols.append(col)
            rename_map[col] = alias

    df2_sub = df2[merge_cols].rename(columns=rename_map)
    df = pd.merge_asof(df1.sort_values("Time"), df2_sub, on="Time", direction="backward")
    df["MTF2_Score"] = df["MTF2_Score"].fillna(0)
    for col in ("Gate2_Pass_Bull", "Gate2_Pass_Bear"):
        if col in df.columns:
            df[col] = df[col].fillna(1)
    df = df.reset_index(drop=True)

    tp_mult = tp_pct / 100
    sl_mult = sl_pct / 100

    signals = _detect_signals_aligned(df, threshold, trigger, entry_mode)

    _raw_cols = {"Time", "Open", "High", "Low", "Close", "Volume", "Turnover"}
    _adx_prefixes = ("ADX_", "DI_plus_", "DI_minus_", "DI_Diff_")
    feature_cols = [c for c in df.columns
                    if c not in _raw_cols
                    and not any(c.startswith(p) for p in _adx_prefixes)
                    and pd.api.types.is_numeric_dtype(df[c])]

    rows              = []
    i                 = 0
    pending_direction = None

    while i < len(df):
        sig = signals.iloc[i]

        if pending_direction is not None:
            entry_sig         = pending_direction
            pending_direction = None
        else:
            if sig not in ("BULL", "BEAR"):
                i += 1
                continue
            if direction_filter != "BOTH" and sig != direction_filter:
                i += 1
                continue
            entry_sig = sig

        entry_price = float(df["Close"].iloc[i])

        if reverse:
            outcome = _find_exit_reverse(df, i, entry_price, entry_sig,
                                         signals, tp_mult, sl_mult)
        else:
            outcome = _find_exit(df, i, entry_price, entry_sig, tp_mult, sl_mult)

        if outcome["result"] == "OPEN":
            break

        feat = {c: float(df[c].iloc[i]) for c in feature_cols}
        feat["direction"]  = 1 if entry_sig == "BULL" else 0
        feat["entry_time"] = df["Time"].iloc[i]
        if reverse:
            feat["outcome"] = 1 if outcome["pnl_pct"] > 0 else 0
        else:
            feat["outcome"] = 1 if outcome["result"] == "TP" else 0

        rows.append(feat)

        if reverse and outcome["result"] == "REV":
            pending_direction = "BEAR" if entry_sig == "BULL" else "BULL"
            i = outcome["exit_idx"]
        else:
            i = outcome["exit_idx"] + 1

    if not rows:
        return pd.DataFrame()

    result_df = pd.DataFrame(rows)
    if output_path:
        result_df.to_csv(output_path, index=False)
    return result_df


def optimize_tp_sl_aligned(df_tf1: pd.DataFrame, df_tf2: pd.DataFrame,
                            tp_values: list, sl_values: list,
                            threshold: float = 50.0, trigger: float = 50.0,
                            entry_mode: str = "MTF Sentiment Crossover",
                            metric: str = "Expected Value",
                            progress_cb=None,
                            reverse: bool = False) -> dict:
    """Grid-search for aligned (dual-TF) backtest."""
    directions = ["BULL", "BEAR", "BOTH"]
    _empty     = {"best": {d: None for d in directions},
                  "all_results": [], "metric": metric}

    required = {"Time", "Open", "High", "Low", "Close", "MTF_Score"}
    for df_check, name in [(df_tf1, "TF1"), (df_tf2, "TF2")]:
        if required - set(df_check.columns):
            return _empty

    df1 = df_tf1.sort_values("Time").reset_index(drop=True).copy()
    df2 = df_tf2.sort_values("Time").reset_index(drop=True).copy()

    if len(df1) < 10 or len(df2) < 10:
        return _empty

    # Pre-merge TF2 into TF1 ONCE
    merge_cols = ["Time", "MTF_Score"]
    rename_map = {"MTF_Score": "MTF2_Score"}
    for col, alias in [("Gate_Pass_Bull", "Gate2_Pass_Bull"),
                       ("Gate_Pass_Bear", "Gate2_Pass_Bear")]:
        if col in df2.columns:
            merge_cols.append(col)
            rename_map[col] = alias

    df2_sub = df2[merge_cols].rename(columns=rename_map)
    df = pd.merge_asof(df1.sort_values("Time"), df2_sub, on="Time", direction="backward")
    df["MTF2_Score"] = df["MTF2_Score"].fillna(0)
    for col in ("Gate2_Pass_Bull", "Gate2_Pass_Bear"):
        if col in df.columns:
            df[col] = df[col].fillna(1)
    df = df.reset_index(drop=True)

    # Pre-compute signals ONCE — independent of TP/SL
    signals_s   = _detect_signals_aligned(df, threshold, trigger, entry_mode)
    signals_arr = signals_s.values
    highs  = df["High"].values
    lows   = df["Low"].values
    closes = df["Close"].values

    combos      = [(tp, sl) for tp in tp_values for sl in sl_values]
    total       = len(combos) * len(directions)
    done        = 0
    all_results = []
    best: dict  = {d: None for d in directions}

    for tp, sl in combos:
        tp_mult = tp / 100
        sl_mult = sl / 100
        for direction in directions:
            if reverse:
                s = _backtest_reverse_fast(df, signals_s, tp_mult, sl_mult, direction)
            else:
                s = _backtest_fast(signals_arr, highs, lows, closes,
                                   tp_mult, sl_mult, direction)
            done += 1
            if progress_cb:
                progress_cb(done, total)

            if s is None:
                continue

            scored = _score(s, metric)
            entry  = {"tp": tp, "sl": sl, "direction": direction,
                      "score": scored, "stats": s}
            all_results.append(entry)

            if best[direction] is None or scored > best[direction]["score"]:
                best[direction] = entry

    return {"best": best, "all_results": all_results, "metric": metric}


# ── R Analytics exports ───────────────────────────────────────────────────────

def export_grid_for_r(
        grid_result: dict,
        output_path: str = "grid_results.csv") -> pd.DataFrame:
    """
    Flatten the output of optimize_tp_sl() / optimize_tp_sl_aligned() into
    the CSV that robust_optimizer.R expects.

    Parameters
    ----------
    grid_result : dict returned by optimize_tp_sl() or optimize_tp_sl_aligned().
                  Must contain an "all_results" list.
    output_path : Destination CSV path.  Pass None to skip writing.

    Returns
    -------
    pd.DataFrame with one row per (tp_pct, sl_pct, direction) combination
    that had at least 1 closed trade.  Returns empty DataFrame on failure.

    CSV Schema (what robust_optimizer.R requires)
    ---------------------------------------------
    tp_pct           float   Take-profit % (e.g. 2.0)
    sl_pct           float   Stop-loss %   (e.g. 1.0)
    direction        str     "BULL", "BEAR", or "BOTH"
    net_pnl_pct      float   Net cumulative P&L % after all costs
    max_drawdown_pct float   Max drawdown % drawn from the equity curve
    win_rate         float   Win rate % (e.g. 55.0 = 55 %)
    total_trades     int     Number of closed trades in this backtest
    profit_factor    float   Gross wins / gross losses (capped at 99 if infinite)
    avg_win_pct      float   Average winning trade return %
    avg_loss_pct     float   Average losing trade return %  (positive number)
    score            float   Metric score used by the Python optimizer
    """
    all_results = grid_result.get("all_results", [])
    if not all_results:
        return pd.DataFrame()

    rows = []
    for entry in all_results:
        s = entry.get("stats", {})
        trades = int(s.get("closed_trades", 0))
        if trades == 0:
            continue  # skip combos with no trades — R can't compute anything useful

        pf = s.get("profit_factor", 0.0)
        if pf == float("inf") or (isinstance(pf, float) and pf != pf):
            pf = 99.0  # cap infinite / NaN profit factors for R compatibility

        rows.append({
            "tp_pct":           round(float(entry["tp"]),         4),
            "sl_pct":           round(float(entry["sl"]),         4),
            "direction":        entry["direction"],
            "net_pnl_pct":      round(float(s.get("net_pnl_pct",    0.0)), 4),
            "max_drawdown_pct": round(float(s.get("max_drawdown",    0.0)), 4),
            "win_rate":         round(float(s.get("win_rate",        0.0)), 2),
            "total_trades":     trades,
            "profit_factor":    round(float(pf),                          4),
            "avg_win_pct":      round(float(s.get("avg_win_pct",    0.0)), 4),
            "avg_loss_pct":     round(float(s.get("avg_loss_pct",   0.0)), 4),
            "score":            round(float(entry.get("score",      0.0)), 6),
        })

    if not rows:
        return pd.DataFrame()

    df_out = pd.DataFrame(rows)

    if output_path:
        df_out.to_csv(output_path, index=False)

    return df_out


def export_signals_for_r(
        df_scored: pd.DataFrame,
        symbol: str,
        threshold: float = 50.0,
        trigger: float = 50.0,
        entry_mode: str = "MTF Sentiment Crossover",
        output_path: str = "signals_history.csv") -> pd.DataFrame:
    """
    Export a full candle-by-candle signal history for R's signal_validation.R.

    Runs _detect_signals() over every candle of df_scored and tags each one as
    "BULL", "BEAR", or "NONE".  The complete time series (not just fired signals)
    is required so that R can compute N-bar forward returns for every candle and
    compare the distribution of returns on signal candles vs. the baseline.

    Parameters
    ----------
    df_scored   : Scored DataFrame from _build_mtf_sentiment_df.
                  Required columns: Time, High, Low, Close, MTF_Score.
                  Optional column: STF_Score (defaults to 0.0 if absent).
    symbol      : Ticker string, e.g. "BTCUSDT".
    threshold   : MTF score level that arms the can-fire flag.
    trigger     : MTF score level that fires the entry signal.
    entry_mode  : "MTF Sentiment Crossover" or "100% Consensus".
    output_path : Destination CSV path.  Pass None to skip writing.

    Returns
    -------
    pd.DataFrame with one row per candle, or empty DataFrame on failure.

    CSV Schema (what signal_validation.R requires)
    -----------------------------------------------
    timestamp    str    ISO-8601 UTC  "YYYY-MM-DD HH:MM:SS"
    symbol       str    Ticker string
    close_price  float  Close price of this candle
    high_price   float  High price
    low_price    float  Low price
    mtf_score    float  MTF sentiment score (-100 to +100)
    stf_score    float  STF sentiment score (-100 to +100); 0 if not available
    signal       str    "BULL", "BEAR", or "NONE"
    """
    required = {"Time", "High", "Low", "Close", "MTF_Score"}
    if required - set(df_scored.columns):
        return pd.DataFrame()

    df = df_scored.sort_values("Time").reset_index(drop=True)
    if len(df) < 10:
        return pd.DataFrame()

    # Detect signals on every candle ("" → "NONE" for R readability)
    signals = _detect_signals(df, threshold, trigger, entry_mode).replace("", "NONE")

    _TS_FMT = "%Y-%m-%d %H:%M:%S"

    def _fmt(ts):
        return ts.strftime(_TS_FMT) if hasattr(ts, "strftime") else str(ts)[:19]

    result = pd.DataFrame({
        "timestamp":   df["Time"].map(_fmt),
        "symbol":      symbol,
        "close_price": df["Close"].round(8),
        "high_price":  df["High"].round(8),
        "low_price":   df["Low"].round(8),
        "mtf_score":   df["MTF_Score"].round(4),
        "stf_score":   (df["STF_Score"].round(4) if "STF_Score" in df.columns
                        else pd.Series(0.0, index=df.index)),
        "signal":      signals.values,
    })

    if output_path:
        result.to_csv(output_path, index=False)

    return result


def export_trades_for_r(
        backtest_result: dict,
        symbol: str,
        leverage: float,
        tp_pct: float,
        sl_pct: float,
        output_path: str = "trades_export.csv") -> pd.DataFrame:
    """
    Convert a run_backtest() / run_backtest_aligned() result into the
    standardised CSV that portfolio_analytics.R expects.

    Parameters
    ----------
    backtest_result : dict returned by run_backtest() or run_backtest_aligned().
    symbol          : Ticker string, e.g. "BTCUSDT".
    leverage        : Leverage used in the backtest (already baked into
                      gross_pnl_pct; stored here as metadata for R).
    tp_pct          : Take-profit % setting used (metadata only).
    sl_pct          : Stop-loss % setting used (metadata only).
    output_path     : Destination CSV path.  Pass None to skip writing.

    Returns
    -------
    pd.DataFrame with one row per *closed* trade, or empty DataFrame on error.

    CSV Schema (what portfolio_analytics.R requires)
    ------------------------------------------------
    Column          Type      Description
    trade_id        int       Sequential index 1..N
    symbol          str       Ticker, e.g. "BTCUSDT"
    direction       str       "BULL" or "BEAR"
    entry_time      str       ISO-8601 UTC  "YYYY-MM-DD HH:MM:SS"
    exit_time       str       ISO-8601 UTC  "YYYY-MM-DD HH:MM:SS"
    entry_price     float     Entry candle Close price
    exit_price      float     Actual fill price (TP/SL/REV level)
    result          str       "TP" | "SL" | "P+TP" | "P+SL" | "REV"
    pnl_pct         float     Raw price-move % (pre-leverage)
    gross_pnl_pct   float     pnl_pct × leverage  (return on margin, %)
    fee_cost_pct    float     Round-trip taker fee as % of margin
    fund_cost_pct   float     Net funding cost as % of margin (+ = paid)
    net_pnl_pct     float     gross_pnl_pct − fee − funding  (final P&L %)
    leverage        float     Leverage multiplier used
    tp_pct          float     TP setting (%)
    sl_pct          float     SL setting (%)
    """
    trades = backtest_result.get("trades", [])
    if not trades:
        return pd.DataFrame()

    # Only closed trades carry a definitive label — OPEN has no outcome yet
    closed = [t for t in trades if t.get("result") != "OPEN"]
    if not closed:
        return pd.DataFrame()

    _TS_FMT = "%Y-%m-%d %H:%M:%S"

    rows = []
    for idx, t in enumerate(closed, start=1):
        entry_ts = t["entry_time"]
        exit_ts  = t["exit_time"]

        # Normalise to string regardless of whether it's a Timestamp or a str
        entry_str = entry_ts.strftime(_TS_FMT) if hasattr(entry_ts, "strftime") else str(entry_ts)[:19]
        exit_str  = exit_ts.strftime(_TS_FMT)  if hasattr(exit_ts,  "strftime") else str(exit_ts)[:19]

        rows.append({
            "trade_id":      idx,
            "symbol":        symbol,
            "direction":     t["direction"],
            "entry_time":    entry_str,
            "exit_time":     exit_str,
            "entry_price":   t["entry_price"],
            "exit_price":    t["exit_price"],
            "result":        t["result"],
            "pnl_pct":       t["pnl_pct"],
            "gross_pnl_pct": t["gross_pnl_pct"],
            "fee_cost_pct":  t["fee_cost_pct"],
            "fund_cost_pct": t["fund_cost_pct"],
            "net_pnl_pct":   t["net_pnl_pct"],
            "leverage":      leverage,
            "tp_pct":        tp_pct,
            "sl_pct":        sl_pct,
        })

    df_out = pd.DataFrame(rows)

    if output_path:
        df_out.to_csv(output_path, index=False)

    return df_out


def export_ohlcv_for_r(
        df_scored: pd.DataFrame,
        symbol: str,
        output_path: str = "ohlcv_export.csv") -> pd.DataFrame:
    """
    Export a clean OHLCV time series enriched with log-returns and rolling
    volatility for R's regime_hmm.R.

    The two derived features (log_return, rolling_volatility_14) are the input
    signals for the Hidden Markov Model.  Computing them in Python rather than
    R keeps the featurisation logic in one place and avoids timezone / candle-
    alignment issues that can arise from re-reading plain OHLCV in R.

    Parameters
    ----------
    df_scored   : Scored DataFrame from _build_mtf_sentiment_df.
                  Required columns: Time, Close, Volume.
                  High and Low are included if present.
    symbol      : Ticker string, e.g. "BTCUSDT".
    output_path : Destination CSV path.  Pass None to skip writing.

    Returns
    -------
    pd.DataFrame with one row per candle (first row always has NaN log_return).

    CSV Schema (what regime_hmm.R requires)
    ----------------------------------------
    timestamp            str    ISO-8601 UTC  "YYYY-MM-DD HH:MM:SS"
    symbol               str    Ticker string
    close_price          float  Close price
    high_price           float  High price  (0 if absent)
    low_price            float  Low price   (0 if absent)
    volume               float  Traded volume
    log_return           float  ln(close[t] / close[t-1])  (NaN for row 0)
    rolling_volatility_14 float Std of log_return over trailing 14 candles
                                (NaN until 5 candles are available)

    Notes
    -----
    rolling_volatility_14 is NOT annualised here — raw per-candle units.
    R can annualise if needed: multiply by sqrt(periods_per_year).
    The first 13 rows have NaN rolling_volatility_14; regime_hmm.R drops
    these rows before fitting the HMM.
    """
    required = {"Time", "Close", "Volume"}
    if required - set(df_scored.columns):
        return pd.DataFrame()

    df = df_scored.sort_values("Time").reset_index(drop=True)
    if len(df) < 20:
        return pd.DataFrame()

    close = df["Close"].astype(float)

    log_ret = np.log(close / close.shift(1))                # NaN at row 0
    roll_vol = log_ret.rolling(14, min_periods=5).std()     # NaN until 5 candles

    _TS_FMT = "%Y-%m-%d %H:%M:%S"

    def _fmt(ts):
        return ts.strftime(_TS_FMT) if hasattr(ts, "strftime") else str(ts)[:19]

    result = pd.DataFrame({
        "timestamp":              df["Time"].map(_fmt),
        "symbol":                 symbol,
        "close_price":            close.round(8),
        "high_price":             (df["High"].round(8) if "High" in df.columns
                                   else pd.Series(0.0, index=df.index)),
        "low_price":              (df["Low"].round(8) if "Low" in df.columns
                                   else pd.Series(0.0, index=df.index)),
        "volume":                 df["Volume"].astype(float).round(4),
        "log_return":             log_ret.round(8),
        "rolling_volatility_14":  roll_vol.round(8),
    })

    if output_path:
        result.to_csv(output_path, index=False)

    return result


# ── Reverse-mode MAE dataset ──────────────────────────────────────────────────

def extract_reverse_mae_dataset(
        df_scored: pd.DataFrame,
        tp_pct: float         = 5.0,
        threshold: float      = 50.0,
        trigger: float        = 50.0,
        entry_mode: str       = "MTF Sentiment Crossover",
        direction_filter: str = "BOTH",
        output_path: str      = "reverse_mae_data.csv") -> pd.DataFrame:
    """
    Replay Reverse-on-Signal mode with a passive SL (50%) and record the
    Maximum Adverse Excursion (MAE%) for every REV-exit trade.

    MAE = worst intrabar move against the position between entry and REV-exit,
    as a % of entry price.  It is the *minimum SL* that would have kept the
    trade alive.  SL/TP/OPEN trades are excluded — they carry no MAE signal
    for SL optimisation.

    Returned columns: indicator features + direction + mae_pct + hold_candles
                       + entry_time (dropped at training time).
    """
    required = {"Time", "Open", "High", "Low", "Close", "MTF_Score"}
    if required - set(df_scored.columns):
        return pd.DataFrame()

    df = df_scored.sort_values("Time").reset_index(drop=True)
    if len(df) < 10:
        return pd.DataFrame()

    df = _add_price_features(df)

    tp_mult = tp_pct / 100.0
    sl_mult = 0.50          # passive — almost never fires; REV drives all exits

    signals = _detect_signals(df, threshold, trigger, entry_mode)

    highs = df["High"].values
    lows  = df["Low"].values

    _raw_cols     = {"Time", "Open", "High", "Low", "Close", "Volume", "Turnover"}
    _adx_prefixes = ("ADX_", "DI_plus_", "DI_minus_", "DI_Diff_")
    feature_cols  = [c for c in df.columns
                     if c not in _raw_cols
                     and not any(c.startswith(p) for p in _adx_prefixes)
                     and pd.api.types.is_numeric_dtype(df[c])]

    rows              = []
    i                 = 0
    pending_direction = None

    while i < len(df):
        sig = signals.iloc[i]

        if pending_direction is not None:
            entry_sig         = pending_direction
            pending_direction = None
        else:
            if sig not in ("BULL", "BEAR"):
                i += 1
                continue
            if direction_filter != "BOTH" and sig != direction_filter:
                i += 1
                continue
            entry_sig = sig

        entry_price = float(df["Close"].iloc[i])
        outcome     = _find_exit_reverse(df, i, entry_price, entry_sig,
                                         signals, tp_mult, sl_mult)

        if outcome["result"] == "OPEN":
            break

        if outcome["result"] != "REV":
            # TP or SL before reversal — not useful for minimum-SL labeling
            i = outcome["exit_idx"] + 1
            continue

        exit_idx = outcome["exit_idx"]

        if entry_sig == "BULL":
            window  = lows[i + 1: exit_idx + 1]
            worst   = float(window.min()) if len(window) else entry_price
            mae_pct = max(0.0, (entry_price - worst) / entry_price * 100)
        else:
            window  = highs[i + 1: exit_idx + 1]
            worst   = float(window.max()) if len(window) else entry_price
            mae_pct = max(0.0, (worst - entry_price) / entry_price * 100)

        feat = {c: float(df[c].iloc[i]) for c in feature_cols}
        feat["direction"]    = 1 if entry_sig == "BULL" else 0
        feat["entry_time"]   = df["Time"].iloc[i]
        feat["mae_pct"]      = round(mae_pct, 5)
        feat["hold_candles"] = exit_idx - i
        rows.append(feat)

        pending_direction = "BEAR" if entry_sig == "BULL" else "BULL"
        i = exit_idx

    if not rows:
        return pd.DataFrame()

    result_df = pd.DataFrame(rows)
    if output_path:
        result_df.to_csv(output_path, index=False)
    return result_df


# ── Reverse-mode SL grid-search ───────────────────────────────────────────────

def optimize_sl_reverse(
        df_scored: pd.DataFrame,
        sl_values: list,
        tp_pct: float         = 5.0,
        threshold: float      = 50.0,
        trigger: float        = 50.0,
        entry_mode: str       = "MTF Sentiment Crossover",
        direction_filter: str = "BOTH",
        metric: str           = "Expected Value",
        efficiency_pct: float = 0.90,
        progress_cb           = None) -> dict:
    """
    Grid-search over SL values for Reverse-on-Signal mode.

    TP is fixed at tp_pct% as a protective fallback — in normal reverse
    operation the opposite signal fires before TP is ever reached, so TP
    has minimal effect on results.

    Parameters
    ----------
    sl_values      : SL% values to test (e.g. [0.5, 1.0, 1.5, …]).
    tp_pct         : Fixed TP% (default 5.0).
    efficiency_pct : Fraction of peak score an SL must reach to be "efficient"
                     (default 0.90 = within 10% of best).  The efficient SL is
                     the smallest SL that satisfies this threshold.

    Returns
    -------
    {
        "best_sl"       : float  — SL with highest metric score
        "efficient_sl"  : float  — smallest SL within efficiency_pct of best
        "ev_curve"      : list[dict] — {sl, score, win_rate, avg_win_pct,
                                         avg_loss_pct, closed_trades, net_pnl_pct}
        "best_stats"    : dict   — full stats dict for best_sl
        "metric"        : str
    }
    """
    _empty = {"best_sl": None, "efficient_sl": None,
              "ev_curve": [], "best_stats": {}, "metric": metric}

    required = {"Time", "Open", "High", "Low", "Close", "MTF_Score"}
    if required - set(df_scored.columns):
        return _empty

    df = df_scored.sort_values("Time").reset_index(drop=True)
    if len(df) < 10:
        return _empty

    signals_s = _detect_signals(df, threshold, trigger, entry_mode)
    tp_mult   = tp_pct / 100.0

    total      = len(sl_values)
    done       = 0
    ev_curve: list = []
    best_score = -float("inf")
    best_sl    = None
    best_stats: dict = {}

    for sl in sl_values:
        sl_mult = sl / 100.0
        s = _backtest_reverse_fast(df, signals_s, tp_mult, sl_mult, direction_filter)
        done += 1
        if progress_cb:
            progress_cb(done, total)

        if s is None:
            continue

        scored = _score(s, metric)
        ev_curve.append({
            "sl":            sl,
            "score":         round(scored, 4),
            "win_rate":      s["win_rate"],
            "avg_win_pct":   s["avg_win_pct"],
            "avg_loss_pct":  s["avg_loss_pct"],
            "closed_trades": s["closed_trades"],
            "net_pnl_pct":   s["net_pnl_pct"],
        })

        if scored > best_score:
            best_score = scored
            best_sl    = sl
            best_stats = s

    if not ev_curve:
        return _empty

    # Efficient SL: smallest SL whose score >= efficiency_pct × best_score
    threshold_score = efficiency_pct * best_score
    efficient_sl    = best_sl
    for entry in sorted(ev_curve, key=lambda x: x["sl"]):
        if entry["score"] >= threshold_score:
            efficient_sl = entry["sl"]
            break

    return {
        "best_sl":      best_sl,
        "efficient_sl": efficient_sl,
        "ev_curve":     ev_curve,
        "best_stats":   best_stats,
        "metric":       metric,
    }


# ── Phase E2: Ablation harness ────────────────────────────────────────────────


def _ablation_sigma(df: pd.DataFrame, window: int = 30) -> tuple[np.ndarray, float]:
    """Rolling return std (GARCH proxy) and long-run average."""
    pct = df["Close"].pct_change() * 100
    sigma = pct.rolling(window, min_periods=5).std().bfill().fillna(1.0).values
    sigma_bar = float(pct.std(ddof=1)) if len(pct) > 1 else 1.0
    return sigma, sigma_bar


def _ablation_p_trend(df: pd.DataFrame, window: int = 20) -> np.ndarray:
    """20-bar rolling fraction of up-candles as HMM P_trend proxy."""
    up = (df["Close"].diff() > 0).astype(float)
    p_trend = up.rolling(window, min_periods=5).mean().bfill().fillna(0.6)
    return p_trend.values


def _signals_and_sizing(
    df: pd.DataFrame,
    threshold: float,
    trigger: float,
    entry_mode: str,
    qbc: object,
    sigma_t_arr: np.ndarray,
    sigma_bar: float,
    P_trend_arr: np.ndarray,
    p_meta_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the overlay bar-by-bar; return (signals, per-bar sizing factors).

    The sizing factor at bar i is:  m_vol × p_meta_factor × regime_factor,
    floored at qbc.size_floor.  It is consumed by the ablation loop to scale
    each trade's P&L so that all three sizing models have an observable effect.
    """
    qc      = qbc.to_quant_config()
    overlay = QuantOverlay(qc)
    n       = len(df)
    signals = np.full(n, '', dtype=object)
    sizing  = np.ones(n, dtype=float)
    mtf     = df["MTF_Score"].values
    adx_arr = df["ADX_State"].values      if "ADX_State"      in df.columns else np.ones(n)
    gb_arr  = df["Gate_Pass_Bull"].values if "Gate_Pass_Bull" in df.columns else np.ones(n)
    gbe_arr = df["Gate_Pass_Bear"].values if "Gate_Pass_Bear" in df.columns else np.ones(n)

    can_bull = can_bear = False
    for i in range(n):
        v  = float(mtf[i])
        ov = overlay.step(
            s         = v,
            T_base    = trigger,
            sigma_t   = float(sigma_t_arr[i]),
            sigma_bar = sigma_bar,
            P_trend   = float(P_trend_arr[i]),
            p_meta    = float(p_meta_arr[i]),
        )
        sizing[i] = max(ov.m_vol * ov.p_meta_factor * ov.regime_factor,
                        qbc.size_floor)

        if v <= -threshold:
            can_bull = True
        if v >= threshold:
            can_bear = True

        if entry_mode == "MTF Sentiment Crossover":
            if (can_bull and ov.s_hat >= ov.T_t
                    and bool(adx_arr[i]) and bool(gb_arr[i]) and ov.gate_pass):
                signals[i] = "BULL"
                can_bull   = False
            elif (can_bear and ov.s_hat <= -ov.T_t
                    and bool(adx_arr[i]) and bool(gbe_arr[i]) and ov.gate_pass):
                signals[i] = "BEAR"
                can_bear   = False
        else:  # 100% Consensus
            if (can_bull and ov.s_hat >= 100
                    and bool(adx_arr[i]) and bool(gb_arr[i]) and ov.gate_pass):
                signals[i] = "BULL"
                can_bull   = False
            elif (can_bear and ov.s_hat <= -100
                    and bool(adx_arr[i]) and bool(gbe_arr[i]) and ov.gate_pass):
                signals[i] = "BEAR"
                can_bear   = False

    return signals, sizing


def _ablation_stats(pnls: list[float], equity: list[float]) -> dict:
    """Compute ablation metrics from a list of per-trade (size-adjusted) P&Ls."""
    _nan = float("nan")
    if not pnls:
        return {"trade_count": 0, "sharpe": _nan, "mar": _nan,
                "profit_factor": _nan, "max_dd": 0.0, "net_pnl": 0.0}

    arr    = np.array(pnls, dtype=float)
    wins   = arr[arr > 0]
    losses = arr[arr <= 0]

    # Trade-level Sharpe (not annualised — trades are irregular in time)
    std    = float(arr.std(ddof=1)) if len(arr) >= 2 else 0.0
    sharpe = float(arr.mean() / std) if std > 0.0 else _nan

    # Max drawdown
    max_dd = 0.0
    peak   = 0.0
    for v in equity:
        if v > peak:
            peak = v
        dd = peak - v
        if dd > max_dd:
            max_dd = dd

    # MAR = net P&L / max drawdown (simplified; no time-weighting)
    net = equity[-1] if equity else 0.0
    if max_dd > 0.0:
        mar = float(net / max_dd)
    elif net > 0.0:
        mar = float("inf")
    else:
        mar = _nan

    # Profit factor
    gw = float(wins.sum())  if len(wins)   else 0.0
    gl = float(abs(losses.sum())) if len(losses) else 0.0
    if gl > 0.0:
        pf = gw / gl
    elif gw > 0.0:
        pf = float("inf")
    else:
        pf = _nan

    def _r(x: float, n: int) -> float:
        return round(x, n) if (x == x and x != float("inf") and x != float("-inf")) else x

    return {
        "trade_count":   len(pnls),
        "sharpe":        _r(sharpe, 3),
        "mar":           _r(mar, 3),
        "profit_factor": _r(pf, 3),
        "max_dd":        _r(max_dd, 2),
        "net_pnl":       _r(net, 2),
    }


def _run_ablation_config(
    df: pd.DataFrame,
    signals: np.ndarray,
    sizing: np.ndarray,
    tp_pct: float,
    sl_pct: float,
    direction_filter: str,
) -> dict:
    """One-trade-at-a-time backtest loop with per-trade sizing applied to P&L."""
    tp_mult = tp_pct / 100.0
    sl_mult = sl_pct / 100.0
    highs   = df["High"].values
    lows    = df["Low"].values
    closes  = df["Close"].values
    n       = len(df)

    pnls: list[float]   = []
    equity: list[float] = []
    cum = 0.0
    i   = 0

    while i < n:
        sig = signals[i]
        if sig not in ("BULL", "BEAR"):
            i += 1
            continue
        if direction_filter != "BOTH" and sig != direction_filter:
            i += 1
            continue

        sf   = float(sizing[i])
        ep   = float(closes[i])
        tp_p = ep * (1.0 + tp_mult) if sig == "BULL" else ep * (1.0 - tp_mult)
        sl_p = ep * (1.0 - sl_mult) if sig == "BULL" else ep * (1.0 + sl_mult)

        exit_i  = -1
        raw_pnl = 0.0
        for j in range(i + 1, n):
            h, l  = highs[j], lows[j]
            tp_hit = (h >= tp_p) if sig == "BULL" else (l <= tp_p)
            sl_hit = (l <= sl_p) if sig == "BULL" else (h >= sl_p)
            if tp_hit and sl_hit:
                raw_pnl = -(sl_mult * 100.0)
                exit_i  = j
                break
            elif tp_hit:
                raw_pnl =  (tp_mult * 100.0)
                exit_i  = j
                break
            elif sl_hit:
                raw_pnl = -(sl_mult * 100.0)
                exit_i  = j
                break

        if exit_i < 0:          # trade still open at end of data — skip
            i += 1
            continue

        net = raw_pnl * sf
        pnls.append(net)
        cum += net
        equity.append(cum)
        i = exit_i + 1

    return _ablation_stats(pnls, equity)


def run_ablation(
    df_scored: pd.DataFrame,
    tp_pct: float,
    sl_pct: float,
    threshold: float = 50.0,
    trigger: float = 50.0,
    entry_mode: str = "MTF Sentiment Crossover",
    direction_filter: str = "BOTH",
    p_meta_arr: np.ndarray | None = None,
) -> list[dict]:
    """Run the Phase-E ablation matrix on out-of-sample data.

    Configs tested (cumulative):
        none     — all models OFF (baseline; sizing = 1.0 always)
        A        — GARCH vol-targeting   (m_vol ∝ σ̄/σ_t)
        A+B      — + meta-label graded sizing factor
        A+B+C    — + HMM hard gate + graded regime factor
        A+B+C+D  — + Kalman S-score smoother

    The caller must pass the out-of-sample slice of df_scored; this function
    does not perform an IS/OOS split.

    Parameters
    ----------
    df_scored        : Scored DataFrame (MTF_Score + OHLCV required).
    tp_pct / sl_pct  : Take-profit / stop-loss % (e.g. 2.0, 1.0).
    threshold        : Score level that arms can-fire.
    trigger          : Score level that fires entry.
    entry_mode       : "MTF Sentiment Crossover" or "100% Consensus".
    direction_filter : "BOTH" | "BULL" | "BEAR".
    p_meta_arr       : Optional per-bar ML win probability (length == len(df_scored)).
                       When None, 1.0 is used — meta sizing passes through unchanged,
                       and only p_skip-based filtering (if any) has effect.

    Returns
    -------
    list[dict] — one row per config — with keys:
        config, trade_count, sharpe, mar, profit_factor, max_dd, net_pnl
    """
    from quant_config import ABLATION_CONFIGS

    required = {"Time", "High", "Low", "Close", "MTF_Score"}
    missing  = required - set(df_scored.columns)
    if missing:
        raise ValueError(f"run_ablation: missing columns {missing}")

    df = df_scored.sort_values("Time").reset_index(drop=True)
    if len(df) < 10:
        raise ValueError("run_ablation: need at least 10 candles.")

    n = len(df)
    sigma_t_arr, sigma_bar = _ablation_sigma(df)
    P_trend_arr = _ablation_p_trend(df)
    _p_meta     = p_meta_arr if p_meta_arr is not None else np.ones(n, dtype=float)

    rows: list[dict] = []
    for label, qbc in ABLATION_CONFIGS:
        sigs, sizing = _signals_and_sizing(
            df, threshold, trigger, entry_mode, qbc,
            sigma_t_arr, sigma_bar, P_trend_arr, _p_meta,
        )
        stats = _run_ablation_config(df, sigs, sizing, tp_pct, sl_pct, direction_filter)
        rows.append({"config": label, **stats})

    return rows


def format_ablation_table(rows: list[dict]) -> str:
    """Format run_ablation() results as a fixed-width text table."""
    if not rows:
        return "(ablation: no results)"

    header = (
        f"{'Config':<10} {'Trades':>7} {'Sharpe':>8} {'MAR':>8} "
        f"{'PF':>7} {'MaxDD%':>8} {'NetPnL%':>9}"
    )
    sep   = "-" * len(header)
    lines = [sep, header, sep]

    def _f(v: float, spec: str) -> str:
        if v != v:              return "     NaN"
        if v == float("inf"):   return "     inf"
        if v == float("-inf"):  return "    -inf"
        return format(v, spec)

    for r in rows:
        lines.append(
            f"{r['config']:<10} {r['trade_count']:>7} "
            f"{_f(r['sharpe'],        '>8.3f')} "
            f"{_f(r['mar'],           '>8.3f')} "
            f"{_f(r['profit_factor'], '>7.3f')} "
            f"{_f(r['max_dd'],        '>8.2f')} "
            f"{_f(r['net_pnl'],       '>9.2f')}"
        )
    lines.append(sep)
    return "\n".join(lines)


# ── TP/SL Optimizer ───────────────────────────────────────────────────────────

def _score(stats: dict, metric: str) -> float:
    """Convert a stats dict to a single comparable score."""
    closed = stats.get("closed_trades", 0)
    if closed < 5:          # too few trades — penalise heavily
        return -9999.0
    wr   = stats.get("win_rate", 0) / 100
    aw   = stats.get("avg_win_pct",  0)
    al   = stats.get("avg_loss_pct", 0)
    pf   = stats.get("profit_factor", 0)
    net  = stats.get("net_pnl_pct",  0)
    dd   = stats.get("max_drawdown",  0.1) or 0.1   # floor at 0.1 to avoid div/0

    if metric == "Best Return / Min Drawdown":
        # Primary metric: maximise return, minimise drawdown, weighted by win rate
        # (Net P&L / Max Drawdown) × Win Rate — balances all three objectives
        return (net / dd) * wr
    if metric == "Expected Value":
        return wr * aw - (1 - wr) * al
    if metric == "Profit Factor":
        return pf if pf != float("inf") else 99.0
    if metric == "Win Rate":
        return wr * 100
    if metric == "Net P&L":
        return net
    # default
    return (net / dd) * wr


def optimize_tp_sl(df_scored: pd.DataFrame,
                   tp_values: list, sl_values: list,
                   threshold: float = 50.0, trigger: float = 50.0,
                   entry_mode: str = "MTF Sentiment Crossover",
                   metric: str = "Expected Value",
                   progress_cb=None,
                   reverse: bool = False) -> dict:
    """
    Grid-search over all (TP%, SL%) combinations for BULL, BEAR, and BOTH.

    Parameters
    ----------
    df_scored   : Pre-scored DataFrame (same as run_backtest).
    tp_values   : List of TP% values to test  (e.g. [1.0, 1.5, 2.0, ...]).
    sl_values   : List of SL% values to test  (e.g. [0.5, 1.0, 1.5, ...]).
    metric      : Optimisation target — one of:
                  "Expected Value", "Profit Factor", "Win Rate",
                  "Net P&L", "Calmar (P&L / DD)".
    progress_cb : Optional callable(done, total) for progress updates.

    Returns
    -------
    dict with:
        "best"        : { "BULL": {...}, "BEAR": {...}, "BOTH": {...} }
        "all_results" : flat list of every tested combination
        "metric"      : the metric used
    """
    directions = ["BULL", "BEAR", "BOTH"]
    _empty     = {"best": {d: None for d in directions},
                  "all_results": [], "metric": metric}

    required = {"Time", "Open", "High", "Low", "Close", "MTF_Score"}
    if required - set(df_scored.columns):
        return _empty

    df = df_scored.sort_values("Time").reset_index(drop=True)
    if len(df) < 10:
        return _empty

    # Pre-compute signals ONCE — the most expensive step, independent of TP/SL
    signals_s   = _detect_signals(df, threshold, trigger, entry_mode)
    signals_arr = signals_s.values
    highs  = df["High"].values
    lows   = df["Low"].values
    closes = df["Close"].values

    combos      = [(tp, sl) for tp in tp_values for sl in sl_values]
    total       = len(combos) * len(directions)
    done        = 0
    all_results = []
    best: dict  = {d: None for d in directions}

    for tp, sl in combos:
        tp_mult = tp / 100
        sl_mult = sl / 100
        for direction in directions:
            if reverse:
                s = _backtest_reverse_fast(df, signals_s, tp_mult, sl_mult, direction)
            else:
                s = _backtest_fast(signals_arr, highs, lows, closes,
                                   tp_mult, sl_mult, direction)
            done += 1
            if progress_cb:
                progress_cb(done, total)

            if s is None:
                continue

            scored = _score(s, metric)
            entry  = {"tp": tp, "sl": sl, "direction": direction,
                      "score": scored, "stats": s}
            all_results.append(entry)

            if best[direction] is None or scored > best[direction]["score"]:
                best[direction] = entry

    return {"best": best, "all_results": all_results, "metric": metric}
