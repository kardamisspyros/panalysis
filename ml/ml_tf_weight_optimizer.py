"""
ml_tf_weight_optimizer.py  —  Timeframe Weight Optimizer (ML)
==============================================================
Learns which combination of timeframe signal scores historically leads to
the highest probability of a successful trade, then expresses that as an
optimised percentage weight for each timeframe.

Why two models?
---------------
Logistic Regression (primary — recommended)
    Assumes each TF contributes *linearly* to the probability of success.
    Its coefficients directly represent "how strongly does TF X confirm a
    winning trade?".  Fast, stable, easy to interpret, and rarely overfits
    with the number of trades typical in crypto backtests.

Random Forest (secondary — cross-check)
    Handles non-linear and correlated TF interactions.
    Feature importances show how much each TF *reduces prediction entropy*
    (Gini criterion) when classifying winning vs losing trades.
    Use to validate LR — if both models rank TFs the same way, the result
    is robust.  Strong disagreement means signal quality is noisy.

Pipeline
--------
1.  build_tf_feature_matrix(engine, ...)
        Runs _build_mtf_sentiment_df once per active TF with only that TF's
        rules, giving an isolated per-TF MTF_Score aligned to base candles.
        A shared price cache avoids redundant Bybit API calls.

2.  build_trade_labels(trades, feature_matrix)
        Joins each trade's entry timestamp to the feature matrix.
        Direction-aware sign flip: for BEAR trades the feature signs are
        inverted so the model always sees "high feature = confirms direction".
        Label: 1 = net_pnl_pct > 0 (profitable), 0 = losing.

3.  TFWeightOptimizer.fit(X, y, tfs)
        Trains both models with TimeSeriesSplit cross-validation so
        chronological order is strictly preserved (no look-ahead bias).
        Extracts and normalises weights to percentages that sum to 100.

4.  TFWeightOptimizer.get_weights()
        Returns {"15": 35.2, "60": 44.1, "240": 20.7} — ready to use as
        multipliers when composing the MTF_Score in the waterfall.

Standalone usage (plug in your own data)
-----------------------------------------
    import pandas as pd
    import numpy as np
    from ml_tf_weight_optimizer import TFWeightOptimizer, build_trade_labels

    # Build X manually: rows = trades, columns = per-TF scores at entry
    # Shape: (n_trades, n_timeframes)
    X = np.array([
        [score_15_at_entry1, score_60_at_entry1, score_240_at_entry1],
        [score_15_at_entry2, score_60_at_entry2, score_240_at_entry2],
        # ...
    ])
    y   = np.array([1, 0, 1, ...])      # 1 = winning trade, 0 = losing
    tfs = ["15", "60", "240"]           # must match column order of X

    opt = TFWeightOptimizer(asset="BTCUSDT")
    result = opt.fit(X, y, tfs)
    print(result["lr_weights"])         # {"15": 35.2, "60": 44.1, "240": 20.7}
    print(opt.summary())

Engine-integrated usage
------------------------
    result = run_full_pipeline(
        engine          = self,         # BotEngineMixin instance
        asset           = "BTCUSDT",
        chart_tf        = "15",
        rules_snap      = self._snapshot_rules(),
        gate_rules_snap = self._snapshot_gate_rules(),
        limit           = 1000,
        fetch_candles   = 1500,
        backtest_params = {
            "tp_pct":          2.0,
            "sl_pct":          1.0,
            "threshold":       50,
            "trigger":         50,
            "entry_mode":      "MTF Sentiment Crossover",
        },
    )
    print(result["summary"])

File layout
-----------
    ml_tf_weights_{ASSET}.pkl           <- trained LR + RF models
    ml_tf_weights_meta_{ASSET}.json     <- weights, metrics, TF list
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("QuantBot.MLTFWeightOptimizer")

from app_paths import MODELS_DIR as _MODEL_DIR
_MIN_TRADES = 30        # minimum trades required for reliable training
_HORIZONS   = [6, 12, 18, 24]  # alpha-decay horizon sweep (candles)


# ── Timeframe helpers ─────────────────────────────────────────────────────────

def _tf_to_minutes(tf: str) -> int:
    """Convert a timeframe string to minutes for consistent sorting."""
    mapping = {
        "1": 1, "3": 3, "5": 5, "15": 15, "30": 30,
        "60": 60, "120": 120, "240": 240, "D": 1440,
        "W": 10080, "M": 43200,
    }
    return mapping.get(str(tf), 9999)


# ── Feature matrix builder ────────────────────────────────────────────────────

def build_tf_feature_matrix(
    engine,
    asset:           str,
    chart_tf:        str,
    rules_snap:      list,
    gate_rules_snap: list,
    limit:           int,
    fetch_candles:   int,
) -> pd.DataFrame:
    """
    Compute an isolated per-TF score column for every active timeframe.

    For each unique TF referenced by *active* rules, this function calls
    engine._build_mtf_sentiment_df with ONLY that TF's rules, so the
    resulting MTF_Score reflects only that timeframe's contribution.

    A shared price-data cache is passed across all per-TF calls so Bybit
    API data is fetched only once per (symbol, timeframe) pair.

    Parameters
    ----------
    engine          : BotEngineMixin instance
    asset           : Symbol, e.g. "BTCUSDT"
    chart_tf        : Base timeframe for output candle alignment, e.g. "15"
    rules_snap      : List of _FakeVar-wrapped rule dicts from _snapshot_rules()
    gate_rules_snap : List of _FakeVar-wrapped gate rule dicts
    limit           : Number of candles to retain in the output
    fetch_candles   : Total candles to fetch (limit + warmup)

    Returns
    -------
    pd.DataFrame
        Index  : candle Time (pd.Timestamp)
        Columns: "score_{tf}" for each active TF  (e.g. "score_15", "score_60")
        NaN rows are dropped (indicator warmup at start of series).
    """
    # Collect every unique TF that at least one active rule references,
    # sorted from shortest to longest period for readability.
    active_tfs = sorted(
        {r["tf"].get() for r in rules_snap if r["active"].get() == 1},
        key=_tf_to_minutes,
    )
    if not active_tfs:
        logger.warning("build_tf_feature_matrix: no active rules — nothing to score")
        return pd.DataFrame()

    # A single shared cache avoids re-fetching the same price data across
    # multiple _build_mtf_sentiment_df calls.  The engine populates it as
    # a side effect; subsequent calls with the same (asset, tf, limit) key
    # return the cached result immediately.
    shared_cache: dict = {}
    per_tf_series: dict[str, pd.Series] = {}

    for tf in active_tfs:
        # Isolate rules that belong exclusively to this timeframe
        tf_rules = [
            r for r in rules_snap
            if r["active"].get() == 1 and r["tf"].get() == tf
        ]
        if not tf_rules:
            continue

        # Gate rules: keep only those whose gate_tf matches this TF.
        # This ensures gate filtering is per-TF consistent.
        tf_gate_rules = [
            g for g in gate_rules_snap
            if (g["active"].get() == 1
                and hasattr(g.get("gate_tf"), "get")
                and g["gate_tf"].get() == tf)
        ]

        try:
            df_tf = engine._build_mtf_sentiment_df(
                asset, chart_tf, fetch_candles, shared_cache,
                rules_snap      = tf_rules,
                gate_rules_snap = tf_gate_rules,
            )
        except Exception as exc:
            logger.warning(
                "build_tf_feature_matrix: TF=%s failed — %s", tf, exc)
            continue

        if df_tf.empty or "MTF_Score" not in df_tf.columns:
            continue

        # Trim to the requested candle window (drop warmup prefix)
        df_tf = df_tf.tail(limit).copy()

        # Use the Time column as the join key so all TFs align on the same
        # chart candle timestamps.
        if "Time" in df_tf.columns:
            df_tf = df_tf.set_index("Time")

        per_tf_series[f"score_{tf}"] = df_tf["MTF_Score"].rename(f"score_{tf}")

    if not per_tf_series:
        logger.warning("build_tf_feature_matrix: all TF runs produced empty data")
        return pd.DataFrame()

    # Concatenate all TF score columns on the shared Time index
    feature_df = pd.concat(per_tf_series.values(), axis=1)

    # Drop any candle where at least one TF has a NaN (indicator warmup gaps)
    feature_df = feature_df.dropna()

    logger.info(
        "build_tf_feature_matrix: %d candles × %d TFs (%s)",
        len(feature_df), len(feature_df.columns),
        ", ".join(feature_df.columns.tolist()),
    )
    return feature_df


# ── Trade label builder ───────────────────────────────────────────────────────

def build_trade_labels(
    trades:          list,
    feature_matrix:  pd.DataFrame,
    direction_aware: bool = True,
    continuous:      bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Join trade entries to the feature matrix and produce ML training arrays.

    Direction-aware sign normalisation:
        A BULL trade succeeds when scores are POSITIVE (bullish).
        A BEAR trade succeeds when scores are NEGATIVE (bearish).
        BEAR trade feature rows are multiplied by -1 so the model always
        learns "higher feature value → stronger directional confirmation".

    Parameters
    ----------
    trades          : List of trade dicts.
                      Required keys: "entry_time", "direction", "net_pnl_pct"
                      Optional key : "result" — "OPEN" trades are skipped.
    feature_matrix  : Output of build_tf_feature_matrix() (Time-indexed).
    direction_aware : Apply BEAR sign flip (default True, recommended).
    continuous      : If True, y contains raw % returns (float) instead of
                      binary 0/1.  Use with Ridge regression.
                      net_pnl_pct from build_price_move_labels is already
                      direction-aware: positive = signal direction confirmed.

    Returns
    -------
    X   : np.ndarray, shape (n_signals, n_tfs).  Feature matrix.
    y   : np.ndarray, shape (n_signals,).
          float (continuous=True) or int 0/1 (continuous=False).
    tfs : list of TF name strings matching columns of X.
    """
    if feature_matrix.empty:
        logger.warning("build_trade_labels: empty feature matrix")
        return np.empty((0, 0)), np.empty(0, dtype=float if continuous else int), []

    tf_cols = list(feature_matrix.columns)
    tfs     = [c.replace("score_", "") for c in tf_cols]

    rows_X: list[np.ndarray] = []
    rows_y: list[float]      = []
    skipped = 0

    for trade in trades:
        if trade.get("result") == "OPEN":
            skipped += 1
            continue

        entry_time = pd.Timestamp(trade["entry_time"])
        direction  = str(trade.get("direction", "BULL")).upper()
        net_pnl    = float(trade.get("net_pnl_pct", 0.0))

        valid_idx = feature_matrix.index[feature_matrix.index <= entry_time]
        if valid_idx.empty:
            skipped += 1
            continue
        nearest = valid_idx[-1]

        row = feature_matrix.loc[nearest, tf_cols].values.astype(float)

        if direction_aware and direction == "BEAR":
            row = -row

        rows_X.append(row)
        rows_y.append(net_pnl if continuous else (1 if net_pnl > 0 else 0))

    if not rows_X:
        logger.warning("build_trade_labels: no signals matched to features")
        return np.empty((0, 0)), np.empty(0, dtype=float if continuous else int), tfs

    X = np.array(rows_X, dtype=float)
    y = np.array(rows_y, dtype=float if continuous else int)

    if continuous:
        logger.info(
            "build_trade_labels: %d signals  mean_return=%.3f%%  skipped=%d  tfs=%s",
            len(y), float(y.mean()), skipped, tfs,
        )
    else:
        logger.info(
            "build_trade_labels: %d signals  win_rate=%.1f%%  skipped=%d  tfs=%s",
            len(y), float(y.mean() * 100), skipped, tfs,
        )
    return X, y, tfs


# ── MTF continuation label builder ───────────────────────────────────────────

def build_mtf_continuation_labels(
    df:              pd.DataFrame,
    threshold:       int,
    trigger:         float,
    entry_mode:      str,
    direction_filter: str = "BOTH",
    forward_candles: int  = 10,
) -> list:
    """
    Label each signal entry by whether MTF_Score continued in the signal
    direction over the next `forward_candles` candles.

    This replaces price-based TP/SL labeling: instead of asking "did price
    hit TP or SL?", we ask "did the market's own MTF score reinforce the
    signal direction after entry?".

    Parameters
    ----------
    df              : Scored DataFrame from _build_mtf_sentiment_df.
                      Must contain "MTF_Score" and either "Time" column or
                      a DatetimeIndex.
    threshold       : Signal threshold (same as waterfall).
    trigger         : Signal trigger (same as waterfall).
    entry_mode      : Entry mode string (same as waterfall).
    direction_filter: "BULL", "BEAR", or "BOTH".
    forward_candles : How many candles after signal to measure MTF direction.

    Returns
    -------
    list of dicts with keys: "entry_time", "direction", "net_pnl_pct", "result"
        net_pnl_pct = +1.0 if MTF moved in signal direction (WIN), -1.0 if not.
        (Fake trade format so build_trade_labels() can be reused unchanged.)
    """
    from strategy_backtest import _detect_signals

    signals = _detect_signals(df, threshold, trigger, entry_mode)
    scores  = df["MTF_Score"].values

    if "Time" in df.columns:
        times = df["Time"].values
    else:
        times = df.index.values

    fake_trades = []
    prev_sig    = ""

    for i, sig in enumerate(signals):
        # Only label candles where a new signal fires (transition point)
        if not sig or sig == prev_sig:
            prev_sig = sig
            continue

        if direction_filter != "BOTH" and sig != direction_filter:
            prev_sig = sig
            continue

        fwd_end = min(i + 1 + forward_candles, len(scores))
        if fwd_end <= i + 1:
            prev_sig = sig
            continue

        mean_future = float(np.mean(scores[i + 1 : fwd_end]))

        # WIN = MTF score is on the correct side of 0 after the signal
        # (positive = net bullish rules active, negative = net bearish)
        if sig == "BULL":
            win = mean_future > 0
        else:
            win = mean_future < 0

        fake_trades.append({
            "entry_time":  pd.Timestamp(times[i]),
            "direction":   sig,
            "net_pnl_pct": 1.0 if win else -1.0,
            "result":      "CLOSED",
        })

        prev_sig = sig

    logger.info(
        "build_mtf_continuation_labels: %d signals  win_rate=%.1f%%  forward=%d candles",
        len(fake_trades),
        (sum(1 for t in fake_trades if t["net_pnl_pct"] > 0) / len(fake_trades) * 100)
        if fake_trades else 0.0,
        forward_candles,
    )
    return fake_trades


# ── Price-move label builder ──────────────────────────────────────────────────

def build_price_move_labels(
    df:              pd.DataFrame,
    threshold:       int,
    trigger:         float,
    entry_mode:      str,
    direction_filter: str = "BOTH",
    forward_candles: int  = 10,
) -> list:
    """
    Label each signal entry by the actual % price move over the next
    `forward_candles` candles.

    For a BULL signal: win = Close[i+N] > Close[i]
    For a BEAR signal: win = Close[i+N] < Close[i]

    net_pnl_pct is the signed % return in the signal's direction, so
    build_trade_labels() can reuse its `net_pnl > 0` win criterion unchanged.
    """
    from strategy_backtest import _detect_signals

    if "Close" not in df.columns:
        logger.warning("build_price_move_labels: 'Close' column missing — falling back to MTF continuation")
        return build_mtf_continuation_labels(df, threshold, trigger, entry_mode, direction_filter, forward_candles)

    signals = _detect_signals(df, threshold, trigger, entry_mode)
    closes  = df["Close"].values

    if "Time" in df.columns:
        times = df["Time"].values
    else:
        times = df.index.values

    n           = len(closes)
    fake_trades = []
    prev_sig    = ""

    for i, sig in enumerate(signals):
        if not sig or sig == prev_sig:
            prev_sig = sig
            continue

        if direction_filter != "BOTH" and sig != direction_filter:
            prev_sig = sig
            continue

        fwd_idx = min(i + forward_candles, n - 1)
        if fwd_idx <= i:
            prev_sig = sig
            continue

        entry_price  = float(closes[i])
        future_price = float(closes[fwd_idx])
        if entry_price == 0:
            prev_sig = sig
            continue

        raw_pct = (future_price - entry_price) / entry_price * 100

        # Make net_pnl_pct direction-aware: positive = signal direction confirmed
        if sig == "BULL":
            net_pnl_pct = raw_pct
        else:
            net_pnl_pct = -raw_pct

        fake_trades.append({
            "entry_time":  pd.Timestamp(times[i]),
            "direction":   sig,
            "net_pnl_pct": net_pnl_pct,
            "result":      "CLOSED",
        })

        prev_sig = sig

    wins = sum(1 for t in fake_trades if t["net_pnl_pct"] > 0)
    logger.info(
        "build_price_move_labels: %d signals  win_rate=%.1f%%  forward=%d candles",
        len(fake_trades),
        (wins / len(fake_trades) * 100) if fake_trades else 0.0,
        forward_candles,
    )
    return fake_trades


# ── Raw-candle feature builder (new architecture) ────────────────────────────

def build_ml_features(
    engine,
    asset:           str,
    chart_tf:        str,
    rules_snap:      list,
    gate_rules_snap: list,
    limit:           int,
    fetch_candles:   int,
    horizons:        list = None,
) -> tuple:
    """
    Build feature matrix X and per-horizon targets from ALL candles.

    Each active rule becomes one column in X:
        +1.0  rule condition fires bullish at this candle
        -1.0  rule condition fires bearish (inverted condition)
         0.0  indicator not yet warmed up or exactly at boundary

    Higher-TF rules are forward-filled to chart_tf resolution inside
    _build_mtf_sentiment_df — no look-ahead bias introduced here.

    The last max(horizons) rows are dropped because those candles have no
    forward data yet for all horizons (alpha-decay clean-up).

    Returns
    -------
    X             : np.ndarray (n_candles, n_rules)
    y_dict        : dict[int, np.ndarray]  — {horizon: forward_return_%}
    feature_names : list[str]  — one name per column, e.g. "r0_60_MACD"
    feature_tfs   : list[str]  — TF string parallel to feature_names
    """
    if horizons is None:
        horizons = _HORIZONS
    shared_cache: dict = {}

    active_rules = [
        r for r in rules_snap
        if r.get("active", type("_", (), {"get": lambda s: 0})()).get() == 1
        and not r.get("_placeholder")
    ]
    if not active_rules:
        logger.warning("build_ml_features: no active rules")
        return np.empty((0, 0)), {}, [], []

    # ── Base OHLCV: first call populates the shared price cache ──────────────
    # Passing the full rules_snap ensures _build_mtf_sentiment_df fetches all
    # TF data it needs and stores them in shared_cache for the per-rule calls.
    try:
        df_base = engine._build_mtf_sentiment_df(
            asset, chart_tf, fetch_candles, shared_cache,
            rules_snap      = rules_snap,
            gate_rules_snap = gate_rules_snap,
        )
    except Exception as exc:
        logger.error("build_ml_features: base fetch failed — %s", exc)
        return np.empty((0, 0)), {}, [], []

    if df_base is None or df_base.empty or "Close" not in df_base.columns:
        return np.empty((0, 0)), {}, [], []

    df_base = df_base.sort_values("Time").tail(limit).reset_index(drop=True)
    time_vals = pd.to_datetime(df_base["Time"].values)
    closes    = df_base["Close"].values.astype(float)
    n         = len(closes)

    max_horizon = max(horizons)
    if n <= max_horizon:
        logger.warning(
            "build_ml_features: only %d candles, need > %d (max horizon)",
            n, max_horizon)
        return np.empty((0, 0)), {}, [], []

    # ── Per-rule feature columns ──────────────────────────────────────────────
    feature_arrays: list  = []
    feature_names:  list  = []
    feature_tfs:    list  = []

    for i, rule in enumerate(active_rules):
        tf  = rule["tf"].get()
        ind = rule["ind"].get()

        try:
            df_rule = engine._build_mtf_sentiment_df(
                asset, chart_tf, fetch_candles, shared_cache,
                rules_snap      = [rule],
                gate_rules_snap = [],
            )
        except Exception as exc:
            logger.warning(
                "build_ml_features: rule %d (%s/%s) skipped — %s", i, tf, ind, exc)
            continue

        if df_rule is None or df_rule.empty or "MTF_Score" not in df_rule.columns:
            logger.warning(
                "build_ml_features: rule %d (%s/%s) returned no score", i, tf, ind)
            continue

        df_rule = df_rule.sort_values("Time").reset_index(drop=True)

        # Reindex to the base chart_tf time grid and explicitly ffill.
        #
        # Why reindex + ffill instead of a dict lookup?
        #   A 60m rule on a 5m chart produces one score per 60m candle.
        #   Every 5m candle inside that 60m window must carry the *same*
        #   score forward — that is the definition of "no look-ahead" for
        #   higher TF data.  A dict .get(t, 0.0) would silently zero out
        #   any 5m timestamp that isn't an exact 60m boundary, which would
        #   corrupt the feature with false "neutral" readings.
        #   ffill() is the only correct operation here.
        #
        # fillna(0.0) covers only the warmup prefix (before the first
        # valid indicator reading) — not inter-bar gaps.
        score_series = (
            df_rule.set_index(pd.to_datetime(df_rule["Time"]))["MTF_Score"]
            .reindex(pd.DatetimeIndex(time_vals))
            .ffill()
            .fillna(0.0)
        )
        # MTF_Score for a single rule ∈ {-100, 0, +100} → normalise to {-1, 0, +1}
        arr = score_series.values.astype(float) / 100.0

        feature_arrays.append(arr)
        feature_names.append(f"r{i}_{tf}_{ind}")
        feature_tfs.append(tf)

    if not feature_arrays:
        logger.error("build_ml_features: all rules produced empty features")
        return np.empty((0, 0)), {}, [], []

    X_full = np.column_stack(feature_arrays)   # (n, n_features)

    # ── Drop last max_horizon rows (no future data for the largest horizon) ──
    # valid_mask[i] = True  iff  Close[i + max_horizon] exists
    valid_mask = np.isfinite(X_full).all(axis=1)
    valid_mask[n - max_horizon:] = False
    valid_idx = np.where(valid_mask)[0]

    X = X_full[valid_mask]

    # ── Per-horizon forward return targets ───────────────────────────────────
    # y[i] = (Close[i+hn] - Close[i]) / Close[i] * 100  for each horizon hn
    # All valid_idx + hn are guaranteed in-bounds since valid_idx < n-max_horizon
    y_dict: dict = {}
    for hn in horizons:
        denom     = np.where(closes[valid_idx] != 0, closes[valid_idx], 1.0)
        y_dict[hn] = (closes[valid_idx + hn] - closes[valid_idx]) / denom * 100

    logger.info(
        "build_ml_features: %d candles × %d rule-features  "
        "horizons=%s  TFs=%s",
        len(X), len(feature_names), horizons,
        sorted(set(feature_tfs), key=_tf_to_minutes),
    )
    return X, y_dict, feature_names, feature_tfs


# ── Weight extraction helper ─────────────────────────────────────────────────

def _coefs_to_tf_weights(
    raw_coefs:   np.ndarray,
    feature_tfs: list,
    unique_tfs:  list,
) -> dict:
    """
    Convert a per-rule coefficient array to per-TF percentage weights.

    Three-step algorithm
    --------------------
    1. |coef_i|  — caller must pass absolute values already.
    2. Group-sum — for each TF, sum all |coef_i| whose rule belongs to that TF.
    3. Normalize — divide each TF sum by the grand total of all |coef_i|,
                   then multiply by 100.  Result is a dict that sums to 100 %.

    Parameters
    ----------
    raw_coefs   : 1-D array of |coef_i| (length = n_features)
    feature_tfs : list of TF strings parallel to raw_coefs (length = n_features)
    unique_tfs  : ordered list of unique TF strings (determines output key order)

    Returns
    -------
    dict {tf: percentage}  — values sum to exactly 100.0 (after rounding ≈ 100).
    Equal weights are returned when the grand total is zero.
    """
    n_unique = len(unique_tfs)

    # Step 2 — group-sum: |coef| contributions per TF
    tf_sums: dict[str, float] = {}
    for _tf in unique_tfs:
        idxs = [j for j, ft in enumerate(feature_tfs) if ft == _tf]
        tf_sums[_tf] = float(raw_coefs[idxs].sum()) if idxs else 0.0

    # Step 3 — normalize to percentages
    grand_total = sum(tf_sums.values())
    if grand_total <= 0.0:
        equal = round(100.0 / n_unique, 2) if n_unique else 0.0
        return {_tf: equal for _tf in unique_tfs}

    weights = {
        _tf: round(tf_sums[_tf] / grand_total * 100.0, 2)
        for _tf in unique_tfs
    }

    # Verify — rounding can push the sum slightly off 100; log if the gap is large
    w_sum = sum(weights.values())
    if abs(w_sum - 100.0) > 0.5:
        logger.warning(
            "_coefs_to_tf_weights: weights sum to %.4f%% (expected ~100%%)", w_sum)

    return weights


# ── Main optimizer class ──────────────────────────────────────────────────────

class TFWeightOptimizer:
    """
    Trains Logistic Regression + Random Forest to quantify each timeframe's
    contribution to trade success, expressed as percentage weights.

    Attributes set after fit()
    --------------------------
    lr_weights : dict {tf_name: pct}  — from Logistic Regression
    rf_weights : dict {tf_name: pct}  — from Random Forest
    metrics    : dict with cross-validation accuracy and AUC scores
    is_trained : bool

    Parameters
    ----------
    asset    : Symbol used for saving/loading per-asset model files.
    cv_folds : Number of TimeSeriesSplit folds.  5 is standard; reduce to 3
               if you have fewer than ~60 signals.
    lr_C     : Inverse regularisation strength for Logistic Regression.
               Smaller C → stronger regularisation → sparser weights.
               Start at 1.0; lower to 0.1 if many TFs are used.
    """

    @staticmethod
    def _sanitize_mode(entry_mode: str) -> str:
        m = entry_mode.lower()
        if "crossover" in m:  return "crossover"
        if "pullback"  in m:  return "pullback"
        if "reverse"   in m:  return "reverse"
        return "custom"

    def __init__(
        self,
        asset:      str   = "default",
        entry_mode: str   = "",
        chart_tf:   str   = "",
        cv_folds:   int   = 5,
        lr_C:       float = 1.0,
    ) -> None:
        self.asset      = asset.upper().replace("/", "_")
        self.entry_mode = entry_mode
        self.chart_tf   = str(chart_tf)
        self.cv_folds   = cv_folds
        self.lr_C       = lr_C

        # Build a unique key: asset_mode_tf  (mode/tf may be blank for legacy files)
        _mode = self._sanitize_mode(entry_mode) if entry_mode else ""
        _tf   = self.chart_tf.replace(" ", "").replace("/", "") if self.chart_tf else ""
        _suffix = f"_{_mode}_{_tf}" if (_mode and _tf) else ""
        self._key = f"{self.asset}{_suffix}"

        # Trained model objects (sklearn Pipelines)
        self.lr_model     = None
        self.rf_model     = None

        # Outputs
        self.tfs:                    list[str]        = []
        self.lr_weights:             dict[str, float] = {}
        self.rf_weights:             dict[str, float] = {}
        self.rule_weights:           dict[str, float] = {}   # per-rule |coef| %
        self.direction_check:        dict             = {}   # per-rule signed coef + alignment
        self.persistence_weights:    dict[str, float] = {}
        self.metrics:                dict             = {}
        self.is_trained:             bool             = False
        self.has_persistence_weights: bool            = False

        self._model_path = str(_MODEL_DIR / f"ml_tf_weights_{self._key}.pkl")
        self._meta_path  = str(_MODEL_DIR / f"ml_tf_weights_meta_{self._key}.json")

        self._try_load()

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(
        self,
        X:           np.ndarray,
        y:           np.ndarray,
        tfs:         list[str],
        feature_tfs: Optional[list] = None,
        _persist:    bool           = True,
    ) -> dict:
        """
        Train both ML models and extract normalised TF weights.

        Parameters
        ----------
        X           : Feature matrix (n_samples, n_features).
                      Old mode : one column per TF (per-TF aggregate score).
                      Raw mode : one column per rule ({-1, 0, +1} values).
        y           : Continuous target (n_samples,) — forward return %.
        tfs         : Column names for X.
                      Old mode : TF strings ("15", "60", …).
                      Raw mode : feature names ("r0_60_MACD", …).
        feature_tfs : Parallel list of TF strings for each column in X.
                      When provided, Ridge/RF coefficients are aggregated
                      to TF level for use in the MTF scoring engine.
                      None = old behaviour (tfs already are TF strings).

        Returns
        -------
        dict with keys:
            "lr_weights"  {tf: pct} from Ridge (aggregated to TF level)
            "rf_weights"  {tf: pct} from Random Forest (aggregated to TF level)
            "metrics"     cross-validation scores and dataset stats
            "tfs"         ordered list of TF strings
        """
        # Deferred imports — sklearn not needed until training time
        from sklearn.linear_model    import RidgeCV
        from sklearn.ensemble        import RandomForestRegressor
        from sklearn.preprocessing   import StandardScaler
        from sklearn.model_selection import TimeSeriesSplit, cross_val_score
        from sklearn.pipeline        import Pipeline

        # ── Input validation ──────────────────────────────────────────────────
        if len(X) < _MIN_TRADES:
            raise ValueError(
                f"Only {len(X)} labelled signals — need at least {_MIN_TRADES}. "
                f"Increase the candle limit or lower the signal threshold."
            )
        if X.shape[1] != len(tfs):
            raise ValueError(
                f"X has {X.shape[1]} columns but tfs has {len(tfs)} entries."
            )

        # Replace any NaN with the column median
        nan_mask = np.isnan(X)
        if nan_mask.any():
            col_medians = np.nanmedian(X, axis=0)
            X = X.copy()
            for col_idx in range(X.shape[1]):
                X[nan_mask[:, col_idx], col_idx] = col_medians[col_idx]

        self.tfs = list(tfs)
        n_signals = len(y)
        n_tfs     = len(tfs)

        # ── CV split sizes ────────────────────────────────────────────────────
        # Outer n_folds: used by cross_val_score for unbiased evaluation.
        # Inner n_folds: used by RidgeCV for alpha selection on each train fold.
        # Both clamped so every test / inner-test fold has ≥ 2 samples.
        n_folds       = max(2, min(self.cv_folds, n_signals // 2))
        n_folds_inner = max(2, min(5,             n_signals // 10))
        cv       = TimeSeriesSplit(n_splits=n_folds)
        cv_inner = TimeSeriesSplit(n_splits=n_folds_inner)

        # ── Model 1: RidgeCV — auto-selects L2 penalty via inner TSS CV ──────
        # alphas: log-spaced grid covering weak (1e-3) to strong (1e3) L2.
        # cv_inner ensures alpha is always chosen on past data only.
        # StandardScaler makes all rule-feature coefficients comparable.
        ridge_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("reg",    RidgeCV(
                alphas  = np.logspace(-3, 3, 10),
                cv      = cv_inner,
                scoring = "r2",
            )),
        ])

        # ── Model 2: Random Forest Regressor ─────────────────────────────────
        # Non-linear cross-check.  max_depth=4 limits overfitting.
        rf_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("reg",    RandomForestRegressor(
                n_estimators = 300,
                max_depth    = 4,
                random_state = 42,
                n_jobs       = -1,
            )),
        ])

        # ── Outer cross-validation (evaluation only, no fitting) ─────────────
        # Nested CV: RidgeCV picks alpha on each inner train split; outer fold
        # evaluates on held-out future data → unbiased R² and MAE estimates.
        ridge_cv_r2  = cross_val_score(ridge_pipe, X, y, cv=cv, scoring="r2")
        ridge_cv_mae = cross_val_score(ridge_pipe, X, y, cv=cv,
                                       scoring="neg_mean_absolute_error")
        rf_cv_r2     = cross_val_score(rf_pipe,    X, y, cv=cv, scoring="r2")
        rf_cv_mae    = cross_val_score(rf_pipe,    X, y, cv=cv,
                                       scoring="neg_mean_absolute_error")

        # ── Full-dataset fit for weight extraction ────────────────────────────
        ridge_pipe.fit(X, y)
        rf_pipe.fit(X, y)

        self.lr_model = ridge_pipe
        self.rf_model = rf_pipe

        # ── Extract weights ───────────────────────────────────────────────────
        # Step 1: signed coefs (kept for direction check) and |coef_i| for weights
        ridge_signed = ridge_pipe.named_steps["reg"].coef_           # signed
        ridge_raw    = np.abs(ridge_signed)                          # |coef_i|
        rf_raw       = rf_pipe.named_steps["reg"].feature_importances_  # already ≥ 0

        if feature_tfs is not None:
            # Raw-candle mode: one column per rule → aggregate to TF level
            unique_tfs = sorted(set(feature_tfs), key=_tf_to_minutes)
            self.tfs   = unique_tfs

            # Steps 2 & 3: group-sum → normalize (Ridge and RF share the same path)
            self.lr_weights = _coefs_to_tf_weights(ridge_raw, feature_tfs, unique_tfs)
            self.rf_weights = _coefs_to_tf_weights(rf_raw,    feature_tfs, unique_tfs)

            # Per-rule breakdown: |coef_i| / grand_total → percentage per rule
            rule_total = float(ridge_raw.sum())
            self.rule_weights = {
                fname: round(float(ridge_raw[j] / rule_total * 100.0), 2)
                       if rule_total > 0 else 0.0
                for j, fname in enumerate(tfs)
            }

            # ── Direction / Logic Check ───────────────────────────────────────
            # Inspect the SIGN of each coefficient:
            #   coef > 0  → rule fires bullish (+1) → model predicts positive
            #               return → rule behaves as trend-following ✅
            #   coef < 0  → rule fires bullish (+1) → model predicts negative
            #               return → rule behaves as mean-reverting ⚠️
            #   |coef| < 5% of strongest → weight too small to matter ⬜
            #
            # StandardScaler preserves sign, so this interpretation holds even
            # though coefficients are in the scaled feature space.
            _max_abs = float(ridge_raw.max()) if ridge_raw.size else 1.0
            _thresh  = _max_abs * 0.05   # < 5% of strongest = negligible

            dc: dict = {}
            for j, fname in enumerate(tfs):
                c = float(ridge_signed[j])
                if ridge_raw[j] < _thresh:
                    alignment = "neutral"
                elif c > 0:
                    alignment = "trend"
                else:
                    alignment = "reverting"
                dc[fname] = {"coef": round(c, 6), "alignment": alignment}

            self.direction_check = dc

            _n_t = sum(1 for v in dc.values() if v["alignment"] == "trend")
            _n_r = sum(1 for v in dc.values() if v["alignment"] == "reverting")
            _n_n = sum(1 for v in dc.values() if v["alignment"] == "neutral")
            logger.info(
                "Direction check [%s]: %d trend-following ✅  "
                "%d mean-reverting ⚠️  %d neutral ⬜",
                self.asset, _n_t, _n_r, _n_n,
            )

            logger.debug(
                "_extract_weights (raw mode): Ridge=%s  RF=%s",
                self.lr_weights, self.rf_weights,
            )

        else:
            # Legacy mode: tfs list already contains TF strings (one column per TF)
            self.lr_weights = _coefs_to_tf_weights(ridge_raw, tfs, list(tfs))
            self.rf_weights = _coefs_to_tf_weights(rf_raw,    tfs, list(tfs))

        # ── Metrics ───────────────────────────────────────────────────────────
        pos_returns      = int(np.sum(y > 0))
        _raw_candle_mode = feature_tfs is not None
        _best_alpha      = float(ridge_pipe.named_steps["reg"].alpha_)
        self.metrics = {
            "n_signals":          n_signals,
            "n_tfs":              len(self.tfs),
            "raw_candle_mode":    _raw_candle_mode,
            "mean_return_pct":    round(float(y.mean()), 4),
            "pct_positive":       round(pos_returns / n_signals * 100, 2),
            "n_folds_cv":         n_folds,
            "n_folds_inner":      n_folds_inner,
            "ridge_best_alpha":   round(_best_alpha, 6),
            "ridge_cv_r2_mean":   round(float(ridge_cv_r2.mean()),   4),
            "ridge_cv_r2_std":    round(float(ridge_cv_r2.std()),    4),
            "ridge_cv_mae_mean":  round(float(-ridge_cv_mae.mean()), 4),
            "ridge_cv_mae_std":   round(float(ridge_cv_mae.std()),   4),
            "rf_cv_r2_mean":      round(float(rf_cv_r2.mean()),      4),
            "rf_cv_r2_std":       round(float(rf_cv_r2.std()),       4),
            "rf_cv_mae_mean":     round(float(-rf_cv_mae.mean()),    4),
            "rf_cv_mae_std":      round(float(rf_cv_mae.std()),      4),
        }

        self.is_trained = True
        if _persist:
            self._save()

        logger.info(
            "TFWeightOptimizer[%s] trained — %d signals  "
            "RidgeCV R²=%.3f (alpha=%.4g)  RF R²=%.3f  tfs=%s",
            self.asset, n_signals,
            ridge_cv_r2.mean(), self.metrics["ridge_best_alpha"],
            rf_cv_r2.mean(), tfs,
        )
        return {
            "lr_weights": self.lr_weights,
            "rf_weights": self.rf_weights,
            "metrics":    self.metrics,
            "tfs":        self.tfs,
        }

    # ── Result access ─────────────────────────────────────────────────────────

    def get_weights(self, model: str = "lr") -> dict[str, float]:
        """
        Return optimised TF weights as {tf_name: percentage}.

        Parameters
        ----------
        model : "lr"  → Logistic Regression weights (default, recommended)
                "rf"  → Random Forest feature importances

        Returns
        -------
        dict, e.g. {"15": 35.2, "60": 44.1, "240": 20.7}
        Percentages sum to ~100 (small rounding differences may occur).
        Returns equal weights if the model has not been trained.
        """
        if not self.is_trained:
            logger.warning("get_weights: model not trained — returning equal weights")
            n = len(self.tfs)
            equal = round(100.0 / n, 2) if n else 0.0
            return {tf: equal for tf in self.tfs}

        if model == "persistence":
            return self.persistence_weights if self.persistence_weights else {}
        return self.lr_weights if model == "lr" else self.rf_weights

    def summary(self) -> str:
        """
        Return a formatted multi-line summary for display in the UI log.

        Example output:
            TF Weight Optimizer — 248 trades  win rate 57.3%
            Logistic Regression (linear, interpretable):
              TF    60   44.1%  ████████
              TF   240   35.2%  ███████
              TF    15   20.7%  ████
              LR CV accuracy 58.5% ± 3.1%  AUC 0.621
            Random Forest (non-linear cross-check):
              TF    60   40.8%  ████████
              ...
        """
        if not self.is_trained:
            return "TFWeightOptimizer: not yet trained"

        m = self.metrics

        def _weight_lines(weights: dict) -> list[str]:
            lines = []
            for tf, pct in sorted(weights.items(), key=lambda kv: -kv[1]):
                bar = "█" * max(1, int(pct / 5))
                lines.append(f"    TF {tf:>5}   {pct:5.1f}%   {bar}")
            return lines

        n_sig      = m.get("n_signals", m.get("n_trades", 0))
        pct_pos    = m.get("pct_positive", 0.0)
        mean_r     = m.get("mean_return_pct", 0.0)
        raw_mode   = m.get("raw_candle_mode", False)
        mode_label = f"{n_sig:,} candles (raw sentiment)" if raw_mode \
                     else f"{n_sig} signals"

        _best_alpha = m.get("ridge_best_alpha")
        _alpha_str  = f"   alpha={_best_alpha:.4g}" if _best_alpha is not None else ""

        parts = [
            f"TF Weight Optimizer [{self.asset}]"
            f" — {mode_label}  "
            f"mean fwd return {mean_r:+.4f}%  "
            f"positive {pct_pos:.1f}%  "
            f"{m.get('n_tfs', len(self.tfs))} timeframes",
            "",
            "  ── RidgeCV (auto L2 penalty via inner TimeSeriesSplit) ──",
        ]
        parts.extend(_weight_lines(self.lr_weights))
        parts.append(
            f"  CV R² {m.get('ridge_cv_r2_mean', 0.0):.4f}"
            f" ± {m.get('ridge_cv_r2_std', 0.0):.4f}"
            f"   MAE {m.get('ridge_cv_mae_mean', 0.0):.4f}%"
            f"{_alpha_str}"
        )
        parts += [
            "",
            "  ── Random Forest Regressor (non-linear cross-check) ──",
        ]
        parts.extend(_weight_lines(self.rf_weights))
        parts.append(
            f"  CV R² {m.get('rf_cv_r2_mean', 0.0):.4f}"
            f" ± {m.get('rf_cv_r2_std', 0.0):.4f}"
            f"   MAE {m.get('rf_cv_mae_mean', 0.0):.4f}%"
        )

        # Per-rule breakdown — only in raw-candle mode
        if raw_mode and self.rule_weights:
            parts += ["", "  ── Per-Rule Breakdown (RidgeCV |coef| %) ──"]
            for fname, pct in sorted(
                    self.rule_weights.items(), key=lambda kv: -kv[1])[:15]:
                bar = "█" * max(1, int(pct / 3))
                parts.append(f"    {fname:<28}  {pct:5.1f}%   {bar}")

        # Logic Check — signed coefficient direction inspection
        if self.direction_check:
            _sym = {"trend": "✅", "reverting": "⚠️", "neutral": "⬜"}
            _n_t = sum(1 for v in self.direction_check.values() if v["alignment"] == "trend")
            _n_r = sum(1 for v in self.direction_check.values() if v["alignment"] == "reverting")
            _n_n = sum(1 for v in self.direction_check.values() if v["alignment"] == "neutral")

            parts += [
                "",
                "  ── Logic Check (signed coefficient → signal direction) ──",
                f"  ✅ trend-following: {_n_t}   ⚠️ mean-reverting: {_n_r}   ⬜ neutral: {_n_n}",
                "",
            ]
            # Sort by |coef| descending; cap at 25 rules to keep the summary readable
            _sorted_dc = sorted(
                self.direction_check.items(),
                key=lambda kv: abs(kv[1]["coef"]),
                reverse=True,
            )[:25]
            for fname, v in _sorted_dc:
                c   = v["coef"]
                sym = _sym.get(v["alignment"], "?")
                tag = "  ← mean reversion" if v["alignment"] == "reverting" else ""
                parts.append(f"  {sym}  {fname:<28}  {c:+.4f}{tag}")
            parts += [
                "",
                "  • ✅ trend      coef > 0: bullish rule predicts positive return (expected)",
                "  • ⚠️ reverting  coef < 0: bullish rule predicts negative return — possible mean reversion",
                "  •               consider removing or flipping direction of ⚠️ rules",
                "  • ⬜ neutral    |coef| < 5% of strongest — negligible predictive power",
            ]

        parts += [
            "",
            "  ── Interpretation ──",
            "  • R² > 0   = model explains some variance in forward returns",
            "  • R² < 0   = model worse than predicting the mean (noisy data)",
            "  • MAE      = average absolute error in % return prediction",
            "  • Raw mode : each rule is a feature; RidgeCV finds per-rule importance",
            "  • If Ridge and RF disagree on top TF, treat both with caution",
        ]
        return "\n".join(parts)

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self) -> None:
        """Persist trained models and metadata to disk."""
        try:
            with open(self._model_path, "wb") as fh:
                pickle.dump({"lr": self.lr_model, "rf": self.rf_model}, fh)
            meta = {
                "tfs":             self.tfs,
                "lr_weights":      self.lr_weights,
                "rf_weights":      self.rf_weights,
                "rule_weights":    self.rule_weights,
                "direction_check": self.direction_check,
                "metrics":         self.metrics,
            }
            with open(self._meta_path, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, indent=2)
            logger.info("TFWeightOptimizer saved → %s", self._meta_path)
        except Exception as exc:
            logger.warning("TFWeightOptimizer._save failed: %s", exc)

    def _try_load(self) -> None:
        """Attempt to restore a previously saved model from disk."""
        try:
            if not Path(self._meta_path).exists():
                return
            with open(self._meta_path, encoding="utf-8") as fh:
                meta = json.load(fh)
            self.tfs                     = meta.get("tfs",                  [])
            self.lr_weights              = meta.get("lr_weights",           {})
            self.rf_weights              = meta.get("rf_weights",           {})
            self.rule_weights            = meta.get("rule_weights",         {})
            self.direction_check         = meta.get("direction_check",      {})
            self.persistence_weights     = meta.get("persistence_weights",  {})
            self.metrics                 = meta.get("metrics",              {})
            self.has_persistence_weights = bool(self.persistence_weights)
            if Path(self._model_path).exists():
                with open(self._model_path, "rb") as fh:
                    models = pickle.load(fh)
                self.lr_model   = models.get("lr")
                self.rf_model   = models.get("rf")
                self.is_trained = True
                logger.info(
                    "TFWeightOptimizer loaded (%s)  tfs=%s",
                    self.asset, self.tfs,
                )
        except Exception as exc:
            logger.warning("TFWeightOptimizer._try_load failed: %s", exc)

    def save_persistence_weights(self, weights: dict) -> None:
        """Write persistence weights into the meta JSON without touching the pkl."""
        self.persistence_weights      = dict(weights)
        self.has_persistence_weights  = True
        try:
            existing: dict = {}
            if Path(self._meta_path).exists():
                with open(self._meta_path, encoding="utf-8") as fh:
                    existing = json.load(fh)
            existing["persistence_weights"] = self.persistence_weights
            if self.tfs:
                existing.setdefault("tfs", self.tfs)
            with open(self._meta_path, "w", encoding="utf-8") as fh:
                json.dump(existing, fh, indent=2)
            logger.info("Persistence weights saved → %s", self._meta_path)
        except Exception as exc:
            logger.warning("save_persistence_weights failed: %s", exc)


# ── Convenience pipeline runner ───────────────────────────────────────────────

def run_full_pipeline(
    engine,
    asset:           str,
    chart_tf:        str,
    rules_snap:      list,
    gate_rules_snap: list,
    limit:           int,
    fetch_candles:   int,
    backtest_params: Optional[dict] = None,
) -> dict:
    """
    End-to-end wrapper using the Raw Sentiment architecture.

    Every candle is an observation (no AND/OR signal filtering).
    Each rule becomes one binary feature (+1/-1/0).
    Ridge and RF are trained on all `limit` candles, giving far more data
    than the old trade-signal approach and eliminating data starvation.

    Parameters
    ----------
    engine          : BotEngineMixin instance
    asset           : Symbol, e.g. "BTCUSDT"
    chart_tf        : Base candle timeframe, e.g. "5"
    rules_snap      : Thread-safe rule snapshot (_snapshot_rules())
    gate_rules_snap : Thread-safe gate rule snapshot
    limit           : Candle window (e.g. 15 000)
    fetch_candles   : Total candles to fetch (limit + warmup)
    backtest_params : Dict — only "entry_mode" is used; "forward_candles",
                      "threshold" / "trigger" are no longer needed (horizon
                      sweep over _HORIZONS=[6,12,18,24] selects best N).

    Returns
    -------
    dict:
        "lr_weights"    : {tf: pct}  — Ridge, aggregated to TF level
        "rf_weights"    : {tf: pct}  — RF, aggregated to TF level
        "metrics"       : cross-val scores + dataset stats
        "tfs"           : TF list
        "summary"       : formatted string for the UI log
        "n_trades_used" : number of candles used for training
        "best_horizon"  : int N with highest CV R² across _HORIZONS
        "horizon_sweep" : {N: {"r2": float, "mae": float}} for all horizons
        "error"         : str (only present on failure)
    """
    bp         = backtest_params or {}
    entry_mode = str(bp.get("entry_mode", "MTF Sentiment Crossover"))

    try:
        # ── Step 1: Build raw-candle feature matrix ───────────────────────────
        # Every candle is an observation.  Each rule is one feature column
        # (+1 bullish / -1 bearish).  Y_dict = forward return for each horizon.
        # Higher-TF rules are forward-filled — no look-ahead bias.
        X, y_dict, feature_names, feature_tfs = build_ml_features(
            engine          = engine,
            asset           = asset,
            chart_tf        = chart_tf,
            rules_snap      = rules_snap,
            gate_rules_snap = gate_rules_snap,
            limit           = limit,
            fetch_candles   = fetch_candles,
        )

        if not y_dict or len(X) < _MIN_TRADES:
            return {
                "error": (
                    f"Only {len(X)} candles with valid features — "
                    f"need at least {_MIN_TRADES}.  "
                    "Check that rules are active and the candle limit is high enough."
                )
            }

        # ── Step 2: Horizon sweep — train each horizon, no save ──────────────
        # For each N in _HORIZONS we fit a temporary model, record CV R².
        # The horizon with the highest R² has the strongest alpha decay signal.
        horizon_results: dict = {}
        for hn, y_n in y_dict.items():
            if len(y_n) < _MIN_TRADES:
                continue
            try:
                _opt = TFWeightOptimizer(
                    asset=asset, entry_mode=entry_mode, chart_tf=chart_tf)
                _res = _opt.fit(
                    X, y_n, feature_names,
                    feature_tfs=feature_tfs, _persist=False)
                m = _res["metrics"]
                horizon_results[hn] = {
                    "r2":  m["ridge_cv_r2_mean"],
                    "mae": m["ridge_cv_mae_mean"],
                }
            except Exception as exc:
                logger.warning("Horizon sweep N=%d failed: %s", hn, exc)

        if not horizon_results:
            return {"error": "No valid horizon produced enough data for training"}

        best_n = max(horizon_results, key=lambda hn: horizon_results[hn]["r2"])
        logger.info(
            "Horizon sweep: best N=%d  R²=%.4f  (sweep=%s)",
            best_n, horizon_results[best_n]["r2"],
            {hn: round(v["r2"], 4) for hn, v in horizon_results.items()},
        )

        # ── Step 3: Final fit with best horizon — saves to disk ───────────────
        opt    = TFWeightOptimizer(asset=asset, entry_mode=entry_mode, chart_tf=chart_tf)
        result = opt.fit(X, y_dict[best_n], feature_names, feature_tfs=feature_tfs)
        result["summary"]         = opt.summary()
        result["n_trades_used"]   = len(y_dict[best_n])
        result["rule_weights"]    = opt.rule_weights
        result["direction_check"] = opt.direction_check
        result["best_horizon"]    = best_n
        result["horizon_sweep"]   = horizon_results
        result["chart_tf"]        = chart_tf
        return result

    except Exception as exc:
        logger.exception("run_full_pipeline error")
        return {"error": str(exc)}


# ── Walk-forward validation ───────────────────────────────────────────────────

def run_walk_forward_validation(
    engine,
    asset:           str,
    chart_tf:        str,
    rules_snap:      list,
    gate_rules_snap: list,
    limit:           int,
    fetch_candles:   int,
    backtest_params: Optional[dict] = None,
    train_pct:       float = 0.70,
) -> dict:
    """
    Walk-forward validation for TF weights.

    Splits signals chronologically: first `train_pct` used for training,
    remaining (1 - train_pct) used as out-of-sample test.

    Returns
    -------
    dict with:
        "train_n"        : number of training signals
        "test_n"         : number of test signals
        "train_winrate"  : win rate on training set (%)
        "test_winrate"   : win rate on test set (%)
        "train_accuracy" : model accuracy on training set (%)
        "test_accuracy"  : model accuracy on test set (%)
        "degradation"    : test_winrate - train_winrate (negative = overfit)
        "tfs"            : TF list with weights learned on train set
        "lr_weights"     : weights from training set
        "summary"        : formatted string for UI
        "error"          : str (only present on failure)
    """
    from sklearn.linear_model  import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline      import Pipeline

    bp               = backtest_params or {}
    threshold        = int(  bp.get("threshold",        50))
    trigger          = float(bp.get("trigger",          50))
    entry_mode       = str(  bp.get("entry_mode",       "MTF Sentiment Crossover"))
    direction_filter = str(  bp.get("direction_filter", "BOTH"))
    forward_candles  = int(  bp.get("forward_candles",  24))

    try:
        # ── Step 1: Full scored DataFrame ────────────────────────────────────
        cache_full: dict = {}
        df_full = engine._build_mtf_sentiment_df(
            asset, chart_tf, fetch_candles, cache_full,
            rules_snap      = rules_snap,
            gate_rules_snap = gate_rules_snap,
        )
        if df_full.empty:
            return {"error": f"No data returned for {asset} [{chart_tf}]"}
        df_full = df_full.tail(limit)

        # ── Step 2: Label all signals by price move ───────────────────────────
        all_trades = build_price_move_labels(
            df_full,
            threshold        = threshold,
            trigger          = trigger,
            entry_mode       = entry_mode,
            direction_filter = direction_filter,
            forward_candles  = forward_candles,
        )
        if len(all_trades) < _MIN_TRADES * 2:
            return {
                "error": (
                    f"Only {len(all_trades)} signals total — need at least "
                    f"{_MIN_TRADES * 2} for a meaningful train/test split."
                )
            }

        # ── Step 3: Chronological train / test split ─────────────────────────
        all_trades.sort(key=lambda t: t["entry_time"])
        split_idx    = int(len(all_trades) * train_pct)
        train_trades = all_trades[:split_idx]
        test_trades  = all_trades[split_idx:]

        # ── Step 4: Per-TF feature matrix ─────────────────────────────────────
        feature_matrix = build_tf_feature_matrix(
            engine, asset, chart_tf,
            rules_snap, gate_rules_snap,
            limit, fetch_candles,
        )
        if feature_matrix.empty:
            return {"error": "Could not build per-TF feature matrix"}

        # ── Step 5: Build ML arrays for each split ────────────────────────────
        X_train, y_train, tfs = build_trade_labels(train_trades, feature_matrix, direction_aware=True)
        X_test,  y_test,  _   = build_trade_labels(test_trades,  feature_matrix, direction_aware=True)

        if len(X_train) < _MIN_TRADES:
            return {"error": f"Only {len(X_train)} training signals after join — need {_MIN_TRADES}"}
        if len(X_test) < 5:
            return {"error": f"Only {len(X_test)} test signals after join — not enough to evaluate"}

        # ── Step 6: Train on train set ────────────────────────────────────────
        lr_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LogisticRegression(C=1.0, penalty="l2", solver="lbfgs",
                                          max_iter=1000, random_state=42)),
        ])
        lr_pipe.fit(X_train, y_train)

        # ── Step 7: Evaluate on both sets ─────────────────────────────────────
        train_acc  = float(lr_pipe.score(X_train, y_train)) * 100
        test_acc   = float(lr_pipe.score(X_test,  y_test))  * 100
        train_wr   = float(y_train.mean()) * 100
        test_wr    = float(y_test.mean())  * 100
        degradation = test_wr - train_wr

        # ── Step 8: Extract weights from train model ──────────────────────────
        lr_raw  = np.abs(lr_pipe.named_steps["clf"].coef_[0])
        lr_sum  = lr_raw.sum()
        lr_pcts = (lr_raw / lr_sum * 100) if lr_sum > 0 else np.full(len(tfs), 100.0 / len(tfs))
        lr_weights = {tf: round(float(p), 2) for tf, p in zip(tfs, lr_pcts)}

        # ── Step 9: Build summary string ──────────────────────────────────────
        deg_str = f"+{degradation:.1f}%" if degradation >= 0 else f"{degradation:.1f}%"
        verdict = "✅ Stable" if abs(degradation) < 5 else ("⚠️ Slight overfit" if degradation > -10 else "❌ Overfit")

        wt_str = "  ".join(
            f"TF{tf}={p:.1f}%"
            for tf, p in sorted(lr_weights.items(), key=lambda kv: kv[1], reverse=True)
        )
        summary = (
            f"Walk-Forward [{train_pct*100:.0f}% train / {(1-train_pct)*100:.0f}% test]  {verdict}\n"
            f"  Train: {len(X_train)} signals  win rate {train_wr:.1f}%  accuracy {train_acc:.1f}%\n"
            f"  Test:  {len(X_test)} signals  win rate {test_wr:.1f}%  accuracy {test_acc:.1f}%\n"
            f"  Degradation: {deg_str}\n"
            f"  Weights (from train): {wt_str}"
        )

        logger.info("walk_forward: %s", summary.replace("\n", " | "))

        return {
            "train_n":        len(X_train),
            "test_n":         len(X_test),
            "train_winrate":  round(train_wr,  2),
            "test_winrate":   round(test_wr,   2),
            "train_accuracy": round(train_acc, 2),
            "test_accuracy":  round(test_acc,  2),
            "degradation":    round(degradation, 2),
            "tfs":            tfs,
            "lr_weights":     lr_weights,
            "summary":        summary,
            "verdict":        verdict,
        }

    except Exception as exc:
        logger.exception("run_walk_forward_validation error")
        return {"error": str(exc)}


# ── Score-Stability (inverse volatility) pipeline ────────────────────────────

def run_persistence_pipeline(
    engine,
    asset:           str,
    chart_tf:        str,
    entry_mode:      str,
    rules_snap:      list,
    gate_rules_snap: list,
    limit:           int,
    fetch_candles:   int,
) -> dict:
    """
    Compute TF weights from the inverse standard deviation of each TF's score.

    No forward-looking labels.  A TF whose score fluctuates less (lower std)
    gives cleaner, more decisive signals and receives a higher weight.
    weight(TF) = 1 / std(score_TF), then normalised to sum to 100%.

    Returns
    -------
    dict with keys: "persistence_weights", "stabilities", "tfs",
                    "n_candles", "summary", "error" (only on failure)
    """
    try:
        feature_df = build_tf_feature_matrix(
            engine, asset, chart_tf,
            rules_snap, gate_rules_snap,
            limit, fetch_candles,
        )
        if feature_df.empty:
            return {"error": f"No data for {asset} [{chart_tf}]"}

        tfs           = [col.replace("score_", "") for col in feature_df.columns]
        chart_minutes = _tf_to_minutes(chart_tf)

        stabilities: dict[str, float] = {}
        stds:        dict[str, float] = {}
        for col, tf in zip(feature_df.columns, tfs):
            series = feature_df[col].dropna()
            # Downsample to native TF resolution before computing std.
            # Forward-fill means a 240min TF on a 5min chart has the same value
            # for 48 consecutive rows — artificially inflating stability.
            # Taking every (tf_minutes // chart_minutes)-th row gives only the
            # points where the TF value actually changed.
            step   = max(1, _tf_to_minutes(tf) // chart_minutes)
            native = series.iloc[::step]
            if len(native) < 10:
                stabilities[tf] = 0.0
                stds[tf]        = 0.0
                continue
            std = float(native.std())
            stds[tf]        = std
            stabilities[tf] = (1.0 / std) if std > 0 else 0.0

        total = sum(stabilities.values())
        if total <= 0:
            w = round(100.0 / len(tfs), 2) if tfs else 0.0
            weights = {tf: w for tf in tfs}
        else:
            weights = {tf: round(v / total * 100, 2) for tf, v in stabilities.items()}

        opt = TFWeightOptimizer(asset=asset, entry_mode=entry_mode, chart_tf=chart_tf)
        opt.tfs = tfs
        opt.save_persistence_weights(weights)

        lines = [
            f"Stability Weights [{asset}]  {len(feature_df):,} candles:",
            "",
        ]
        for tf, pct in sorted(weights.items(), key=lambda kv: -kv[1]):
            bar = "█" * max(1, int(pct / 5))
            std = stds.get(tf, 0.0)
            lines.append(f"  TF {tf:>5}   {pct:5.1f}%   std={std:.2f}   {bar}")
        lines += [
            "",
            "  ── Interpretation ──",
            "  • Low std  = score stays decisive → less noise → more weight",
            "  • High std = score fluctuates widely → noisy TF → less weight",
        ]

        logger.info(
            "run_persistence_pipeline [%s] done — %d candles  weights=%s",
            asset, len(feature_df), weights,
        )
        return {
            "persistence_weights": weights,
            "stabilities":         stabilities,
            "tfs":                 tfs,
            "n_candles":           len(feature_df),
            "summary":             "\n".join(lines),
        }

    except Exception as exc:
        logger.exception("run_persistence_pipeline error")
        return {"error": str(exc)}
