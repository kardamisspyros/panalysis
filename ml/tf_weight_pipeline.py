#!/usr/bin/env python3
"""
tf_weight_pipeline.py — 5-Stage Timeframe Weight Pipeline
==========================================================
Standalone analysis script: reads a strategy JSON, fetches 5m OHLCV data
from Bybit's public API, and executes the 5-stage anti-leakage pipeline to
produce normalized per-TF weights via RidgeCV.

Run from the Trading Journal directory:
    python tf_weight_pipeline.py
    python tf_weight_pipeline.py --strategy "Main Crypto.json" --symbol SOLUSDT --candles 15000

Outputs:
  • Optimal horizon N (where R² is strongest)
  • R², best alpha, MAE per horizon
  • Table: Timeframe | #Rules | Absolute Strength | Final Weight %
  • Warning list of mean-reverting rules
"""

from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ── project imports — bootstrap repo root so source packages resolve ─────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app_paths  # noqa: F401  — installs source-package paths
from indicators import IndicatorFactory

WARMUP_CANDLES = 250
TF_MINUTES = {
    "1": 1, "3": 3, "5": 5, "15": 15, "30": 30,
    "60": 60, "120": 120, "240": 240, "D": 1440,
    "W": 10080, "M": 43200,
}


# ══════════════════════════════════════════════════════════════════════════════
# Data fetching
# ══════════════════════════════════════════════════════════════════════════════

def _fetch_bybit(symbol: str, interval: str, n_candles: int) -> pd.DataFrame:
    """Fetch klines from Bybit public API with backwards pagination."""
    from pybit.unified_trading import HTTP
    session = HTTP()

    all_bars: list = []
    end_ms: int | None = None

    while len(all_bars) < n_candles:
        want   = min(1000, n_candles - len(all_bars))
        kwargs: dict = dict(category="linear", symbol=symbol,
                            interval=interval, limit=want)
        if end_ms is not None:
            kwargs["end"] = end_ms

        try:
            resp = session.get_kline(**kwargs)
        except Exception as exc:
            print(f"  WARNING: Bybit fetch error — {exc}")
            break

        bars = resp.get("result", {}).get("list", [])
        if not bars:
            break

        all_bars.extend(bars)
        end_ms = int(bars[-1][0]) - 1
        time.sleep(0.05)

    if not all_bars:
        return pd.DataFrame()

    cols = ["Time", "Open", "High", "Low", "Close", "Volume", "Turnover"]
    df   = pd.DataFrame(all_bars, columns=cols)
    for c in ("Open", "High", "Low", "Close", "Volume"):
        df[c] = df[c].astype(float)
    df["Time"] = pd.to_datetime(df["Time"].astype(np.int64), unit="ms")
    return df.sort_values("Time").reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# Stage 1 — Data Integrity & Parity (The Anti-Leakage Rule)
# ══════════════════════════════════════════════════════════════════════════════

def stage1_build_feature_df(
    df_base:  pd.DataFrame,
    rules:    list,
    htf_data: dict,
) -> pd.DataFrame:
    """
    Attach indicator columns to the 5m base DataFrame.

    Same-TF (5m) rules: computed directly on df_base.

    HTF rules (15m, 30m, 60m):
      1. Compute indicator on the HTF DataFrame.
      2. Apply .shift(1) — this is THE anti-leakage step. It ensures every
         5m bar only sees the indicator from the previous CLOSED HTF candle,
         never the currently-forming one.
      3. merge_asof(direction="backward") joins the shifted indicator to the
         5m timeline using the HTF candle's opening timestamp as the join key.
      4. ffill() carries the HTF value forward across all 5m bars that fall
         inside that HTF candle's window.

    Finally, the first WARMUP_CANDLES rows are dropped because indicators
    (MACD, ADX, etc.) are numerically unstable until the series is long enough.
    """
    df = df_base.copy().sort_values("Time").reset_index(drop=True)

    # Cache computed HTF indicator series to avoid recomputing for duplicate TFs
    htf_col_cache: dict = {}

    for rule in rules:
        if not rule.get("active", 0):
            rule["_col"] = None
            continue

        ind     = rule["ind"]
        params  = rule["params"]
        rule_tf = str(rule["tf"])

        if rule_tf == "5":
            df, col = IndicatorFactory.add_indicators(df, ind, params)
            rule["_col"] = col

        else:
            df_htf = htf_data.get(rule_tf)
            if df_htf is None or df_htf.empty:
                print(f"  WARNING: No HTF data for TF={rule_tf}, skipping rule {ind}")
                rule["_col"] = None
                continue

            cache_key = (rule_tf, ind, params)

            if cache_key not in htf_col_cache:
                df_h = df_htf.copy().sort_values("Time").reset_index(drop=True)
                df_h, orig_col = IndicatorFactory.add_indicators(df_h, ind, params)

                # ── THE ANTI-LEAKAGE STEP ────────────────────────────────────
                # shift(1) moves each row's indicator value one position forward
                # in time. After merge_asof("backward"), a 5m bar at time T will
                # pick up the HTF indicator value that was computed on the HTF
                # candle that CLOSED at or before T, not the forming candle.
                df_h[orig_col] = df_h[orig_col].shift(1)

                htf_col_cache[cache_key] = (
                    df_h[["Time", orig_col]].copy(), orig_col
                )

            df_htf_sub, orig_col = htf_col_cache[cache_key]
            col_htf = f"{orig_col}_{rule_tf}m"

            if col_htf not in df.columns:
                merged = pd.merge_asof(
                    df.sort_values("Time"),
                    df_htf_sub.rename(columns={orig_col: col_htf})
                               .sort_values("Time"),
                    on="Time", direction="backward",
                )
                # ffill fills 5m bars inside the same HTF candle's window
                merged[col_htf] = merged[col_htf].ffill()
                df = merged.reset_index(drop=True)

            rule["_col"] = col_htf

    # Drop warmup — indicators are unreliable before sufficient history
    df = df.iloc[WARMUP_CANDLES:].reset_index(drop=True)
    print(f"  [Stage 1] {len(df):,} bars after dropping {WARMUP_CANDLES} warmup rows")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Stage 2 — Feature & Target Engineering
# ══════════════════════════════════════════════════════════════════════════════

def _sentiment_vec(series: pd.Series, op: str, val: float) -> pd.Series:
    """
    Vectorised: indicator series → {+1.0 bull, -1.0 bear, NaN warmup}.

    +1 when the indicator satisfies the rule condition (bullish direction).
    -1 when it does not (bearish / opposite direction).
    """
    valid = series.notna()
    if op == ">":
        cond = series > val
    elif op == "<":
        cond = series < val
    else:
        cond = series.round(2) == round(val, 2)
    return pd.Series(
        np.where(~valid, np.nan, np.where(cond, 1.0, -1.0)),
        index=series.index,
        dtype=float,
    )


def stage2_features_targets(
    df:       pd.DataFrame,
    rules:    list,
    horizons: list,
) -> tuple:
    """
    Build X (sentiment matrix) and y_dict (forward returns per horizon).

    X[i, j] ∈ {-1, 0, +1}
        +1 : rule j fires bullish at candle i
        -1 : rule j fires bearish (inverted condition)
         0 : warmup / NaN placeholder

    Y[i] = (Close[i+N] − Close[i]) / Close[i]   for each horizon N

    The last max(horizons) rows are excluded because those candles have no
    complete forward return yet (alpha-decay guard).
    """
    closes      = df["Close"].values.astype(float)
    n           = len(closes)
    max_horizon = max(horizons)

    feature_arrays: list = []
    feature_names:  list = []
    feature_tfs:    list = []

    for i, rule in enumerate(rules):
        if not rule.get("active", 0):
            continue
        col = rule.get("_col")
        if col is None or col not in df.columns:
            continue

        sv = _sentiment_vec(df[col], rule["op"], float(rule["val"]))
        arr = sv.fillna(0.0).values.astype(float)

        feature_arrays.append(arr)
        feature_names.append(f"r{i}_{rule['tf']}_{rule['ind']}")
        feature_tfs.append(str(rule["tf"]))

    if not feature_arrays:
        raise RuntimeError(
            "No feature columns produced — check active rules and indicator data.")

    X_full = np.column_stack(feature_arrays)    # (n, n_rules)

    # Valid rows: all features finite AND sufficient future candles remain
    valid_mask = np.isfinite(X_full).all(axis=1)
    valid_mask[n - max_horizon:] = False
    valid_idx = np.where(valid_mask)[0]

    X = X_full[valid_mask]

    # Forward returns (continuous, not %)
    denom  = np.where(closes[valid_idx] != 0, closes[valid_idx], 1.0)
    y_dict = {
        hn: (closes[valid_idx + hn] - closes[valid_idx]) / denom
        for hn in horizons
    }

    print(f"  [Stage 2] {len(X):,} observations × {len(feature_names)} rule-features")
    print(f"            Horizons to test: {horizons}")
    return X, y_dict, feature_names, feature_tfs


# ══════════════════════════════════════════════════════════════════════════════
# Stage 3 — Optimization with RidgeCV
# ══════════════════════════════════════════════════════════════════════════════

def stage3_ridgecv(
    X:        np.ndarray,
    y_dict:   dict,
    horizons: list,
) -> dict:
    """
    Horizon sweep: for each N, train RidgeCV with TimeSeriesSplit(n_splits=5).
    Select the horizon with the highest mean CV R².
    Re-train on the full dataset with the winning horizon and return the model.

    alpha grid: np.logspace(-3, 6, 20) — wide range from weak to strong L2.
    Primary metrics: R² (explained variance) and MAE.
    """
    from sklearn.linear_model    import RidgeCV
    from sklearn.preprocessing   import StandardScaler
    from sklearn.pipeline        import Pipeline
    from sklearn.model_selection import TimeSeriesSplit, cross_val_score

    alphas = np.logspace(-3, 6, 20)
    cv     = TimeSeriesSplit(n_splits=5)

    horizon_sweep: dict = {}

    print("\n  [Stage 3] Horizon sweep:")
    print(f"  {'N':>4}  {'CV R²':>10}  {'± std':>8}  {'MAE':>12}")
    print(f"  {'─'*4}  {'─'*10}  {'─'*8}  {'─'*12}")

    for hn in horizons:
        y = y_dict[hn]
        pipe = Pipeline([
            ("sc",  StandardScaler()),
            ("reg", RidgeCV(
                alphas  = alphas,
                cv      = TimeSeriesSplit(n_splits=5),
                scoring = "r2",
            )),
        ])
        r2s  = cross_val_score(pipe, X, y, cv=cv, scoring="r2")
        maes = cross_val_score(pipe, X, y, cv=cv,
                               scoring="neg_mean_absolute_error")
        horizon_sweep[hn] = {
            "r2_mean":  float(r2s.mean()),
            "r2_std":   float(r2s.std()),
            "mae_mean": float(-maes.mean()),
        }
        print(f"  {hn:>4}  {r2s.mean():>+10.4f}  {r2s.std():>8.4f}  {-maes.mean():>12.8f}")

    best_n = max(horizon_sweep, key=lambda hn: horizon_sweep[hn]["r2_mean"])
    print(f"\n  Best horizon: N={best_n}  "
          f"R²={horizon_sweep[best_n]['r2_mean']:+.4f}")

    # Final fit on best horizon with the full dataset to extract coefficients
    y_best     = y_dict[best_n]
    final_pipe = Pipeline([
        ("sc",  StandardScaler()),
        ("reg", RidgeCV(
            alphas  = alphas,
            cv      = TimeSeriesSplit(n_splits=5),
            scoring = "r2",
        )),
    ])
    final_pipe.fit(X, y_best)
    best_alpha = float(final_pipe.named_steps["reg"].alpha_)

    print(f"  Best alpha:   {best_alpha:.4g}")

    return {
        "pipe":          final_pipe,
        "best_n":        best_n,
        "best_alpha":    best_alpha,
        "r2":            horizon_sweep[best_n]["r2_mean"],
        "r2_std":        horizon_sweep[best_n]["r2_std"],
        "mae":           horizon_sweep[best_n]["mae_mean"],
        "horizon_sweep": horizon_sweep,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Stage 4 — Logic & Direction Audit
# ══════════════════════════════════════════════════════════════════════════════

def stage4_direction_audit(
    pipe:          object,
    feature_names: list,
    feature_tfs:   list,
) -> tuple:
    """
    Extract signed coefficients from the fitted RidgeCV and audit each rule.

    Interpretation (after StandardScaler, signs are preserved):
      coef > 0  → feature=+1 (bull rule fires) predicts POSITIVE return ✅  Trend
      coef < 0  → feature=+1 (bull rule fires) predicts NEGATIVE return ⚠️  Mean-Reverting
      |coef| < 5% of strongest → negligible weight                         ⬜  Neutral

    Mean-reverting rules are not necessarily bad, but they warrant inspection:
    the model found that the "bullish" condition historically leads to short-term
    pull-backs rather than continuations.
    """
    coefs  = pipe.named_steps["reg"].coef_
    max_ab = float(np.abs(coefs).max()) or 1.0
    thresh = max_ab * 0.05

    audit: list = []
    for fname, tf, c in zip(feature_names, feature_tfs, coefs):
        c = float(c)
        if abs(c) < thresh:
            alignment = "neutral"
        elif c > 0:
            alignment = "trend"
        else:
            alignment = "reverting"
        audit.append({"feature": fname, "tf": tf, "coef": c, "alignment": alignment})

    n_t = sum(1 for a in audit if a["alignment"] == "trend")
    n_r = sum(1 for a in audit if a["alignment"] == "reverting")
    n_n = sum(1 for a in audit if a["alignment"] == "neutral")
    print(f"  [Stage 4] ✅ trend: {n_t}   ⚠️  reverting: {n_r}   ⬜ neutral: {n_n}")

    return audit, coefs


# ══════════════════════════════════════════════════════════════════════════════
# Stage 5 — Weight Consolidation
# ══════════════════════════════════════════════════════════════════════════════

def stage5_tf_weights(
    coefs:         np.ndarray,
    feature_tfs:   list,
    feature_names: list,
) -> dict:
    """
    Three-step weight derivation:
      1. Absolute magnitude: Strength_i = |coef_i|
      2. Group-sum by timeframe: TF_strength = Σ Strength_i  for all rules in TF
      3. Normalize: Weight_TF = TF_strength / grand_total × 100

    Result: a dict that sums to 100% (modulo tiny floating-point rounding).
    """
    abs_coefs  = np.abs(coefs)
    unique_tfs = sorted(set(feature_tfs), key=lambda t: TF_MINUTES.get(t, 9999))

    tf_rules:    dict = {tf: [] for tf in unique_tfs}
    tf_strength: dict = {tf: 0.0 for tf in unique_tfs}

    for fname, tf, ac in zip(feature_names, feature_tfs, abs_coefs):
        tf_rules[tf].append((fname, float(ac)))
        tf_strength[tf] += float(ac)

    grand_total = sum(tf_strength.values())
    if grand_total <= 0:
        equal   = round(100.0 / len(unique_tfs), 2)
        weights = {tf: equal for tf in unique_tfs}
    else:
        weights = {
            tf: round(tf_strength[tf] / grand_total * 100.0, 2)
            for tf in unique_tfs
        }

    return {
        "weights":     weights,
        "tf_strength": tf_strength,
        "tf_rules":    tf_rules,
        "unique_tfs":  unique_tfs,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Deliverable report
# ══════════════════════════════════════════════════════════════════════════════

def print_deliverable(
    symbol: str,
    s3:     dict,
    s4:     tuple,
    s5:     dict,
    n_obs:  int,
) -> None:
    audit, _coefs = s4
    weights       = s5["weights"]
    tf_rules      = s5["tf_rules"]
    tf_strength   = s5["tf_strength"]
    unique_tfs    = s5["unique_tfs"]

    sep = "═" * 74
    print(f"\n{sep}")
    print(f"  DELIVERABLE — 5-Stage TF Weight Pipeline  [{symbol}]")
    print(sep)

    # ── Key metrics ──────────────────────────────────────────────────────────
    print(f"\n  Training observations : {n_obs:,}")
    print(f"  Optimal Horizon N     : {s3['best_n']} × 5m candles "
          f"= {s3['best_n'] * 5} min forward")
    print(f"  Best Alpha (L2)       : {s3['best_alpha']:.4g}")
    print(f"  CV R²                 : {s3['r2']:+.4f} ± {s3['r2_std']:.4f}")
    print(f"  CV MAE                : {s3['mae']:.8f}  (fraction of price)")

    # ── Horizon sweep table ───────────────────────────────────────────────────
    print(f"\n  {'─'*74}")
    print(f"  Horizon Sweep  (R² from TimeSeriesSplit-5 cross-validation)")
    print(f"  {'N':>4}  {'R² mean':>10}  {'R² std':>8}  {'MAE':>14}  {'':}")
    print(f"  {'─'*4}  {'─'*10}  {'─'*8}  {'─'*14}  {'─'*12}")
    for hn, m in sorted(s3["horizon_sweep"].items()):
        marker = "← BEST" if hn == s3["best_n"] else ""
        print(f"  {hn:>4}  {m['r2_mean']:>+10.4f}  {m['r2_std']:>8.4f}"
              f"  {m['mae_mean']:>14.8f}  {marker}")

    # ── Main deliverable table ────────────────────────────────────────────────
    print(f"\n  {'─'*74}")
    print(f"  Timeframe Weight Table")
    print(f"  {'TF (min)':>8}  {'Rules':>5}  {'Abs Strength':>13}  "
          f"{'Weight %':>9}  {'Bar'}")
    print(f"  {'─'*8}  {'─'*5}  {'─'*13}  {'─'*9}  {'─'*24}")
    for tf in unique_tfs:
        n_rules  = len(tf_rules[tf])
        strength = tf_strength[tf]
        w        = weights[tf]
        bar      = "█" * max(1, int(w / 5))
        print(f"  {tf:>8}  {n_rules:>5}  {strength:>13.4f}  {w:>8.1f}%  {bar}")
    total_w = sum(weights.values())
    print(f"  {'─'*8}  {'─'*5}  {'─'*13}  {'─'*9}")
    print(f"  {'TOTAL':>8}  {sum(len(tf_rules[t]) for t in unique_tfs):>5}"
          f"  {sum(tf_strength.values()):>13.4f}  {total_w:>8.1f}%")

    # ── Per-rule breakdown (sorted by |coef|) ─────────────────────────────────
    print(f"\n  {'─'*74}")
    print(f"  Per-Rule Breakdown (all rules, sorted by |coef|)")
    sym_map = {"trend": "✅", "reverting": "⚠️ ", "neutral": "⬜"}
    print(f"  {'Status':>4}  {'Rule':30}  {'TF':>5}  {'coef':>10}")
    print(f"  {'─'*4}  {'─'*30}  {'─'*5}  {'─'*10}")
    for a in sorted(audit, key=lambda x: abs(x["coef"]), reverse=True):
        sym = sym_map.get(a["alignment"], "?")
        print(f"  {sym}  {a['feature']:<30}  {a['tf']:>5}  {a['coef']:>+10.4f}")

    # ── Warnings ──────────────────────────────────────────────────────────────
    reverting = [a for a in audit if a["alignment"] == "reverting"]
    neutral   = [a for a in audit if a["alignment"] == "neutral"]
    trending  = [a for a in audit if a["alignment"] == "trend"]

    print(f"\n  {'─'*74}")
    print(f"  Logic Audit Summary:  "
          f"✅ trend: {len(trending)}   "
          f"⚠️  mean-reverting: {len(reverting)}   "
          f"⬜ neutral: {len(neutral)}")

    if reverting:
        print("\n  ⚠️  Mean-Reverting Rules — bullish signal predicted negative return:")
        print("      (Consider reviewing rule direction, removing, or using as a contrarian gate)")
        for a in sorted(reverting, key=lambda x: abs(x["coef"]), reverse=True):
            print(f"      {a['feature']:<32}  TF={a['tf']:>5}  coef={a['coef']:+.4f}")
    else:
        print("\n  ✅  No mean-reverting rules detected.")

    if neutral:
        print(f"\n  ⬜  Negligible Rules (|coef| < 5% of strongest — low predictive power):")
        for a in neutral:
            print(f"      {a['feature']:<32}  TF={a['tf']:>5}  coef={a['coef']:+.6f}")

    # ── Interpretation guide ──────────────────────────────────────────────────
    print(f"\n  {'─'*74}")
    print("  Interpretation:")
    print("  • R² > 0        model explains variance in forward returns")
    print("  • R² < 0        model worse than predicting the mean (noisy data)")
    print("  • MAE           mean absolute prediction error (fraction of price)")
    print("  • ✅ trend       coef > 0: bull rule → positive return (expected)")
    print("  • ⚠️  reverting   coef < 0: bull rule → negative return (mean reversion)")
    print("  • ⬜ neutral      |coef| < 5% of strongest → negligible weight")
    print("  • Weight %       use as multiplier when composing MTF_Score in engine")
    print(f"\n{sep}\n")


# ══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="5-Stage Timeframe Weight Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--strategy", default="Main Crypto.json",
                        help="Strategy JSON file in this directory")
    parser.add_argument("--symbol",   default="BTCUSDT",
                        help="Bybit linear perpetual symbol")
    parser.add_argument("--candles",  type=int, default=15000,
                        help="5m training candles (after warmup)")
    parser.add_argument("--horizons", nargs="+", type=int,
                        default=[6, 12, 18, 24],
                        help="Forward-return horizons in 5m candles")
    args = parser.parse_args()

    strat_path = app_paths.STRATEGIES_DIR / args.strategy

    print(f"\n{'═'*74}")
    print(f"  5-Stage TF Weight Pipeline")
    print(f"  Symbol: {args.symbol}  |  Strategy: {args.strategy}")
    print(f"  Candles: {args.candles:,}  |  Horizons: {args.horizons}")
    print(f"{'═'*74}\n")

    # ── Load and parse strategy ───────────────────────────────────────────────
    print(f"Loading: {strat_path}")
    if not strat_path.exists():
        sys.exit(f"ERROR: Strategy file not found: {strat_path}")

    with open(strat_path, encoding="utf-8") as f:
        strat = json.load(f)

    all_rules    = [r for r in strat.get("rules", []) if r.get("gate", 0) == 0]
    active_rules = [r for r in all_rules if r.get("active", 0)]
    print(f"  Active signal rules: {len(active_rules)} / {len(all_rules)}")

    tfs_needed = sorted(
        {str(r["tf"]) for r in active_rules},
        key=lambda t: TF_MINUTES.get(t, 9999),
    )
    print(f"  Timeframes in use:   {tfs_needed}\n")

    # ── Fetch 5m base data ────────────────────────────────────────────────────
    # Fetch extra: warmup + max_horizon buffer + rounding margin
    max_horizon = max(args.horizons)
    fetch_5m    = args.candles + WARMUP_CANDLES + max_horizon + 100

    print(f"[Data] Fetching {fetch_5m:,} × 5m candles for {args.symbol}...")
    df_5m = _fetch_bybit(args.symbol, "5", fetch_5m)
    if df_5m.empty:
        sys.exit("ERROR: No 5m data returned from Bybit.")
    print(f"  Got {len(df_5m):,} bars  "
          f"({df_5m['Time'].iloc[0]}  →  {df_5m['Time'].iloc[-1]})")

    # ── Fetch HTF data ────────────────────────────────────────────────────────
    htf_data: dict = {}
    for tf in tfs_needed:
        if tf == "5":
            continue
        tf_min     = TF_MINUTES.get(tf, int(tf))
        # Time span covered by 5m fetch in minutes; convert to HTF candle count
        span_min   = fetch_5m * 5
        htf_fetch  = (span_min // tf_min) + WARMUP_CANDLES + 100
        htf_fetch  = max(htf_fetch, 1000)
        print(f"[Data] Fetching {htf_fetch:,} × {tf}m candles...")
        htf_data[tf] = _fetch_bybit(args.symbol, tf, htf_fetch)
        print(f"  Got {len(htf_data[tf]):,} bars")

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    print("\n[Stage 1] Building features with anti-leakage HTF sync...")
    df_feat = stage1_build_feature_df(df_5m, all_rules, htf_data)

    if len(df_feat) > args.candles:
        df_feat = df_feat.tail(args.candles).reset_index(drop=True)
    print(f"  Training window kept: {len(df_feat):,} candles")

    # ── Stage 2 ───────────────────────────────────────────────────────────────
    print("\n[Stage 2] Engineering sentiment vectors and forward returns...")
    X, y_dict, feature_names, feature_tfs = stage2_features_targets(
        df_feat, all_rules, args.horizons)

    if len(X) < 30:
        sys.exit(f"ERROR: Only {len(X)} valid observations — need ≥ 30. "
                 "Increase --candles or check rule configuration.")

    # ── Stage 3 ───────────────────────────────────────────────────────────────
    print("\n[Stage 3] RidgeCV optimization  (alphas=logspace(-3,6,20) | TSS-5 CV)...")
    s3 = stage3_ridgecv(X, y_dict, args.horizons)

    # ── Stage 4 ───────────────────────────────────────────────────────────────
    print("\n[Stage 4] Logic & direction audit...")
    s4 = stage4_direction_audit(s3["pipe"], feature_names, feature_tfs)

    # ── Stage 5 ───────────────────────────────────────────────────────────────
    print("\n[Stage 5] Consolidating weights by timeframe...")
    s5 = stage5_tf_weights(s4[1], feature_tfs, feature_names)
    for tf in s5["unique_tfs"]:
        print(f"  TF {tf:>5} → {s5['weights'][tf]:.1f}%")

    # ── Deliverable ───────────────────────────────────────────────────────────
    print_deliverable(args.symbol, s3, s4, s5, n_obs=len(X))


if __name__ == "__main__":
    main()
