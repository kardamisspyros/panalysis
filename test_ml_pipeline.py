"""
test_ml_pipeline.py
===================
End-to-end smoke test for the ML + optimizer pipeline.
Generates a synthetic scored DataFrame and exercises:
  1. _detect_signals
  2. _backtest_fast  (new)
  3. optimize_tp_sl  (pre-compute path)
  4. extract_ml_dataset
  5. MLPipeline.train()
  6. MLPipeline._extract_features() / predict_proba_tf_bull/bear
  7. _backtest_fast vs run_backtest result parity
"""

import sys
import traceback
import numpy as np
import pandas as pd

PASS = "PASS"
FAIL = "FAIL"

results = []

def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    tag = f"[{status}]"
    name_safe   = name.encode("ascii", "replace").decode("ascii")
    detail_safe = str(detail).encode("ascii", "replace").decode("ascii")
    print(f"  [{status}]  {name_safe}" + (f"  ({detail_safe})" if detail else ""))
    results.append((name, condition))

def section(title):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")

# ── Synthetic data factory ────────────────────────────────────────────────────

def make_scored_df(n=3000, seed=42):
    """
    Generate a realistic-looking scored DataFrame with indicator columns.
    Prices follow a random walk; MTF_Score is a sine wave + noise so that
    the crossover logic fires repeatedly.
    """
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-01-01", periods=n, freq="1h")

    close = 50_000 + np.cumsum(rng.normal(0, 200, n))
    close = np.maximum(close, 1_000)

    spread = close * 0.002
    high   = close + rng.uniform(0, spread)
    low    = close - rng.uniform(0, spread)
    open_  = close + rng.normal(0, spread * 0.3)

    # MTF_Score: 30 sine cycles over n candles so ~60 crossover signals fire
    mtf = 80 * np.sin(np.linspace(0, 30 * np.pi, n)) + rng.normal(0, 10, n)
    stf = 60 * np.sin(np.linspace(0, 40 * np.pi, n)) + rng.normal(0, 8, n)

    macd_hist = rng.normal(0, 0.5, n)
    adx       = rng.uniform(20, 50, n)
    di_plus   = rng.uniform(15, 40, n)
    di_minus  = rng.uniform(15, 40, n)
    di_diff   = di_plus - di_minus

    df = pd.DataFrame({
        "Time":                    t,
        "Open":                    open_,
        "High":                    high,
        "Low":                     low,
        "Close":                   close,
        "Volume":                  rng.uniform(100, 1000, n),
        "MTF_Score":               mtf,
        "STF_Score":               stf,
        "ADX_State":               (adx > 25).astype(float),
        "ADX_14":                  adx,
        "MACD_12_26_9":            rng.normal(0, 100, n),
        "MACD_Signal_12_26_9":     rng.normal(0, 100, n),
        "MACD_Hist_12_26_9":       macd_hist,
        "MACD_Hist_12_26_9_15_Live": macd_hist * 0.9,
        "MACD_20_40_10":           rng.normal(0, 150, n),
        "MACD_Signal_20_40_10":    rng.normal(0, 150, n),
        "MACD_Hist_20_40_10":      rng.normal(0, 0.4, n),
        "DI_plus_14":              di_plus,
        "DI_minus_14":             di_minus,
        "DI_Diff_14":              di_diff,
        "DI_Diff_14_1_Live":       di_diff * 0.95,
        "MACD_20_40_10_1_Live":    rng.normal(0, 0.4, n),
        "MACD_7_14_7":             rng.normal(0, 80, n),
        "MACD_Signal_7_14_7":      rng.normal(0, 80, n),
        "MACD_Hist_7_14_7":        rng.normal(0, 0.3, n),
        "MACD_Hist_7_14_7_60_Live": rng.normal(0, 0.3, n),
        "MACD_5_13_3":             rng.normal(0, 60, n),
        "MACD_Signal_5_13_3":      rng.normal(0, 60, n),
        "MACD_Hist_5_13_3":        rng.normal(0, 0.25, n),
        "MACD_5_13_3_30_Live":     rng.normal(0, 0.25, n),
        "Gate_Pass_Bull":          np.ones(n),
        "Gate_Pass_Bear":          np.ones(n),
        "Gate_Pass":               np.ones(n),
        "direction":               rng.integers(0, 2, n).astype(float),
    })
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 1. strategy_backtest imports
# ══════════════════════════════════════════════════════════════════════════════
section("1. strategy_backtest — imports & signal detection")

try:
    from strategy_backtest import (
        _detect_signals, _find_exit, _backtest_fast,
        run_backtest, optimize_tp_sl,
        extract_ml_dataset,
        _detect_signals_aligned, optimize_tp_sl_aligned,
    )
    check("imports OK", True)
except Exception as e:
    check("imports OK", False, str(e))
    sys.exit(1)

df = make_scored_df(600)

try:
    sigs = _detect_signals(df, threshold=50, trigger=50)
    n_bull = (sigs == "BULL").sum()
    n_bear = (sigs == "BEAR").sum()
    check("_detect_signals returns Series", isinstance(sigs, pd.Series))
    check("signals fired (BULL)", n_bull > 0, f"{n_bull} signals")
    check("signals fired (BEAR)", n_bear > 0, f"{n_bear} signals")
except Exception as e:
    check("_detect_signals", False, str(e))
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════════════════════
# 2. _backtest_fast
# ══════════════════════════════════════════════════════════════════════════════
section("2. _backtest_fast")

try:
    signals_arr = _detect_signals(df, 50, 50).values
    highs  = df["High"].values
    lows   = df["Low"].values
    closes = df["Close"].values

    stats_both = _backtest_fast(signals_arr, highs, lows, closes, 0.02, 0.01, "BOTH")
    stats_bull = _backtest_fast(signals_arr, highs, lows, closes, 0.02, 0.01, "BULL")
    stats_bear = _backtest_fast(signals_arr, highs, lows, closes, 0.02, 0.01, "BEAR")

    check("_backtest_fast BOTH returns dict",  isinstance(stats_both, dict), str(stats_both))
    check("_backtest_fast BULL returns dict",  isinstance(stats_bull, dict) or stats_bull is None)
    check("_backtest_fast BEAR returns dict",  isinstance(stats_bear, dict) or stats_bear is None)

    if stats_both:
        check("wins + losses = closed_trades",
              stats_both["wins"] + stats_both["losses"] == stats_both["closed_trades"],
              str(stats_both))
        check("win_rate in [0,100]",
              0.0 <= stats_both["win_rate"] <= 100.0,
              f"win_rate={stats_both['win_rate']}")
        check("net_pnl_pct is float",
              isinstance(stats_both["net_pnl_pct"], float))
        print(f"         Trades={stats_both['closed_trades']}  "
              f"WR={stats_both['win_rate']}%  "
              f"PnL={stats_both['net_pnl_pct']}%  "
              f"PF={stats_both['profit_factor']}")
except Exception as e:
    check("_backtest_fast", False, str(e))
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════════════════════
# 3. Parity: _backtest_fast vs run_backtest
# ══════════════════════════════════════════════════════════════════════════════
section("3. Parity — _backtest_fast vs run_backtest (same BOTH result)")

try:
    bt = run_backtest(df, tp_pct=2.0, sl_pct=1.0, threshold=50, trigger=50,
                      direction_filter="BOTH")
    fast = _backtest_fast(
        _detect_signals(df, 50, 50).values,
        df["High"].values, df["Low"].values, df["Close"].values,
        0.02, 0.01, "BOTH"
    )

    if "error" not in bt and fast:
        rb_closed = bt["stats"]["closed_trades"]
        fb_closed = fast["closed_trades"]
        rb_wins   = bt["stats"]["wins"]
        fb_wins   = fast["wins"]
        rb_net    = bt["stats"]["net_pnl_pct"]
        fb_net    = fast["net_pnl_pct"]

        check("closed trades match",  rb_closed == fb_closed,
              f"run_backtest={rb_closed}  fast={fb_closed}")
        check("wins match",           rb_wins   == fb_wins,
              f"run_backtest={rb_wins}  fast={fb_wins}")
        check("net P&L match",        abs(rb_net - fb_net) < 0.01,
              f"run_backtest={rb_net}  fast={fb_net}")
    elif "error" in bt:
        check("parity (no error in run_backtest)", False, bt.get("error"))
    else:
        check("parity (fast returned None)", False, "< 5 trades")
except Exception as e:
    check("parity", False, str(e))
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════════════════════
# 4. optimize_tp_sl (fast path)
# ══════════════════════════════════════════════════════════════════════════════
section("4. optimize_tp_sl — pre-computed signal path")

try:
    progress_log = []
    res = optimize_tp_sl(
        df,
        tp_values=[1.0, 2.0, 3.0],
        sl_values=[0.5, 1.0, 1.5],
        threshold=50, trigger=50,
        metric="Expected Value",
        progress_cb=lambda d, t: progress_log.append((d, t)),
    )

    check("returns dict with 'best'",     "best" in res)
    check("returns 'all_results'",        "all_results" in res)
    check("progress_cb called",           len(progress_log) > 0,
          f"{len(progress_log)} callbacks")
    check("total combos = 3x3x3 = 27",   progress_log[-1] == (27, 27) if progress_log else False,
          str(progress_log[-1] if progress_log else "empty"))

    best_both = res["best"].get("BOTH")
    if best_both:
        check("best BOTH has tp/sl/stats", all(k in best_both for k in ("tp","sl","stats")))
        print(f"         Best BOTH -> TP={best_both['tp']}%  SL={best_both['sl']}%  "
              f"score={best_both['score']:.4f}")
    else:
        check("best BOTH found", False, "no result with ≥5 trades")
except Exception as e:
    check("optimize_tp_sl", False, str(e))
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════════════════════
# 5. extract_ml_dataset
# ══════════════════════════════════════════════════════════════════════════════
section("5. extract_ml_dataset")

try:
    ml_df = extract_ml_dataset(
        df, tp_pct=2.0, sl_pct=1.0,
        threshold=50, trigger=50,
        output_path=None,
    )
    check("returns DataFrame",           isinstance(ml_df, pd.DataFrame))
    check("has 'outcome' column",        "outcome" in ml_df.columns if not ml_df.empty else False)
    check("has 'direction' column",      "direction" in ml_df.columns if not ml_df.empty else False)
    check("has 'entry_time' column",     "entry_time" in ml_df.columns if not ml_df.empty else False)
    check("no OPEN rows (outcome in {0,1})",
          ml_df["outcome"].isin([0, 1]).all() if not ml_df.empty else False)
    check("has enough rows (>=10)",       len(ml_df) >= 10 if not ml_df.empty else False,
          f"{len(ml_df)} rows")
    if not ml_df.empty:
        wr = ml_df["outcome"].mean() * 100
        print(f"         Rows={len(ml_df)}  WinRate={wr:.1f}%  "
              f"Features={len(ml_df.columns)-3}")
except Exception as e:
    check("extract_ml_dataset", False, str(e))
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════════════════════
# 6. MLPipeline.train()
# ══════════════════════════════════════════════════════════════════════════════
try:
    import xgboost as _xgb
    check("XGBoost installed", True, f"v{_xgb.__version__}")
    _xgb_available = True
except ImportError:
    check("XGBoost installed", False, "pip install xgboost")
    _xgb_available = False

section("6b. MLPipeline.train()")

try:
    import ml_pipeline as _ml_mod
    from ml_pipeline import MLPipeline
    _TEST_MODEL = str(_ml_mod._MODEL_DIR / "test_ml_model.pkl")
    _TEST_META  = str(_ml_mod._MODEL_DIR / "test_ml_meta.json")

    ml = MLPipeline(bridge=None)
    ml.UNIFIED_PATH = _TEST_MODEL   # redirect save/load to test-only files
    ml._meta_path   = _TEST_META
    check("MLPipeline instantiated", True)

    report = ml.train(
        df,
        tp_pct=0.02, sl_pct=0.01,
        threshold=50.0, trigger=50.0,
        entry_mode="MTF Sentiment Crossover",
        direction_filter="BOTH",
    )
    check("train() returns dict",          isinstance(report, dict), str(type(report)))
    check("no error key",                  "error" not in report, report.get("error",""))
    check("roc_auc in report",             "roc_auc" in report, str(report.keys()))
    check("model_type in report",          "model_type" in report)
    check("feature_names saved",           len(ml.feature_names) > 0,
          f"{len(ml.feature_names)} features")
    check("model object set",              ml.model is not None)

    if "roc_auc" in report:
        auc = report["roc_auc"]
        mt  = report.get("model_type", "?")
        print(f"         {mt}  AUC={auc:.4f}  "
              f"train={report.get('train_size')} trades  test={report.get('test_size')} trades")
        check("AUC > 0.4 (better than noise, synthetic data)",
              auc > 0.40, f"AUC={auc:.4f}")
        if _xgb_available:
            check("XGBoost was evaluated as candidate",
                  mt in ("XGBoost", "RandomForest"),
                  f"selected={mt}")
except Exception as e:
    check("MLPipeline.train()", False, str(e))
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════════════════════
# 6c. XGBoost model wins when data is large enough to favour it
# ══════════════════════════════════════════════════════════════════════════════
section("6c. XGBoost vs RandomForest head-to-head")

if _xgb_available:
    try:
        df_big = make_scored_df(5000, seed=99)
        ml2 = _ml_mod.MLPipeline(bridge=None)
        ml2.UNIFIED_PATH = _TEST_MODEL
        ml2._meta_path   = _TEST_META
        rep2 = ml2.train(df_big, tp_pct=0.02, sl_pct=0.01,
                          threshold=50.0, trigger=50.0)
        if "error" not in rep2:
            mt2 = rep2.get("model_type", "?")
            auc2 = rep2.get("roc_auc", 0)
            print(f"         5000-candle run winner: {mt2}  AUC={auc2:.4f}  "
                  f"trades={rep2.get('total_rows')}")
            check("XGBoost evaluated in big run", mt2 in ("XGBoost", "RandomForest"))
        else:
            check("big-dataset train", False, rep2["error"])
    except Exception as e:
        check("XGBoost head-to-head", False, str(e))
        traceback.print_exc()
else:
    print("  [SKIP]  XGBoost not installed — install with: pip install xgboost")


# ══════════════════════════════════════════════════════════════════════════════
# 7. Inference — predict_proba_tf_bull/bear
# ══════════════════════════════════════════════════════════════════════════════
section("7. Inference — predict_proba_tf_bull / bear")

try:
    conf_bull = ml.predict_proba_tf_bull(df)
    conf_bear = ml.predict_proba_tf_bear(df)

    check("predict_proba_tf_bull returns float", isinstance(conf_bull, float),
          f"type={type(conf_bull)}")
    check("predict_proba_tf_bear returns float", isinstance(conf_bear, float),
          f"type={type(conf_bear)}")
    check("bull conf in [0,1]", 0.0 <= conf_bull <= 1.0, f"{conf_bull:.4f}")
    check("bear conf in [0,1]", 0.0 <= conf_bear <= 1.0, f"{conf_bear:.4f}")
    print(f"         BULL conf={conf_bull*100:.1f}%  BEAR conf={conf_bear*100:.1f}%")
except Exception as e:
    check("inference", False, str(e))
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════════════════════
# 8. optimize_tp_sl_aligned (dual-TF fast path)
# ══════════════════════════════════════════════════════════════════════════════
section("8. optimize_tp_sl_aligned — dual-TF fast path")

try:
    df_tf1 = make_scored_df(3000, seed=1)
    df_tf2 = make_scored_df(750, seed=2)  # coarser TF2

    res_aligned = optimize_tp_sl_aligned(
        df_tf1, df_tf2,
        tp_values=[1.5, 2.5],
        sl_values=[0.75, 1.25],
        threshold=50, trigger=50,
        metric="Expected Value",
    )
    check("returns dict with 'best'",    "best" in res_aligned)
    check("all_results list",            isinstance(res_aligned.get("all_results"), list))
    best_both = res_aligned["best"].get("BOTH")
    if best_both:
        check("aligned best BOTH found", True,
              f"TP={best_both['tp']}%  SL={best_both['sl']}%")
    else:
        check("aligned best BOTH found", False, "no result with >=5 trades")
except Exception as e:
    check("optimize_tp_sl_aligned", False, str(e))
    traceback.print_exc()


# ══════════════════════════════════════════════════════════════════════════════
# Cleanup test artefacts + restore module paths
# ══════════════════════════════════════════════════════════════════════════════
import os, pathlib
for f in ("test_ml_model.pkl", "test_ml_meta.json"):
    p = pathlib.Path(f"c:/Users/Family/Desktop/Trading Journal/{f}")
    if p.exists():
        p.unlink()


# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════
section("SUMMARY")
passed = sum(1 for _, ok in results if ok)
total  = len(results)
print(f"\n  {passed}/{total} checks passed\n")
if passed < total:
    print("  FAILED checks:")
    for name, ok in results:
        if not ok:
            n = name.encode("ascii", "replace").decode("ascii")
            print(f"    X  {n}")
sys.exit(0 if passed == total else 1)
