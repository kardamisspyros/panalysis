"""
ml_reverse_sl.py  —  Reverse-Signal SL Optimizer (ML)
======================================================
Trains a RandomForestRegressor to predict the Maximum Adverse Excursion (MAE%)
for each entry in Reverse-on-Signal mode.

MAE = worst intrabar move against the position between entry and the REV-exit
candle, as a % of entry price.  It is the minimum SL that would have kept the
trade alive until the next opposite signal.

Two outputs
-----------
optimal_sl_pct   : global recommended SL — the mae_percentile-th percentile
                   of historical MAEs × (1 + safety_margin).  Use as a fixed
                   SL in the strategy config.

efficient_sl_pct : smallest SL within 90% of peak Expected Value from a
                   grid-search over sl_scan_values.  A complementary view
                   from the pure performance angle.

Per-entry dynamic SL (live inference)
--------------------------------------
predict_sl(df_scored) → float
    Predicts the MAE for the current entry from indicator conditions at the
    last closed candle and returns MAE × (1 + safety_margin).
    Falls back to optimal_sl_pct when the model is absent or fails.

File layout
-----------
    ml_reverse_sl_{ASSET}.pkl           ← trained RandomForestRegressor
    ml_reverse_sl_meta_{ASSET}.json     ← thresholds, metrics, ev_curve
"""

import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("QuantBot.MLReverseSL")

from app_paths import MODELS_DIR as _MODEL_DIR
_MIN_SL    = 0.10   # hard floor: never recommend below 0.1% SL


class MLReverseSL:
    """
    Reverse-Signal SL Optimizer backed by a RandomForestRegressor.

    Parameters
    ----------
    asset           : Bybit symbol used for per-asset file naming.
    mae_percentile  : Percentile of the MAE distribution used to derive
                      optimal_sl_pct (default 80 — protects 80% of trades).
    safety_margin   : Multiplicative buffer added on top of predicted MAE
                      (default 0.15 = +15%).
    """

    def __init__(self,
                 asset:          str   = "default",
                 mae_percentile: int   = 80,
                 safety_margin:  float = 0.15):
        self.asset            = asset.upper().replace("/", "_")
        self.mae_percentile   = mae_percentile
        self.safety_margin    = safety_margin
        self.model            = None
        self.feature_names:   list = []
        self.is_trained       = False
        self.optimal_sl_pct   = 1.0
        self.efficient_sl_pct = 1.0
        self.metrics:         dict = {}

        self._model_path = str(_MODEL_DIR / f"ml_reverse_sl_{self.asset}.pkl")
        self._meta_path  = str(_MODEL_DIR / f"ml_reverse_sl_meta_{self.asset}.json")

        self._try_load()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _try_load(self):
        try:
            import joblib
            if (os.path.exists(self._model_path)
                    and os.path.exists(self._meta_path)):
                self.model = joblib.load(self._model_path)
                with open(self._meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
                self.feature_names    = meta.get("feature_names",    [])
                self.optimal_sl_pct   = meta.get("optimal_sl_pct",   1.0)
                self.efficient_sl_pct = meta.get("efficient_sl_pct", 1.0)
                self.mae_percentile   = meta.get("mae_percentile",   80)
                self.safety_margin    = meta.get("safety_margin",    0.15)
                self.metrics          = meta.get("metrics",          {})
                self.is_trained       = True
                logger.info(
                    "MLReverseSL loaded (%s) — features=%d  "
                    "opt_sl=%.2f%%  eff_sl=%.2f%%",
                    self.asset, len(self.feature_names),
                    self.optimal_sl_pct, self.efficient_sl_pct)
        except Exception as exc:
            logger.warning("MLReverseSL load failed: %s", exc)

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self,
              df_scored:        pd.DataFrame,
              tp_pct:           float = 5.0,
              threshold:        float = 50.0,
              trigger:          float = 50.0,
              entry_mode:       str   = "MTF Sentiment Crossover",
              direction_filter: str   = "BOTH",
              sl_scan_values:   list  = None,
              progress_cb             = None) -> dict:
        """
        Full training pipeline:

        1. Extract MAE dataset from reverse-mode backtest (passive SL=50%).
        2. Train RandomForestRegressor: entry_features → mae_pct.
        3. Derive optimal_sl_pct from the MAE percentile distribution.
        4. Run SL grid-search (optimize_sl_reverse) for efficient_sl_pct.
        5. Persist model + metadata.

        Parameters
        ----------
        tp_pct          : Protective TP used in both MAE extraction and grid
                          search (default 5 %).
        sl_scan_values  : SL% values for the grid search.
                          Default: 0.25, 0.50, … 4.00 (16 values).
        progress_cb     : Optional callable(done, total) — unified progress
                          covering both MAE extraction trades and SL scan steps.

        Returns
        -------
        dict with keys: n_rev_trades, optimal_sl_pct, efficient_sl_pct,
                        test_mae_pct, test_r2, mae_p50, mae_p80, mae_p95,
                        ev_curve, best_grid_sl, feature_importances.
        On failure:     {"error": "<reason>"}
        """
        try:
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.model_selection import TimeSeriesSplit, cross_val_score
            from sklearn.metrics import mean_absolute_error, r2_score
            import joblib
        except ImportError:
            return {"error": "scikit-learn / joblib not installed.  "
                             "Run: pip install scikit-learn joblib"}

        from strategy_backtest import (extract_reverse_mae_dataset,
                                       optimize_sl_reverse)

        if sl_scan_values is None:
            sl_scan_values = [round(v * 0.25, 2) for v in range(1, 17)]  # 0.25…4.00

        # ── Step 1: MAE labeled dataset ───────────────────────────────────────
        df_mae = extract_reverse_mae_dataset(
            df_scored,
            tp_pct           = tp_pct,
            threshold        = threshold,
            trigger          = trigger,
            entry_mode       = entry_mode,
            direction_filter = direction_filter,
            output_path      = None,
        )

        if df_mae.empty:
            return {"error": "No REV trades found — try a larger candle limit."}
        if len(df_mae) < 20:
            return {"error": (f"Too few REV trades ({len(df_mae)}) for reliable "
                              "training. Increase candle limit.")}

        # ── Step 2: prepare X, y ─────────────────────────────────────────────
        _drop = {"mae_pct", "hold_candles", "entry_time"}
        X = df_mae.drop(columns=[c for c in _drop if c in df_mae.columns])
        X = X.select_dtypes(include=[np.number]).fillna(0.0)
        y = df_mae["mae_pct"].values.astype(float)

        zero_var = X.columns[X.var() == 0].tolist()
        if zero_var:
            logger.info("Dropping %d zero-variance features: %s", len(zero_var), zero_var)
            X = X.drop(columns=zero_var)

        feature_names = list(X.columns)
        n_total = len(X)
        split   = max(1, int(n_total * 0.80))

        X_train, X_test = X.iloc[:split].values, X.iloc[split:].values
        y_train, y_test = y[:split],              y[split:]

        logger.info(
            "MAE dataset: %d REV trades | %d features | "
            "train=%d  test=%d | p50=%.3f%%  p80=%.3f%%  p95=%.3f%%",
            n_total, len(feature_names), split, len(y_test),
            float(np.percentile(y, 50)),
            float(np.percentile(y, 80)),
            float(np.percentile(y, 95)))

        # Regressor depth scales with training-set size
        if split < 150:
            n_est, depth = 200, 5
        elif split < 400:
            n_est, depth = 300, 6
        else:
            n_est, depth = 400, 7

        model = RandomForestRegressor(
            n_estimators     = n_est,
            max_depth        = depth,
            min_samples_leaf = max(1, split // 30),
            random_state     = 42,
            n_jobs           = -1,
        )

        n_splits  = min(5, max(2, split // 20))
        cv        = TimeSeriesSplit(n_splits=n_splits)
        cv_scores = cross_val_score(
            model, X_train, y_train,
            cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
        cv_mae = -float(cv_scores.mean())

        model.fit(X_train, y_train)

        if len(y_test) > 0:
            test_preds = model.predict(X_test)
            test_mae   = float(mean_absolute_error(y_test, test_preds))
            test_r2    = float(r2_score(y_test, test_preds)) if len(y_test) > 1 else 0.0
        else:
            test_mae, test_r2 = cv_mae, 0.0

        logger.info("RF regressor — CV MAE=%.4f%%  Test MAE=%.4f%%  R²=%.3f",
                    cv_mae, test_mae, test_r2)

        # ── Step 3: global optimal SL from MAE percentile ────────────────────
        mae_raw        = float(np.percentile(y, self.mae_percentile))
        optimal_sl_pct = max(_MIN_SL, round(mae_raw * (1.0 + self.safety_margin), 3))

        # ── Step 4: SL grid-search ────────────────────────────────────────────
        _scan_total = len(sl_scan_values)
        _scan_done  = [0]

        def _pcb(done, total):
            _scan_done[0] = done
            if progress_cb:
                progress_cb(n_total + done, n_total + total)

        sl_result = optimize_sl_reverse(
            df_scored,
            sl_values        = sl_scan_values,
            tp_pct           = tp_pct,
            threshold        = threshold,
            trigger          = trigger,
            entry_mode       = entry_mode,
            direction_filter = direction_filter,
            metric           = "Expected Value",
            efficiency_pct   = 0.90,
            progress_cb      = _pcb,
        )
        efficient_sl_pct = float(sl_result.get("efficient_sl") or optimal_sl_pct)
        efficient_sl_pct = max(_MIN_SL, efficient_sl_pct)

        # ── Step 5: persist ───────────────────────────────────────────────────
        importances: dict = {}
        if hasattr(model, "feature_importances_"):
            importances = {c: round(float(v), 6)
                           for c, v in zip(feature_names,
                                           model.feature_importances_)}

        self.model            = model
        self.feature_names    = feature_names
        self.optimal_sl_pct   = optimal_sl_pct
        self.efficient_sl_pct = efficient_sl_pct
        self.is_trained       = True
        self.metrics = {
            "cv_mae_pct":   round(cv_mae,   4),
            "test_mae_pct": round(test_mae, 4),
            "test_r2":      round(test_r2,  3),
            "n_rev_trades": n_total,
            "mae_p50":      round(float(np.percentile(y, 50)), 4),
            "mae_p80":      round(float(np.percentile(y, 80)), 4),
            "mae_p95":      round(float(np.percentile(y, 95)), 4),
        }

        import joblib
        joblib.dump(model, self._model_path)
        with open(self._meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "asset":               self.asset,
                "tp_pct":              tp_pct,
                "threshold":           threshold,
                "trigger":             trigger,
                "entry_mode":          entry_mode,
                "direction_filter":    direction_filter,
                "mae_percentile":      self.mae_percentile,
                "safety_margin":       self.safety_margin,
                "optimal_sl_pct":      optimal_sl_pct,
                "efficient_sl_pct":    efficient_sl_pct,
                "feature_names":       feature_names,
                "metrics":             self.metrics,
                "feature_importances": importances,
                "ev_curve":            sl_result.get("ev_curve", []),
            }, f, indent=2)

        logger.info(
            "MLReverseSL trained: %d REV trades | opt_sl=%.3f%% | "
            "eff_sl=%.3f%% | test_mae=%.4f%%",
            n_total, optimal_sl_pct, efficient_sl_pct, test_mae)

        return {
            "n_rev_trades":        n_total,
            "optimal_sl_pct":      optimal_sl_pct,
            "efficient_sl_pct":    efficient_sl_pct,
            "test_mae_pct":        round(test_mae, 4),
            "test_r2":             round(test_r2,  3),
            "mae_p50":             round(float(np.percentile(y, 50)), 4),
            "mae_p80":             round(float(np.percentile(y, 80)), 4),
            "mae_p95":             round(float(np.percentile(y, 95)), 4),
            "ev_curve":            sl_result.get("ev_curve", []),
            "best_grid_sl":        sl_result.get("best_sl"),
            "feature_importances": importances,
        }

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_sl(self, df_scored: pd.DataFrame) -> float:
        """
        Predict the recommended SL% for the current entry conditions.

        Uses the last CLOSED candle (iloc[-2]) to avoid intrabar lookahead.
        Falls back to self.optimal_sl_pct when the model is unavailable.

        Returns
        -------
        float — recommended SL% (>= _MIN_SL = 0.10)
        """
        if self.model is None or not self.feature_names:
            return self.optimal_sl_pct
        try:
            if df_scored.empty or len(df_scored) < 2:
                return self.optimal_sl_pct

            _price_cols = {"ATR_14_pct", "price_chg_5", "price_chg_10"}
            if _price_cols & (set(self.feature_names) - set(df_scored.columns)):
                from strategy_backtest import _add_price_features
                df_scored = _add_price_features(df_scored)

            row   = df_scored.iloc[-2]
            feats = {c: float(row[c])
                     if c in df_scored.columns and pd.notna(row[c]) else 0.0
                     for c in self.feature_names}
            X             = np.array([[feats.get(c, 0.0) for c in self.feature_names]])
            predicted_mae = max(0.0, float(self.model.predict(X)[0]))
            return max(_MIN_SL,
                       round(predicted_mae * (1.0 + self.safety_margin), 3))
        except Exception as exc:
            logger.warning("MLReverseSL.predict_sl error: %s", exc)
            return self.optimal_sl_pct
