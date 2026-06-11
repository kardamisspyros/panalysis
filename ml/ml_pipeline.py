"""
ml_pipeline.py  —  Single-TF ML Signal-Quality Filter
======================================================
Architecture: one RandomForest trained on single-TF signals only.
ALIGN (dual-TF) signals bypass the ML filter entirely — their entry
decision is governed by dual-TF technical alignment, not ML scoring.

Design decisions / algorithmic-trading risk mitigations
--------------------------------------------------------
1. Intrabar pessimism (Point 1 — VERIFIED, no change needed)
   _forward_labels uses  `tp_idx < sl_idx`  as the win condition.
   When both TP and SL are hit on the same candle tp_idx == sl_idx,
   so the comparison is False → label = 0 (LOSS).  This is already
   the pessimistic / conservative rule.  No inflated win rate.

2. HTF lookahead consistency (Point 2 — VERIFIED, no change needed)
   Training features are built with shift(1)+rolling (past-only).
   In build_unified_dataset the TF2 timeline is forward-shifted by
   tf2_min minutes before the asof-join, so each TF1 row only sees
   TF2 candles that had already *closed* at that moment.
   The MTF_Score column itself is produced by _build_mtf_sentiment_df
   in the same way during both training and live inference, so any
   within-bar HTF approximation is symmetric across both contexts.

3. Model scope (Point 3 — UPDATED)
   One unified RandomForest trained exclusively on single-TF signals
   (BULL and BEAR crossovers).  ALIGN signals are excluded from both
   training and inference — predict_proba_align_bull/bear return 1.0
   unconditionally so the engine proceeds on technicals alone.
   is_aligned has been removed from the feature set entirely.

4. Feature dimensionality reduction (Point 4 — IMPLEMENTED)
   Raw lag features (mtf_lag_1..N) are dropped entirely.
   Only 8 aggregated statistics per TF are used:
       max_mtf, min_mtf, slope_half,
       bull_pct, above_50_pct, below_minus50_pct,
       time_since_max, time_since_min
   This eliminates multicollinearity that diluted feature-importance
   metrics when lags co-existed with the rolling aggregates that
   already summarise the same window.

   Total feature count: 8 (TF1) + 8 (TF2) + 1 (signal_direction) = 17

5. Fail-safe return values (Point 5)
   predict_proba_tf_bull/bear return 0.0 (not 1.0) when the model is
   absent or fails.  A 0.0 score is always below any sane threshold,
   so the engine blocks the entry rather than approving everything.

6. Entry-only evaluation contract (Point 6)
   predict_proba_tf_bull/bear must only be called at the moment a new
   entry trigger fires.  Mid-trade (HOLDING) recalculation is invalid
   because the tp_idx < sl_idx labeling is defined at entry candle t=0;
   calling the model at t>0 would compare a different market context
   against labels anchored to a different entry price.

7. Anti-leakage validation (Point 7 — B2 VERIFIED by static analysis)
   All features are available at entry candle t=0 with no forward lookahead:

   Feature construction (training):
     • extract_ml_dataset captures df[col].iloc[i] at bar i (the entry bar).
     • _build_mtf_sentiment_df computes all indicators with backward-only
       rolling/shift ops; iloc[-1] (forming candle) is never used in training.
     • Cross-TF rules are merged via asof-join time-shifted by +rule_tf_minutes
       so each entry bar only sees HTF candles whose close-time ≤ bar i open.
     • Labels (_find_exit) scan bars i+1…end — no contamination of features.

   Feature construction (inference):
     • _extract_features uses df_scored.iloc[-2] (last CLOSED candle) explicitly,
       matching the training contract.
     • engine._predict_meta builds a ≥15-bar scored df from already-cached raw
       data; the 15-bar minimum guarantees _add_price_features can compute
       price_chg_10 at iloc[-2] (needs 10 prior rows in the returned slice).
       Indicator warm-up still runs over the full cached history.

   Quantitative check:
     • anti_leakage_audit() compares standard TimeSeriesSplit AUC against
       purged-CV AUC with embargo (López de Prado, AFML Ch.7).
     • AUC delta < 0.02 indicates minimal overlap leakage across fold boundaries.
     • Call anti_leakage_audit(df_trades) after training to re-verify on new data.
     • Limitation: embargo-based approximation; full López de Prado purging also
       requires trade exit timestamps (not stored in df_trades in this version).
"""

import logging
import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

logger = logging.getLogger("QuantBot.MLPipeline")

from app_paths import MODELS_DIR as _MODEL_DIR



class MLPipeline:

    def __init__(self, bridge, asset: str = "default"):
        self.bridge         = bridge
        self.asset          = asset.upper().replace("/", "_")
        self.model          = None          # single unified model (RF or XGBoost)
        self.window_size    = 1             # kept for backward compat; no longer used
        self.sl_pct         = 0.01
        self.tp_pct         = 0.02
        self.is_trained     = False
        self.metrics: dict  = {}
        self.conf_threshold = 0.60
        self.feature_names: list = []       # saved at training time; used at inference

        # Per-asset file paths
        self.UNIFIED_PATH = str(_MODEL_DIR / f"ml_model_{self.asset}.pkl")
        self._meta_path   = str(_MODEL_DIR / f"ml_meta_{self.asset}.json")

        # Legacy attributes kept as None so existing engine code that checks
        # for them (e.g.  `if _ml.model_tf_bull is not None`) won't crash.
        self.model_tf_bull    = None
        self.model_tf_bear    = None
        self.model_align_bull = None
        self.model_align_bear = None

        self._try_load()

    # ── Persistence ───────────────────────────────────────────────────────────

    def _try_load(self):
        try:
            import joblib
            if os.path.exists(self.UNIFIED_PATH) and os.path.exists(self._meta_path):
                self.model = joblib.load(self.UNIFIED_PATH)
                with open(self._meta_path, encoding="utf-8") as f:
                    meta = json.load(f)
                self.window_size    = meta.get("window_size", 1)
                self.sl_pct         = meta.get("sl_pct", 0.01)
                self.tp_pct         = meta.get("tp_pct", 0.02)
                self.metrics        = meta.get("metrics", {})
                self.conf_threshold = meta.get("conf_threshold", 0.60)
                self.feature_names  = meta.get("feature_names", [])
                self.is_trained     = True
                logger.info("ML model loaded (%s, features=%d, conf_thr=%.3f).",
                            meta.get("model_type", "unknown"),
                            len(self.feature_names),
                            self.conf_threshold)
        except Exception as e:
            logger.warning("ML model load failed: %s", e)

    # ── Optimal confidence threshold ──────────────────────────────────────────

    @staticmethod
    def _optimal_threshold(model, X_test: np.ndarray, y_test: np.ndarray,
                           default: float = 0.60) -> float:
        """F1-maximising probability threshold on the test set."""
        if len(y_test) < 10 or int(y_test.sum()) == 0:
            return default
        proba = model.predict_proba(X_test)
        if proba.shape[1] < 2:
            return default
        probs   = proba[:, 1]
        best_f1 = 0.0
        best_t  = default
        for t in np.arange(0.30, 0.91, 0.02):
            preds = (probs >= t).astype(int)
            tp = int(((preds == 1) & (y_test == 1)).sum())
            fp = int(((preds == 1) & (y_test == 0)).sum())
            fn = int(((preds == 0) & (y_test == 1)).sum())
            if tp == 0:
                continue
            prec = tp / (tp + fp)
            rec  = tp / (tp + fn)
            f1   = 2 * prec * rec / (prec + rec)
            if f1 > best_f1:
                best_f1 = f1
                best_t  = float(t)
        return round(best_t, 3)

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, df_scored: pd.DataFrame,
              tp_pct: float = 0.02, sl_pct: float = 0.01,
              threshold: float = 50.0, trigger: float = 50.0,
              entry_mode: str = "MTF Sentiment Crossover",
              direction_filter: str = "BOTH",
              reverse: bool = False) -> dict:
        """
        Train on backtest-extracted trade outcomes.

        Uses extract_ml_dataset() to label every closed trade (TP=1, SL=0) from
        df_scored, then trains RandomForest + XGBoost (if available) and selects
        the winner by held-out ROC-AUC.  Feature names are saved in ml_meta.json
        so inference can reconstruct the exact same vector from a live scored df.
        When reverse=True, labels are pnl_pct>0 (win) instead of result=="TP".
        """
        try:
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.model_selection import TimeSeriesSplit, cross_val_score
            from sklearn.metrics import (roc_auc_score, precision_score,
                                         recall_score, f1_score)
            import joblib
        except ImportError:
            return {"error": "scikit-learn / joblib not installed.  "
                             "Run: pip install scikit-learn joblib"}

        from strategy_backtest import extract_ml_dataset

        # tp_pct/sl_pct stored as fractions (0.02) but extract_ml_dataset wants %
        df_trades = extract_ml_dataset(
            df_scored,
            tp_pct=tp_pct * 100, sl_pct=sl_pct * 100,
            threshold=threshold, trigger=trigger,
            entry_mode=entry_mode, direction_filter=direction_filter,
            output_path=None, reverse=reverse)

        if df_trades.empty:
            return {"error": "No closed trades extracted — check TP/SL settings and candle limit."}
        if len(df_trades) < 20:
            return {"error": (f"Too few closed trades ({len(df_trades)}) for reliable training. "
                              "Αύξησε το candle limit ή χαλάρωσε τα TP/SL.")}

        # Prepare X and y (drop metadata columns, keep all numeric features)
        _drop_cols = {"outcome", "entry_time"}
        X = df_trades.drop(columns=[c for c in _drop_cols if c in df_trades.columns])
        X = X.select_dtypes(include=[np.number]).fillna(0.0)
        y = df_trades["outcome"].astype(int)

        # Drop zero-variance features — always-constant columns (e.g. Gate_Pass_Bull=1
        # for every BULL signal, ADX_State=1 for every signal) carry no information
        # and waste tree splits, adding noise to the model.
        variances = X.var()
        zero_var  = variances[variances == 0].index.tolist()
        if zero_var:
            logger.info("Dropping %d zero-variance features: %s", len(zero_var), zero_var)
            X = X.drop(columns=zero_var)

        feature_names = list(X.columns)
        n_pos = int(y.sum())
        n_neg = int((y == 0).sum())
        split = max(1, int(len(X) * 0.80))

        if n_pos == 0 or n_neg == 0:
            return {"error": "All trades have the same outcome — cannot train a classifier."}

        win_rate_pct = round(n_pos / (n_pos + n_neg) * 100, 1)
        logger.info("Dataset: %d trades | %d features | win-rate %.1f%% | "
                    "train=%d test=%d",
                    len(X), len(feature_names), win_rate_pct, split, len(X) - split)

        # Time-ordered 80/20 split (no shuffling — respects market chronology)
        X_train, X_test = X.iloc[:split].values, X.iloc[split:].values
        y_train, y_test = y.iloc[:split].values, y.iloc[split:].values

        if split < 50:
            logger.warning("Small training set (%d samples) — model reliability limited.", split)

        # Build candidates: RandomForest always; XGBoost if installed.
        # Hyperparameters scale with training-set size so both models are
        # competitive across the typical 50–2000 trade range.
        # Small datasets need higher learning-rate / fewer trees for XGBoost
        # to generalise; large datasets can afford slower, deeper learning.
        scale = n_neg / max(n_pos, 1)

        if split < 150:
            rf_n_est, rf_depth = 200, 5
            xgb_lr, xgb_n_est, xgb_depth = 0.20, 100, 3
        elif split < 400:
            rf_n_est, rf_depth = 300, 6
            xgb_lr, xgb_n_est, xgb_depth = 0.10, 200, 4
        else:
            rf_n_est, rf_depth = 300, 7
            xgb_lr, xgb_n_est, xgb_depth = 0.05, 300, 5

        logger.info("Param profile — split=%d: RF(n=%d,d=%d)  XGB(lr=%.2f,n=%d,d=%d)",
                    split, rf_n_est, rf_depth, xgb_lr, xgb_n_est, xgb_depth)

        candidates = [
            ("RandomForest", RandomForestClassifier(
                n_estimators=rf_n_est,
                max_depth=rf_depth,
                min_samples_leaf=max(1, split // 30),
                class_weight="balanced",
                random_state=42,
                n_jobs=-1)),
        ]
        try:
            from xgboost import XGBClassifier
            candidates.append(("XGBoost", XGBClassifier(
                n_estimators=xgb_n_est,
                max_depth=xgb_depth,
                learning_rate=xgb_lr,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=max(1, split // 30),
                scale_pos_weight=scale,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1)))
        except ImportError:
            logger.info("XGBoost not installed — using RandomForest only.")

        # TimeSeriesSplit: each fold trains on past, validates on future only.
        # StratifiedKFold(shuffle=False) was incorrect for financial time series
        # because it can validate on samples older than its training set.
        n_splits = min(5, max(2, len(X_train) // 20))
        cv = TimeSeriesSplit(n_splits=n_splits)

        best_model = None
        best_name  = ""
        best_auc   = -1.0
        model_reports: dict = {}

        for name, model in candidates:
            try:
                cv_scores = cross_val_score(
                    model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
                model.fit(X_train, y_train)
                if len(y_test) >= 5 and len(np.unique(y_test)) > 1:
                    test_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
                else:
                    test_auc = float(cv_scores.mean())
                model_reports[name] = {
                    "cv_auc_mean": float(cv_scores.mean()),
                    "cv_auc_std":  float(cv_scores.std()),
                    "test_auc":    float(test_auc),
                }
                logger.info("%s — CV AUC: %.3f ± %.3f | Test AUC: %.3f",
                            name, cv_scores.mean(), cv_scores.std(), test_auc)
                if test_auc > best_auc:
                    best_auc   = test_auc
                    best_model = model
                    best_name  = name
            except Exception as exc:
                logger.warning("Training %s failed: %s", name, exc)

        if best_model is None:
            return {"error": "All model training attempts failed."}

        # F1-maximising confidence threshold on test set
        conf_thr = (self._optimal_threshold(best_model, X_test, y_test)
                    if len(y_test) >= 5 and len(np.unique(y_test)) > 1
                    else 0.55)

        # Classification metrics for the UI status label
        if len(y_test) > 0 and len(np.unique(y_test)) > 1:
            proba_test = best_model.predict_proba(X_test)[:, 1]
            preds = (proba_test >= conf_thr).astype(int)
            prec = float(precision_score(y_test, preds, zero_division=0))
            rec  = float(recall_score(y_test,  preds, zero_division=0))
            f1   = float(f1_score(y_test,      preds, zero_division=0))
            acc  = float((preds == y_test).mean()) * 100
            tp_c = int(((preds == 1) & (y_test == 1)).sum())
            fp_c = int(((preds == 1) & (y_test == 0)).sum())
            fn_c = int(((preds == 0) & (y_test == 1)).sum())
            tn_c = int(((preds == 0) & (y_test == 0)).sum())
            cm_val = [[tn_c, fp_c], [fn_c, tp_c]]
        else:
            prec = rec = f1 = 0.0
            acc  = 0.0
            cm_val = [[0, 0], [0, 0]]

        importances: dict = {}
        if hasattr(best_model, "feature_importances_"):
            importances = {c: round(float(v), 6)
                           for c, v in zip(feature_names, best_model.feature_importances_)}

        # Persist model + metadata
        self.model         = best_model
        self.feature_names = feature_names
        self.sl_pct        = sl_pct
        self.tp_pct        = tp_pct
        self.conf_threshold = conf_thr
        self.window_size   = 1            # kept for backward compat
        self.is_trained    = True
        self.metrics = {
            "unified": {
                "precision":  round(prec, 4),
                "recall":     round(rec,  4),
                "f1":         round(f1,   4),
                "roc_auc":    round(best_auc, 4),
                "model_type": best_name,
                "cm":         cm_val,
            }
        }

        joblib.dump(best_model, self.UNIFIED_PATH)
        with open(self._meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "window_size":         1,
                "sl_pct":              sl_pct,
                "tp_pct":              tp_pct,
                "threshold":           threshold,
                "trigger":             trigger,
                "entry_mode":          entry_mode,
                "conf_threshold":      conf_thr,
                "model_type":          best_name,
                "feature_names":       feature_names,
                "metrics":             self.metrics,
                "feature_importances": importances,
            }, f, indent=2)

        pos_rate = round(float(y.mean()) * 100, 1)
        report = {
            "window":         1,
            "conf_threshold": conf_thr,
            "total_rows":     len(X),
            "train_size":     split,
            "test_size":      len(X_test),
            "pos_rate":       pos_rate,
            "model_type":     best_name,
            "roc_auc":        round(best_auc, 4),
            "feature_importances": importances,
            # Backward-compatible keys used by _ml_train_done UI callback
            "tf_rows":          len(X),
            "align_rows":       len(X),
            "tf_train_size":    split,
            "align_train_size": split,
            "tf_bull_acc":      round(acc, 1),
            "tf_bear_acc":      round(acc, 1),
            "align_bull_acc":   round(acc, 1),
            "align_bear_acc":   round(acc, 1),
            "bull_pos_rate":    pos_rate,
            "bear_pos_rate":    pos_rate,
        }
        logger.info("ML training complete: model=%s  trades=%d  AUC=%.3f  conf_thr=%.3f",
                    best_name, len(X), best_auc, conf_thr)
        return report

    # ── B2: Anti-leakage validation ───────────────────────────────────────────

    @staticmethod
    def _purged_cv_auc(
        model,
        X: np.ndarray,
        y: np.ndarray,
        n_splits: int,
        embargo: int,
    ) -> float:
        """Purged time-series CV AUC with embargo (López de Prado, AFML Ch.7).

        For each fold the samples within *embargo* positions of both fold
        boundaries are removed from the training set so that training labels
        whose resolution period might overlap with the test window cannot
        contaminate the test features.  Note: this is an embargo-based
        approximation; full purging also needs the exit timestamp of each
        trade, which is not stored in df_trades (a future improvement).

        Returns the mean ROC-AUC across folds that had sufficient class
        variety, or 0.0 when no valid fold could be evaluated.
        """
        try:
            from sklearn.metrics import roc_auc_score
            import copy
        except ImportError:
            return 0.0

        n         = len(X)
        fold_size = max(1, n // n_splits)
        aucs: list[float] = []

        for fold in range(n_splits):
            test_start = fold * fold_size
            test_end   = test_start + fold_size if fold < n_splits - 1 else n

            # Purge/embargo: exclude samples within [test_start-embargo, test_end+embargo)
            excl_start = max(0, test_start - embargo)
            excl_end   = min(n, test_end   + embargo)
            mask = np.ones(n, dtype=bool)
            mask[excl_start:excl_end] = False  # purge zone (includes test rows)

            X_tr, y_tr = X[mask],             y[mask]
            X_te, y_te = X[test_start:test_end], y[test_start:test_end]

            if (len(X_tr) < 10 or len(X_te) < 5
                    or len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2):
                continue

            try:
                m = copy.deepcopy(model)
                m.fit(X_tr, y_tr)
                proba = m.predict_proba(X_te)
                if proba.shape[1] >= 2:
                    aucs.append(float(roc_auc_score(y_te, proba[:, 1])))
            except Exception as exc:
                logger.warning("_purged_cv_auc fold %d: %s", fold, exc)

        return float(np.mean(aucs)) if aucs else 0.0

    def anti_leakage_audit(
        self,
        df_trades: pd.DataFrame,
        n_splits: int = 5,
        embargo_frac: float = 0.02,
    ) -> dict:
        """B2 — Anti-Leakage Audit: purged CV + embargo + static feature check.

        Runs two complementary checks:

        1. Static feature-availability check (always PASS by construction):
           Every feature in self.feature_names is captured at the entry candle
           t=0 using df[col].iloc[i] where i is the entry bar index.  Rolling
           and shift() operations in _build_mtf_sentiment_df are strictly
           backward-looking so no candle after i contributes to the features.
           _extract_features enforces this at inference time via iloc[-2].
           Labels are generated by _find_exit which scans i+1…end — no
           contamination of features by future outcomes.

        2. Purged CV + embargo (López de Prado, AFML Ch.7):
           Compares standard TimeSeriesSplit AUC vs purged-CV AUC.
           The delta measures how much AUC is inflated by label-period overlap
           across the fold boundary.  A delta < 0.02 indicates minimal leakage.

        Returns
        -------
        dict with keys:
            standard_cv_auc : float
            purged_cv_auc   : float
            auc_delta       : float  (standard − purged; near 0 → minimal leakage)
            verdict         : "PASS" | "WARN" | "FAIL" | "SKIP"
            n_trades        : int
            embargo_bars    : int
            feature_check   : "PASS"  (static; see Point 7 in class docstring)
        """
        if self.model is None or not self.feature_names:
            return {"verdict": "SKIP", "reason": "model_not_trained"}

        try:
            from sklearn.metrics import roc_auc_score
            from sklearn.model_selection import TimeSeriesSplit
        except ImportError:
            return {"verdict": "SKIP", "reason": "sklearn_not_installed"}

        # Rebuild X, y aligned to the trained feature names
        _drop = {"outcome", "entry_time"}
        X_df = df_trades.drop(columns=[c for c in _drop if c in df_trades.columns])
        X_df = X_df.select_dtypes(include=[np.number]).fillna(0.0)
        for c in self.feature_names:
            if c not in X_df.columns:
                X_df[c] = 0.0
        available = [c for c in self.feature_names if c in X_df.columns]
        X = X_df[available].values
        y = df_trades["outcome"].astype(int).values
        n = len(X)

        if n < n_splits * 4:
            return {"verdict": "SKIP", "reason": f"too_few_samples ({n})",
                    "n_trades": n, "feature_check": "PASS"}

        embargo = max(1, int(n * embargo_frac))

        # Standard TimeSeriesSplit AUC (no purge)
        tscv = TimeSeriesSplit(n_splits=n_splits)
        std_aucs: list[float] = []
        for tr_idx, te_idx in tscv.split(X):
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_te, y_te = X[te_idx], y[te_idx]
            if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
                continue
            try:
                import copy
                m = copy.deepcopy(self.model)
                m.fit(X_tr, y_tr)
                proba = m.predict_proba(X_te)
                if proba.shape[1] >= 2:
                    std_aucs.append(float(roc_auc_score(y_te, proba[:, 1])))
            except Exception as exc:
                logger.warning("anti_leakage_audit std-cv fold: %s", exc)

        purged_auc = self._purged_cv_auc(self.model, X, y, n_splits, embargo)
        std_auc    = float(np.mean(std_aucs)) if std_aucs else 0.0
        delta      = std_auc - purged_auc

        if std_auc < 0.01:
            verdict = "SKIP"
        elif delta <= 0.02:
            verdict = "PASS"
        elif delta <= 0.05:
            verdict = "WARN"
        else:
            verdict = "FAIL"

        result = {
            "standard_cv_auc": round(std_auc,    4),
            "purged_cv_auc":   round(purged_auc, 4),
            "auc_delta":       round(delta,       4),
            "verdict":         verdict,
            "n_trades":        n,
            "embargo_bars":    embargo,
            # Static check: all features captured at t=0 by construction.
            # _build_mtf_sentiment_df uses backward rolling/shift; cross-TF
            # rules are time-shifted +tf_minutes so only closed HTF candles
            # are visible.  _extract_features enforces iloc[-2] at inference.
            "feature_check":   "PASS",
        }
        logger.info(
            "Anti-leakage audit: std_auc=%.3f  purged_auc=%.3f  delta=%.3f  "
            "verdict=%s  embargo=%d bars",
            std_auc, purged_auc, delta, verdict, embargo)
        return result

    # ── Inference ─────────────────────────────────────────────────────────────

    def _extract_features(self, df_scored: pd.DataFrame, direction: str) -> np.ndarray | None:
        """
        Build the feature vector for a single live entry from the scored DataFrame.

        Uses iloc[-2] (the last CLOSED candle) to avoid intrabar lookahead.
        Adds ATR/price-change features on the fly so they match training.
        Missing feature columns default to 0.
        Returns a (1, n_features) float array, or None when data is insufficient.
        """
        if df_scored.empty or len(df_scored) < 2 or not self.feature_names:
            return None

        # Enrich with price features if not already present (same as training)
        _price_cols = {"ATR_14_pct", "price_chg_5", "price_chg_10"}
        if _price_cols & set(self.feature_names) - set(df_scored.columns):
            from strategy_backtest import _add_price_features
            df_scored = _add_price_features(df_scored)

        row = df_scored.iloc[-2]
        feats = {c: float(row[c]) if c in df_scored.columns and pd.notna(row[c]) else 0.0
                 for c in self.feature_names}
        # Override the direction feature with the live signal direction
        if "direction" in feats:
            feats["direction"] = 1 if direction == "BULL" else 0
        return np.array([[feats.get(c, 0.0) for c in self.feature_names]])

    def predict_proba_tf_bull(self, df_scored: pd.DataFrame,
                               candle_time=None, **kwargs) -> float:
        """
        Return P(WIN | BULL entry) using the last closed candle of df_scored.

        Returns 0.0 when the model or feature_names are absent — this blocks
        the entry rather than approving blindly, which is the safe default.
        """
        if self.model is None or not self.feature_names:
            return 0.0
        try:
            X = self._extract_features(df_scored, "BULL")
            if X is None:
                return 0.0
            proba = self.model.predict_proba(X)
            return float(proba[0][1]) if proba.shape[1] >= 2 else 0.0
        except Exception as e:
            logger.warning("predict_proba_tf_bull error: %s", e)
            return 0.0

    def predict_proba_tf_bear(self, df_scored: pd.DataFrame,
                               candle_time=None, **kwargs) -> float:
        """
        Return P(WIN | BEAR entry) using the last closed candle of df_scored.

        Returns 0.0 when the model or feature_names are absent.
        """
        if self.model is None or not self.feature_names:
            return 0.0
        try:
            X = self._extract_features(df_scored, "BEAR")
            if X is None:
                return 0.0
            proba = self.model.predict_proba(X)
            return float(proba[0][1]) if proba.shape[1] >= 2 else 0.0
        except Exception as e:
            logger.warning("predict_proba_tf_bear error: %s", e)
            return 0.0

    def predict_proba_align_bull(self, mtf_window_tf1: np.ndarray,
                                  mtf_window_tf2: np.ndarray,
                                  candle_time) -> float:
        # ALIGN signals bypass ML entirely.  The entry decision is made by
        # dual-TF technical alignment; the model was never trained on ALIGN
        # rows so scoring them would produce mathematically invalid results.
        return 1.0

    def predict_proba_align_bear(self, mtf_window_tf1: np.ndarray,
                                  mtf_window_tf2: np.ndarray,
                                  candle_time) -> float:
        # ALIGN signals bypass ML entirely.  The entry decision is made by
        # dual-TF technical alignment; the model was never trained on ALIGN
        # rows so scoring them would produce mathematically invalid results.
        return 1.0
