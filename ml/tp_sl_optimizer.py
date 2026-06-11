"""
tp_sl_optimizer.py
==================
Bayesian TP/SL optimisation using Optuna.

Two-step workflow
-----------------
Step 1 (ML)   : TFWeightOptimizer locks per-TF weights.
Step 2 (Risk) : TPSLOptimizer takes those locked weights, builds the scored
                DataFrame ONCE, then lets Optuna search the TP/SL space.

Golden rules
------------
* df_scored is built ONE time outside the Optuna objective — no I/O inside
  the hot loop.
* Search grid is coarse on purpose (step=0.005) to prevent curve-fitting on
  a single historical sample.
* Objective = Sharpe Ratio (per-trade returns, no annualisation factor needed
  for relative comparison across trials).
* Hard penalty (-1 000 000) when closed_trades < min_trades so Optuna ignores
  low-activity parameter combinations.
"""

import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

logger = logging.getLogger("QuantBot.TPSLOptimizer")

from app_paths import MODELS_DIR
_META_FILE          = MODELS_DIR / "tpsl_optimizer_meta.json"
_DEFAULT_MIN_TRADES = 50
_PENALTY            = -1_000_000.0


def _sharpe_from_equity(equity: list) -> float:
    """Per-trade Sharpe from cumulative equity list (no annualisation)."""
    if len(equity) < 2:
        return 0.0
    returns = np.diff([0.0] + list(equity))
    std = float(returns.std())
    return float(returns.mean() / std) if std > 1e-12 else 0.0


class TPSLOptimizer:
    """Bayesian optimiser for Take-Profit and Stop-Loss percentages."""

    def __init__(self):
        self.best_tp_pct:        float = 2.0
        self.best_sl_pct:        float = 1.0
        self.best_sharpe:        float = 0.0
        self.best_trades:        int   = 0
        self.best_win_rate:      float = 0.0
        self.best_net_pnl_pct:   float = 0.0
        self.best_profit_factor: float = 0.0
        self.n_trials_done:      int   = 0
        self.is_optimized:       bool  = False
        self._try_load()

    # ── Persistence ──────────────────────────────────────────────────────────

    def _try_load(self) -> None:
        if not _META_FILE.exists():
            return
        try:
            with open(_META_FILE, "r", encoding="utf-8") as f:
                d = json.load(f)
            self.best_tp_pct        = float(d.get("best_tp_pct",        2.0))
            self.best_sl_pct        = float(d.get("best_sl_pct",        1.0))
            self.best_sharpe        = float(d.get("best_sharpe",        0.0))
            self.best_trades        = int(  d.get("best_trades",          0))
            self.best_win_rate      = float(d.get("best_win_rate",      0.0))
            self.best_net_pnl_pct   = float(d.get("best_net_pnl_pct",  0.0))
            self.best_profit_factor = float(d.get("best_profit_factor", 0.0))
            self.n_trials_done      = int(  d.get("n_trials_done",        0))
            self.is_optimized       = bool( d.get("is_optimized",      False))
        except Exception as exc:
            logger.warning("TPSLOptimizer: could not load meta — %s", exc)

    def save(self) -> None:
        try:
            d = {
                "best_tp_pct":        self.best_tp_pct,
                "best_sl_pct":        self.best_sl_pct,
                "best_sharpe":        self.best_sharpe,
                "best_trades":        self.best_trades,
                "best_win_rate":      self.best_win_rate,
                "best_net_pnl_pct":   self.best_net_pnl_pct,
                "best_profit_factor": self.best_profit_factor,
                "n_trials_done":      self.n_trials_done,
                "is_optimized":       self.is_optimized,
            }
            with open(_META_FILE, "w", encoding="utf-8") as f:
                json.dump(d, f, indent=2)
        except Exception as exc:
            logger.error("TPSLOptimizer: save failed — %s", exc)

    def reset(self) -> None:
        self.is_optimized       = False
        self.n_trials_done      = 0
        self.best_sharpe        = 0.0
        self.best_trades        = 0
        self.best_win_rate      = 0.0
        self.best_net_pnl_pct   = 0.0
        self.best_profit_factor = 0.0
        try:
            if _META_FILE.exists():
                _META_FILE.unlink()
        except Exception:
            pass

    # ── Optimisation ─────────────────────────────────────────────────────────

    def run_optimization(
        self,
        df_scored:        pd.DataFrame,
        threshold:        float = 50.0,
        trigger:          float = 50.0,
        entry_mode:       str   = "MTF Sentiment Crossover",
        direction_filter: str   = "BOTH",
        taker_fee_pct:    float = 0.0,
        leverage:         float = 1.0,
        funding_df:       Optional[pd.DataFrame] = None,
        n_trials:         int   = 100,
        n_jobs:           int   = 1,
        min_trades:       int   = _DEFAULT_MIN_TRADES,
        progress_cb=None,
    ) -> dict:
        """
        Run Optuna Bayesian search over (tp_pct, sl_pct).

        df_scored  : pre-built MTF sentiment DataFrame — passed ONCE and reused
                     for every trial without re-fetching data from the exchange.
        progress_cb: optional callable(current_trial, total_trials, sharpe)
                     invoked after each completed trial for UI progress updates.

        Returns a dict with best params + summary, or {"error": "..."}.
        """
        try:
            import optuna
        except ImportError:
            return {"error": "optuna not installed. Run: pip install optuna"}

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        from strategy_backtest import run_backtest

        def objective(trial: "optuna.Trial") -> float:
            # Coarse grid — prevents curve-fitting on a single historical sample
            tp = trial.suggest_float("tp_pct", 0.01, 0.06, step=0.005)   # 1 % – 6 %
            sl = trial.suggest_float("sl_pct", 0.005, 0.03, step=0.005)  # 0.5 % – 3 %

            result = run_backtest(
                df_scored,
                tp_pct           = tp * 100,
                sl_pct           = sl * 100,
                threshold        = threshold,
                trigger          = trigger,
                entry_mode       = entry_mode,
                direction_filter = direction_filter,
                taker_fee_pct    = taker_fee_pct,
                leverage         = leverage,
                funding_df       = funding_df,
            )

            if "error" in result or not result.get("equity"):
                return _PENALTY

            stats  = result["stats"]
            equity = result["equity"]

            if stats.get("closed_trades", 0) < min_trades:
                return _PENALTY

            sharpe = _sharpe_from_equity(equity)

            if progress_cb is not None:
                try:
                    progress_cb(trial.number + 1, n_trials, sharpe)
                except Exception:
                    pass

            return sharpe

        study = optuna.create_study(
            direction  = "maximize",
            study_name = "tpsl_bayesian",
            sampler    = optuna.samplers.TPESampler(seed=42),
        )
        study.optimize(objective, n_trials=n_trials, n_jobs=n_jobs,
                       show_progress_bar=False)

        try:
            best = study.best_trial
        except Exception:
            best = None

        if best is None or best.value is None or best.value <= _PENALTY:
            return {
                "error": (
                    f"No valid trial found ({n_trials} trials all penalised). "
                    f"Try lowering min_trades (currently {min_trades}) "
                    "or widening the TP/SL search range."
                )
            }

        best_tp = round(best.params["tp_pct"] * 100, 2)
        best_sl = round(best.params["sl_pct"] * 100, 2)

        # Re-run with best params to capture the full stats cleanly
        final = run_backtest(
            df_scored,
            tp_pct           = best_tp,
            sl_pct           = best_sl,
            threshold        = threshold,
            trigger          = trigger,
            entry_mode       = entry_mode,
            direction_filter = direction_filter,
            taker_fee_pct    = taker_fee_pct,
            leverage         = leverage,
            funding_df       = funding_df,
        )
        s = final.get("stats", {})

        self.best_tp_pct        = best_tp
        self.best_sl_pct        = best_sl
        self.best_sharpe        = round(best.value, 4)
        self.best_trades        = int(s.get("closed_trades",   0))
        self.best_win_rate      = float(s.get("win_rate",      0.0))
        self.best_net_pnl_pct   = float(s.get("net_pnl_pct",  0.0))
        self.best_profit_factor = float(s.get("profit_factor", 0.0))
        self.n_trials_done      = len(study.trials)
        self.is_optimized       = True
        self.save()

        logger.info(
            "TPSLOptimizer: best TP=%.2f%% SL=%.2f%% Sharpe=%.4f "
            "Trades=%d WR=%.1f%% NetPnL=%.2f%%",
            self.best_tp_pct, self.best_sl_pct, self.best_sharpe,
            self.best_trades, self.best_win_rate, self.best_net_pnl_pct,
        )

        # Top-10 valid trials for display in the results panel
        valid_trials = sorted(
            [t for t in study.trials
             if t.value is not None and t.value > _PENALTY],
            key=lambda t: t.value,
            reverse=True,
        )[:10]

        return {
            "best_tp_pct":        self.best_tp_pct,
            "best_sl_pct":        self.best_sl_pct,
            "best_sharpe":        self.best_sharpe,
            "best_trades":        self.best_trades,
            "best_win_rate":      self.best_win_rate,
            "best_net_pnl_pct":   self.best_net_pnl_pct,
            "best_profit_factor": self.best_profit_factor,
            "n_trials":           self.n_trials_done,
            "top_trials": [
                {
                    "tp_pct": round(t.params["tp_pct"] * 100, 2),
                    "sl_pct": round(t.params["sl_pct"] * 100, 2),
                    "sharpe": round(t.value, 4),
                }
                for t in valid_trials
            ],
        }


def run_tpsl_pipeline(
    engine_instance,
    asset:            str,
    tf:               str,
    limit:            int   = 15_000,
    data_cache:       Optional[dict] = None,
    rules_snap:       Optional[list] = None,
    gate_rules_snap:  Optional[list] = None,
    tf_weights:       Optional[dict] = None,
    threshold:        float = 50.0,
    trigger:          float = 50.0,
    entry_mode:       str   = "MTF Sentiment Crossover",
    direction_filter: str   = "BOTH",
    taker_fee_pct:    float = 0.0,
    leverage:         float = 1.0,
    funding_df:       Optional[pd.DataFrame] = None,
    n_trials:         int   = 100,
    min_trades:       int   = _DEFAULT_MIN_TRADES,
    progress_cb=None,
    optimizer:        Optional[TPSLOptimizer] = None,
) -> dict:
    """
    Convenience wrapper: build df_scored once, then run Bayesian optimisation.

    engine_instance : Engine with _build_mtf_sentiment_df available.
    tf_weights      : locked weights from TFWeightOptimizer (Step 1).
    optimizer       : pass an existing TPSLOptimizer to persist state across
                      calls; a fresh instance is created if None.
    """
    opt = optimizer or TPSLOptimizer()

    df_scored = engine_instance._build_mtf_sentiment_df(
        asset, tf, limit, data_cache or {},
        rules_snap      = rules_snap,
        gate_rules_snap = gate_rules_snap,
        tf_weights      = tf_weights,
    )

    if df_scored is None or df_scored.empty:
        return {"error": f"No data returned for {asset} [{tf}]"}

    logger.info(
        "TPSLOptimizer: df_scored ready — %d candles, %s [%s]",
        len(df_scored), asset, tf,
    )

    return opt.run_optimization(
        df_scored,
        threshold        = threshold,
        trigger          = trigger,
        entry_mode       = entry_mode,
        direction_filter = direction_filter,
        taker_fee_pct    = taker_fee_pct,
        leverage         = leverage,
        funding_df       = funding_df,
        n_trials         = n_trials,
        min_trades       = min_trades,
        progress_cb      = progress_cb,
    )
