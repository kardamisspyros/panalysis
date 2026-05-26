# No-Code Quant Bot v3.6 — System Architecture

## Architectural Principle

The system is split into two completely separate concerns connected by JSON files on disk:

| Layer | Language | Responsibility |
|-------|----------|----------------|
| **Execution** | Python | Live trading, UI, order management, risk gating |
| **Analytics** | R | Statistical research, backtesting, model fitting |

**Python never fits models. R never places orders.**

The JSON files are the only bridge. Python exports CSV → R reads CSV, fits models, writes JSON → Python reads JSON on the next signal. There are no network calls, no shared memory, no imports between layers.

---

## Component Map

```
┌─────────────────────────────────────────────────────────────────┐
│                        PYTHON LAYER                             │
│                                                                 │
│  engine.py ──► _fire_live_signal()                              │
│                     │                                           │
│                     ▼  (DRC intercept)                          │
│             DynamicRiskController          ◄── optimal_tpsl.json│
│             (risk_manager.py)              ◄── signal_validity  │
│                     │                          .json            │
│                     │                     ◄── regime_state.json │
│                     ▼                                           │
│  execution_engine.py ──► signal_consumer.py ──► RiskManager     │
│                                                      │          │
│                                                      ▼          │
│                                              order_manager.py   │
│                                                      │          │
│                                                      ▼          │
│                                              bybit_client.py    │
│                                              (Bybit REST API)   │
└────────────────────────────┬────────────────────────────────────┘
                             │  CSV exports
                             │  (strategy_backtest.py)
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                          R LAYER                                │
│                                                                 │
│  trades_history.csv  ──► portfolio_analytics.R                  │
│                               └──► r_analytics_output.json      │
│                               └──► tearsheet.pdf                │
│                                                                 │
│  grid_results.csv    ──► robust_optimizer.R                     │
│                               └──► optimal_tpsl.json    ───┐   │
│                                                             │   │
│  signals_history.csv ──► signal_validation.R                │   │
│                               └──► signal_validity.json ───┤   │
│                                                             │   │
│  ohlcv_export.csv    ──► regime_hmm.R                       │   │
│  signals_history.csv ──►     └──► regime_state.json    ────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Data Flow — Step by Step

### Phase 1: Research (offline, run manually or on a schedule)

1. Run a backtest in Python (`strategy_backtest.py`).
2. Call the four export functions to write CSVs to disk:
   - `export_trades_for_r()`  → `trades_history.csv`
   - `export_grid_for_r()`    → `grid_results.csv`
   - `export_signals_for_r()` → `signals_history.csv`
   - `export_ohlcv_for_r()`   → `ohlcv_export.csv`
3. Run the four R scripts (once, or on a nightly schedule):
   ```
   Rscript portfolio_analytics.R
   Rscript robust_optimizer.R
   Rscript signal_validation.R
   Rscript regime_hmm.R
   ```
4. Each R script writes its JSON to the working directory.

### Phase 2: Live trading (continuous)

5. `engine.py` starts up, creates `ExecutionEngine` via `live_bridge.py`.
6. `live_bridge.py` attaches a `DynamicRiskController` to `engine._drc`.
7. On every signal: `_fire_live_signal()` calls `drc.evaluate_trade_risk()` **before** computing absolute prices.
8. The DRC reads the JSON files (cached in memory, refreshed every 24 h).
9. Based on the JSON content, the DRC either:
   - **APPROVE** — pass the signal through unchanged.
   - **REDUCE** — override `tp_pct`, `sl_pct`, or `leverage`, then pass through.
   - **REJECT** — return early, no thread spawned, no order placed.
10. If approved/reduced, execution continues through `ExecutionEngine` → `SignalConsumer` → `RiskManager` → `OrderManager` → Bybit.

---

## File Inventory

### Python — Execution Layer

| File | Role |
|------|------|
| `engine.py` | Main app loop, `_fire_live_signal()`, DRC intercept |
| `live_bridge.py` | One-call factory for `ExecutionEngine` + DRC wiring |
| `execution_engine.py` | Signal deduplication, position reversal logic |
| `signal_consumer.py` | Calls `RiskManager`, builds `TradeIntent` |
| `risk_manager.py` | `RiskManager` (9-step gate) + `DynamicRiskController` |
| `order_manager.py` | Bybit order placement and lifecycle tracking |
| `bybit_client.py` | Thin wrapper around pybit REST session |
| `paper_client.py` | Paper trading simulation client |
| `state_store.py` | SQLite persistence for orders and cooldowns |
| `strategy_backtest.py` | Backtesting engine + 4 R-export functions |

### R — Analytics Layer

| File | Input CSV(s) | Output |
|------|-------------|--------|
| `portfolio_analytics.R` | `trades_history.csv` | `r_analytics_output.json`, `tearsheet.pdf` |
| `robust_optimizer.R` | `grid_results.csv` | `optimal_tpsl.json` |
| `signal_validation.R` | `signals_history.csv` | `signal_validity.json` |
| `regime_hmm.R` | `ohlcv_export.csv`, `signals_history.csv` | `regime_state.json`, `regime_charts.pdf` |

### JSON Bridge Files

| File | Written by | Read by | Purpose |
|------|-----------|---------|---------|
| `optimal_tpsl.json` | `robust_optimizer.R` | `DynamicRiskController` | Statistically robust TP/SL percentages |
| `signal_validity.json` | `signal_validation.R` | `DynamicRiskController` | Edge gate — kill switch if no edge detected |
| `regime_state.json` | `regime_hmm.R` | `DynamicRiskController` | Current market regime + per-regime win rates |
| `r_analytics_output.json` | `portfolio_analytics.R` | UI / monitoring | Backtest tear sheet metrics + Monte Carlo |

---

## JSON Schemas

### `optimal_tpsl.json`

```json
{
  "generated_at": "2026-05-23 14:30:00",
  "optimization": {
    "BULL": {
      "snapped_tp_pct":  2.50,
      "snapped_sl_pct":  1.20,
      "robust_tp_pct":   2.47,
      "robust_sl_pct":   1.19,
      "peak_calmar":     3.41,
      "plateau_size":    42
    },
    "BEAR": { "...": "same fields" },
    "BOTH": { "...": "same fields" }
  },
  "parameters": {
    "loess_span": 0.5,
    "plateau_threshold": 0.8,
    "min_trades": 20,
    "max_drawdown_filter": 50,
    "min_win_rate": 40,
    "grid_resolution": 200
  },
  "grid_summary": {
    "n_total_combos": 450,
    "directions": ["BEAR", "BOTH", "BULL"],
    "tp_range": [0.5, 5.0],
    "sl_range": [0.3, 3.0]
  }
}
```

**DRC reads**: `optimization.BULL.snapped_tp_pct` / `snapped_sl_pct` (or `BEAR`).
Use `snapped_*` (nearest tested grid point), not `robust_*` (interpolated centroid).

---

### `signal_validity.json`

```json
{
  "generated_at": "2026-05-23 14:30:00",
  "symbol": "BTCUSDT",
  "n_candles": 5000,
  "n_bull_signals": 312,
  "n_bear_signals": 289,
  "parameters": {
    "horizons": [5, 10, 20],
    "p_threshold": 0.05,
    "min_signals": 30
  },
  "horizons": {
    "5": {
      "BULL": {
        "n_signals":      312,
        "mean_fwd_ret":   0.0042,
        "baseline_mean":  0.0008,
        "t_statistic":    2.31,
        "t_pvalue":       0.011,
        "ks_statistic":   0.14,
        "ks_pvalue":      0.032,
        "has_edge":       true
      },
      "BEAR": { "...": "same fields" }
    },
    "10": { "...": "..." },
    "20": { "...": "..." }
  },
  "overall": {
    "bull_has_edge": true,
    "bear_has_edge": true,
    "any_edge":      true
  }
}
```

**DRC reads**: `overall.any_edge`. If `false`, the signal is rejected entirely.
A signal has edge at a given horizon if **both** Welch T-test and KS-test pass at p < 0.05 with the correct directional sign.

---

### `regime_state.json`

```json
{
  "generated_at": "2026-05-23 14:30:00",
  "symbol": "BTCUSDT",
  "n_candles_fitted": 2000,
  "n_states": 3,
  "fwd_horizon_bars": 10,
  "current_regime": {
    "id": 2,
    "label": "Bull Trend",
    "last_n_candles_in_regime": 14
  },
  "regime_definitions": {
    "1": { "label": "Bear Trend",      "mean_return": -0.0023, "mean_volatility": 0.031 },
    "2": { "label": "Bull Trend",      "mean_return":  0.0015, "mean_volatility": 0.018 },
    "3": { "label": "Sideways / Chop", "mean_return":  0.0001, "mean_volatility": 0.012 }
  },
  "transition_matrix": {
    "Bull Trend":      { "Bull Trend": 0.85, "Bear Trend": 0.05, "Sideways / Chop": 0.10 },
    "Bear Trend":      { "Bull Trend": 0.08, "Bear Trend": 0.80, "Sideways / Chop": 0.12 },
    "Sideways / Chop": { "Bull Trend": 0.20, "Bear Trend": 0.15, "Sideways / Chop": 0.65 }
  },
  "signal_performance": {
    "BULL": {
      "1": { "regime_label": "Bear Trend",      "n": 42,  "win_rate": 0.38, "mean_fwd_ret": -0.002 },
      "2": { "regime_label": "Bull Trend",      "n": 120, "win_rate": 0.63, "mean_fwd_ret":  0.004 },
      "3": { "regime_label": "Sideways / Chop", "n": 55,  "win_rate": 0.45, "mean_fwd_ret":  0.001 }
    },
    "BEAR": { "...": "same structure" }
  },
  "trading_recommendation": {
    "current_regime_label": "Bull Trend",
    "current_regime_id":    2,
    "consecutive_candles":  14,
    "trade_aggressively":   true,
    "reasoning": "Regime 'Bull Trend' shows historically favourable signal performance."
  }
}
```

**DRC reads**:
- `signal_performance[direction][current_regime.id].win_rate` — stored as 0–1 fraction, compared against 40% threshold.
- `trading_recommendation.trade_aggressively` — if `false`, leverage is halved.

---

### `r_analytics_output.json`

```json
{
  "generated_at": "2026-05-23 14:30:00",
  "symbol": "BTCUSDT",
  "n_trades": 150,
  "period_start": "2025-01-01",
  "period_end": "2026-05-20",
  "performance": {
    "total_return_pct":    42.3,
    "annualized_return_pct": 38.1,
    "sharpe_ratio":        1.84,
    "sortino_ratio":       2.31,
    "calmar_ratio":        3.42,
    "max_drawdown_pct":   -11.1,
    "win_rate_pct":        58.7,
    "profit_factor":       2.14
  },
  "monte_carlo": {
    "n_simulations":          5000,
    "confidence":             0.95,
    "median_max_dd_pct":     -9.4,
    "expected_shortfall_95_pct": -18.2,
    "p_ruin":                 0.02
  }
}
```

This file is **not read by the DRC**. It is for monitoring and UI display only.

---

## DynamicRiskController Decision Tree

```
_fire_live_signal() called
        │
        ▼
drc.evaluate_trade_risk(symbol, signal_direction, base_tp, base_sl, base_lev)
        │
        ├─ [signal_validity.json loaded?]
        │        │
        │        └─ overall.any_edge == False  ──► REJECT
        │                                          "no statistical edge"
        │
        ├─ [optimal_tpsl.json loaded?]
        │        │
        │        └─ optimization[BULL|BEAR].snapped_tp_pct > 0  ──► override tp_pct
        │           optimization[BULL|BEAR].snapped_sl_pct > 0  ──► override sl_pct
        │
        ├─ [regime_state.json loaded?]
        │        │
        │        ├─ signal_performance[BULL|BEAR][current_id].win_rate * 100 < 40%
        │        │       └──► REJECT  "regime win rate below threshold"
        │        │
        │        └─ trading_recommendation.trade_aggressively == False
        │                └──► leverage = max(1.0, leverage * 0.5)
        │
        └─ Any changes made?
                 ├─ Yes  ──► REDUCE  (modified tp/sl/lev passed downstream)
                 └─ No   ──► APPROVE (base values passed downstream)

[REJECT path]  _fire_live_signal() returns immediately — no order
[APPROVE/REDUCE path]  sl_price / tp_price computed from (possibly new) %s
                       engine.on_signal() called in daemon thread
```

**Graceful degradation**: if any JSON file is missing, that check is skipped silently. The system operates at full capacity before any R analysis has been run.

---

## R Package Dependencies

| Package | Used in | Purpose |
|---------|---------|---------|
| `PerformanceAnalytics` | `portfolio_analytics.R` | Sharpe, Sortino, Calmar, drawdown |
| `xts`, `zoo` | `portfolio_analytics.R` | Time-series objects for returns |
| `ggplot2` | `portfolio_analytics.R`, `regime_hmm.R` | Charts |
| `gridExtra` | `portfolio_analytics.R`, `regime_hmm.R` | Multi-panel PDF layout |
| `jsonlite` | all R scripts | JSON serialisation |
| `depmixS4` | `regime_hmm.R` | Hidden Markov Model fitting |

Install all at once:
```r
install.packages(c(
  "PerformanceAnalytics", "xts", "zoo",
  "ggplot2", "gridExtra", "jsonlite", "depmixS4"
))
```

---

## Running the R Analysis

### Manual (run after each significant backtest)

```bat
Rscript portfolio_analytics.R
Rscript robust_optimizer.R
Rscript signal_validation.R
Rscript regime_hmm.R
```

All four scripts read their input from the working directory and write their output there. Run them from the same folder as the CSV exports.

### Forcing a DRC cache refresh

The DRC caches each JSON for 24 hours. To force an immediate reload after re-running R:

```python
engine._drc.load_r_analytics()
```

### Custom JSON paths

If files live outside the working directory, configure at engine build time:

```python
from risk_manager import DynamicRiskController
from live_bridge import build_execution_engine

drc = DynamicRiskController(
    tpsl_json    = "/data/quant/optimal_tpsl.json",
    validity_json = "/data/quant/signal_validity.json",
    regime_json  = "/data/quant/regime_state.json",
    stale_hours  = 12.0,   # refresh cache every 12 h instead of 24
)
engine = build_execution_engine(testnet=True, drc=drc)
```

---

## Extending the System

### Adding a new R analytics module

1. Create `new_analysis.R` that reads a CSV exported by Python and writes a JSON.
2. Add a new export function `export_X_for_r()` in `strategy_backtest.py`.
3. Add the new JSON path to `DynamicRiskController.__init__()` and `_paths`.
4. Add a new check block in `evaluate_trade_risk()` following the same guard pattern (`if new_data:` → read → return early or modify).

### Adjusting risk thresholds

All thresholds are class-level constants or `__init__` parameters — no magic numbers in logic:

| Constant | Location | Default | Meaning |
|----------|----------|---------|---------|
| `MIN_REGIME_WIN_RATE` | `DynamicRiskController` | `40.0` | % win rate below which regime triggers REJECT |
| `stale_hours` | `DynamicRiskController.__init__` | `24.0` | Hours before JSON cache is considered stale |
| `P_THRESHOLD` | `signal_validation.R` | `0.05` | p-value threshold for edge detection |
| `PLATEAU_THRESHOLD` | `robust_optimizer.R` | `0.80` | Fraction of peak Calmar to include in plateau |
| `MIN_REGIME_WIN_RATE` can also be overridden per-instance: `drc.MIN_REGIME_WIN_RATE = 45.0` | | | |
