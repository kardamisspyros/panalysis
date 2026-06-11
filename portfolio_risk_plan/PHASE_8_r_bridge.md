# Phase 8 — R Bridge Enhancement (Live Positions → Optimizer)

**Ρόλος:** Κλείνει τον κύκλο Python↔R: εξάγει live positions στο R για βαριά
portfolio optimization, και διαβάζει πίσω optimal weights για τον capital allocator.

## Architecture

```
Python (live)                    JSON Bridge              R (offline/async)
─────────────                    ───────────              ────────────────
portfolio_state.py               live_positions.json  →   portfolio_analytics.R
capital_allocator.py          ←  portfolio_optim.json  ←  robust_optimizer.R
r_analytics_bridge.py         ←  r_analytics_output.json  (ήδη υπάρχει)
```

## JSON Bridges (νέα)

### `live_positions.json` (Python → R)
```json
{
  "exported_at": "2026-06-05T14:00:00",
  "portfolio_value_usdt": 10000.0,
  "positions": [
    {
      "symbol": "AAPL",
      "direction": "BUY",
      "qty": 5.0,
      "entry_price": 195.20,
      "current_price": 197.50,
      "exposure_usdt": 987.50,
      "weight": 0.0988,
      "unrealized_pnl": 11.50,
      "strategy_id": "RSI_Bounce"
    }
  ],
  "returns_history": {
    "AAPL": [0.012, -0.005, 0.008, ...],  // last 60 daily log-returns
    "BTC":  [0.023, -0.011, 0.015, ...]
  }
}
```

### `portfolio_optimization.json` (R → Python)
```json
{
  "computed_at": "2026-06-05T14:02:00",
  "method": "robust_min_cvar",
  "optimal_weights": {
    "AAPL": 0.25,
    "BTC": 0.15,
    "ETH": 0.10
  },
  "expected_return_annual": 0.18,
  "expected_vol_annual": 0.22,
  "sharpe": 0.82,
  "max_weight": 0.30,
  "rebalance_needed": true,
  "rebalance_suggestions": [
    {"symbol": "AAPL", "current_weight": 0.10, "target_weight": 0.25, "action": "INCREASE"}
  ]
}
```

## Tasks

### 8.1 — Python exporter: `r_portfolio_bridge.py`
```python
class RPortfolioBridge:
    def export_live_positions(
        self,
        portfolio: PortfolioState,
        returns_history: dict[str, list[float]],   # από correlation_engine
        output_path: Path = Path("live_positions.json")
    ) -> None
        """Εξάγει live state σε JSON για R."""
    
    def load_optimization(
        self,
        path: Path = Path("portfolio_optimization.json"),
        max_age_minutes: float = 60.0
    ) -> dict[str, float] | None
        """Διαβάζει optimal weights. None αν stale (>60 min) ή missing."""
    
    def run_r_async(self) -> None
        """Τρέχει Rscript portfolio_analytics.R σε background thread.
        Non-blocking. Called every N minutes."""
```

### 8.2 — R side: `portfolio_analytics.R` enhancement
Προσθήκη στο υπάρχον R script:
```r
# Νέο section: διαβάζει live_positions.json αν υπάρχει
if (file.exists("live_positions.json")) {
  live <- fromJSON("live_positions.json")
  returns_matrix <- do.call(cbind, live$returns_history)
  
  # Robust optimization (Min CVaR) — ήδη υπάρχει robust_optimizer.R
  source("robust_optimizer.R")
  result <- optimize_portfolio(returns_matrix, method="min_cvar")
  
  optim_output <- list(
    computed_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%S"),
    method = "robust_min_cvar",
    optimal_weights = as.list(result$weights),
    expected_return_annual = result$exp_return,
    expected_vol_annual = result$exp_vol,
    sharpe = result$sharpe,
    rebalance_needed = any(abs(result$weights - live_weights) > 0.05)
  )
  write_json(optim_output, "portfolio_optimization.json", auto_unbox=TRUE)
}
```

### 8.3 — Integration με capital_allocator.py
- `AllocationMode.R_OPTIMIZER`: διαβάζει `portfolio_optimization.json`
- Αν stale/missing → fallback σε `SCORE_PROPORTIONAL`
- Weights χρησιμοποιούνται ως target allocation (capital × weight_i)

### 8.4 — Async R runner
- `r_portfolio_bridge.run_r_async()` σε background thread (δεν μπλοκάρει)
- Τρέχει κάθε 30 λεπτά (configurable)
- Error handling: αν R αποτύχει → log warning, keep using cached weights

### 8.5 — UI integration
- "Last R optimization: {time}" label στο Portfolio tab
- "Rebalance suggestions" section: τι πρέπει να αυξηθεί/μειωθεί
- "Run optimization now" button → trigger async R run

### 8.6 — Tests
- Unit: export_live_positions → valid JSON με correct fields
- Unit: load_optimization returns None αν >60 min old
- Unit: load_optimization returns None αν file missing
- Integration: full round-trip (export → R → import) με dry-run R script

## Files touched
- `r_portfolio_bridge.py` (νέο)
- `portfolio_analytics.R` (R-side extension)
- `capital_allocator.py` (R_OPTIMIZER mode)
- `ui_builder.py` (R status + rebalance suggestions)

## Acceptance criteria
- Export produces valid JSON readable by R
- Stale JSON (>60 min) → fallback, no crash
- R failure (Rscript not found) → graceful degradation, log warning
- Async R run δεν μπλοκάρει signal path
- pytest green
