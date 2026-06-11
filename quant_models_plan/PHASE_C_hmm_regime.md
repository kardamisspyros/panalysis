# Phase C — HMM Regime (gate + P_trend)

**Role: regime CONTEXT — one consolidated effect, plus a `P_trend` probability.**
R infra exists: `regime_hmm.R` (3-state depmixS4 + Viterbi) → `regime_state.json` → DRC.

## ⚠️ Critical: HMM must have ONE coherent effect (design rule #5)
Today the DRC already applies TWO HMM-derived penalties:
1. `signal_performance[dir][regime].win_rate < 40%` → REJECT
2. `trading_recommendation.trade_aggressively == False` → leverage ×0.5

Adding a third (`P_trend ≥ τ` hard gate) **triple-penalizes the same regime**. Instead:
**consolidate** into a single regime size factor, e.g.
```
P_trend = max_k{ P(state=k | obs_t) : k ∈ trend_regime_ids }
regime_factor = w_winrate · P_trend          # one graded number, replaces the ad-hoc stack
size *= regime_factor      (graded; keep win_rate REJECT only as an extreme floor)
```

## Math
- `posterior()` from depmixS4 already yields `P(state=k | obs_t)` per bar — export the last row.
- `P_trend` = posterior mass on trend regimes (ids flagged by mean_return sign / magnitude).

## Tasks
- [x] **C1 — `regime_hmm.R`:** add to `regime_state.json`:
      `current_regime.posterior_prob`, `current_regime.posterior_by_state`, `trend_regime_ids`.
- [x] **C2 — DRC consolidation (`risk_manager.py`):** replace the stacked HMM penalties with a
      single `regime_factor` (graded), keep `win_rate` reject as extreme floor only.
      ⚠️ **security-reviewer** (live-money file).
- [x] **C3 — UI:** regime badge (label + `P_trend %`), slider `τ`, toggle `[ ] HMM regime gate`.

## Files touched
- `regime_hmm.R` (C1) · `regime_state.json` (contract — update ARCHITECTURE.md too) ·
  `risk_manager.py` (C2, sec-review) · `ui_builder.py` (C3)

## Validation / ablation
- Backtest: HMM OFF vs ON. Measure win-rate lift in kept trades vs trade-count loss.
- Correlation check (#2): ensure not double-counting volatility already handled by GARCH.

## Acceptance criteria
- `regime_state.json` schema updated on BOTH sides (R writer + Python reader + ARCHITECTURE.md).
- Net HMM effect is ONE graded factor (no triple penalty). Stale/missing JSON → skip (TTL guard).
- Security review PASS, baseline green.
