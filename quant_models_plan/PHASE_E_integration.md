# Phase E — Integration, Ablation & Confidence

**Role: unify the surviving models, prove the combination out-of-sample, surface confidence.**

## Tasks
- [x] **E1 — `quant_config.py`:** one typed config holding every flag + param
      (`use_vol_targeting, target_vol, use_meta, p₀, p_skip, use_hmm_gate, τ, use_kalman, Q, R,
      size_floor`). Single source of truth; loaded by engine + risk_manager + UI.
      `QuantBotConfig` (frozen dataclass) + `to_quant_config()` / `to_vol_target_config()` +
      `from_json/to_json`. Predefined `ABLATION_NONE/A/AB/ABC/ABCD` constants.
      All 7 self-tests pass. 2026-06-06.
- [x] **E2 — Ablation harness in `strategy_backtest.py`:** run the matrix
      {none, A, A+B, A+B+C, A+B+C+D} on out-of-sample data; output a comparison table
      (Sharpe, MAR, profit factor, max-DD, trade count). **Keep only configs that add edge.**
      `run_ablation()` + `format_ablation_table()`. Per-bar sigma (rolling-std proxy),
      P_trend (rolling up-candle fraction), p_meta (caller-supplied or 1.0).
      `_detect_signals` extended with sigma/P_trend/p_meta arrays (backward-compat verified).
      64 existing tests pass. 2026-06-06.
- [ ] **E3 — Final sizing order-of-operations** (avoid double-applying):
      ```
      size = base
           · m_vol(σ_t)            # Phase A (GARCH)
           · f(p_meta)             # Phase B (meta), graded
           · regime_factor(P_trend)# Phase C (HMM), graded
      size = max(size, base · floor)   # floor (e.g. 0.1)
      ```
      Ensure HMM's leverage-halving is NOT also applied separately (rule #5 consolidation).
- [ ] **E4 — Confidence in UI:** `C = p_meta · P_trend` column; per-model status badges
      (live / stale / disabled) so it is always clear which gates are actually active.

## Files touched
- `quant_config.py` (new) · `strategy_backtest.py` (ablation) · `risk_manager.py` (sizing order,
  sec-review) · `engine.py` (flags) · `ui_builder.py` (confidence + status)

## Validation
- The ablation table (E2) is the final arbiter. Ship to live ONLY the subset that beats baseline
  out-of-sample. Document the chosen subset + params here when decided.

## Acceptance criteria
- All flags default OFF → behaviour byte-identical to today.
- One config object drives engine + risk + UI (no param drift).
- Ablation table produced and reviewed; chosen live subset recorded.
- Security review PASS on all live-money wiring; pytest baseline green.

---

## Final decision log (fill in after ablation)
| Model | Marginal OOS edge | Kept live? | Params |
|---|---|---|---|
| A GARCH sizing | _tbd_ | _tbd_ | _tbd_ |
| B Meta-label | _tbd_ | _tbd_ | _tbd_ |
| C HMM regime | _tbd_ | _tbd_ | _tbd_ |
| D Kalman | _tbd_ | _tbd_ | _tbd_ |
