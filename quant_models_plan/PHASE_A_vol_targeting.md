# Phase A — GARCH Vol-Targeting (sizing)

**ROI: highest. Role: position SIZING (not entry timing).**
GARCH is the project's **single primary volatility handler** (per design rule #2).

## Math
```
σ_t² = ω + α·ε_{t-1}² + β·σ_{t-1}²            # GARCH(1,1) conditional variance
m_vol = clamp(σ̄ / σ_t, 0.1, 2.0)             # inverse-vol multiplier
size  = base · m_vol            (final floor applied in Phase E)
```
`σ̄` = neutral/target volatility (multiplier = 1.0 there). High vol → smaller size.

## Tasks
- [x] **A1 — `vol_targeting.py`** (done, self-test PASS). `calculate_target_size()` +
      `VolatilityTargetSizer` (GARCH via `arch`, rolling-std fallback).
- [x] **A2 — Wire into `risk_manager.py`** `qty` calculation, behind `cfg.use_vol_targeting`.
      Multiply computed qty by `m_vol`. Security review: **PASS, 0 ❌ FAIL** (2026-06-05).
      RC-4/RC-5 advisories resolved: `setdefault` for regime dict init; `invalidate_cache` docstring.
- [x] **A3 — UI:** Risk panel → input `target_vol`, read-only `σ_t` + `Size ×` column in
      the signal/positions table. Toggle `[ ] GARCH vol-targeting`.
      `ui_builder.py`: new "GARCH Vol-Targeting (Sizing)" card in controls_side — CTkCheckBox
      (`vol_targeting_var`), CTkEntry (`vol_target_vol_entry`, default "1.0"), read-only CTkLabel
      (`vol_sigma_lbl`). All Signals table: "Size×" header column added. `main.py` signal rows:
      `lbl_size` widget (shows "×—" placeholder). save/load_strategy: `use_vol_targeting` +
      `target_vol_pct` persisted in strategy JSON meta.
- [x] **A4 — Tests:** unit on qty-scaling (m_vol applied once, floor respected); pytest baseline green.
      `test_vol_targeting_sizing.py`: 23 tests across 5 classes (calculate_target_size edge cases,
      m_vol applied once, sizing floor enforced, neutral m_vol=1.0, risk_pct mode scaling).
      Full pytest: **181 passed, 0 failed, 4 skipped** (2026-06-05).

## Files touched
- `vol_targeting.py` (done) · `risk_manager.py` (A2, sec-review) · `ui_builder.py` (A3) · tests (A4)

## Validation / ablation
- Backtest: sizing OFF vs ON. Metric: out-of-sample Sharpe / MAR, max-DD reduction.
- **Accept** only if risk-adjusted return improves (or DD drops materially) out-of-sample.

## Acceptance criteria
- `arch` present → GARCH path; absent → rolling-std fallback (already verified).
- qty never scaled below the `min_position_usdt` cap (interaction with existing hard caps).
- Security review PASS, baseline green.
