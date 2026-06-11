# Phase D — Kalman S-score smoothing (entry timing)

**Role: smooth `S_t → Ŝ_t` to cut whipsaw crossovers. LOWEST priority — most likely to be cut.**
Honest note: a 1D Kalman with constant Q,R ≈ an adaptive EMA. Validate hard; drop if no edge.

## Math (scalar local-level filter)
```
predict:  Ŝ⁻ = Ŝ_{t-1};   P⁻ = P_{t-1} + Q
gain:     K_t = P⁻ / (P⁻ + R)
update:   Ŝ_t = Ŝ⁻ + K_t·(S_t − Ŝ⁻);   P_t = (1 − K_t)·P⁻
```
Entry uses `Ŝ_t` instead of `S_t`. **Keep R CONSTANT in v1** (design rule #2 — do NOT feed
σ from GARCH yet; only consider it if ablation proves it helps). High `Q/R` → less lag.

## Crossover interaction (important)
The hysteresis state machine (`bull_can_fire`, reset on `S ≤ 0`) must run on **`Ŝ_t`**, not raw
`S_t`, consistently — otherwise reset and fire use different signals.

## Tasks
- [x] **D1 — `kalman_filter.py`:** scalar filter class, params from config/JSON, type-annotated,
      `__main__` self-test (incl. EMA-equivalence sanity check). No bare except.
- [x] **D2 — Calibration:** estimate `Q, R` (offline R MLE, or simple: R = var of high-freq S
      diffs, Q = var of low-freq level changes) → `kalman_state.json` / config.
- [ ] **D3 — Wire into `engine.py`:** smooth `S` in `get_sentiment_score`/`_decide_verdict` and
      the live waterfall, behind `cfg.use_kalman`. Crossover runs on `Ŝ`.
- [ ] **D4 — (optional) coupling:** `R_t ← g(σ_t)` from GARCH — ONLY if D-ablation shows gain.
- [ ] **D5 — UI:** chart overlay `Ŝ_t` vs `S_t`; toggle `[ ] Kalman smoothing`; Q/R inputs.

## Files touched
- `kalman_filter.py` (D1, new) · `engine.py` (D3, behind flag) · `ui_builder.py` (D5)

## Validation / ablation (STRICT — this phase has the highest cut-probability)
- Backtest: raw `S` vs `Ŝ`. Metrics: false-crossover count, whipsaw losses, net edge.
- **Accept ONLY IF** `Ŝ` beats raw `S` out-of-sample on net edge. If not → **drop Phase D**.

## Acceptance criteria
- EMA-equivalence sanity test passes (steady-state gain).
- Crossover hysteresis consistent on `Ŝ`. Flag-off = byte-identical to current behaviour.
