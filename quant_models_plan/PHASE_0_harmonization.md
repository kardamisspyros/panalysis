# Phase 0 — Harmonization (PREREQUISITE — do this FIRST)

**Why:** the quant models must work **identically everywhere** — every strategy, every asset,
every execution path. Today the entry decision is **duplicated**, so naive wiring would make
backtest ≠ live and scanner ≠ waterfall, invalidating all ablation/validation.

## The duplication map (verified 2026-06-04)

Entry decision lives in TWO families across 5 sites:

**Scalar / stateful (per-bar + crossover hysteresis):**
- `engine.py:813` `_decide_verdict` — historical search (`_verdict_at`, `find_last_entry`)
- `engine.py:1498-1528` — LIVE waterfall (inline copy)
- `engine.py:3052-3067` — SCANNER `_scanner_worker` (inline copy)

**Vectorized (numpy arrays, for backtest):**
- `charts.py:916-934` — visual backtest (inline)
- `strategy_backtest.py:80` `_detect_signals` + `:730` `_detect_signals_aligned`
  (also consumed by `ml_tf_weight_optimizer`, `ml_reverse_sl`, and `engine.py:392/405`)

➡️ A model wired into only one site drifts from the others. **Validation would be meaningless.**

## Requirements (the "harmony" contract)

- **R1 — Single scalar decision.** Consolidate the 3 scalar sites to call ONE shared function
  (extend `_decide_verdict`) so waterfall/scanner/historical never diverge.
- **R2 — Single vectorized decision.** Consolidate `charts.py:916` and
  `strategy_backtest._detect_signals` to ONE shared vectorized detector.
- **R3 — One quant overlay, two forms.** A single module (`quant_overlay.py`) exposes the model
  math in BOTH a scalar (per-bar, stateful) and a vectorized (array) form, sharing the same core
  so the two CANNOT drift. Both decision families call it. The overlay covers:
  Kalman `Ŝ`, GARCH `T_t` & `m_vol`, HMM `regime_factor`, Meta `f(p_meta)`.
- **R4 — Per-(asset, strategy, timeframe) scoping.**
  - Kalman state keyed by `(asset, tf)` (never global). Reset on reload, like existing `(asset,tf)` state.
  - Quant params (`QuantConfig`) **persisted inside the strategy JSON** (`meta` dict), so each
    strategy/asset keeps its own `use_kalman, Q, R, target_vol, γ, τ, p₀, …` — saved/loaded
    exactly like `entry_mode` is today (`ui_builder.py:2582/2660`).
  - Per-asset bridge files: meta is already `ml_model_{asset}.pkl`. **`regime_state.json` is
    currently single-file → make it `regime_state_{SYMBOL}.json`** so a multi-asset scanner works.
- **R5 — Backtest ⇄ live parity test.** A test asserting the scalar and vectorized overlays
  produce the SAME `Ŝ / T_t / factors` on the same input. This is the guardrail that keeps
  "works everywhere" true over time.

## Tasks
- [x] **0.1** Refactor the 3 scalar sites → single `_decide_verdict` (no behaviour change yet).
      ✅ DONE 2026-06-05 — 3 engine.py sites → `_decide_verdict`; 123 tests passed.
- [x] **0.2** Refactor the 2 vectorized sites → single shared detector.
      ✅ DONE 2026-06-06 — `detect_signals_vec()` added to `quant_overlay.py`; `charts.py`
      `_compute_backtest_signals` (17-line inline block) + `strategy_backtest._detect_signals`
      (50-line per-bar loop) both replaced with calls to the shared core. `strategy_backtest`
      hysteresis loop preserved unchanged. 215 tests passed, 0 failed.
- [x] **0.3** Create `quant_overlay.py` skeleton (scalar + vectorized forms, shared core; all
      models default OFF / identity so behaviour is unchanged).
      ✅ DONE 2026-06-04 — `quant_overlay.py`: `QuantConfig`, `OverlayResult`, `QuantOverlay`,
      `overlay_vec`; all models default OFF; self-test PASS.
- [x] **0.4** Add `QuantConfig` to the strategy-JSON save/load path (`ui_builder.py`) + per-asset
      `regime_state_{SYMBOL}.json` naming (R writer + Python reader + ARCHITECTURE.md).
      ✅ DONE 2026-06-05 — `ui_builder.py`: `meta["quant"]` dict saved/loaded; `self._quant_cfg`
      rebuilt on load (14 fields, same pattern as `entry_mode`). `risk_manager.py`
      `DynamicRiskController`: `regime_json` constructor param defaults to
      `"regime_state_{symbol}.json"` template; `{symbol}` substituted per-call in `_fresh_regime()`.
      `ARCHITECTURE.md` component map + JSON Bridge table + DRC decision tree all updated.
- [x] **0.5** Parity test (scalar vs vectorized overlay) + pytest baseline stays green.
      ✅ DONE 2026-06-05 — `test_quant_parity.py`: 33 tests across all-OFF, Kalman-only,
      GARCH-only, HMM-only, Meta-only, all-ON, edge cases (single bar, constant/zero/extreme
      scores, degenerate σ_bar=0), and QuantConfig dict round-trip (Phase 0.4 verification).
      All 33 pass. Full pytest: **181 passed, 0 failed, 4 skipped** (includes A4 vol-targeting).

## Acceptance criteria
- All 5 entry sites route through the shared scalar/vectorized decision (grep shows no inline copies).
- Quant params round-trip through a strategy JSON (save → load → identical).
- `regime_state_{SYMBOL}.json` resolves per asset; missing file → silent skip (unchanged).
- Parity test passes; flags OFF → behaviour byte-identical to today.

> **Without Phase 0, Phases A–E cannot be guaranteed to work harmoniously.** Build this first.
