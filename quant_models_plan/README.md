# Quant Models — Implementation Plan

**Created:** 2026-06-04 · **Goal:** Layer four quantitative models onto the existing
entry engine **without changing the core S-score logic** — for better *entries* and
explicit *probabilities*.

> Architecture note: CLAUDE.md **Hard Rule 1 was removed (2026-06-04)** — statistical/quant
> models in Python are now permitted. R stays the *preferred* home for heavy offline research.
> Live-money files (`risk_manager.py`, `signal_consumer.py`, etc.) still trigger
> **security-reviewer** (Hard Rule 5) on change.

---

## Status board

| Phase | Model | Role | Status | Live-money? |
|------|-------|------|--------|-------------|
| **0** | — | **HARMONIZATION (prerequisite)** — unify decision sites, per-asset/strategy scoping, backtest⇄live parity | ⛔ TODO FIRST | refactor only |
| **A** | GARCH | vol-targeting **sizing** | A1 ✅ (`vol_targeting.py`) · A2–A4 TODO | A2 yes (sec-review) |
| **B** | Meta-Labeling | win **probability** → sizing | infra exists (`ml_pipeline.py`), wiring TODO | B3 yes (sec-review) |
| **C** | HMM | regime **gate** + `P_trend` | R infra exists, extend + consolidate | C2 yes (sec-review) |
| **D** | Kalman | S-score **smoothing** (entry) | new (`kalman_filter.py`) | flag in engine.py |
| **E** | — | integration + ablation backtest | TODO | — |

Detailed task files: [`PHASE_0`](PHASE_0_harmonization.md) ⚠️ · [`PHASE_A`](PHASE_A_vol_targeting.md) · [`PHASE_B`](PHASE_B_meta_labeling.md) · [`PHASE_C`](PHASE_C_hmm_regime.md) · [`PHASE_D`](PHASE_D_kalman.md) · [`PHASE_E`](PHASE_E_integration.md)

> **Order:** **0 → A → B → C → D → E.** Phase 0 is non-negotiable — without it the models drift
> across execution paths and validation is invalid (see `PHASE_0_harmonization.md`).

---

## Adaptability matrix — "works harmoniously everywhere"

How every model stays correct across each dimension (enforced by Phase 0):

| Dimension | Mechanism | Guaranteed by |
|---|---|---|
| **Per strategy** | `QuantConfig` persisted inside the strategy JSON `meta` (like `entry_mode`); each strategy keeps its own flags/params | Phase 0.4 |
| **Per asset** | Per-asset state `(asset,tf)`; `ml_model_{asset}.pkl` (exists); `regime_state_{SYMBOL}.json` (new naming); `vol_targeting`/Kalman operate on the asset's own df/state | Phase 0.4, R4 |
| **Per timeframe** | All state keyed `(asset, tf)`; GARCH/Kalman computed on that TF's bars | Phase 0.4 |
| **Across execution paths** (live waterfall, scanner, visual backtest, strategy backtest, historical search) | ONE shared scalar decision + ONE shared vectorized decision, both calling the SAME `quant_overlay` core | Phase 0.1–0.3, R1–R3 |
| **Backtest ⇄ live parity** | Scalar and vectorized overlays share core math; a parity test asserts identical output | Phase 0.5, R5 |
| **Graceful per-component absence** | Missing bridge/model → identity/skip (no block); flags default OFF = today's behaviour | All phases |

---

## What each model is for

| Model | Entries | Probabilities | Sizing |
|---|:--:|:--:|:--:|
| **Kalman** (`Ŝ_t`) | ✅ | | |
| **GARCH** (`σ_t`) | ✅ (`T_t`) | | ✅ (`m_vol`) |
| **HMM** (`P_trend`) | ✅ gate | ✅ | (graded) |
| **Meta** (`p_meta`) | | ✅ | ✅ |

- **Entries (the WHEN):** Kalman `Ŝ_t` crosses a GARCH-adaptive `T_t`, with HMM regime context.
- **Probabilities (the HOW-SURE):** Meta `p_meta` (primary) + HMM `P_trend` → drive sizing + UI confidence.

---

## Unified math

Current entry (`engine.py:1499`):
```
wants_bull = (S_t ≥ T) ∧ adx ∧ filter⁺ ∧ gate⁺ ∧ bhv⁺
```

Augmented entry:
```
wants_bull = (Ŝ_t ≥ T_t) ∧ adx ∧ filter⁺ ∧ gate⁺ ∧ bhv⁺ ∧ (P_trend ≥ τ)
```

Components:
- **Kalman:** `K_t = (P_{t-1}+Q)/(P_{t-1}+Q+R)`, `Ŝ_t = Ŝ_{t-1} + K_t(S_t − Ŝ_{t-1})`, `P_t = (1−K_t)(P_{t-1}+Q)`
- **GARCH:** `σ_t² = ω + α·ε_{t-1}² + β·σ_{t-1}²`; `T_t = clamp(T_base·(σ_t/σ̄)^γ)`; `m_vol = clamp(σ̄/σ_t, 0.1, 2.0)`
- **HMM:** `P_trend = max_k{ P(state=k | obs_t) : k ∈ trend regimes }`
- **Meta:** `p_meta = RF/XGB(features_t)`; `f(p_meta) = clamp((p_meta−p₀)/(1−p₀), 0, 1)`

**Final sizing (with floor):**
```
size = base · max( m_vol · f(p_meta), floor )      # floor e.g. 0.1
```
**UI confidence:** `C = p_meta · P_trend ∈ [0,1]`

---

## ⚠️ Interaction risks → design rules (READ BEFORE CODING)

Stacking four filters naively makes the whole **worse** than the parts. The plan bakes in
these mitigations — do not skip them:

1. **Over-filtering / starvation.** 4 AND-gates at 60% each → ~13% of signals survive.
   → **RULE: prefer GRADED SIZING over hard gates.** Meta & HMM reduce *size*, they do not
   binary-block (except an optional extreme `p_skip` floor).
2. **Correlation / double-counting.** GARCH σ and HMM volatility-feature measure the same thing.
   → **RULE: ONE primary volatility handler = GARCH (sizing).** Do NOT feed σ into Kalman R in
   v1. Do NOT let GARCH raise `T_t` *and* HMM block the same high-vol regime simultaneously
   without ablation justifying it.
3. **Lag stacking.** Kalman + HMM + GARCH all add lag → late entries.
   → **RULE: keep Kalman light (high Q/R), and validate Kalman LAST — it may be cut.**
4. **Overfitting (~15 joint params).** → **RULE: enable ONE model at a time, measure
   out-of-sample marginal edge (ablation), keep only what adds edge.**
5. **HMM triple-penalty.** DRC already (a) rejects on win_rate<40% and (b) halves leverage on
   `trade_aggressively=False`. → **RULE: consolidate HMM into ONE coherent effect, not three.**
6. **Stale bridges.** → **RULE: freshness guards (TTL) + UI shows which gates are actually live.**

**Realistic expectation:** after ablation, ~2–3 models add edge, 1–2 are noise (Kalman the
likeliest cut). Dropping a model that fails out-of-sample is SUCCESS, not failure.

---

## Execution discipline (every phase)

1. **Backtest-first**, then live behind a **feature flag**.
2. **Ablation gate:** a phase ships to live only if it adds positive **out-of-sample** marginal
   edge (walk-forward + purged CV / embargo to prevent leakage).
3. **One model on at a time** until E (integration).
4. Live-money wiring (A2, B3, C2) → **security-reviewer mandatory** before close.
5. Never touch `test_execution.py`. Keep pytest baseline green.

**Order:** A → B → C → D → E (ROI-first).

---

## Module inventory

| Module | New/Existing | Layer |
|---|---|---|
| `vol_targeting.py` | ✅ exists (A1) | Python |
| `kalman_filter.py` | 🆕 new (D1) | Python |
| `ml_pipeline.py` | ✅ exists (meta) | Python |
| `regime_hmm.R` → `regime_state.json` | ✅ exists, extend (C1) | R |
| `quant_config.py` | 🆕 new (E1) | Python |
| ablation harness in `strategy_backtest.py` | extend (E2) | Python |
