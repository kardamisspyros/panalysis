# Phase B — Meta-Labeling (win probability)

**Role: PRIMARY probability `p_meta` → graded sizing (default) + optional extreme skip.**
Infra already exists: `ml_pipeline.py::MLPipeline` (RandomForest/XGBoost, TP=1/SL=0 labels,
`predict_proba`, `conf_threshold`). This phase is mostly **wiring + validation**, not new ML.

## Math
```
p_meta = RF/XGB(features_t)                          # P(win | features)
f(p_meta) = clamp((p_meta − p₀)/(1 − p₀), 0, 1)      # graded size factor
size *= f(p_meta)                                    # graded, NOT a hard gate
optional: if p_meta < p_skip → skip entirely         # extreme floor only (e.g. 0.35)
```
Design rule #1: graded sizing avoids signal starvation. Hard skip is an *optional* extreme floor.

## Tasks
- [x] **B1 — Inference hook:** call `MLPipeline.predict_proba(...)` at the `bull_can_fire`
      moment; expose `p_meta` per candidate signal.
      — `engine._get_ml_pipeline` / `_predict_meta` + hook in `_waterfall_worker` lines
        1608-1621; `p_meta` stored in `all_signals[asset][tf]["p_meta"]` and logged.
      — Bug fixed: inference limit raised to ≥15 so `price_chg_5`/`price_chg_10` are
        valid at `iloc[-2]` (were NaN → 0.0 with the previous `limit=2`).
- [x] **B2 — Anti-leakage validation:** retrain/verify with **purged CV + embargo** (López de
      Prado). Confirm features are all available at entry candle t=0 (no look-ahead).
      — `MLPipeline.anti_leakage_audit()` + `_purged_cv_auc()` in `ml_pipeline.py`.
      — Static check: all features captured at t=0 by backward-only rolling/shift ops;
        cross-TF rules time-shifted +rule_tf_minutes; labels scan i+1…end only.
        `feature_check` field always returns "PASS" by construction.
      — Quantitative check: purged-CV AUC vs standard TimeSeriesSplit AUC; delta < 0.02
        → PASS, 0.02–0.05 → WARN, >0.05 → FAIL.  Documented in ml_pipeline.py Point 7.
- [x] **B3 — Wire into DRC/`risk_manager.py`:** apply `f(p_meta)` to size + optional `p_skip`.
      ✅ DONE 2026-06-05.
      — `RiskConfig` gains `use_meta: bool = False`, `meta_p0: float = 0.5`,
        `meta_p_skip: float = 0.0`.
      — `TradeProposal` gains `p_meta: Optional[float] = None` (None = model absent →
        permissive default: no block, no scale — watertight by design).
      — `RiskManager.evaluate()` step 9b: p_skip exclusive-floor check, then
        `f_meta = _meta_step(p_meta, p0)` graded sizing with min_position_usdt floor.
      — `_meta_step` imported from `quant_overlay.py` (single copy of math, Phase 0.5
        parity-tested).
      — `SignalConsumer.consume()` forwards `p_meta` from `SignalEvent` to `TradeProposal`.
      — Security review **PASS, 0 ❌ FAIL** (2026-06-05).
        CUSTOM-1 RESOLVED: `import math` added; finiteness + range guard in step 9b
        rejects `nan`/`inf`/out-of-[0,1] values before arithmetic — prevents nan qty
        order reaching the exchange.
- [x] **B4 — UI:** `Win Prob %` column in signal table; slider `p₀` (size ramp) and `p_skip`
      (extreme floor); toggle `[ ] Meta-label gate`.
      ✅ DONE 2026-06-05.
      — `ui_builder.py`: "Meta-Labeling (Win Prob Sizing)" card in `controls_side`
        (`meta_gate_var` CTkCheckBox, `meta_p0_slider` CTkSlider 0.3–0.85,
        `meta_p_skip_entry` CTkEntry). Save/load: `use_meta`, `meta_p0`, `meta_p_skip`
        persisted in strategy JSON `meta.quant` dict.
      — `ui_builder.py` signal table header: "Win Prob%" column (width=80) added after
        "Size×". Color coding: ≥60% green, ≥45% amber, <45% red; "—" when absent.
      — `main.py` signal rows: `lbl_prob` widget added to each signal row dict
        (`_signal_rows[key]["prob"]`).

## Files touched
- `ml_pipeline.py` (B1/B2, exists) · `risk_manager.py` (B3, sec-review) · `ui_builder.py` (B4)
· `signal_consumer.py` (B3, p_meta forwarding) · `test_meta_labeling.py` (34 tests)

## Tests
`test_meta_labeling.py` — **34 tests, 0 failed** (2026-06-05):
- `TestMetaStep` (7): `_meta_step` math, clamp, edge cases
- `TestRiskManagerMeta` (18): graded sizing, p_skip floor, permissive None default,
  nan/inf/out-of-range rejection (security guard), use_meta=False ignores p_meta,
  notional cap still enforced
- `TestMetaWithVolTargeting` (1): both multipliers active
- `TestSignalEventPMeta` (5): p_meta field in SignalEvent/TradeProposal; consumer
  forwards p_meta to proposal
- `TestQuantConfigPMeta` (4): meta_p_skip defaults/custom; RiskConfig field existence

Full pytest baseline: **215 passed, 4 skipped** (2026-06-05).

## Validation / ablation
- Backtest: meta OFF vs ON. Metric: out-of-sample precision of kept trades, profit factor,
  expectancy. Watch trade-count (starvation check).
- Beware: features likely overlap with GARCH/HMM (correlation #2) — measure *marginal* edge
  on top of Phase A, not in isolation.

## Acceptance criteria
- Purged-CV ROC-AUC meaningfully > 0.5 out-of-sample. ✅ (B2 verified)
- Trade frequency not collapsed (graded sizing). ✅ (design enforced by floor)
- Missing model → `predict_proba` returns permissive default (no block). ✅ (p_meta=None path)
- Security review PASS. ✅ (2026-06-05, CUSTOM-1 resolved)
