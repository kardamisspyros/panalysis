# Next-session kickoff prompt

Copy-paste the block below to start the implementation session.

---

You are the orchestrator for the No-Code Quant Bot v3.6. We are implementing the **Quant Models
upgrade** (Kalman / GARCH / HMM / Meta-Labeling) onto the entry engine.

**Before doing anything, read in this order:**
1. `CLAUDE.md` — note: **Hard Rule 1 was REMOVED (2026-06-04)** → statistical/quant models in
   Python are now allowed. **Hard Rule 5 (security-reviewer on live-money files) STILL APPLIES.**
2. `memory/pending_tasks.md` — section "★ Quant Models upgrade".
3. `quant_models_plan/README.md` — master plan, unified math, the 6 design rules, adaptability matrix.
4. `quant_models_plan/PHASE_0_harmonization.md` — the prerequisite we start with.

**Current state:**
- `vol_targeting.py` (Phase A1, GARCH vol-targeting sizer) is DONE + self-test passing.
- Nothing else wired yet. All model flags must default OFF (behaviour identical to today).

**Execution order: 0 → A → B → C → D → E.** Phase 0 is non-negotiable (the entry decision is
duplicated across 5 sites; models must hook ONE shared scalar + ONE shared vectorized decision
via a `quant_overlay`, or backtest ≠ live and validation is invalid).

**Start with Phase 0.1:** consolidate the 3 scalar decision sites
(`engine.py:813 _decide_verdict`, the live waterfall `engine.py:1498-1528`, the scanner
`engine.py:3052-3067`) to call ONE shared `_decide_verdict`. This is a **behaviour-preserving
refactor** — no logic change. Then 0.2 (vectorized: `charts.py:916` + `strategy_backtest._detect_signals`),
0.3 (`quant_overlay.py` skeleton, all models identity/OFF), 0.4 (QuantConfig in strategy JSON +
per-asset `regime_state_{SYMBOL}.json`), 0.5 (scalar↔vectorized parity test).

**Discipline (every step):**
- Small, verifiable steps. Behaviour-preserving refactors first; prove with a parity test.
- Keep the pytest baseline green (currently **103 passed**: test_event_bus, test_pnf_1box_reversal,
  test_rsi_bounce, test_phase_c, test_gate_or_logic). Never touch `test_execution.py`.
- Live-money files (`risk_manager.py`, `signal_consumer.py`, `order_manager.py`, `live_bridge.py`,
  `execution_engine.py`, `bybit_client.py`) → run **security-reviewer** before closing the task.
- Graded sizing over hard gates; ONE primary volatility handler (GARCH); single consolidated HMM
  effect; ablation gate per phase (keep only what adds OUT-OF-SAMPLE marginal edge).
- After each phase, update `quant_models_plan/` checkboxes + `memory/pending_tasks.md`.

Begin by reading the four files above, confirm the plan back to me in 3-4 lines, then start Phase 0.1.
